//! Native NHWC inference engine for `PP-OCRv6_small_det` and `PP-OCRv6_tiny_det`.
//!
//! Features:
//! - L2-tiled fused stem (`u8` RGB -> `3x256` BGR LUT -> Conv0 -> MaxPool||Conv1->Conv2 -> Conv3 -> Conv4)
//! - Tile-pipelined L2-resident fused FFN (eliminates expansion tensor + Mul/Gelu/Add passes)
//! - FPN SE-Add algebraic folding (`X * (1 + scale)`) + exact `GAP(W X) = W * GAP(X)` hoisting
//! - L2-tiled fused DB head (`Concat(up8,up4,up2,p2)` -> Direct 3x3 Conv -> Fused Dual-ConvTranspose)

use crate::image::ResizePlan;
use crate::native::blocks::{
    match_add_pair, match_backbone_block, match_conv, match_relu, match_se, match_stem_v6,
    matvec_packed, pack_dense_conv, BackboneBlock, Cursor, DenseConv, SeBlock, StemV6,
};
use crate::native::conv::{
    compute_dw_gap_exact, compute_fused_lat_dw_gap_exact, conv_dense_row, dw_then_pw_se_fused,
    fused_lat_up2_pan_head, lateral_se_plus_up2_fused, DualConvTranspose, DwWeights,
};
use crate::native::gemm::{gemm_packed_par, Activation, Epilogue, PackedB, PanelWidth};
use crate::native::onnx::parse_onnx;
use crate::native::pool::{AlignedBuf, DetArena, EnginePool};
use crate::ImageRef;

struct FpnLateral {
    w: PackedB, // [fpn_c, in_c, 1, 1], bias-free!
    se: SeBlock,
}

struct FpnPanHead {
    dw: DwWeights, // 7x7 (small_det) or 5x5 (tiny_det)
    pad: usize,
    pw: PackedB,   // [c_head, fpn_c, 1, 1], bias-free!
    se: SeBlock,
}

pub(crate) struct NativeDetModel {
    stem: StemV6,
    stages: [Vec<BackboneBlock>; 4],
    stage_c: [usize; 4],
    c_head: usize,
    // Lateral projections for [P5, P4, P3, P2]
    laterals: [FpnLateral; 4],
    // PAN heads for [out5, out4, out3, out2]
    pan_heads: [FpnPanHead; 4],
    head_conv: DenseConv, // 4*c_head -> c_head, 3x3 s1 p1 + Relu
    dual_ct: DualConvTranspose,
    bgr_lut: [[f32; 256]; 3],
}

fn build_imagenet_bgr_lut() -> [[f32; 256]; 3] {
    const MEAN: [f32; 3] = [0.485, 0.456, 0.406];
    const STD: [f32; 3] = [0.229, 0.224, 0.225];
    let mut lut = [[0.0f32; 256]; 3];
    for c in 0..3 {
        for (v, dst) in lut[c].iter_mut().enumerate() {
            *dst = (v as f32 / 255.0 - MEAN[c]) / STD[c];
        }
    }
    lut
}

/// Strictly match and compile a `PP-OCRv6_small_det` or `PP-OCRv6_tiny_det` ONNX graph.
/// Returns `None` if anything is unrecognized so caller falls back to `rten::Model`.
pub(crate) fn try_load_det(onnx_bytes: &[u8]) -> Option<NativeDetModel> {
    let graph = parse_onnx(onnx_bytes)?;
    if graph.opset < 11 || graph.inputs.len() != 1 || graph.outputs.len() != 1 {
        return None;
    }

    let mut c = Cursor::new(&graph);
    let (stem, mut cur_name) = match_stem_v6(&mut c, &graph.inputs[0])?;
    let mut cur_c = stem.conv4.oc;

    // 4 stages: stage 0 has 2 blocks (Res, Res); stage 1 has 3 (Down, Res, Res);
    // stage 2 has 5 (Down, Res, Res, Res, Res); stage 3 has 3 (Down, Res, Res).
    // Match flexibly until we hit the bias-free lateral 1x1 conv of LKPAN!
    let mut stages: [Vec<BackboneBlock>; 4] = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
    let mut stage_taps: [String; 4] = Default::default();
    let mut stage_c = [0usize; 4];
    let mut st = 0usize;

    loop {
        // Check if next node is a depthwise 3x3 Conv (another backbone block) vs 1x1 Conv (FPN start).
        let next = c.peek()?;
        if next.op_type != "Conv" {
            return None;
        }
        let group = next.attr_i("group").unwrap_or(1);
        if group == 1 {
            // End of final stage (stage 3)
            if st != 3 || stages[3].is_empty() {
                return None;
            }
            stage_taps[3] = cur_name.clone();
            stage_c[3] = cur_c;
            break;
        }
        let strides = next.attr_ints("strides").unwrap_or(&[1, 1]);
        if strides == [2, 2] {
            if st >= 3 || stages[st].is_empty() {
                return None;
            }
            stage_taps[st] = cur_name.clone();
            stage_c[st] = cur_c;
            st += 1;
        } else if strides != [1, 1] {
            return None;
        }
        let (blk, out_name, out_c) = match_backbone_block(&mut c, &cur_name, cur_c)?;
        stages[st].push(blk);
        cur_name = out_name;
        cur_c = out_c;
    }

    // LKPAN Lateral SE-Add projections for P5, P4, P3, P2 (indices 3, 2, 1, 0 in stage_taps)
    let mut lat_outs: [String; 4] = Default::default();
    let mut lat_vec = Vec::with_capacity(4);
    let mut fpn_c = 0usize;
    for (idx, tap_idx) in [3usize, 2, 1, 0].into_iter().enumerate() {
        let rc = match_conv(&mut c, &stage_taps[tap_idx], false)?;
        if rc.is_dw || rc.kh != 1 || rc.kw != 1 || rc.bias.is_some() || rc.ic != stage_c[tap_idx] {
            return None;
        }
        if idx == 0 {
            fpn_c = rc.oc;
        } else if rc.oc != fpn_c {
            return None;
        }
        let (se, out_name) = match_se(&mut c, &rc.out_name, fpn_c, true)?;
        let w = PackedB::from_conv_oihw(&rc.w, fpn_c, rc.ic, 1, 1, PanelWidth::auto_kn(rc.ic, fpn_c));
        lat_vec.push(FpnLateral { w, se });
        lat_outs[idx] = out_name;
    }
    let laterals: [FpnLateral; 4] = lat_vec.try_into().ok()?;

    // Top-down Resize 2x + Add chain: out5 = lat[0], out4 = lat[1] + up2(out5), ...
    let mut td_outs: [String; 4] = Default::default();
    td_outs[0] = lat_outs[0].clone();
    for i in 1..4 {
        let up = match_resize_nearest(&mut c, &td_outs[i - 1], 2.0)?;
        td_outs[i] = match_add_pair(&mut c, &lat_outs[i], &up)?;
    }

    // PAN heads: DW(5x5 or 7x7) -> 1x1(fpn_c -> c_head, no bias) -> SE-Add for [out5, out4, out3, out2]
    let mut pan_outs: [String; 4] = Default::default();
    let mut pan_vec = Vec::with_capacity(4);
    let mut c_head = 0usize;
    for i in 0..4 {
        let dw_raw = match_conv(&mut c, &td_outs[i], false)?;
        if !dw_raw.is_dw || dw_raw.sh != 1 || dw_raw.sw != 1 || dw_raw.kh != dw_raw.kw || dw_raw.ic != fpn_c {
            return None;
        }
        if dw_raw.pad_top != dw_raw.kh / 2 || dw_raw.pad_left != dw_raw.kw / 2 {
            return None;
        }
        let pad = dw_raw.pad_top;
        let dw = DwWeights::from_oihw(&dw_raw.w, dw_raw.bias.as_deref(), fpn_c, dw_raw.kh, dw_raw.kw);

        let pw_raw = match_conv(&mut c, &dw_raw.out_name, false)?;
        if pw_raw.is_dw || pw_raw.kh != 1 || pw_raw.kw != 1 || pw_raw.bias.is_some() || pw_raw.ic != fpn_c {
            return None;
        }
        if i == 0 {
            c_head = pw_raw.oc;
        } else if pw_raw.oc != c_head {
            return None;
        }
        let (se, out_name) = match_se(&mut c, &pw_raw.out_name, c_head, true)?;
        let pw = PackedB::from_conv_oihw(&pw_raw.w, c_head, fpn_c, 1, 1, PanelWidth::auto_kn(fpn_c, c_head));
        pan_vec.push(FpnPanHead { dw, pad, pw, se });
        pan_outs[i] = out_name;
    }
    let pan_heads: [FpnPanHead; 4] = pan_vec.try_into().ok()?;

    // Resize 8x(p5), 4x(p4), 2x(p3), Concat([p5_8x, p4_4x, p3_2x, p2], axis=1)
    let p5_up = match_resize_nearest(&mut c, &pan_outs[0], 8.0)?;
    let p4_up = match_resize_nearest(&mut c, &pan_outs[1], 4.0)?;
    let p3_up = match_resize_nearest(&mut c, &pan_outs[2], 2.0)?;
    let cat = c.next_op("Concat")?;
    if cat.attr_i("axis") != Some(1)
        || cat.inputs.len() != 4
        || cat.inputs[0] != p5_up
        || cat.inputs[1] != p4_up
        || cat.inputs[2] != p3_up
        || cat.inputs[3] != pan_outs[3]
    {
        return None;
    }

    // DB Head Conv65: 4*c_head -> c_head, 3x3 s1 p1 + Relu
    let hc_raw = match_conv(&mut c, &cat.outputs[0], false)?;
    if hc_raw.is_dw || hc_raw.kh != 3 || hc_raw.kw != 3 || hc_raw.sh != 1 || hc_raw.sw != 1 || hc_raw.pad_top != 1 || hc_raw.pad_left != 1 || hc_raw.ic != 4 * c_head || hc_raw.oc != c_head {
        return None;
    }
    let hc_relu = match_relu(&mut c, &hc_raw.out_name)?;
    let head_conv = pack_dense_conv(hc_raw)?;

    // Dual ConvTranspose 2x2 s2
    let ct1 = c.next_op("ConvTranspose")?;
    if ct1.inputs.len() < 2
        || ct1.inputs[0] != hc_relu
        || ct1.attr_ints("kernel_shape") != Some(&[2, 2])
        || ct1.attr_ints("strides") != Some(&[2, 2])
        || ct1.attr_ints("pads").unwrap_or(&[0, 0, 0, 0]) != [0, 0, 0, 0]
        || ct1.attr_i("group").unwrap_or(1) != 1
    {
        return None;
    }
    let (ct1_d, ct1_w) = c.init_f32(&ct1.inputs[1])?;
    if ct1_d != [c_head, c_head, 2, 2] {
        return None;
    }
    let ct1_add = c.next_op("Add")?;
    if ct1_add.inputs.len() != 2 || ct1_add.inputs[0] != ct1.outputs[0] {
        return None;
    }
    let (_, ct1_b) = c.init_f32(&ct1_add.inputs[1])?;
    if ct1_b.len() != c_head {
        return None;
    }
    let ct1_relu = match_relu(&mut c, &ct1_add.outputs[0])?;

    let ct2 = c.next_op("ConvTranspose")?;
    if ct2.inputs.len() < 2
        || ct2.inputs[0] != ct1_relu
        || ct2.attr_ints("kernel_shape") != Some(&[2, 2])
        || ct2.attr_ints("strides") != Some(&[2, 2])
        || ct2.attr_ints("pads").unwrap_or(&[0, 0, 0, 0]) != [0, 0, 0, 0]
        || ct2.attr_i("group").unwrap_or(1) != 1
    {
        return None;
    }
    let (ct2_d, ct2_w) = c.init_f32(&ct2.inputs[1])?;
    if ct2_d != [c_head, 1, 2, 2] {
        return None;
    }
    let ct2_add = c.next_op("Add")?;
    if ct2_add.inputs.len() != 2 || ct2_add.inputs[0] != ct2.outputs[0] {
        return None;
    }
    let ct2_b = c.init_scalar_f32(&ct2_add.inputs[1])?;
    let sig = c.next_op("Sigmoid")?;
    if sig.inputs.len() != 1 || sig.inputs[0] != ct2_add.outputs[0] || sig.outputs[0] != graph.outputs[0] {
        return None;
    }
    if !c.is_eof() {
        return None;
    }

    let dual_ct = DualConvTranspose::new(ct1_w, ct1_b, ct2_w, ct2_b, c_head);

    Some(NativeDetModel {
        stem,
        stages,
        stage_c,
        c_head,
        laterals,
        pan_heads,
        head_conv,
        dual_ct,
        bgr_lut: build_imagenet_bgr_lut(),
    })
}

fn match_resize_nearest(c: &mut Cursor<'_>, expected_in: &str, scale: f32) -> Option<String> {
    let n = c.next_op("Resize")?;
    if n.inputs.len() < 3
        || n.inputs[0] != expected_in
        || n.attr_s("mode") != Some("nearest")
        || n.attr_s("coordinate_transformation_mode") != Some("asymmetric")
        || n.attr_s("nearest_mode") != Some("floor")
    {
        return None;
    }
    let (_, sc) = c.init_f32(&n.inputs[2])?;
    if sc.len() != 4 || (sc[0] - 1.0).abs() > 1e-5 || (sc[1] - 1.0).abs() > 1e-5 || (sc[2] - scale).abs() > 1e-5 || (sc[3] - scale).abs() > 1e-5 {
        return None;
    }
    Some(n.outputs[0].clone())
}

impl NativeDetModel {
    /// Run full PP-OCRv6 detector directly from `ImageRef<'_>` (zero intermediate `rgb` buffer!)
    /// at resized dimensions `h x w` (multiples of 32), writing the `[h * w]` probability map
    /// into lifetime-aliased `arena.p2` and returning it.
    pub fn run<'a>(&self, pool: &EnginePool, img: ImageRef<'_>, h: usize, w: usize, arena: &'a mut DetArena) -> &'a [f32] {
        debug_assert!(h >= 32 && w >= 32 && h.is_multiple_of(32) && w.is_multiple_of(32));
        let nt = pool.num_threads();
        arena.ensure_scratch(nt);

        let h4 = h / 4;
        let w4 = w / 4;
        let c1 = self.stem.conv4.oc;

        // 1. Zero-`rgb` rolling-ring stem (`STRIP_H4 = 16`) -> writes into `arena.p2` when stage 0
        //    has even block count (else `arena.a`) so stage 0 lands in `arena.p2` with ZERO swaps!
        let s0_starts_in_tap = self.stages[0].len().is_multiple_of(2);
        let stem_out = if s0_starts_in_tap { &mut arena.p2 } else { &mut arena.a };
        stem_out.ensure_len(h4 * w4 * c1);
        let out_addr = stem_out.as_mut_ptr() as usize;
        {
            const STRIP_H4: usize = 16;
            let plan = ResizePlan::new(img.width(), img.height(), w, h);
            let n_strips = h4.div_ceil(STRIP_H4);
            let scratch_ptrs: Vec<usize> = arena.scratch.iter_mut().take(nt).map(|s| s as *mut _ as usize).collect();
            pool.par_for(n_strips, |tid, si| {
                let y4_0 = si * STRIP_H4;
                let y4_1 = (y4_0 + STRIP_H4).min(h4);
                let scratch = unsafe { &mut *(scratch_ptrs[tid] as *mut crate::native::pool::ThreadScratch) };
                unsafe {
                    self.stem.run_strip_from_image(
                        img,
                        &plan,
                        &self.bgr_lut,
                        h,
                        w,
                        y4_0,
                        y4_1,
                        out_addr as *mut f32,
                        scratch,
                    );
                }
            });
        }

        // 2. Backbone stages 0..4 (ZERO `std::mem::swap` -> `p2..p5` NEVER bloat to `arena.a` size,
        //    and non-SE blocks run fused `DW 3x3 -> FFN` without ever touching `arena.b`!).
        let mut cur_h = h4;
        let mut cur_w = w4;
        let mut stage_hw = [(0usize, 0usize); 4];
        let mut stage_gaps = [[0.0f32; 512]; 4];

        // Stage 0 -> arena.p2
        let (h0, w0) = run_stage_blocks(
            pool,
            &self.stages[0],
            &mut arena.a,
            &mut arena.b,
            &mut arena.p2,
            s0_starts_in_tap,
            cur_h,
            cur_w,
            &mut stage_gaps[0][..self.stage_c[0]],
            &mut arena.scratch,
        );
        stage_hw[0] = (h0, w0);
        cur_h = h0;
        cur_w = w0;

        // Stage 1 (starts from arena.p2) -> arena.p3
        let (h1, w1) = run_stage_from_tap(
            pool,
            &self.stages[1],
            &arena.p2,
            &mut arena.a,
            &mut arena.b,
            &mut arena.p3,
            cur_h,
            cur_w,
            &mut stage_gaps[1][..self.stage_c[1]],
            &mut arena.scratch,
        );
        stage_hw[1] = (h1, w1);
        cur_h = h1;
        cur_w = w1;

        // Stage 2 (starts from arena.p3) -> arena.p4
        let (h2, w2) = run_stage_from_tap(
            pool,
            &self.stages[2],
            &arena.p3,
            &mut arena.a,
            &mut arena.b,
            &mut arena.p4,
            cur_h,
            cur_w,
            &mut stage_gaps[2][..self.stage_c[2]],
            &mut arena.scratch,
        );
        stage_hw[2] = (h2, w2);
        cur_h = h2;
        cur_w = w2;

        // Stage 3 (starts from arena.p4) -> arena.p5
        let (h3, w3) = run_stage_from_tap(
            pool,
            &self.stages[3],
            &arena.p4,
            &mut arena.a,
            &mut arena.b,
            &mut arena.p5,
            cur_h,
            cur_w,
            &mut stage_gaps[3][..self.stage_c[3]],
            &mut arena.scratch,
        );
        stage_hw[3] = (h3, w3);

        // 3. Lifetime-Aliased LKPAN Top-Down + PAN Heads (P5 -> P4 -> P3 -> P2):
        //    Once a level's lateral consumes `p_k`, `p_k` is dead and immediately receives `pan_k`
        //    (always smaller than `p_k` -> zero allocations!). Level 2 writes `pan2` into `arena.a`.
        let c_head = self.c_head;

        // Level 5 (stage 3): p5 -> out5 in arena.b -> pan5 in arena.p5
        let (h_s3, w_s3) = stage_hw[3];
        run_fpn_lateral(
            pool,
            &self.laterals[0],
            arena.p5.as_slice(),
            &stage_gaps[3][..self.stage_c[3]],
            h_s3 * w_s3,
            &mut arena.scaled_lat,
            &mut arena.b,
        );
        run_pan_head_fused(
            pool,
            &self.pan_heads[0],
            arena.b.as_slice(),
            h_s3,
            w_s3,
            &mut arena.scaled_pw,
            &mut arena.p5,
            &mut arena.scratch,
        );

        // Level 4 (stage 2): p4 + up2(out5=b) -> out4 in arena.a -> pan4 in arena.p4
        let (h_s2, w_s2) = stage_hw[2];
        run_fpn_lateral_up2(
            pool,
            &self.laterals[1],
            arena.p4.as_slice(),
            &stage_gaps[2][..self.stage_c[2]],
            h_s2,
            w_s2,
            arena.b.as_slice(),
            h_s3,
            w_s3,
            &mut arena.scaled_lat,
            &mut arena.a,
            &mut arena.scratch,
        );
        run_pan_head_fused(
            pool,
            &self.pan_heads[1],
            arena.a.as_slice(),
            h_s2,
            w_s2,
            &mut arena.scaled_pw,
            &mut arena.p4,
            &mut arena.scratch,
        );

        // Level 3 (stage 1): p3 + up2(out4=a) -> out3 in arena.b -> pan3 in arena.p3
        let (h_s1, w_s1) = stage_hw[1];
        run_fpn_lateral_up2(
            pool,
            &self.laterals[2],
            arena.p3.as_slice(),
            &stage_gaps[1][..self.stage_c[1]],
            h_s1,
            w_s1,
            arena.a.as_slice(),
            h_s2,
            w_s2,
            &mut arena.scaled_lat,
            &mut arena.b,
            &mut arena.scratch,
        );
        run_pan_head_fused(
            pool,
            &self.pan_heads[2],
            arena.b.as_slice(),
            h_s1,
            w_s1,
            &mut arena.scaled_pw,
            &mut arena.p3,
            &mut arena.scratch,
        );

        // Level 2 (stage 0): fused rolling-ring lat[3](p2) + up2(out3=b) -> pan2 in arena.a!
        let (h_s0, w_s0) = stage_hw[0];
        run_fpn_level2_fused(
            pool,
            &self.laterals[3],
            &self.pan_heads[3],
            arena.p2.as_slice(),
            &stage_gaps[0][..self.stage_c[0]],
            h_s0,
            w_s0,
            arena.b.as_slice(),
            h_s1,
            w_s1,
            &mut arena.scaled_lat,
            &mut arena.scaled_pw,
            &mut arena.a,
            &mut arena.scratch,
        );

        // 4. L2-Tiled Fused DB Head (`STRIP_H4 = 8`):
        //    Reads `pan5=p5`, `pan4=p4`, `pan3=p3`, `pan2=a`, writes `prob[h * w]` directly into
        //    dead `arena.p2` (already `2..3x` larger than `h * w` -> zero allocation & zero page faults!).
        arena.p2.ensure_len(h * w);
        {
            const STRIP_H4: usize = 8;
            let n_strips = h4.div_ceil(STRIP_H4);
            let cat_c = 4 * c_head;
            let p5 = arena.p5.as_ptr() as usize;
            let p4 = arena.p4.as_ptr() as usize;
            let p3 = arena.p3.as_ptr() as usize;
            let p2 = arena.a.as_ptr() as usize;
            let prob_addr = arena.p2.as_mut_ptr() as usize;
            let scratch_ptrs: Vec<usize> = arena.scratch.iter_mut().take(nt).map(|s| s as *mut _ as usize).collect();
            let epi_hc = Epilogue::bias_act(self.head_conv.bias.as_ref().map(|b| b.as_slice()), Activation::Relu);

            pool.par_for(n_strips, |tid, si| {
                let y4_0 = si * STRIP_H4;
                let y4_1 = (y4_0 + STRIP_H4).min(h4);
                let cy_start = y4_0.saturating_sub(1);
                let cy_end = (y4_1 + 1).min(h4);
                let cy_rows = cy_end - cy_start;

                let sc = unsafe { &mut *(scratch_ptrs[tid] as *mut crate::native::pool::ThreadScratch) };
                sc.buf_a.ensure_len(cy_rows * w4 * cat_c);
                sc.buf_b.ensure_len(w4 * c_head);
                sc.buf_c.ensure_len(w4 * 4 * c_head);
                sc.buf_d.ensure_len(w4 * 16);

                let cat_ptr = sc.buf_a.as_mut_ptr();
                let p5_ptr = p5 as *const f32;
                let p4_ptr = p4 as *const f32;
                let p3_ptr = p3 as *const f32;
                let p2_ptr = p2 as *const f32;
                for cy in cy_start..cy_end {
                    let row_dst = unsafe { cat_ptr.add((cy - cy_start) * w4 * cat_c) };
                    let y5 = (cy / 8).min(h_s3 - 1);
                    let y4 = (cy / 4).min(h_s2 - 1);
                    let y3 = (cy / 2).min(h_s1 - 1);
                    let r5 = unsafe { p5_ptr.add(y5 * w_s3 * c_head) };
                    let r4 = unsafe { p4_ptr.add(y4 * w_s2 * c_head) };
                    let r3 = unsafe { p3_ptr.add(y3 * w_s1 * c_head) };
                    let r2 = unsafe { p2_ptr.add(cy * w4 * c_head) };
                    if c_head == 24 {
                        for x in 0..w4 {
                            let d = unsafe { row_dst.add(x * 96) };
                            let x5 = (x >> 3).min(w_s3 - 1);
                            let x4 = (x >> 2).min(w_s2 - 1);
                            let x3 = (x >> 1).min(w_s1 - 1);
                            unsafe {
                                std::ptr::copy_nonoverlapping(r5.add(x5 * 24), d, 24);
                                std::ptr::copy_nonoverlapping(r4.add(x4 * 24), d.add(24), 24);
                                std::ptr::copy_nonoverlapping(r3.add(x3 * 24), d.add(48), 24);
                                std::ptr::copy_nonoverlapping(r2.add(x * 24), d.add(72), 24);
                            }
                        }
                    } else if c_head == 16 {
                        for x in 0..w4 {
                            let d = unsafe { row_dst.add(x * 64) };
                            let x5 = (x >> 3).min(w_s3 - 1);
                            let x4 = (x >> 2).min(w_s2 - 1);
                            let x3 = (x >> 1).min(w_s1 - 1);
                            unsafe {
                                std::ptr::copy_nonoverlapping(r5.add(x5 * 16), d, 16);
                                std::ptr::copy_nonoverlapping(r4.add(x4 * 16), d.add(16), 16);
                                std::ptr::copy_nonoverlapping(r3.add(x3 * 16), d.add(32), 16);
                                std::ptr::copy_nonoverlapping(r2.add(x * 16), d.add(48), 16);
                            }
                        }
                    } else {
                        for x in 0..w4 {
                            let d = unsafe { row_dst.add(x * cat_c) };
                            let x5 = (x >> 3).min(w_s3 - 1);
                            let x4 = (x >> 2).min(w_s2 - 1);
                            let x3 = (x >> 1).min(w_s1 - 1);
                            unsafe {
                                std::ptr::copy_nonoverlapping(r5.add(x5 * c_head), d, c_head);
                                std::ptr::copy_nonoverlapping(r4.add(x4 * c_head), d.add(c_head), c_head);
                                std::ptr::copy_nonoverlapping(r3.add(x3 * c_head), d.add(2 * c_head), c_head);
                                std::ptr::copy_nonoverlapping(r2.add(x * c_head), d.add(3 * c_head), c_head);
                            }
                        }
                    }
                }

                let hc_row = sc.buf_b.as_mut_ptr();
                let mid_ct = sc.buf_c.as_mut_ptr();
                let out4_ct = sc.buf_d.as_mut_ptr();
                let prob_ptr = prob_addr as *mut f32;
                for oy in y4_0..y4_1 {
                    unsafe {
                        conv_dense_row(
                            cat_ptr,
                            h4,
                            cy_start,
                            w4,
                            cat_c,
                            &self.head_conv.w,
                            3,
                            3,
                            1,
                            1,
                            1,
                            1,
                            oy,
                            w4,
                            hc_row,
                            c_head,
                            epi_hc,
                        );
                        self.dual_ct.run_row(hc_row, w4, oy, w, prob_ptr, mid_ct, out4_ct);
                    }
                }
            });
        }
        &arena.p2.as_slice()[..h * w]
    }
}

/// Run a sequence of same-stage backbone blocks ping-ponging between `cur_in` (`arena.a`) and
/// `tap_out` (`arena.p2..p5`) with ZERO `std::mem::swap` so tap buffers NEVER inherit `arena.a`'s
/// larger capacity! Caller places the initial input in `tap_out` iff `blocks.len()` is even.
#[allow(clippy::too_many_arguments)]
fn run_stage_blocks(
    pool: &EnginePool,
    blocks: &[BackboneBlock],
    cur_in: &mut AlignedBuf,
    mid: &mut AlignedBuf,
    tap_out: &mut AlignedBuf,
    mut use_tap_as_in: bool,
    mut h: usize,
    mut w: usize,
    gap_out: &mut [f32],
    scratch: &mut [crate::native::pool::ThreadScratch],
) -> (usize, usize) {
    debug_assert_eq!(use_tap_as_in, blocks.len().is_multiple_of(2));
    let last = blocks.len() - 1;
    for (i, blk) in blocks.iter().enumerate() {
        let gap = if i == last { Some(&mut *gap_out) } else { None };
        if !use_tap_as_in {
            (h, w) = blk.run_par(pool, cur_in.as_slice(), h, w, mid, tap_out, gap, scratch);
            use_tap_as_in = true;
        } else {
            (h, w) = blk.run_par(pool, tap_out.as_slice(), h, w, mid, cur_in, gap, scratch);
            use_tap_as_in = false;
        }
    }
    debug_assert!(use_tap_as_in, "final stage block must land in tap_out without swapping buffers");
    (h, w)
}

#[allow(clippy::too_many_arguments)]
fn run_stage_from_tap(
    pool: &EnginePool,
    blocks: &[BackboneBlock],
    prev_tap: &AlignedBuf,
    buf_a: &mut AlignedBuf,
    buf_b: &mut AlignedBuf,
    tap_out: &mut AlignedBuf,
    h: usize,
    w: usize,
    gap_out: &mut [f32],
    scratch: &mut [crate::native::pool::ThreadScratch],
) -> (usize, usize) {
    if blocks.len() == 1 {
        return blocks[0].run_par(pool, prev_tap.as_slice(), h, w, buf_b, tap_out, Some(gap_out), scratch);
    }
    let rem_even = (blocks.len() - 1).is_multiple_of(2);
    if rem_even {
        let (h1, w1) = blocks[0].run_par(pool, prev_tap.as_slice(), h, w, buf_b, tap_out, None, scratch);
        run_stage_blocks(pool, &blocks[1..], buf_a, buf_b, tap_out, true, h1, w1, gap_out, scratch)
    } else {
        let (h1, w1) = blocks[0].run_par(pool, prev_tap.as_slice(), h, w, buf_b, buf_a, None, scratch);
        run_stage_blocks(pool, &blocks[1..], buf_a, buf_b, tap_out, false, h1, w1, gap_out, scratch)
    }
}

#[allow(clippy::too_many_arguments)]
fn run_fpn_lateral(
    pool: &EnginePool,
    lat: &FpnLateral,
    inp: &[f32],
    gap_in: &[f32],
    m: usize,
    scaled_w: &mut PackedB,
    out: &mut crate::native::pool::AlignedBuf,
) {
    let fpn_c = lat.w.n;
    out.ensure_len(m * fpn_c);
    // Exact hoisting: GAP(W @ X) = W @ GAP(X) because lateral 1x1 conv has no bias!
    let mut gap_y = [0.0f32; 256];
    let mut scale = [0.0f32; 256];
    matvec_packed(gap_in, &lat.w, &mut gap_y[..fpn_c]);
    lat.se.eval(&gap_y[..fpn_c], &mut scale[..fpn_c], true); // 1.0 + HardSigmoid(...)
    lat.w.scale_cols_into(&scale[..fpn_c], scaled_w);
    gemm_packed_par(
        pool,
        inp,
        scaled_w.k,
        scaled_w,
        out.as_mut_slice(),
        fpn_c,
        m,
        Epilogue::bias_act(None, Activation::None),
    );
}

#[allow(clippy::too_many_arguments)]
fn run_fpn_lateral_up2(
    pool: &EnginePool,
    lat: &FpnLateral,
    inp: &[f32],
    gap_in: &[f32],
    fh: usize,
    fw: usize,
    coarse: &[f32],
    ch: usize,
    cw: usize,
    scaled_w: &mut PackedB,
    out: &mut crate::native::pool::AlignedBuf,
    scratch: &mut [crate::native::pool::ThreadScratch],
) {
    let fpn_c = lat.w.n;
    out.ensure_len(fh * fw * fpn_c);
    let mut gap_y = [0.0f32; 256];
    let mut scale = [0.0f32; 256];
    matvec_packed(gap_in, &lat.w, &mut gap_y[..fpn_c]);
    lat.se.eval(&gap_y[..fpn_c], &mut scale[..fpn_c], true);
    lat.w.scale_cols_into(&scale[..fpn_c], scaled_w);
    lateral_se_plus_up2_fused(pool, inp, fh, fw, scaled_w, None, coarse, ch, cw, out.as_mut_slice(), scratch);
}

#[allow(clippy::too_many_arguments)]
fn run_pan_head_fused(
    pool: &EnginePool,
    head: &FpnPanHead,
    inp: &[f32],
    h: usize,
    w: usize,
    scaled_pw: &mut PackedB,
    out: &mut crate::native::pool::AlignedBuf,
    scratch: &mut [crate::native::pool::ThreadScratch],
) {
    let fpn_c = head.dw.c;
    let c_head = head.pw.n;
    out.ensure_len(h * w * c_head);

    let mut gap_dw = [0.0f32; 256];
    compute_dw_gap_exact(pool, inp, h, w, &head.dw, head.pad, &mut gap_dw[..fpn_c], scratch);

    let mut gap_y = [0.0f32; 128];
    let mut scale = [0.0f32; 128];
    matvec_packed(&gap_dw[..fpn_c], &head.pw, &mut gap_y[..c_head]);
    head.se.eval(&gap_y[..c_head], &mut scale[..c_head], true);
    head.pw.scale_cols_into(&scale[..c_head], scaled_pw);

    dw_then_pw_se_fused(pool, inp, h, w, &head.dw, head.pad, scaled_pw, None, out.as_mut_slice(), scratch);
}

#[allow(clippy::too_many_arguments)]
fn run_fpn_level2_fused(
    pool: &EnginePool,
    lat: &FpnLateral,
    head: &FpnPanHead,
    p2: &[f32],
    gap_p2: &[f32],
    h0: usize,
    w0: usize,
    out3: &[f32],
    h1: usize,
    w1: usize,
    scaled_lat: &mut PackedB,
    scaled_pw: &mut PackedB,
    pan2_out: &mut crate::native::pool::AlignedBuf,
    scratch: &mut [crate::native::pool::ThreadScratch],
) {
    let fpn_c = lat.w.n;
    let c_head = head.pw.n;
    pan2_out.ensure_len(h0 * w0 * c_head);

    // 1. Pre-scale lateral[3] weights by SE_lat(GAP(p2) @ W_lat).
    let mut gap_lat = [0.0f32; 256];
    let mut se_lat = [0.0f32; 256];
    matvec_packed(gap_p2, &lat.w, &mut gap_lat[..fpn_c]);
    lat.se.eval(&gap_lat[..fpn_c], &mut se_lat[..fpn_c], true);
    lat.w.scale_cols_into(&se_lat[..fpn_c], scaled_lat);

    // 2. Compute exact GAP(DW(p2 @ W_lat_scaled + up2(out3))) algebraically without materializing out2!
    let mut gap_dw = [0.0f32; 256];
    compute_fused_lat_dw_gap_exact(
        pool,
        p2,
        h0,
        w0,
        scaled_lat,
        out3,
        h1,
        w1,
        &head.dw,
        head.pad,
        &mut gap_dw[..fpn_c],
        scratch,
    );

    // 3. Pre-scale pan_head[3].pw by SE_pan(GAP_dw @ W_pw).
    let mut gap_y = [0.0f32; 128];
    let mut se_pan = [0.0f32; 128];
    matvec_packed(&gap_dw[..fpn_c], &head.pw, &mut gap_y[..c_head]);
    head.se.eval(&gap_y[..c_head], &mut se_pan[..c_head], true);
    head.pw.scale_cols_into(&se_pan[..c_head], scaled_pw);

    // 4. Stream out2 through L2-resident kh-row ring buffer directly into DW -> PW_scaled -> pan2!
    fused_lat_up2_pan_head(
        pool,
        p2,
        h0,
        w0,
        scaled_lat,
        out3,
        h1,
        w1,
        &head.dw,
        head.pad,
        scaled_pw,
        pan2_out.as_mut_slice(),
        scratch,
    );
}
