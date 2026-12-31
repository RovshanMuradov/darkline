//! Native NHWC inference engine for `PP-OCRv6_small_det` and `PP-OCRv6_tiny_det`.
//!
//! Features:
//! - L2-tiled fused stem (`u8` RGB -> `3x256` BGR LUT -> Conv0 -> MaxPool||Conv1->Conv2 -> Conv3 -> Conv4)
//! - Tile-pipelined L2-resident fused FFN (eliminates expansion tensor + Mul/Gelu/Add passes)
//! - FPN SE-Add algebraic folding (`X * (1 + scale)`) + exact `GAP(W X) = W * GAP(X)` hoisting
//! - L2-tiled fused DB head (`Concat(up8,up4,up2,p2)` -> Direct 3x3 Conv -> Fused Dual-ConvTranspose)

use crate::image::ResizePlan;
use crate::native::blocks::{
    match_backbone_block, match_conv, match_se, match_stem_v6, matvec_packed, pack_dense_conv,
    BackboneBlock, Cursor, DenseConv, SeBlock, StemInput, StemV6, GAP_CHANNELS,
};
use crate::native::conv::{
    compute_dw_gap_exact, compute_fused_lat_dw_gap_exact, conv_dense_row, dw_then_pw_se_fused,
    fused_lat_up2_pan_head, lateral_se_plus_up2_fused, DualConvTranspose, DwWeights,
};
use crate::native::gemm::{gemm_packed, Activation, Epilogue, Output, PackedB, PanelWidth};
use crate::native::onnx::{parse_onnx, Node};
use crate::native::pool::{AlignedBuf, DetArena, EnginePool, ThreadScratch};
use crate::ImageRef;

struct FpnLateral {
    w: PackedB, // [fpn_c, in_c, 1, 1], bias-free
    se: SeBlock,
}

struct FpnPanHead {
    dw: DwWeights, // 7x7 (small_det) or 5x5 (tiny_det)
    pad: usize,
    pw: PackedB,   // [c_head, fpn_c, 1, 1], bias-free
    se: SeBlock,
}

impl FpnPanHead {
    #[allow(clippy::too_many_arguments)]
    fn run(
        &self,
        pool: &EnginePool,
        inp: &[f32],
        h: usize,
        w: usize,
        scaled_pw: &mut PackedB,
        out: &mut AlignedBuf,
        scratch: &mut [ThreadScratch],
    ) {
        let (fpn_c, c_head) = (self.dw.c, self.pw.n);
        out.ensure_len(h * w * c_head);
        let mut gap_dw = [0.0f32; 256];
        compute_dw_gap_exact(pool, inp, h, w, &self.dw, self.pad, &mut gap_dw[..fpn_c], scratch);
        scale_additive_se::<128>(&gap_dw[..fpn_c], &self.pw, &self.se, scaled_pw);
        dw_then_pw_se_fused(pool, inp, h, w, &self.dw, self.pad, scaled_pw, None, out.as_mut_slice(), scratch);
    }
}

pub(crate) struct NativeDetModel {
    stem: StemV6,
    stages: [Vec<BackboneBlock>; 4],
    stage_c: [usize; 4],
    c_head: usize,
    laterals: [FpnLateral; 4], // [P5, P4, P3, P2]
    pan_heads: [FpnPanHead; 4], // [out5, out4, out3, out2]
    head_conv: DenseConv,       // 4*c_head -> c_head, 3x3 s1 p1 + Relu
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
    let mut cur_c = stem.conv4.w.n;

    // 4 stages ending when we hit the bias-free 1x1 lateral Conv of LKPAN.
    let mut stages: [Vec<BackboneBlock>; 4] = Default::default();
    let mut stage_taps: [String; 4] = Default::default();
    let mut stage_c = [0usize; 4];
    let mut st = 0usize;
    loop {
        let next = c.peek()?;
        if next.op_type != "Conv" {
            return None;
        }
        if next.attr_i("group").unwrap_or(1) == 1 {
            if st != 3 || stages[3].is_empty() {
                return None;
            }
            stage_taps[3] = cur_name;
            stage_c[3] = cur_c;
            break;
        }
        match next.attr_ints("strides").unwrap_or(&[1, 1]) {
            [2, 2] if st < 3 && !stages[st].is_empty() => {
                stage_taps[st] = cur_name.clone();
                stage_c[st] = cur_c;
                st += 1;
            }
            [1, 1] => {}
            _ => return None,
        }
        let (blk, out_name, out_c) = match_backbone_block(&mut c, &cur_name, cur_c)?;
        stages[st].push(blk);
        cur_name = out_name;
        cur_c = out_c;
    }

    // LKPAN lateral SE-Add projections for P5, P4, P3, P2.
    let mut lat_outs: [String; 4] = Default::default();
    let mut lat_vec = Vec::with_capacity(4);
    let mut fpn_c = 0usize;
    for (idx, tap_idx) in [3usize, 2, 1, 0].into_iter().enumerate() {
        let rc = match_conv(&mut c, &stage_taps[tap_idx], false)?;
        if rc.is_dw || rc.kh != 1 || rc.kw != 1 || rc.bias.is_some() || rc.ic != stage_c[tap_idx] || rc.oc > 256 {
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
        td_outs[i] = c.comm("Add", &lat_outs[i], &up)?;
    }

    // PAN heads: DW(5x5 or 7x7) -> 1x1(fpn_c -> c_head, no bias) -> SE-Add for [out5..out2].
    let mut pan_outs: [String; 4] = Default::default();
    let mut pan_vec = Vec::with_capacity(4);
    let mut c_head = 0usize;
    for i in 0..4 {
        let dw_raw = match_conv(&mut c, &td_outs[i], false)?;
        if !dw_raw.is_dw || dw_raw.sh != 1 || dw_raw.sw != 1 || dw_raw.kh != dw_raw.kw
            || dw_raw.ic != fpn_c || !matches!(dw_raw.kh, 1 | 3 | 5 | 7)
        {
            return None;
        }
        let pad = dw_raw.pad_top;
        let dw = DwWeights::from_oihw(&dw_raw.w, dw_raw.bias.as_deref(), fpn_c, dw_raw.kh, dw_raw.kw);

        let pw_raw = match_conv(&mut c, &dw_raw.out_name, false)?;
        if pw_raw.is_dw || pw_raw.kh != 1 || pw_raw.kw != 1 || pw_raw.bias.is_some() || pw_raw.ic != fpn_c || pw_raw.oc > 128 {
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

    // Resize 8x(p5), 4x(p4), 2x(p3), Concat([p5_8x, p4_4x, p3_2x, p2], axis=1).
    let p5_up = match_resize_nearest(&mut c, &pan_outs[0], 8.0)?;
    let p4_up = match_resize_nearest(&mut c, &pan_outs[1], 4.0)?;
    let p3_up = match_resize_nearest(&mut c, &pan_outs[2], 2.0)?;
    let cat = c.next_op("Concat")?;
    if cat.attr_i("axis") != Some(1)
        || cat.inputs != [p5_up.as_str(), p4_up.as_str(), p3_up.as_str(), pan_outs[3].as_str()]
    {
        return None;
    }

    // DB Head Conv: 4*c_head -> c_head, 3x3 s1 p1 + Relu.
    let hc_raw = match_conv(&mut c, &cat.outputs[0], false)?;
    if hc_raw.is_dw || hc_raw.kh != 3 || hc_raw.kw != 3 || hc_raw.sh != 1 || hc_raw.sw != 1
        || hc_raw.pad_top != 1 || hc_raw.pad_left != 1 || hc_raw.ic != 4 * c_head || hc_raw.oc != c_head
    {
        return None;
    }
    let hc_relu = c.unary("Relu", &hc_raw.out_name)?;
    let head_conv = pack_dense_conv(hc_raw)?;

    // Dual ConvTranspose 2x2 s2.
    let ct1 = match_conv_transpose(&mut c, &hc_relu)?;
    let (ct1_d, ct1_w) = c.init_f32(&ct1.inputs[1])?;
    if ct1_d != [c_head, c_head, 2, 2] {
        return None;
    }
    let (ct1_add, ct1_b) = c.binary_init_f32("Add", &ct1.outputs[0], c_head)?;
    let ct1_relu = c.unary("Relu", &ct1_add)?;

    let ct2 = match_conv_transpose(&mut c, &ct1_relu)?;
    let (ct2_d, ct2_w) = c.init_f32(&ct2.inputs[1])?;
    if ct2_d != [c_head, 1, 2, 2] {
        return None;
    }
    let (ct2_add, ct2_b) = c.binary_scalar("Add", &ct2.outputs[0])?;
    let sig = c.unary("Sigmoid", &ct2_add)?;
    if sig != graph.outputs[0] || !c.is_eof() {
        return None;
    }

    Some(NativeDetModel {
        stem,
        stages,
        stage_c,
        c_head,
        laterals,
        pan_heads,
        head_conv,
        dual_ct: DualConvTranspose::new(ct1_w, ct1_b, ct2_w, ct2_b, c_head),
        bgr_lut: build_imagenet_bgr_lut(),
    })
}

fn match_conv_transpose<'a>(c: &mut Cursor<'a>, expected_in: &str) -> Option<&'a Node> {
    let n = c.next_op("ConvTranspose")?;
    (n.inputs.len() == 2
        && n.inputs[0] == expected_in
        && n.attr_ints("kernel_shape") == Some(&[2, 2])
        && n.attr_ints("strides") == Some(&[2, 2])
        && n.attr_i("group").unwrap_or(1) == 1
        && n.attr_ints("dilations").unwrap_or(&[1, 1]) == [1, 1]
        && n.attr_s("auto_pad").unwrap_or("NOTSET") == "NOTSET"
        && n.attr_ints("pads").unwrap_or(&[0; 4]) == [0; 4]
        && n.attr_ints("output_padding").unwrap_or(&[0, 0]) == [0, 0]
        && !n.attrs.contains_key("output_shape"))
    .then_some(n)
}

fn match_resize_nearest(c: &mut Cursor<'_>, expected_in: &str, scale: f32) -> Option<String> {
    let n = c.next_op("Resize")?;
    if n.inputs.len() < 3
        || n.inputs[0] != expected_in
        || n.attr_s("mode") != Some("nearest")
        || n.attr_s("coordinate_transformation_mode") != Some("asymmetric")
        || n.attr_s("nearest_mode") != Some("floor")
        || c.init_f32(&n.inputs[2])?.1 != [1.0, 1.0, scale, scale]
    {
        return None;
    }
    Some(n.outputs[0].clone())
}

impl NativeDetModel {
    /// Run full PP-OCRv6 detector directly from `ImageRef<'_>` (zero intermediate `rgb` buffer!)
    /// at resized dimensions `h x w` (multiples of 32), writing the `[h * w]` probability map
    /// into lifetime-aliased `arena.p[0]` and returning it.
    pub fn run<'a>(&self, pool: &EnginePool, img: ImageRef<'_>, h: usize, w: usize, arena: &'a mut DetArena) -> &'a [f32] {
        assert!(h >= 32 && w >= 32 && h.is_multiple_of(32) && w.is_multiple_of(32));
        arena.ensure_scratch(pool.num_threads());

        let (h4, w4, c1) = (h / 4, w / 4, self.stem.conv4.w.n);

        // 1. Zero-`rgb` rolling-ring stem (`STRIP_H4 = 16`): writes into `arena.p[0]` when stage 0
        //    has even block count (else `arena.a`) so stage 0 lands in `arena.p[0]` with ZERO swaps!
        let stem_out = if self.stages[0].len().is_multiple_of(2) { &mut arena.p[0] } else { &mut arena.a };
        stem_out.ensure_len(h4 * w4 * c1);
        let out_addr = stem_out.as_mut_ptr() as usize;
        {
            const STRIP_H4: usize = 16;
            let plan = ResizePlan::new(img.width(), img.height(), w, h);
            pool.par_for_with(&mut arena.scratch, h4.div_ceil(STRIP_H4), |scratch, si| {
                let y4_0 = si * STRIP_H4;
                let y4_1 = (y4_0 + STRIP_H4).min(h4);
                let src = StemInput::Image { img, plan: &plan, lut: &self.bgr_lut };
                unsafe { self.stem.run_tile(src, h, w, y4_0..y4_1, 0..w4, out_addr as *mut f32, scratch) };
            });
        }

        // 2. Backbone stages 0..4 (ZERO `std::mem::swap` -> `p[0..4]` NEVER inherit `arena.a`'s
        //    capacity, and non-SE blocks run fused `DW 3x3 -> FFN` without touching `arena.b`!).
        let mut stage_gaps = [[0.0f32; GAP_CHANNELS]; 4];
        let mut dims = [(0usize, 0usize); 4];
        dims[0] = run_stage_blocks(
            pool, &self.stages[0], &mut arena.a, &mut arena.b, &mut arena.p[0],
            h4, w4, &mut stage_gaps[0][..self.stage_c[0]], &mut arena.scratch,
        );
        for st in 1..4 {
            let (prev_p, cur_p) = arena.p.split_at_mut(st);
            let (ph, pw) = dims[st - 1];
            dims[st] = run_stage_from_tap(
                pool, &self.stages[st], &prev_p[st - 1], &mut arena.a, &mut arena.b, &mut cur_p[0],
                ph, pw, &mut stage_gaps[st][..self.stage_c[st]], &mut arena.scratch,
            );
        }
        let [(h0, w0), (h1, w1), (h2, w2), (h3, w3)] = dims;

        // 3. Lifetime-Aliased LKPAN Top-Down + PAN Heads (P5 -> P4 -> P3 -> P2):
        //    Once a level's lateral consumes `p[st]`, `p[st]` is dead and receives `pan_{st+2}`.
        // Level 5 (stage 3): p[3] -> out5 in arena.b -> pan5 in arena.p[3]
        {
            let lat = &self.laterals[0];
            arena.b.ensure_len(h3 * w3 * lat.w.n);
            scale_additive_se::<256>(&stage_gaps[3][..self.stage_c[3]], &lat.w, &lat.se, &mut arena.scaled_lat);
            gemm_packed(Some(pool), arena.p[3].as_slice(), &arena.scaled_lat, arena.b.as_mut_slice(), h3 * w3, Output::Write(None, Activation::None));
            self.pan_heads[0].run(pool, arena.b.as_slice(), h3, w3, &mut arena.scaled_pw, &mut arena.p[3], &mut arena.scratch);
        }

        // Levels 4 & 3 (stages 2 & 1): ping-pong out4/out3 between `arena.a` and `arena.b`.
        for i in 1..3 {
            let st = 3 - i;
            let ((fh, fw), (ch, cw)) = (dims[st], dims[st + 1]);
            let lat = &self.laterals[i];
            let (coarse, td_out) = if i == 1 { (&arena.b, &mut arena.a) } else { (&arena.a, &mut arena.b) };
            td_out.ensure_len(fh * fw * lat.w.n);
            scale_additive_se::<256>(&stage_gaps[st][..self.stage_c[st]], &lat.w, &lat.se, &mut arena.scaled_lat);
            lateral_se_plus_up2_fused(pool, arena.p[st].as_slice(), fh, fw, &arena.scaled_lat, None, coarse.as_slice(), ch, cw, td_out.as_mut_slice(), &mut arena.scratch);
            self.pan_heads[i].run(pool, td_out.as_slice(), fh, fw, &mut arena.scaled_pw, &mut arena.p[st], &mut arena.scratch);
        }

        // Level 2 (stage 0): fused rolling-ring lat[3](p[0]) + up2(out3=b) -> pan2 in arena.a!
        {
            let (lat, head) = (&self.laterals[3], &self.pan_heads[3]);
            let fpn_c = lat.w.n;
            arena.a.ensure_len(h0 * w0 * head.pw.n);
            scale_additive_se::<256>(&stage_gaps[0][..self.stage_c[0]], &lat.w, &lat.se, &mut arena.scaled_lat);
            let mut gap_dw = [0.0f32; 256];
            compute_fused_lat_dw_gap_exact(
                pool, arena.p[0].as_slice(), h0, w0, &arena.scaled_lat,
                arena.b.as_slice(), h1, w1, &head.dw, head.pad, &mut gap_dw[..fpn_c], &mut arena.scratch,
            );
            scale_additive_se::<128>(&gap_dw[..fpn_c], &head.pw, &head.se, &mut arena.scaled_pw);
            fused_lat_up2_pan_head(
                pool, arena.p[0].as_slice(), h0, w0, &arena.scaled_lat,
                arena.b.as_slice(), h1, w1, &head.dw, head.pad, &arena.scaled_pw, arena.a.as_mut_slice(), &mut arena.scratch,
            );
        }

        // 4. L2-Tiled Fused DB Head (`STRIP_H4 = 8`):
        //    Reads `pan5=p[3]`, `pan4=p[2]`, `pan3=p[1]`, `pan2=a`, writes `prob[h * w]` into dead `arena.p[0]`.
        let c_head = self.c_head;
        arena.p[0].ensure_len(h * w);
        {
            const STRIP_H4: usize = 8;
            let cat_c = 4 * c_head;
            let (p5, p4, p3, p2) = (
                arena.p[3].as_ptr() as usize,
                arena.p[2].as_ptr() as usize,
                arena.p[1].as_ptr() as usize,
                arena.a.as_ptr() as usize,
            );
            let prob_addr = arena.p[0].as_mut_ptr() as usize;
            let epi_hc = Epilogue::bias_act(self.head_conv.bias.as_ref().map(|b| b.as_slice()), Activation::Relu);

            pool.par_for_with(&mut arena.scratch, h4.div_ceil(STRIP_H4), |sc, si| {
                let y4_0 = si * STRIP_H4;
                let y4_1 = (y4_0 + STRIP_H4).min(h4);
                let cy_start = y4_0.saturating_sub(1);
                let cy_end = (y4_1 + 1).min(h4);

                sc.buf_a.ensure_len((cy_end - cy_start) * w4 * cat_c);
                sc.buf_b.ensure_len(w4 * c_head);
                sc.buf_c.ensure_len(w4 * 4 * c_head);
                sc.buf_d.ensure_len(w4 * 16);

                let cat_ptr = sc.buf_a.as_mut_ptr();
                for cy in cy_start..cy_end {
                    let row_dst = unsafe { cat_ptr.add((cy - cy_start) * w4 * cat_c) };
                    let r5 = unsafe { (p5 as *const f32).add((cy / 8).min(h3 - 1) * w3 * c_head) };
                    let r4 = unsafe { (p4 as *const f32).add((cy / 4).min(h2 - 1) * w2 * c_head) };
                    let r3 = unsafe { (p3 as *const f32).add((cy / 2).min(h1 - 1) * w1 * c_head) };
                    let r2 = unsafe { (p2 as *const f32).add(cy * w4 * c_head) };
                    macro_rules! concat_row {
                        ($channels:expr) => {{
                            let c = $channels;
                            for x in 0..w4 {
                                let (x5, x4, x3) = ((x >> 3).min(w3 - 1), (x >> 2).min(w2 - 1), (x >> 1).min(w1 - 1));
                                unsafe {
                                    let d = row_dst.add(x * 4 * c);
                                    std::ptr::copy_nonoverlapping(r5.add(x5 * c), d, c);
                                    std::ptr::copy_nonoverlapping(r4.add(x4 * c), d.add(c), c);
                                    std::ptr::copy_nonoverlapping(r3.add(x3 * c), d.add(2 * c), c);
                                    std::ptr::copy_nonoverlapping(r2.add(x * c), d.add(3 * c), c);
                                }
                            }
                        }};
                    }
                    match c_head {
                        24 => concat_row!(24),
                        16 => concat_row!(16),
                        _ => concat_row!(c_head),
                    }
                }

                let (hc_row, mid_ct, out4_ct, prob_ptr) =
                    (sc.buf_b.as_mut_ptr(), sc.buf_c.as_mut_ptr(), sc.buf_d.as_mut_ptr(), prob_addr as *mut f32);
                for oy in y4_0..y4_1 {
                    unsafe {
                        conv_dense_row(cat_ptr, h4, cy_start, w4, cat_c, &self.head_conv.w, 3, 3, 1, 1, 1, 1, oy, w4, hc_row, c_head, epi_hc);
                        self.dual_ct.run_row(hc_row, w4, oy, w, prob_ptr, mid_ct, out4_ct);
                    }
                }
            });
        }
        &arena.p[0].as_slice()[..h * w]
    }
}

/// Run same-stage backbone blocks ping-ponging between `cur_in` (`arena.a`) and `tap_out`
/// (`arena.p[st]`) with ZERO `std::mem::swap` so tap buffers never inherit `arena.a`'s capacity.
#[allow(clippy::too_many_arguments)]
fn run_stage_blocks(
    pool: &EnginePool,
    blocks: &[BackboneBlock],
    cur_in: &mut AlignedBuf,
    mid: &mut AlignedBuf,
    tap_out: &mut AlignedBuf,
    mut h: usize,
    mut w: usize,
    gap_out: &mut [f32],
    scratch: &mut [ThreadScratch],
) -> (usize, usize) {
    let mut use_tap_as_in = blocks.len().is_multiple_of(2);
    let last = blocks.len() - 1;
    for (i, blk) in blocks.iter().enumerate() {
        let gap = (i == last).then_some(&mut *gap_out);
        if !use_tap_as_in {
            (h, w) = blk.run_into(Some(pool), cur_in.as_slice(), h, w, mid, tap_out, gap, scratch);
        } else {
            (h, w) = blk.run_into(Some(pool), tap_out.as_slice(), h, w, mid, cur_in, gap, scratch);
        }
        use_tap_as_in = !use_tap_as_in;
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
    scratch: &mut [ThreadScratch],
) -> (usize, usize) {
    if blocks.len() == 1 {
        return blocks[0].run_into(Some(pool), prev_tap.as_slice(), h, w, buf_b, tap_out, Some(gap_out), scratch);
    }
    let remaining = &blocks[1..];
    let first_out = if remaining.len().is_multiple_of(2) { &mut *tap_out } else { &mut *buf_a };
    let (h1, w1) = blocks[0].run_into(Some(pool), prev_tap.as_slice(), h, w, buf_b, first_out, None, scratch);
    run_stage_blocks(pool, remaining, buf_a, buf_b, tap_out, h1, w1, gap_out, scratch)
}

// Bias-free projections let us compute GAP(W @ X) as W @ GAP(X).
#[inline]
fn scale_additive_se<const N: usize>(gap_in: &[f32], w: &PackedB, se: &SeBlock, scaled_w: &mut PackedB) {
    let mut gap_y = [0.0f32; N];
    let mut scale = [0.0f32; N];
    matvec_packed(gap_in, w, &mut gap_y[..w.n]);
    se.eval(&gap_y[..w.n], &mut scale[..w.n], true); // 1.0 + HardSigmoid(...)
    w.scale_cols_into(&scale[..w.n], scaled_w);
}
