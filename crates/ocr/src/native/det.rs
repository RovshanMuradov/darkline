//! Native NHWC inference engine for `PP-OCRv6_small_det` and `PP-OCRv6_tiny_det`.
//! L2-tiled rolling-ring stem, fused FFN backbone, algebraic FPN SE-Add folding (`W @ GAP(X)`), and fused DB head.
#![allow(clippy::too_many_arguments)]

use crate::image::ResizePlan;
use crate::native::blocks::{
    match_backbone_block, match_conv, match_se, match_stem_v6, matvec_packed, pack_dense_conv,
    BackboneBlock, Cursor, DenseConv, SeBlock, StemInput, StemV6, GAP_CHANNELS,
};
use crate::native::conv::{
    compute_dw_gap_exact, compute_fused_lat_dw_gap_exact, conv_dense_row, dw_then_pw_se_fused,
    fused_lat_up2_pan_head, lateral_se_plus_up2_fused, DualConvTranspose, DwWeights,
};
use crate::native::gemm::{gemm_packed, Activation, Output, PackedB, PanelWidth};
use crate::native::onnx::parse_onnx;
use crate::native::pool::{AlignedBuf, DetArena, EnginePool, ThreadScratch};
use crate::ImageRef;

const IMAGENET_BGR_LUT: [[f32; 256]; 3] = {
    const MEAN: [f32; 3] = [0.485, 0.456, 0.406];
    const STD: [f32; 3] = [0.229, 0.224, 0.225];
    let (mut lut, mut c) = ([[0.0f32; 256]; 3], 0);
    while c < 3 {
        let mut v = 0;
        while v < 256 { lut[c][v] = (v as f32 / 255.0 - MEAN[c]) / STD[c]; v += 1; }
        c += 1;
    }
    lut
};

struct SeProj { w: PackedB, se: SeBlock }
impl SeProj {
    // Bias-free 1x1 projections hoist `GAP(W @ X) = W @ GAP(X)` and fold `1 + SE` into weights.
    #[inline(never)]
    fn scale_into(&self, gap_in: &[f32], out: &mut PackedB) {
        let (mut gap_y, mut scale) = ([0.0f32; 256], [0.0f32; 256]);
        matvec_packed(gap_in, &self.w, &mut gap_y[..self.w.n]);
        self.se.eval(&gap_y[..self.w.n], &mut scale[..self.w.n], true);
        self.w.scale_cols_into(&scale[..self.w.n], out);
    }
}

struct FpnPanHead { dw: DwWeights, proj: SeProj }

pub(crate) struct NativeDetModel {
    stem: StemV6, stages: Vec<Vec<BackboneBlock>>, laterals: Vec<SeProj>, pan_heads: Vec<FpnPanHead>,
    head_conv: DenseConv, dual_ct: DualConvTranspose,
}

#[inline(never)]
fn match_se_proj<'a>(c: &Cursor<'a>, inp: &str, ic: usize, oc: &mut usize, max_oc: usize) -> Option<(SeProj, &'a str)> {
    let rc = match_conv(c, inp, false)?;
    if !rc.is_pw(ic) || rc.bias.is_some() || rc.oc > max_oc { return None; }
    if *oc == 0 { *oc = rc.oc; } else if rc.oc != *oc { return None; }
    let (se, out) = match_se(c, rc.out_name, rc.oc, true)?;
    Some((SeProj { w: rc.pack_w(PanelWidth::auto_kn(rc.ic, rc.oc)), se }, out))
}

#[inline(never)]
fn match_ct2x2<'a>(c: &Cursor<'a>, inp: &str, ic: usize, oc: usize) -> Option<(&'a str, &'a [f32])> {
    let n = c.next_op("ConvTranspose")?;
    if n.inputs.len() != 2 || n.inputs[0] != inp
        || n.attr_ints("kernel_shape") != Some(&[2, 2]) || n.attr_ints("strides") != Some(&[2, 2])
        || n.attr_i("group").unwrap_or(1) != 1 || n.attr_ints("dilations").unwrap_or(&[1, 1]) != [1, 1]
        || n.attr_s("auto_pad").unwrap_or("NOTSET") != "NOTSET" || n.attr_ints("pads").unwrap_or(&[0; 4]) != [0; 4]
        || n.attr_ints("output_padding").unwrap_or(&[0, 0]) != [0, 0] || n.attr("output_shape").is_some()
    { return None; }
    let (d, w) = c.init_f32(n.inputs[1])?;
    (d == [ic, oc, 2, 2]).then_some((n.output, w))
}

#[inline(never)]
fn match_resize_nearest<'a>(c: &Cursor<'a>, inp: &str, scale: f32) -> Option<&'a str> {
    let n = c.next_op("Resize")?;
    (n.inputs.len() >= 3 && n.inputs[0] == inp && n.attr_s("mode") == Some("nearest")
        && n.attr_s("coordinate_transformation_mode") == Some("asymmetric")
        && n.attr_s("nearest_mode") == Some("floor") && c.init_f32(n.inputs[2])?.1 == [1.0, 1.0, scale, scale])
    .then_some(n.output)
}

struct MatchedStages<'a> { stages: Vec<Vec<BackboneBlock>>, taps: [&'a str; 4], chs: [usize; 4] }
struct MatchedFpn<'a> { laterals: Vec<SeProj>, pan_heads: Vec<FpnPanHead>, pan_outs: [&'a str; 4], c_head: usize }

#[inline(never)]
fn match_stages<'a>(c: &Cursor<'a>, mut cur_name: &'a str, mut cur_c: usize) -> Option<MatchedStages<'a>> {
    let (mut stages, mut taps, mut chs, mut st) = (vec![Vec::new(), Vec::new(), Vec::new(), Vec::new()], [""; 4], [0; 4], 0usize);
    loop {
        let next = c.peek().filter(|n| n.op_type == "Conv")?;
        if next.attr_i("group").unwrap_or(1) == 1 {
            if st != 3 || stages[3].is_empty() { return None; }
            (taps[3], chs[3]) = (cur_name, cur_c);
            return Some(MatchedStages { stages, taps, chs });
        }
        match next.attr_ints("strides").unwrap_or(&[1, 1]) {
            [2, 2] if st < 3 && !stages[st].is_empty() => { (taps[st], chs[st]) = (cur_name, cur_c); st += 1; }
            [1, 1] => {}
            _ => return None,
        }
        let (blk, out_name, out_c) = match_backbone_block(c, cur_name, cur_c)?;
        stages[st].push(blk);
        (cur_name, cur_c) = (out_name, out_c);
    }
}

#[inline(never)]
fn match_fpn<'a>(c: &Cursor<'a>, taps: [&'a str; 4], chs: [usize; 4]) -> Option<MatchedFpn<'a>> {
    let (mut laterals, mut pan_heads, mut lat_outs, mut pan_outs, mut fpn_c, mut c_head) = (Vec::with_capacity(4), Vec::with_capacity(4), [""; 4], [""; 4], 0, 0);
    for i in 0..4 { let (p, o) = match_se_proj(c, taps[3 - i], chs[3 - i], &mut fpn_c, 256)?; lat_outs[i] = o; laterals.push(p); }
    let mut td_outs = [lat_outs[0]; 4];
    for i in 1..4 { td_outs[i] = c.comm("Add", lat_outs[i], match_resize_nearest(c, td_outs[i - 1], 2.0)?)?; }
    for i in 0..4 {
        let dw_raw = match_conv(c, td_outs[i], false)?;
        if !dw_raw.is_dw || dw_raw.sh != 1 || dw_raw.sw != 1 || dw_raw.kh != dw_raw.kw || dw_raw.ic != fpn_c || !matches!(dw_raw.kh, 1 | 3 | 5 | 7) { return None; }
        let (dw_out, dw) = (dw_raw.out_name, dw_raw.into_dw());
        let (proj, out) = match_se_proj(c, dw_out, fpn_c, &mut c_head, 128)?;
        pan_outs[i] = out;
        pan_heads.push(FpnPanHead { dw, proj });
    }
    Some(MatchedFpn { laterals, pan_heads, pan_outs, c_head })
}

/// Strictly match and compile `PP-OCRv6_small_det` or `PP-OCRv6_tiny_det`; `None` falls back to `rten`.
#[inline(never)]
pub(crate) fn try_load_det(onnx_bytes: &[u8]) -> Option<NativeDetModel> {
    let graph = parse_onnx(onnx_bytes)?;
    let c = Cursor::new(&graph);
    let (stem, stem_out) = match_stem_v6(&c, graph.input)?;
    let MatchedStages { stages, taps, chs } = match_stages(&c, stem_out, stem.conv4.w.n)?;
    let MatchedFpn { laterals, pan_heads, pan_outs, c_head } = match_fpn(&c, taps, chs)?;

    let cat = c.concat(1, &[
        match_resize_nearest(&c, pan_outs[0], 8.0)?, match_resize_nearest(&c, pan_outs[1], 4.0)?,
        match_resize_nearest(&c, pan_outs[2], 2.0)?, pan_outs[3],
    ])?;
    let hc_raw = match_conv(&c, cat, false)?;
    if !hc_raw.is_dense(3, 1, 4 * c_head) || hc_raw.oc != c_head { return None; }
    let (hc_relu, head_conv) = (c.unary("Relu", hc_raw.out_name)?, pack_dense_conv(hc_raw)?);
    let (ct1_out, ct1_w) = match_ct2x2(&c, hc_relu, c_head, c_head)?;
    let (ct1_add, ct1_b) = c.binary_init_f32("Add", ct1_out, c_head)?;
    let (ct2_out, ct2_w) = match_ct2x2(&c, c.unary("Relu", ct1_add)?, c_head, 1)?;
    let (ct2_add, ct2_b) = c.binary_scalar("Add", ct2_out)?;
    if c.unary("Sigmoid", ct2_add)? != graph.output || !c.is_eof() { return None; }
    Some(NativeDetModel { stem, stages, laterals, pan_heads, head_conv, dual_ct: DualConvTranspose::new(ct1_w, ct1_b, ct2_w, ct2_b, c_head) })
}

impl NativeDetModel {
    /// Run full PP-OCRv6 detector directly from `ImageRef<'_>` at `h x w` (multiples of 32),
    /// returning `[h * w]` probability map stored in lifetime-aliased `arena.p[0]`.
    #[inline(never)]
    pub fn run<'a>(&self, pool: &EnginePool, img: ImageRef<'_>, h: usize, w: usize, arena: &'a mut DetArena) -> &'a [f32] {
        assert!(h >= 32 && w >= 32 && h.is_multiple_of(32) && w.is_multiple_of(32));
        arena.ensure_scratch(pool.num_threads());
        let (h4, w4, c1) = (h / 4, w / 4, self.stem.conv4.w.n);

        // 1. Zero-`rgb` rolling-ring stem (parity matches stage 0 so stage 0 lands in `p[0]` with zero swaps).
        let stem_out = if self.stages[0].len().is_multiple_of(2) { &mut arena.p[0] } else { &mut arena.a };
        stem_out.ensure_len(h4 * w4 * c1);
        let (out_addr, plan) = (stem_out.as_mut_ptr() as usize, ResizePlan::new(img.width(), img.height(), w, h));
        pool.par_for_with(&mut arena.scratch, h4.div_ceil(16), |sc, si| {
            let src = StemInput::Image { img, plan: &plan, lut: &IMAGENET_BGR_LUT };
            unsafe { self.stem.run_tile(src, h, w, (si * 16)..(si * 16 + 16).min(h4), 0..w4, out_addr as *mut f32, sc) };
        });

        // 2. Backbone stages 0..4 (zero `std::mem::swap` preserves `DetArena` tap capacities).
        let (mut stage_gaps, mut dims) = ([[0.0f32; GAP_CHANNELS]; 4], [(0usize, 0usize); 4]);
        for st in 0..4 {
            let (prev, rest) = arena.p.split_at_mut(st);
            let (prev_tap, in_hw, c_out) = ((st > 0).then(|| &prev[st - 1]), if st == 0 { (h4, w4) } else { dims[st - 1] }, self.laterals[3 - st].w.k);
            dims[st] = run_stage(pool, &self.stages[st], prev_tap, &mut arena.a, &mut arena.b, &mut rest[0], in_hw, &mut stage_gaps[st][..c_out], &mut arena.scratch);
        }
        let [(h0, w0), (h1, w1), (_, w2), (_, w3)] = dims;
        debug_assert_eq!(dims, [(h4, w4), (h4 / 2, w4 / 2), (h4 / 4, w4 / 4), (h4 / 8, w4 / 8)]);

        // 3. Lifetime-Aliased LKPAN Top-Down + PAN Heads (P5 -> P4 -> P3 -> P2).
        let mut gap_dw = [0.0f32; 256];
        for i in 0..3 {
            let (st, (fh, fw), lat, head) = (3 - i, dims[3 - i], &self.laterals[i], &self.pan_heads[i]);
            let (coarse, td_out) = if i == 1 { (&arena.b, &mut arena.a) } else { (&arena.a, &mut arena.b) };
            td_out.ensure_len(fh * fw * lat.w.n);
            lat.scale_into(&stage_gaps[st][..lat.w.k], &mut arena.scaled_lat);
            if i == 0 {
                gemm_packed(Some(pool), arena.p[st].as_slice(), &arena.scaled_lat, td_out.as_mut_slice(), fh * fw, Output::Write(None, Activation::None));
            } else {
                let (ch, cw) = dims[st + 1];
                lateral_se_plus_up2_fused(pool, arena.p[st].as_slice(), fh, fw, &arena.scaled_lat, coarse.as_slice(), ch, cw, td_out.as_mut_slice(), &mut arena.scratch);
            }
            let (fpn_c, pad) = (head.dw.c, head.dw.kh / 2);
            compute_dw_gap_exact(pool, td_out.as_slice(), fh, fw, &head.dw, pad, &mut gap_dw[..fpn_c], &mut arena.scratch);
            head.proj.scale_into(&gap_dw[..fpn_c], &mut arena.scaled_pw);
            arena.p[st].ensure_len(fh * fw * head.proj.w.n);
            dw_then_pw_se_fused(pool, td_out.as_slice(), fh, fw, &head.dw, pad, &arena.scaled_pw, arena.p[st].as_mut_slice(), &mut arena.scratch);
        }
        // Level 2 (stage 0): fused rolling-ring lat[3](p[0]) + up2(out3=b) -> pan2 in arena.a.
        let (lat, head) = (&self.laterals[3], &self.pan_heads[3]);
        let (fpn_c, pad) = (lat.w.n, head.dw.kh / 2);
        arena.a.ensure_len(h0 * w0 * head.proj.w.n);
        lat.scale_into(&stage_gaps[0][..lat.w.k], &mut arena.scaled_lat);
        compute_fused_lat_dw_gap_exact(pool, arena.p[0].as_slice(), h0, w0, &arena.scaled_lat, arena.b.as_slice(), h1, w1, &head.dw, pad, &mut gap_dw[..fpn_c], &mut arena.scratch);
        head.proj.scale_into(&gap_dw[..fpn_c], &mut arena.scaled_pw);
        fused_lat_up2_pan_head(pool, arena.p[0].as_slice(), h0, w0, &arena.scaled_lat, arena.b.as_slice(), h1, w1, &head.dw, pad, &arena.scaled_pw, arena.a.as_mut_slice(), &mut arena.scratch);

        // 4. L2-Tiled Fused DB Head: pan5..pan2 (`p[3..1], a`) -> `prob[h * w]` in dead `arena.p[0]`.
        let (c_head, cat_c, epi_hc) = (self.head_conv.w.n, 4 * self.head_conv.w.n, self.head_conv.epi(Activation::Relu));
        arena.p[0].ensure_len(h * w);
        let (p5, p4, p3, p2, prob_addr) = (arena.p[3].as_ptr() as usize, arena.p[2].as_ptr() as usize, arena.p[1].as_ptr() as usize, arena.a.as_ptr() as usize, arena.p[0].as_mut_ptr() as usize);
        pool.par_for_with(&mut arena.scratch, h4.div_ceil(8), |sc, si| {
            let (y0, y1) = (si * 8, (si * 8 + 8).min(h4));
            let (cy0, cy1) = (y0.saturating_sub(1), (y1 + 1).min(h4));
            sc.buf_a.ensure_len((cy1 - cy0) * w4 * cat_c); sc.buf_b.ensure_len(w4 * c_head); sc.buf_c.ensure_len(w4 * cat_c); sc.buf_d.ensure_len(w4 * 16);
            let cat_ptr = sc.buf_a.as_mut_ptr();
            for cy in cy0..cy1 {
                unsafe {
                    let rows = [(p5 as *const f32).add((cy >> 3) * w3 * c_head), (p4 as *const f32).add((cy >> 2) * w2 * c_head), (p3 as *const f32).add((cy >> 1) * w1 * c_head), (p2 as *const f32).add(cy * w4 * c_head)];
                    concat_db_row_dispatch(rows, cat_ptr.add((cy - cy0) * w4 * cat_c), w4, c_head);
                }
            }
            let (hc_row, mid_ct, out4_ct, prob_ptr) = (sc.buf_b.as_mut_ptr(), sc.buf_c.as_mut_ptr(), sc.buf_d.as_mut_ptr(), prob_addr as *mut f32);
            for oy in y0..y1 {
                unsafe {
                    conv_dense_row(cat_ptr, h4, cy0, w4, cat_c, &self.head_conv.w, 3, 3, 1, 1, 1, 1, oy, w4, hc_row, c_head, epi_hc);
                    self.dual_ct.run_row(hc_row, w4, oy, w, prob_ptr, mid_ct, out4_ct);
                }
            }
        });
        &arena.p[0].as_slice()[..h * w]
    }
}

#[inline]
unsafe fn concat_db_row<const C: usize>(r: [*const f32; 4], dst: *mut f32, w4: usize, c_dyn: usize) {
    let c = if C != 0 { C } else { c_dyn };
    for x in 0..w4 {
        let d = unsafe { dst.add(x * 4 * c) };
        for (k, sh) in [(0, 3), (1, 2), (2, 1), (3, 0)] { unsafe { std::ptr::copy_nonoverlapping(r[k].add((x >> sh) * c), d.add(k * c), c) }; }
    }
}

#[inline(never)]
unsafe fn concat_db_row_dispatch(r: [*const f32; 4], dst: *mut f32, w4: usize, c_head: usize) {
    unsafe { match c_head { 24 => concat_db_row::<24>(r, dst, w4, 24), 16 => concat_db_row::<16>(r, dst, w4, 16), _ => concat_db_row::<0>(r, dst, w4, c_head) } }
}

/// Run one backbone stage landing in `tap_out` with zero `std::mem::swap`.
#[inline(never)]
fn run_stage(pool: &EnginePool, blocks: &[BackboneBlock], mut prev_tap: Option<&AlignedBuf>, buf_a: &mut AlignedBuf, mid: &mut AlignedBuf, tap_out: &mut AlignedBuf, (mut h, mut w): (usize, usize), gap_out: &mut [f32], scratch: &mut [ThreadScratch]) -> (usize, usize) {
    let last = blocks.len() - 1;
    for (i, blk) in blocks.iter().enumerate() {
        let (inp, out) = match (prev_tap.take(), (last - i).is_multiple_of(2)) {
            (Some(p), true) => (p.as_slice(), &mut *tap_out), (Some(p), false) => (p.as_slice(), &mut *buf_a),
            (None, true) => (buf_a.as_slice(), &mut *tap_out), (None, false) => (tap_out.as_slice(), &mut *buf_a),
        };
        (h, w) = blk.run_into(Some(pool), inp, h, w, Some(mid), out, (i == last).then_some(&mut *gap_out), scratch);
    }
    (h, w)
}
