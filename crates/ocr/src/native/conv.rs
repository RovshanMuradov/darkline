//! NHWC direct dense convolution, register-tiled AVX2+FMA depthwise convolution,
//! tile-pipelined fused FFN, pooling, nearest resize, fused dual-ConvTranspose,
//! LayerNorm, and SVTR multi-head attention (each paired with a portable scalar oracle).
#![allow(clippy::too_many_arguments)]

use std::ops::Range;

use crate::native::blocks::{matvec_packed, GAP_CHANNELS};
use crate::native::gemm::{
    apply_act_scalar, gemm_packed_multi_k, gemm_packed_tile, has_avx2_fma, Activation, Epilogue,
    PackedB, PanelWidth, MC,
};
use crate::native::math::softmax_inplace;
use crate::native::pool::{par_or_single_with, AlignedBuf, EnginePool, ThreadScratch};

// ---------- Depthwise weights ([KH, KW, C] NHWC) ----------

pub(crate) struct DwWeights { pub data: AlignedBuf, pub bias: Option<AlignedBuf>, pub kh: usize, pub kw: usize, pub c: usize }

impl DwWeights {
    /// Convert ONNX depthwise weights `[C, 1, KH, KW]` into contiguous `[KH, KW, C]`.
    #[inline(never)]
    pub fn from_oihw(w: &[f32], bias: Option<&[f32]>, c: usize, kh: usize, kw: usize) -> Self {
        let (mut data, k2) = (AlignedBuf::zeroed(kh * kw * c), kh * kw);
        let dst = data.as_mut_slice();
        for ch in 0..c { for k in 0..k2 { dst[k * c + ch] = w[ch * k2 + k]; } }
        Self { data, bias: bias.map(AlignedBuf::from_slice), kh, kw, c }
    }
}

// ---------- Shared Row/Column Geometry & Direct NHWC Dense Conv ----------

#[inline]
fn interior_x_bounds(x0: usize, x1: usize, in_w: usize, kw: usize, sw: usize, pad_left: usize) -> (usize, usize) {
    let int0 = pad_left.div_ceil(sw).clamp(x0, x1);
    let int1 = if in_w + pad_left >= kw { ((in_w + pad_left - kw) / sw + 1).clamp(int0, x1) } else { int0 };
    (int0, int1)
}

#[inline]
unsafe fn resolve_row_ptrs<const K: usize>(
    inp: *const f32, in_h: usize, y_off: usize, ring_mask: usize, row_stride: usize, kh: usize, sh: usize, pad_top: usize, oy: usize,
) -> [Option<*const f32>; K] {
    let (mut rows, iy_base) = ([None; K], oy as isize * sh as isize - pad_top as isize);
    for (ky, slot) in rows.iter_mut().enumerate().take(kh) {
        let iy = iy_base + ky as isize;
        if iy >= 0 && (iy as usize) < in_h {
            let local_y = if ring_mask != 0 { (iy as usize) & ring_mask } else { iy as usize - y_off };
            *slot = Some(unsafe { inp.add(local_y * row_stride) });
        }
    }
    rows
}

#[inline(never)]
unsafe fn conv_dense_borders(
    rows: &[Option<*const f32>], in_w_global: usize, in_x_offset: usize, ic: usize, w: &PackedB, kw: usize,
    sw: usize, pad_left: usize, ox0: usize, borders: [(usize, usize); 2], out_row: *mut f32, out_stride: usize, epi: Epilogue<'_>,
) {
    let (k_total, mut stack, mut heap) = (rows.len() * kw * ic, [std::mem::MaybeUninit::<f32>::uninit(); 1024], Vec::new());
    let patch = if k_total <= stack.len() { stack.as_mut_ptr() as *mut f32 } else { heap.resize(k_total, 0.0); heap.as_mut_ptr() };
    for (bx0, bx1) in borders {
        for ox in bx0..bx1 {
            unsafe { std::ptr::write_bytes(patch, 0, k_total) };
            let ix_base = ox as isize * sw as isize - pad_left as isize;
            for (ky, &row_opt) in rows.iter().enumerate() {
                let Some(rp) = row_opt else { continue };
                for kx in 0..kw {
                    let ix = ix_base + kx as isize;
                    if ix >= 0 && (ix as usize) < in_w_global {
                        unsafe { std::ptr::copy_nonoverlapping(rp.add((ix as usize - in_x_offset) * ic), patch.add((ky * kw + kx) * ic), ic) };
                    }
                }
            }
            unsafe { gemm_packed_tile(patch, k_total, w, out_row.add((ox - ox0) * out_stride), out_stride, 1, epi) };
        }
    }
}

/// Compute output columns `ox_range` of one dense NHWC conv row from per-`ky` input row pointers.
#[inline(never)]
pub(crate) unsafe fn conv_dense_row_ptrs_xrange(
    rows: &[Option<*const f32>], in_w_global: usize, in_x_offset: usize, ic: usize, w: &PackedB, kw: usize,
    sw: usize, pad_left: usize, ox_range: Range<usize>, out_row: *mut f32, out_stride: usize, epi: Epilogue<'_>,
) {
    let (ox0, ox1) = (ox_range.start, ox_range.end);
    if ox0 >= ox1 { return; }
    let (ox_start, ox_end) = interior_x_bounds(ox0, ox1, in_w_global, kw, sw, pad_left);
    if ox_start < ox_end {
        let (mut slices, mut ns, ix0) = ([(std::ptr::null::<f32>(), 0usize, 0usize); 4], 0, (ox_start * sw - pad_left) - in_x_offset);
        for (ky, &row_opt) in rows.iter().enumerate() {
            if let Some(rp) = row_opt { slices[ns] = (unsafe { rp.add(ix0 * ic) }, ky * kw * ic, kw * ic); ns += 1; }
        }
        unsafe { gemm_packed_multi_k(&slices[..ns], sw * ic, w, out_row.add((ox_start - ox0) * out_stride), out_stride, ox_end - ox_start, epi) };
    }
    let borders = if ox_start < ox_end { [(ox0, ox_start), (ox_end, ox1)] } else { [(ox0, ox1), (0, 0)] };
    if borders[0].0 < borders[0].1 || borders[1].0 < borders[1].1 {
        unsafe { conv_dense_borders(rows, in_w_global, in_x_offset, ic, w, kw, sw, pad_left, ox0, borders, out_row, out_stride, epi) };
    }
}

/// Compute one full output row `oy` of a dense NHWC convolution directly on unpacked NHWC input.
pub(crate) unsafe fn conv_dense_row(
    inp: *const f32, in_h_global: usize, in_y_offset: usize, in_w: usize, ic: usize, w: &PackedB,
    kh: usize, kw: usize, sh: usize, sw: usize, pad_top: usize, pad_left: usize, oy: usize, out_w: usize,
    out_row: *mut f32, out_stride: usize, epi: Epilogue<'_>,
) {
    let rows = unsafe { resolve_row_ptrs::<4>(inp, in_h_global, in_y_offset, 0, in_w * ic, kh, sh, pad_top, oy) };
    unsafe { conv_dense_row_ptrs_xrange(&rows[..kh], in_w, 0, ic, w, kw, sw, pad_left, 0..out_w, out_row, out_stride, epi) };
}

/// Scalar oracle for dense NHWC conv (full image, `in_y_offset = 0`).
#[cfg(test)]
pub(crate) fn conv_dense_nhwc_scalar(
    inp: &[f32], in_h: usize, in_w: usize, ic: usize, w_oihw: &[f32], bias: Option<&[f32]>, oc: usize,
    kh: usize, kw: usize, sh: usize, sw: usize, pad_top: usize, pad_left: usize, out_h: usize, out_w: usize,
    out: &mut [f32], out_stride: usize, act: Activation,
) {
    for oy in 0..out_h {
        let iy_base = oy as isize * sh as isize - pad_top as isize;
        for ox in 0..out_w {
            let (ix_base, o_base) = (ox as isize * sw as isize - pad_left as isize, (oy * out_w + ox) * out_stride);
            for o in 0..oc {
                let mut acc = bias.map_or(0.0, |b| b[o]);
                for ky in 0..kh {
                    let iy = iy_base + ky as isize;
                    if iy < 0 || (iy as usize) >= in_h { continue; }
                    for kx in 0..kw {
                        let ix = ix_base + kx as isize;
                        if ix < 0 || (ix as usize) >= in_w { continue; }
                        let in_off = (iy as usize * in_w + ix as usize) * ic;
                        for c in 0..ic { acc += inp[in_off + c] * w_oihw[((o * ic + c) * kh + ky) * kw + kx]; }
                    }
                }
                out[o_base + o] = apply_act_scalar(acc, act);
            }
        }
    }
}

// ---------- Single-Pass AVX2+FMA NHWC Depthwise Conv ----------

#[inline(never)]
fn reset_scratch_gaps(scratch: &mut [ThreadScratch], nt: usize, c: usize) {
    for s in scratch.iter_mut().take(nt) { s.gap.clear(); s.gap.resize(c, 0.0); }
}

#[inline(never)]
fn reduce_scratch_gaps(dst: &mut [f32], scratch: &[ThreadScratch], nt: usize, div: Option<usize>) {
    dst.fill(0.0);
    for s in scratch.iter().take(nt) { for (d, &v) in dst.iter_mut().zip(&s.gap) { *d += v; } }
    if let Some(pixels) = div { let inv = 1.0 / pixels as f32; for d in dst { *d *= inv; } }
}

/// Unified portable scalar oracle for one depthwise row sub-range `x0..x1` from explicit row pointers.
#[inline(never)]
pub(crate) unsafe fn dw_conv_row_ptrs_xrange_scalar(
    row_ptrs: &[Option<*const f32>], in_w: usize, w: &DwWeights, sw: usize, pad_left: usize,
    x0: usize, x1: usize, out_buf: *mut f32, act: Activation, gap_acc: Option<*mut f32>,
) {
    let (c, kw, w_ptr, b_ptr) = (w.c, w.kw, w.data.as_ptr(), w.bias.as_ref().map(AlignedBuf::as_ptr));
    for ox in x0..x1 {
        let (ix_base, dst) = (ox as isize * sw as isize - pad_left as isize, unsafe { out_buf.add((ox - x0) * c) });
        if let Some(bp) = b_ptr { unsafe { std::ptr::copy_nonoverlapping(bp, dst, c) }; } else { unsafe { std::ptr::write_bytes(dst, 0, c) }; }
        for (ky, &rp_opt) in row_ptrs.iter().enumerate() {
            let Some(in_y) = rp_opt else { continue };
            for kx in 0..kw {
                let ix = ix_base + kx as isize;
                if ix < 0 || (ix as usize) >= in_w { continue; }
                let (src, wp) = unsafe { (in_y.add(ix as usize * c), w_ptr.add((ky * kw + kx) * c)) };
                for ch in 0..c { unsafe { *dst.add(ch) += *src.add(ch) * *wp.add(ch) }; }
            }
        }
        if act != Activation::None { for ch in 0..c { unsafe { *dst.add(ch) = apply_act_scalar(*dst.add(ch), act) }; } }
        if let Some(gp) = gap_acc { for ch in 0..c { unsafe { *gp.add(ch) += *dst.add(ch) }; } }
    }
}

#[cfg(test)]
pub(crate) unsafe fn dw_conv_row_xrange_scalar(
    inp: *const f32, in_h: usize, in_w: usize, w: &DwWeights, sh: usize, sw: usize, pad_top: usize,
    pad_left: usize, oy: usize, x0: usize, x1: usize, out_buf: *mut f32, act: Activation, gap_acc: Option<*mut f32>,
) {
    let rows = unsafe { resolve_row_ptrs::<7>(inp, in_h, 0, 0, in_w * w.c, w.kh, sh, pad_top, oy) };
    unsafe { dw_conv_row_ptrs_xrange_scalar(&rows[..w.kh], in_w, w, sw, pad_left, x0, x1, out_buf, act, gap_acc) };
}

#[inline(never)]
unsafe fn dw_row_ptrs_xrange(
    row_ptrs: &[Option<*const f32>], in_w: usize, w: &DwWeights, sw: usize, pad_left: usize,
    x0: usize, x1: usize, out_buf: *mut f32, act: Activation, gap_acc: Option<*mut f32>, use_avx2: bool,
) {
    if x0 >= x1 { return; }
    #[cfg(target_arch = "x86_64")]
    if use_avx2 && w.c.is_multiple_of(8) && w.c > 0 {
        let (c, kh, kw) = (w.c, w.kh, w.kw);
        let (int0, int1) = interior_x_bounds(x0, x1, in_w, kw, sw, pad_left);
        let (quad_end, wp, bp) = (int0 + ((int1 - int0) & !3), w.data.as_ptr(), w.bias.as_ref().map(AlignedBuf::as_ptr));
        let ran = if int0 >= quad_end {
            false
        } else if kh == 3 && kw == 3 && (sw == 1 || sw == 2) {
            let rows = [row_ptrs[0], row_ptrs[1], row_ptrs[2]];
            unsafe { if sw == 1 { avx2::dw3x3_interior::<1>(rows, wp, bp, c, pad_left, x0, int0, quad_end, out_buf); } else { avx2::dw3x3_interior::<2>(rows, wp, bp, c, pad_left, x0, int0, quad_end, out_buf); } }
            true
        } else if sw == 1 && matches!(kw, 5 | 7) && kh <= 7 && let Some(ky0) = row_ptrs.iter().take(kh).position(Option::is_some) {
            let ky1 = row_ptrs.iter().take(kh).rposition(Option::is_some).unwrap_or(ky0);
            unsafe { if kw == 7 { avx2::dw_ptrs_tile_kw::<7>(row_ptrs, ky0, ky1, wp, bp, c, pad_left, x0, int0, quad_end, out_buf); } else { avx2::dw_ptrs_tile_kw::<5>(row_ptrs, ky0, ky1, wp, bp, c, pad_left, x0, int0, quad_end, out_buf); } }
            true
        } else { false };
        if ran {
            for (bx0, bx1) in [(x0, int0), (quad_end, x1)] {
                if bx0 < bx1 { unsafe { dw_conv_row_ptrs_xrange_scalar(row_ptrs, in_w, w, sw, pad_left, bx0, bx1, out_buf.add((bx0 - x0) * c), Activation::None, None) }; }
            }
            if act != Activation::None || gap_acc.is_some() { unsafe { avx2::apply_act_gap_row(out_buf, x1 - x0, c, act, gap_acc) }; }
            return;
        }
    }
    let _ = use_avx2;
    unsafe { dw_conv_row_ptrs_xrange_scalar(row_ptrs, in_w, w, sw, pad_left, x0, x1, out_buf, act, gap_acc) };
}

#[inline(never)]
unsafe fn dw_row_xrange(
    inp: *const f32, in_h: usize, in_w: usize, w: &DwWeights, sh: usize, sw: usize, pad_top: usize,
    pad_left: usize, oy: usize, x0: usize, x1: usize, out_buf: *mut f32, act: Activation, gap_acc: Option<*mut f32>, use_avx2: bool,
) {
    let rows = unsafe { resolve_row_ptrs::<7>(inp, in_h, 0, 0, in_w * w.c, w.kh, sh, pad_top, oy) };
    unsafe { dw_row_ptrs_xrange(&rows[..w.kh], in_w, w, sw, pad_left, x0, x1, out_buf, act, gap_acc, use_avx2) };
}

#[cfg(test)]
#[inline]
pub(crate) unsafe fn dw3x3_row_range(
    inp: *const f32, in_h: usize, in_w: usize, w: &DwWeights, sh: usize, sw: usize, oy: usize,
    x0: usize, x1: usize, out_buf: *mut f32, act: Activation, gap_acc: Option<*mut f32>,
) {
    unsafe { dw_row_xrange(inp, in_h, in_w, w, sh, sw, 1, 1, oy, x0, x1, out_buf, act, gap_acc, has_avx2_fma()) };
}

#[inline(never)]
fn dw_conv_inner(
    pool: Option<&EnginePool>, inp: &[f32], in_h: usize, in_w: usize, w: &DwWeights, sh: usize, sw: usize,
    pad_top: usize, pad_left: usize, out_h: usize, out_w: usize, out: &mut [f32], act: Activation,
    gap_out: Option<&mut [f32]>, scratch: &mut [ThreadScratch], use_avx2: bool,
) {
    let mut fallback;
    let scratch = if scratch.is_empty() { fallback = [ThreadScratch::default()]; &mut fallback[..] } else { scratch };
    let (c, nt, has_gap, out_addr) = (w.c, pool.map_or(1, EnginePool::num_threads), gap_out.is_some(), out.as_mut_ptr() as usize);
    if has_gap { reset_scratch_gaps(scratch, nt, c); }
    let rpt = if pool.is_some() { (out_h / (nt * 4)).clamp(1, 16) } else { out_h.max(1) };
    par_or_single_with(pool, scratch, out_h.div_ceil(rpt), |sc, t| {
        let (y0, y1, gp) = (t * rpt, ((t + 1) * rpt).min(out_h), has_gap.then_some(sc.gap.as_mut_ptr()));
        for oy in y0..y1 { unsafe { dw_row_xrange(inp.as_ptr(), in_h, in_w, w, sh, sw, pad_top, pad_left, oy, 0, out_w, (out_addr as *mut f32).add(oy * out_w * c), act, gp, use_avx2) }; }
    });
    if let Some(gap) = gap_out { reduce_scratch_gaps(gap, scratch, nt, Some(out_h * out_w)); }
}

/// Run NHWC depthwise convolution `[in_h, in_w, C]` -> `[out_h, out_w, C]`, optionally accumulating GAP.
pub(crate) fn dw_conv_nhwc(
    pool: Option<&EnginePool>, inp: &[f32], in_h: usize, in_w: usize, w: &DwWeights, sh: usize, sw: usize,
    pad_top: usize, pad_left: usize, out_h: usize, out_w: usize, out: &mut [f32], act: Activation,
    gap_out: Option<&mut [f32]>, scratch: &mut [ThreadScratch],
) {
    dw_conv_inner(pool, inp, in_h, in_w, w, sh, sw, pad_top, pad_left, out_h, out_w, out, act, gap_out, scratch, has_avx2_fma());
}

#[cfg(test)]
pub(crate) fn dw_conv_nhwc_scalar(
    inp: &[f32], in_h: usize, in_w: usize, w: &DwWeights, sh: usize, sw: usize, pad_top: usize, pad_left: usize,
    out_h: usize, out_w: usize, out: &mut [f32], act: Activation, gap_out: Option<&mut [f32]>,
) {
    dw_conv_inner(None, inp, in_h, in_w, w, sh, sw, pad_top, pad_left, out_h, out_w, out, act, gap_out, &mut [], false);
}

// ---------- Tile-Pipelined Fused FFN ----------

#[derive(Clone, Copy)]
pub(crate) struct FfnSpec<'a> { pub pw1: &'a PackedB, pub b1: &'a [f32], pub act1: Activation, pub pw2: &'a PackedB, pub b2: &'a [f32], pub has_res: bool }

impl FfnSpec<'_> {
    #[inline]
    unsafe fn tile(&self, input: *const f32, c_in: usize, hidden: *mut f32, out: *mut f32, rm: usize, gap_acc: Option<*mut f32>) {
        unsafe {
            gemm_packed_tile(input, c_in, self.pw1, hidden, self.pw1.n, rm, Epilogue::bias_act(Some(self.b1), self.act1));
            gemm_packed_tile(hidden, self.pw1.n, self.pw2, out, self.pw2.n, rm, Epilogue { bias: Some(self.b2), residual: self.has_res.then_some((input, c_in)), act: Activation::None, gap_acc });
        }
    }
}

#[inline] fn ffn_mc(c_exp: usize) -> usize { if c_exp >= 512 { 48 } else if c_exp >= 256 { 72 } else { MC } }

#[inline(never)]
fn prep_ffn(pool: Option<&EnginePool>, ffn: FfnSpec<'_>, c_in: usize, a_len: usize, mc_eff: usize, has_gap: bool, scratch: &mut [ThreadScratch]) -> usize {
    let (c_exp, c_out, nt) = (ffn.pw1.n, ffn.pw2.n, pool.map_or(1, EnginePool::num_threads));
    debug_assert!(ffn.pw1.k == c_in && ffn.pw2.k == c_exp && (!ffn.has_res || c_out == c_in));
    for s in scratch.iter_mut().take(nt) { if a_len > 0 { s.buf_a.ensure_len(a_len); } s.buf_b.ensure_len(mc_eff * c_exp); }
    if has_gap { reset_scratch_gaps(scratch, nt, c_out); }
    nt
}

/// Tile-pipelined L2-resident fused FFN (`optional SE scale -> PW1+act1 -> PW2+ResAdd+GAP`).
#[inline(never)]
pub(crate) fn ffn_fused(
    pool: Option<&EnginePool>, inp: &[f32], m: usize, c_in: usize, se_scale: Option<&[f32]>,
    ffn: FfnSpec<'_>, out: &mut [f32], gap_out: Option<&mut [f32]>, scratch: &mut [ThreadScratch],
) {
    let (mc_eff, c_out, out_addr, has_gap) = (ffn_mc(ffn.pw1.n), ffn.pw2.n, out.as_mut_ptr() as usize, gap_out.is_some());
    let nt = prep_ffn(pool, ffn, c_in, se_scale.map_or(0, |_| mc_eff * c_in), mc_eff, has_gap, scratch);
    par_or_single_with(pool, scratch, m.div_ceil(mc_eff), |sc, ti| {
        let (r0, rm, gap) = (ti * mc_eff, (m - ti * mc_eff).min(mc_eff), has_gap.then_some(sc.gap.as_mut_ptr()));
        let in_ptr = inp[r0 * c_in..].as_ptr();
        let x_mid = if let Some(scale) = se_scale {
            let dst = sc.buf_a.as_mut_ptr();
            for r in 0..rm {
                let (s, d) = unsafe { (std::slice::from_raw_parts(in_ptr.add(r * c_in), c_in), std::slice::from_raw_parts_mut(dst.add(r * c_in), c_in)) };
                for ((o, &v), &sv) in d.iter_mut().zip(s).zip(scale) { *o = v * sv; }
            }
            dst as *const f32
        } else { in_ptr };
        unsafe { ffn.tile(x_mid, c_in, sc.buf_b.as_mut_ptr(), (out_addr as *mut f32).add(r0 * c_out), rm, gap) };
    });
    if let Some(gap) = gap_out { reduce_scratch_gaps(gap, scratch, nt, Some(m)); }
}

/// Fused single-pass `DW 3x3 (pad=1) -> PW1+act1 -> PW2+ResAdd+GAP` in L2 (parallel or single).
#[inline(never)]
pub(crate) fn dw3x3_ffn_fused(
    pool: Option<&EnginePool>, inp: &[f32], in_h: usize, in_w: usize, dw: &DwWeights, sh: usize, sw: usize,
    ffn: FfnSpec<'_>, out: &mut [f32], gap_out: Option<&mut [f32]>, scratch: &mut [ThreadScratch],
) {
    let (out_h, out_w, c_in, c_out, has_gap) = (in_h.div_ceil(sh), in_w.div_ceil(sw), dw.c, ffn.pw2.n, gap_out.is_some());
    // Preserve exact L2 tile sizing: `det` (parallel) uses `MC = 96`, `rec` (single) uses `48/72/96`.
    let (mc_eff, use_avx2, out_addr) = (if pool.is_some() { MC } else { ffn_mc(ffn.pw1.n) }, has_avx2_fma(), out.as_mut_ptr() as usize);
    let nt = prep_ffn(pool, ffn, c_in, mc_eff * c_in, mc_eff, has_gap, scratch);
    let chunk_w = (out_w >= mc_eff).then(|| (out_w.div_ceil(out_w.div_ceil(mc_eff)).div_ceil(12) * 12).min(mc_eff));
    let rpt = match (pool.is_some(), chunk_w.is_some()) {
        (true, true) => (out_h / (nt * 4)).clamp(1, 4), (true, false) => (mc_eff / out_w.max(1)).clamp(1, (out_h / nt).max(1)),
        (false, true) => out_h.max(1), (false, false) => (mc_eff / out_w.max(1)).clamp(1, out_h.max(1)),
    };
    par_or_single_with(pool, scratch, out_h.div_ceil(rpt), |sc, ti| {
        let (y0, y1, dw_buf, hidden, out_ptr, gap) = (ti * rpt, ((ti + 1) * rpt).min(out_h), sc.buf_a.as_mut_ptr(), sc.buf_b.as_mut_ptr(), out_addr as *mut f32, has_gap.then_some(sc.gap.as_mut_ptr()));
        if let Some(cw) = chunk_w {
            for oy in y0..y1 {
                let (out_row, mut x0) = (unsafe { out_ptr.add(oy * out_w * c_out) }, 0usize);
                while x0 < out_w {
                    let x1 = (x0 + cw).min(out_w);
                    unsafe { dw_row_xrange(inp.as_ptr(), in_h, in_w, dw, sh, sw, 1, 1, oy, x0, x1, dw_buf, Activation::None, None, use_avx2); ffn.tile(dw_buf, c_in, hidden, out_row.add(x0 * c_out), x1 - x0, gap); }
                    x0 = x1;
                }
            }
        } else {
            for dy in 0..(y1 - y0) { unsafe { dw_row_xrange(inp.as_ptr(), in_h, in_w, dw, sh, sw, 1, 1, y0 + dy, 0, out_w, dw_buf.add(dy * out_w * c_in), Activation::None, None, use_avx2) }; }
            unsafe { ffn.tile(dw_buf, c_in, hidden, out_ptr.add(y0 * out_w * c_out), (y1 - y0) * out_w, gap) };
        }
    });
    if let Some(gap) = gap_out { reduce_scratch_gaps(gap, scratch, nt, Some(out_h * out_w)); }
}

// ---------- MaxPool 2x2 s1 SAME_UPPER & AveragePool 3x2 s(3,2) ----------

#[inline(never)]
pub(crate) unsafe fn maxpool2x2_same_upper_row_ext(
    row0: *const f32, row1: Option<*const f32>, w: usize, c: usize, out_row: *mut f32, out_stride: usize, has_right_edge: bool,
) {
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() && c.is_multiple_of(8) { unsafe { avx2::maxpool2x2_row(row0, row1, w, c, out_row, out_stride, has_right_edge) }; return; }
    unsafe { maxpool2x2_same_upper_row_scalar_ext(row0, row1, w, c, out_row, out_stride, has_right_edge) };
}

#[inline(never)]
pub(crate) unsafe fn maxpool2x2_same_upper_row_scalar_ext(
    row0: *const f32, row1: Option<*const f32>, w: usize, c: usize, out_row: *mut f32, out_stride: usize, has_right_edge: bool,
) {
    let r1 = row1.unwrap_or(row0);
    for ox in 0..w {
        let (off, off_r, dst) = (ox * c, if has_right_edge || ox + 1 < w { (ox + 1) * c } else { ox * c }, unsafe { out_row.add(ox * out_stride) });
        for ch in 0..c { unsafe { *dst.add(ch) = (*row0.add(off + ch)).max(*row0.add(off_r + ch)).max((*r1.add(off + ch)).max(*r1.add(off_r + ch))); } }
    }
}

#[inline(never)]
pub(crate) fn avgpool_3x2_nhwc(inp: &[f32], in_w: usize, c: usize, out: &mut [f32]) {
    let out_w = in_w / 2;
    assert!(in_w.checked_mul(c).is_some_and(|row| row <= inp.len() / 3) && out.len() >= out_w * c);
    let (r0, r1, r2) = (&inp[..in_w * c], &inp[in_w * c..2 * in_w * c], &inp[2 * in_w * c..3 * in_w * c]);
    for ox in 0..out_w {
        let ((i0, i1), dst) = ((2 * ox * c, (2 * ox + 1) * c), &mut out[ox * c..(ox + 1) * c]);
        for ch in 0..c { dst[ch] = (r0[i0 + ch] + r0[i1 + ch] + r1[i0 + ch] + r1[i1 + ch] + r2[i0 + ch] + r2[i1 + ch]) / 6.0; }
    }
}

// ---------- Exact Algebraic FPN GAP + Fused FPN Kernels ----------

#[inline(never)]
fn for_dw_gap_bands(len: usize, k: usize, pad: usize, f: &mut dyn FnMut(Range<usize>, Range<usize>)) {
    let pt = |i: usize| (i..i + 1, (i + pad + 1).saturating_sub(len)..(i + pad + 1).min(k));
    if len > 2 * pad {
        for i in 0..pad { let (r, kr) = pt(i); f(r, kr); }
        f(pad..len - pad, 0..k);
        for i in len - pad..len { let (r, kr) = pt(i); f(r, kr); }
    } else { for i in 0..len { let (r, kr) = pt(i); f(r, kr); } }
}

#[inline(never)]
fn sum_dw_window(dw: &DwWeights, ky_r: Range<usize>, kx_r: Range<usize>, out: &mut [f32]) {
    let (c, kw, w_data) = (dw.c, dw.kw, dw.data.as_slice());
    out.fill(0.0);
    for ky in ky_r { for kx in kx_r.clone() { for (d, &v) in out.iter_mut().zip(&w_data[(ky * kw + kx) * c..(ky * kw + kx + 1) * c]) { *d += v; } } }
}

/// Decompose `i -> (i / 2).min(c_len - 1)` over `r` into <= 3 non-empty `(coarse_range, multiplicity)` runs.
#[inline(never)]
fn coarse_runs(r: Range<usize>, c_len: usize) -> ([(Range<usize>, u32); 3], usize) {
    let (mut out, mut n) = ([(0..0, 0), (0..0, 0), (0..0, 0)], 0usize);
    if r.is_empty() || c_len == 0 { return (out, 0); }
    let (c0, c1) = ((r.start / 2).min(c_len - 1), ((r.end - 1) / 2).min(c_len - 1));
    if c0 == c1 { out[0] = (c0..c0 + 1, r.len() as u32); return (out, 1); }
    let mut push = |rng: Range<usize>, m: u32| { out[n] = (rng, m); n += 1; };
    let mid0 = if r.start & 1 == 1 { push(c0..c0 + 1, 1); c0 + 1 } else { c0 };
    let m_right = r.end - 2 * c1;
    let mid1 = if m_right == 2 { c1 + 1 } else { c1 };
    if mid0 < mid1 { push(mid0..mid1, 2); }
    if m_right != 2 { push(c1..c1 + 1, m_right as u32); }
    (out, n)
}

/// Sum NHWC rectangle `y_r x x_r` into `out[..c]` (parallel AVX2 when large, direct on thin borders).
#[inline(never)]
fn sum_rect_nhwc(
    pool: &EnginePool, inp: &[f32], w: usize, c: usize, y_r: Range<usize>, x_r: Range<usize>,
    out: &mut [f32], scratch: &mut [ThreadScratch], use_avx2: bool,
) {
    let (bh, bw) = (y_r.len(), x_r.len());
    let par = (bh * bw >= 4096 && bh >= 4).then_some(pool);
    let nt = par.map_or(1, EnginePool::num_threads);
    reset_scratch_gaps(scratch, nt, c);
    let (rpt, inp_addr) = (if par.is_some() { (bh / (nt * 4)).clamp(1, 32) } else { bh.max(1) }, inp.as_ptr() as usize);
    par_or_single_with(par, scratch, bh.div_ceil(rpt), |sc, t| {
        let (y0, y1) = (y_r.start + t * rpt, (y_r.start + (t + 1) * rpt).min(y_r.end));
        for iy in y0..y1 {
            let row = unsafe { std::slice::from_raw_parts((inp_addr as *const f32).add((iy * w + x_r.start) * c), bw * c) };
            #[cfg(target_arch = "x86_64")]
            if use_avx2 { unsafe { avx2::add_pixels_to_acc(row.as_ptr(), bw, c, sc.gap.as_mut_ptr()) }; continue; }
            let _ = use_avx2;
            // Row-level sum before adding to `sc.gap` prevents multi-row f32 precision loss on large feature maps.
            for ch in 0..c { let mut s = 0.0f32; for p in 0..bw { s += row[p * c + ch]; } sc.gap[ch] += s; }
        }
    });
    reduce_scratch_gaps(out, scratch, nt, None);
}

type BandSum<'a> = dyn FnMut(Range<usize>, Range<usize>, &mut [f32]) + 'a;

#[inline(never)]
fn dw_gap_bands_acc(h: usize, w: usize, dw: &DwWeights, pad: usize, out_gap: &mut [f32], sum_band: &mut BandSum<'_>) {
    let c = dw.c;
    assert!(c <= GAP_CHANNELS);
    let (mut acc, mut w_eff, mut band) = ([0.0f32; GAP_CHANNELS], [0.0f32; GAP_CHANNELS], [0.0f32; GAP_CHANNELS]);
    for_dw_gap_bands(h, dw.kh, pad, &mut |yr, kyr| {
        for_dw_gap_bands(w, dw.kw, pad, &mut |xr, kxr| {
            sum_dw_window(dw, kyr.clone(), kxr, &mut w_eff[..c]);
            sum_band(yr.clone(), xr, &mut band[..c]);
            for ch in 0..c { acc[ch] += band[ch] * w_eff[ch]; }
        });
    });
    let (inv, bias) = (1.0 / (h * w) as f32, dw.bias.as_ref().map(AlignedBuf::as_slice));
    for (ch, dst) in out_gap.iter_mut().enumerate().take(c) { *dst = acc[ch] * inv + bias.map_or(0.0, |b| b[ch]); }
}

/// Exact algebraic `GAP(DW(inp))` for stride-1 zero-padded depthwise conv without materializing `DW(inp)`.
#[inline(never)]
pub(crate) fn compute_dw_gap_exact(pool: &EnginePool, inp: &[f32], h: usize, w: usize, dw: &DwWeights, pad: usize, out_gap: &mut [f32], scratch: &mut [ThreadScratch]) {
    let (c, use_avx2) = (dw.c, has_avx2_fma());
    dw_gap_bands_acc(h, w, dw, pad, out_gap, &mut |yr, xr, band| sum_rect_nhwc(pool, inp, w, c, yr, xr, band, scratch, use_avx2));
}

#[inline(never)]
fn acc_coarse_rect(pool: &EnginePool, src: &[f32], w: usize, c: usize, yr: Range<usize>, xr: Range<usize>, f: f32, band: &mut [f32], tmp: &mut [f32], scratch: &mut [ThreadScratch], use_avx2: bool) {
    sum_rect_nhwc(pool, src, w, c, yr, xr, tmp, scratch, use_avx2);
    for (d, &v) in band.iter_mut().zip(tmp.iter()) { *d += v * f; }
}

/// Exact algebraic `GAP(DW(p2 @ W_lat_scaled + up2(out3)))` without ever materializing `out2`.
#[inline(never)]
pub(crate) fn compute_fused_lat_dw_gap_exact(
    pool: &EnginePool, p2: &[f32], h0: usize, w0: usize, scaled_lat_w: &PackedB, out3: &[f32], h1: usize, w1: usize,
    dw: &DwWeights, pad: usize, out_gap: &mut [f32], scratch: &mut [ThreadScratch],
) {
    let (in_c, fpn_c, use_avx2) = (scaled_lat_w.k, dw.c, has_avx2_fma());
    assert!(in_c <= GAP_CHANNELS);
    let (mut p2_sum, mut row_o3) = ([0.0f32; GAP_CHANNELS], [0.0f32; GAP_CHANNELS]);
    dw_gap_bands_acc(h0, w0, dw, pad, out_gap, &mut |yr, xr, band| {
        sum_rect_nhwc(pool, p2, w0, in_c, yr.clone(), xr.clone(), &mut p2_sum[..in_c], scratch, use_avx2);
        matvec_packed(&p2_sum[..in_c], scaled_lat_w, band);
        let ((y_runs, ny), (x_runs, nx)) = (coarse_runs(yr, h1), coarse_runs(xr, w1));
        for (cy_r, my) in &y_runs[..ny] {
            for (cx_r, mx) in &x_runs[..nx] {
                acc_coarse_rect(pool, out3, w1, fpn_c, cy_r.clone(), cx_r.clone(), (my * mx) as f32, band, &mut row_o3[..fpn_c], scratch, use_avx2);
            }
        }
    });
}

#[inline]
unsafe fn maybe_up2_row(coarse: *const f32, fy: usize, ch: usize, last_cy: &mut usize, cw: usize, fw: usize, c: usize, dst: *mut f32) {
    let cy = (fy / 2).min(ch - 1);
    if cy != *last_cy {
        let c_row = unsafe { coarse.add(cy * cw * c) };
        for fx in 0..fw { unsafe { std::ptr::copy_nonoverlapping(c_row.add((fx / 2).min(cw - 1) * c), dst.add(fx * c), c) }; }
        *last_cy = cy;
    }
}

#[inline(never)]
fn prep_rows_buf_a(pool: &EnginePool, scratch: &mut [ThreadScratch], h: usize, buf_a_len: usize) -> usize {
    let nt = pool.num_threads();
    for s in scratch.iter_mut().take(nt) { s.buf_a.ensure_len(buf_a_len); }
    (h / (nt * 4)).clamp(1, 8)
}

/// Fused L2-resident FPN PAN Head: runs `DW(kxk)` row-by-row into L2 scratch and feeds `PW(1x1)`.
#[inline(never)]
pub(crate) fn dw_then_pw_se_fused(
    pool: &EnginePool, inp: &[f32], h: usize, w: usize, dw: &DwWeights, pad: usize, pw: &PackedB, out: &mut [f32], scratch: &mut [ThreadScratch],
) {
    let (fpn_c, c_head, out_addr, use_avx2, epi) = (dw.c, pw.n, out.as_mut_ptr() as usize, has_avx2_fma(), Epilogue::bias_act(None, Activation::None));
    let rpt = prep_rows_buf_a(pool, scratch, h, w * fpn_c);
    pool.par_for_with(scratch, h.div_ceil(rpt), |sc, t| {
        let row_buf = sc.buf_a.as_mut_ptr();
        for oy in (t * rpt)..((t + 1) * rpt).min(h) {
            unsafe {
                dw_row_xrange(inp.as_ptr(), h, w, dw, 1, 1, pad, pad, oy, 0, w, row_buf, Activation::None, None, use_avx2);
                gemm_packed_tile(row_buf, fpn_c, pw, (out_addr as *mut f32).add(oy * w * c_head), c_head, w, epi);
            }
        }
    });
}

/// Fused FPN Lateral + Nearest-2x Upsample Add: `out = (inp @ W) + up2(coarse)`.
#[inline(never)]
pub(crate) fn lateral_se_plus_up2_fused(
    pool: &EnginePool, inp: &[f32], fh: usize, fw: usize, w: &PackedB, coarse: &[f32], ch: usize, cw: usize, out: &mut [f32], scratch: &mut [ThreadScratch],
) {
    let (fpn_c, in_c, coarse_addr, out_addr) = (w.n, w.k, coarse.as_ptr() as usize, out.as_mut_ptr() as usize);
    let rpt = prep_rows_buf_a(pool, scratch, fh, fw * fpn_c);
    pool.par_for_with(scratch, fh.div_ceil(rpt), |sc, t| {
        let (up_row, mut last_cy) = (sc.buf_a.as_mut_ptr(), usize::MAX);
        for fy in (t * rpt)..((t + 1) * rpt).min(fh) {
            unsafe {
                maybe_up2_row(coarse_addr as *const f32, fy, ch, &mut last_cy, cw, fw, fpn_c, up_row);
                gemm_packed_tile(inp.as_ptr().add(fy * fw * in_c), in_c, w, (out_addr as *mut f32).add(fy * fw * fpn_c), fpn_c, fw, Epilogue { residual: Some((up_row, fpn_c)), ..Epilogue::bias_act(None, Activation::None) });
            }
        }
    });
}

/// Fused rolling-ring Level-2 FPN (`lat[3] + up2(out3) -> 8-row ring -> DW -> PW_scaled -> pan2`).
#[inline(never)]
pub(crate) fn fused_lat_up2_pan_head(
    pool: &EnginePool, p2: &[f32], h0: usize, w0: usize, scaled_lat_w: &PackedB, out3: &[f32], h1: usize, w1: usize,
    dw: &DwWeights, pad: usize, scaled_pw: &PackedB, pan_out: &mut [f32], scratch: &mut [ThreadScratch],
) {
    if h0 == 0 || w0 == 0 { return; }
    let (in_c, fpn_c, c_head, kh, nt, use_avx2) = (scaled_lat_w.k, dw.c, scaled_pw.n, dw.kh, pool.num_threads(), has_avx2_fma());
    debug_assert!(kh <= 7);
    for s in scratch.iter_mut().take(nt) { s.buf_a.ensure_len(w0 * fpn_c); s.buf_b.ensure_len(8 * w0 * fpn_c); s.buf_c.ensure_len(w0 * fpn_c); }
    let (p2_addr, o3_addr, pan_addr, strip_h, epi_pw) = (p2.as_ptr() as usize, out3.as_ptr() as usize, pan_out.as_mut_ptr() as usize, h0.div_ceil(nt).clamp(16, 64), Epilogue::bias_act(None, Activation::None));
    pool.par_for_with(scratch, h0.div_ceil(strip_h), |sc, si| {
        let (y0, y1) = (si * strip_h, ((si + 1) * strip_h).min(h0));
        let (up_row, ring, dw_row, mut next_iy, mut last_cy) = (sc.buf_a.as_mut_ptr(), sc.buf_b.as_mut_ptr(), sc.buf_c.as_mut_ptr(), y0.saturating_sub(pad), usize::MAX);
        for oy in y0..y1 {
            while next_iy < (oy + pad + 1).min(h0) {
                unsafe {
                    maybe_up2_row(o3_addr as *const f32, next_iy, h1, &mut last_cy, w1, w0, fpn_c, up_row);
                    gemm_packed_tile((p2_addr as *const f32).add(next_iy * w0 * in_c), in_c, scaled_lat_w, ring.add((next_iy & 7) * w0 * fpn_c), fpn_c, w0, Epilogue { residual: Some((up_row, fpn_c)), ..epi_pw });
                }
                next_iy += 1;
            }
            let rptrs = unsafe { resolve_row_ptrs::<7>(ring, h0, 0, 7, w0 * fpn_c, kh, 1, pad, oy) };
            unsafe { dw_row_ptrs_xrange(&rptrs[..kh], w0, dw, 1, pad, 0, w0, dw_row, Activation::None, None, use_avx2); gemm_packed_tile(dw_row, fpn_c, scaled_pw, (pan_addr as *mut f32).add(oy * w0 * c_head), c_head, w0, epi_pw); }
        }
    });
}

// ---------- Fused Dual-ConvTranspose 2x2 s2 (DB Head) ----------

/// Prepacked weights for `ConvTranspose(2x2, s2)` pair (`x -> ReLU(ct1) -> Sigmoid(ct2) -> 4x4 prob`).
pub(crate) struct DualConvTranspose {
    pub c_head: usize, pub ct1_w: PackedB, pub ct1_b4: AlignedBuf, pub ct2_w: PackedB,
    #[cfg(target_arch = "x86_64")] pub ct2_w_rm: AlignedBuf,
    pub ct2_b4: [f32; 4],
}

impl DualConvTranspose {
    #[inline(never)]
    pub fn new(w1: &[f32], b1: &[f32], w2: &[f32], b2: f32, c_head: usize) -> Self {
        let (n1, mut mat1) = (4 * c_head, vec![0.0f32; 4 * c_head * c_head]);
        for (w_ic, m_ic) in w1.chunks_exact(n1).take(c_head).zip(mat1.chunks_exact_mut(n1)) {
            for (oc, q4) in w_ic.as_chunks::<4>().0.iter().enumerate() { for (q, &v) in q4.iter().enumerate() { m_ic[q * c_head + oc] = v; } }
        }
        let (ct1_w, mut ct1_b4) = (PackedB::from_matmul_kn(&mat1, c_head, n1, PanelWidth::auto_kn(c_head, n1)), AlignedBuf::zeroed(n1));
        for dst in ct1_b4.as_mut_slice().chunks_exact_mut(c_head) { dst.copy_from_slice(b1); }
        let (w2, ct2_w) = (&w2[..n1], PackedB::from_matmul_kn(&w2[..n1], c_head, 4, PanelWidth::N16));
        #[cfg(target_arch = "x86_64")]
        let ct2_w_rm = {
            let mut tr = AlignedBuf::zeroed(n1);
            let out = tr.as_mut_slice();
            for (ic, q4) in w2.as_chunks::<4>().0.iter().enumerate() { for (q, &v) in q4.iter().enumerate() { out[q * c_head + ic] = v; } }
            tr
        };
        let _ = w2;
        Self { c_head, ct1_w, ct1_b4, ct2_w, #[cfg(target_arch = "x86_64")] ct2_w_rm, ct2_b4: [b2; 4] }
    }

    #[inline(never)]
    unsafe fn scatter_4x4(out4_buf: *const f32, w4: usize, rows: [*mut f32; 4]) {
        for ox in 0..w4 {
            let (p, x) = (unsafe { out4_buf.add(ox * 16) }, 4 * ox);
            for qy in 0..2 { for qx in 0..2 { let qp = unsafe { p.add((qy * 2 + qx) * 4) }; for dy in 0..2 { unsafe { std::ptr::copy_nonoverlapping(qp.add(dy * 2), rows[2 * qy + dy].add(x + 2 * qx), 2) }; } } }
        }
    }

    #[inline(never)]
    pub unsafe fn run_row(&self, in_row: *const f32, w4: usize, oy: usize, prob_w: usize, prob: *mut f32, mid_buf: *mut f32, out4_buf: *mut f32) {
        let (c, rows): (_, [*mut f32; 4]) = (self.c_head, std::array::from_fn(|r| unsafe { prob.add((4 * oy + r) * prob_w) }));
        unsafe { gemm_packed_tile(in_row, c, &self.ct1_w, mid_buf, 4 * c, w4, Epilogue::bias_act(Some(self.ct1_b4.as_slice()), Activation::Relu)) };
        #[cfg(target_arch = "x86_64")]
        if has_avx2_fma() && c.is_multiple_of(8) && c > 0 { unsafe { avx2::ct2_sigmoid_scatter(mid_buf, self.ct2_w_rm.as_ptr(), self.ct2_b4[0], c, w4, rows) }; return; }
        unsafe { gemm_packed_tile(mid_buf, c, &self.ct2_w, out4_buf, 4, w4 * 4, Epilogue::bias_act(Some(&self.ct2_b4), Activation::Sigmoid)); Self::scatter_4x4(out4_buf, w4, rows); }
    }

    #[cfg(test)]
    pub unsafe fn run_row_scalar(&self, in_row: *const f32, w4: usize, oy: usize, prob_w: usize, prob: *mut f32, mid_buf: *mut f32, out4_buf: *mut f32) {
        let (c, rows): (_, [*mut f32; 4]) = (self.c_head, std::array::from_fn(|r| unsafe { prob.add((4 * oy + r) * prob_w) }));
        unsafe {
            crate::native::gemm::gemm_packed_tile_scalar(in_row, c, &self.ct1_w, mid_buf, 4 * c, w4, Epilogue::bias_act(Some(self.ct1_b4.as_slice()), Activation::Relu));
            crate::native::gemm::gemm_packed_tile_scalar(mid_buf, c, &self.ct2_w, out4_buf, 4, w4 * 4, Epilogue::bias_act(Some(&self.ct2_b4), Activation::Sigmoid));
            Self::scatter_4x4(out4_buf, w4, rows);
        }
    }
}

// ---------- LayerNorm & SVTR Multi-Head Attention ----------

#[inline(never)]
pub(crate) fn layernorm_rows(inp: &[f32], rows: usize, d: usize, gamma: &[f32], beta: &[f32], eps: f32, out: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() && d.is_multiple_of(8) { unsafe { avx2::layernorm_rows(inp, rows, d, gamma, beta, eps, out) }; return; }
    layernorm_rows_scalar(inp, rows, d, gamma, beta, eps, out);
}

#[inline(never)]
pub(crate) fn layernorm_rows_scalar(inp: &[f32], rows: usize, d: usize, gamma: &[f32], beta: &[f32], eps: f32, out: &mut [f32]) {
    let inv_d = 1.0f32 / d as f32;
    for r in 0..rows {
        let (src, dst) = (&inp[r * d..(r + 1) * d], &mut out[r * d..(r + 1) * d]);
        let mean = src.iter().copied().sum::<f32>() * inv_d;
        let inv_std = 1.0 / (src.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() * inv_d + eps).sqrt();
        for i in 0..d { dst[i] = (src[i] - mean) * inv_std * gamma[i] + beta[i]; }
    }
}

#[cold] #[inline(never)]
unsafe fn svtr_mha_head_scalar(qh: *const f32, kh: *const f32, vh: *const f32, t_len: usize, head_dim: usize, d_pad: usize, scores: &mut [f32], out_b: *mut f32, c: usize, h: usize) {
    for t1 in 0..t_len {
        let (qp, dst) = unsafe { (qh.add(t1 * d_pad), out_b.add(t1 * c + h * head_dim)) };
        for (t2, sc) in scores.iter_mut().enumerate().take(t_len) {
            let kp = unsafe { kh.add(t2 * d_pad) };
            *sc = (0..head_dim).map(|i| unsafe { *qp.add(i) * *kp.add(i) }).sum();
        }
        softmax_inplace(&mut scores[..t_len]);
        unsafe { std::ptr::write_bytes(dst, 0, head_dim) };
        for (t2, &w) in scores.iter().enumerate().take(t_len) {
            let vp = unsafe { vh.add(t2 * d_pad) };
            for i in 0..head_dim { unsafe { *dst.add(i) += w * *vp.add(i) }; }
        }
    }
}

/// Gather `Q*scale`, `K`, `V` for head `h` into `[T, d_pad]` inside `scratch_buf` and compute attention into `out_b`.
#[inline(never)]
pub(crate) unsafe fn svtr_mha_head_from_qkv(qkv_b: *const f32, t_len: usize, c: usize, h: usize, head_dim: usize, d_pad: usize, scale: f32, scratch_buf: *mut f32, out_b: *mut f32, use_avx2: bool) {
    let (qh, kh, vh) = unsafe { (scratch_buf, scratch_buf.add(t_len * d_pad), scratch_buf.add(2 * t_len * d_pad)) };
    let (scores, pad) = (unsafe { std::slice::from_raw_parts_mut(scratch_buf.add(3 * t_len * d_pad), 4 * t_len) }, d_pad - head_dim);
    for t in 0..t_len {
        unsafe {
            let (tok, qd, kd, vd) = (qkv_b.add(t * 3 * c + h * head_dim), qh.add(t * d_pad), kh.add(t * d_pad), vh.add(t * d_pad));
            for i in 0..head_dim { *qd.add(i) = *tok.add(i) * scale; }
            std::ptr::copy_nonoverlapping(tok.add(c), kd, head_dim);
            std::ptr::copy_nonoverlapping(tok.add(2 * c), vd, head_dim);
            if pad > 0 { for p in [qd, kd, vd] { std::ptr::write_bytes(p.add(head_dim), 0, pad); } }
        }
    }
    #[cfg(target_arch = "x86_64")]
    if use_avx2 && d_pad == 16 { unsafe { avx2::svtr_mha_head_d16(qh, kh, vh, t_len, head_dim, scores, out_b, c, h) }; return; }
    let _ = use_avx2;
    unsafe { svtr_mha_head_scalar(qh, kh, vh, t_len, head_dim, d_pad, scores, out_b, c, h) };
}

// ---------- x86_64 AVX2+FMA Kernels ----------

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use std::arch::x86_64::*;

    use super::{apply_act_scalar, Activation};
    use crate::native::gemm::apply_act_avx2;
    use crate::native::math::{avx2_sigmoid_ps, hsum256_ps, softmax_inplace_avx2};

    #[inline] #[target_feature(enable = "avx2")]
    unsafe fn load_bias(b_ptr: Option<*const f32>, ch: usize) -> __m256 {
        b_ptr.map_or_else(|| _mm256_setzero_ps(), |bp| unsafe { _mm256_loadu_ps(bp.add(ch)) })
    }

    #[inline] #[target_feature(enable = "avx2")]
    unsafe fn hsum4_ps(a0: __m256, a1: __m256, a2: __m256, a3: __m256) -> __m128 {
        let s = _mm256_hadd_ps(_mm256_hadd_ps(a0, a1), _mm256_hadd_ps(a2, a3));
        _mm_add_ps(_mm256_castps256_ps128(s), _mm256_extractf128_ps(s, 1))
    }

    #[inline(never)] #[target_feature(enable = "avx2")]
    pub(super) unsafe fn add_pixels_to_acc(pixels: *const f32, n_px: usize, c: usize, acc: *mut f32) {
        let mut ch = 0usize;
        while ch + 8 <= c {
            let (mut s, mut p) = (_mm256_setzero_ps(), unsafe { pixels.add(ch) });
            for _ in 0..n_px { s = _mm256_add_ps(s, unsafe { _mm256_loadu_ps(p) }); p = unsafe { p.add(c) }; }
            unsafe { _mm256_storeu_ps(acc.add(ch), _mm256_add_ps(_mm256_loadu_ps(acc.add(ch)), s)) };
            ch += 8;
        }
        while ch < c {
            let mut s = 0.0f32;
            for px in 0..n_px { s += unsafe { *pixels.add(px * c + ch) }; }
            unsafe { *acc.add(ch) += s };
            ch += 1;
        }
    }

    #[inline(never)] #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn apply_act_gap_row(out_buf: *mut f32, n_px: usize, c: usize, act: Activation, gap_acc: Option<*mut f32>) {
        if act != Activation::None {
            let (total, mut i) = (n_px * c, 0usize);
            while i + 8 <= total { unsafe { _mm256_storeu_ps(out_buf.add(i), apply_act_avx2(_mm256_loadu_ps(out_buf.add(i)), act)) }; i += 8; }
            while i < total { unsafe { *out_buf.add(i) = apply_act_scalar(*out_buf.add(i), act) }; i += 1; }
        }
        if let Some(gp) = gap_acc { unsafe { add_pixels_to_acc(out_buf, n_px, c, gp) }; }
    }

    macro_rules! accum_dw3x3_quad {
        ($sw:expr, $c:expr, $p:expr, $w:expr, $a:ident) => {{
            let (p, [wa, wb, wc]) = ($p, $w);
            if $sw == 1 {
                for i in 0..6 {
                    let v = unsafe { _mm256_loadu_ps(p.add(i * $c)) };
                    if i >= 2 { $a[i - 2] = _mm256_fmadd_ps(v, wc, $a[i - 2]); }
                    if (1..5).contains(&i) { $a[i - 1] = _mm256_fmadd_ps(v, wb, $a[i - 1]); }
                    if i < 4 { $a[i] = _mm256_fmadd_ps(v, wa, $a[i]); }
                }
            } else {
                for q in 0..4 {
                    let x = unsafe { _mm256_loadu_ps(p.add(2 * q * $c)) };
                    if q > 0 { $a[q - 1] = _mm256_fmadd_ps(x, wc, $a[q - 1]); }
                    $a[q] = _mm256_fmadd_ps(x, wa, $a[q]);
                    $a[q] = _mm256_fmadd_ps(unsafe { _mm256_loadu_ps(p.add((2 * q + 1) * $c)) }, wb, $a[q]);
                }
                $a[3] = _mm256_fmadd_ps(unsafe { _mm256_loadu_ps(p.add(8 * $c)) }, wc, $a[3]);
            }
        }};
    }

    #[cold] #[inline(never)] #[target_feature(enable = "avx2,fma")]
    unsafe fn dw3x3_edge(rows: &[Option<*const f32>], w_ptr: *const f32, b_ptr: Option<*const f32>, sw: usize, c: usize, n_quads: usize, in_off0: usize, out_off0: usize, in_step: usize, out_step: usize, out_buf: *mut f32) {
        let px_step = sw * c;
        for ch in (0..c).step_by(8) {
            let (bvec, mut dst) = (unsafe { load_bias(b_ptr, ch) }, unsafe { out_buf.add(out_off0 + ch) });
            for q in 0..n_quads {
                let mut a = [bvec; 4];
                for (ky, &rp) in rows.iter().enumerate() {
                    let Some(r) = rp else { continue };
                    for kx in 0..3 {
                        let (wk, p) = unsafe { (_mm256_loadu_ps(w_ptr.add((ky * 3 + kx) * c + ch)), r.add(in_off0 + q * in_step + kx * c + ch)) };
                        for (i, ai) in a.iter_mut().enumerate() { *ai = _mm256_fmadd_ps(unsafe { _mm256_loadu_ps(p.add(i * px_step)) }, wk, *ai); }
                    }
                }
                for (p, &v) in a.iter().enumerate() { unsafe { _mm256_storeu_ps(dst.add(p * c), v) }; }
                dst = unsafe { dst.add(out_step) };
            }
        }
    }

    /// Zero-spill AVX2+FMA `3x3` depthwise kernel (`SW in {1, 2}`): pins 9 weights + `bvec` + 4 accs + 1 input in 15 YMMs.
    #[inline(never)] #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn dw3x3_interior<const SW: usize>(rows: [Option<*const f32>; 3], w_ptr: *const f32, b_ptr: Option<*const f32>, c: usize, pad_left: usize, x0: usize, int0: usize, quad_end: usize, out_buf: *mut f32) {
        let (tx_step, in_step, out_step, mut tx0) = ((2048 / c.max(1)).clamp(4, 32) & !3, 4 * SW * c, 4 * c, int0);
        while tx0 < quad_end {
            let tx1 = (tx0 + tx_step).min(quad_end);
            let (n_quads, in_off0, out_off0) = ((tx1 - tx0) >> 2, (tx0 * SW - pad_left) * c, (tx0 - x0) * c);
            if let [Some(r0), Some(r1), Some(r2)] = rows {
                for ch in (0..c).step_by(8) {
                    let (bvec, w): (_, [[__m256; 3]; 3]) = (unsafe { load_bias(b_ptr, ch) }, std::array::from_fn(|ky| std::array::from_fn(|kx| unsafe { _mm256_loadu_ps(w_ptr.add((ky * 3 + kx) * c + ch)) })));
                    let (mut p0, mut p1, mut p2, mut dst) = unsafe { (r0.add(in_off0 + ch), r1.add(in_off0 + ch), r2.add(in_off0 + ch), out_buf.add(out_off0 + ch)) };
                    for _ in 0..n_quads {
                        let mut a = [bvec; 4];
                        accum_dw3x3_quad!(SW, c, p0, w[0], a); accum_dw3x3_quad!(SW, c, p1, w[1], a); accum_dw3x3_quad!(SW, c, p2, w[2], a);
                        for (q, &v) in a.iter().enumerate() { unsafe { _mm256_storeu_ps(dst.add(q * c), v) }; }
                        unsafe { p0 = p0.add(in_step); p1 = p1.add(in_step); p2 = p2.add(in_step); dst = dst.add(out_step); }
                    }
                }
            } else {
                unsafe { dw3x3_edge(&rows, w_ptr, b_ptr, SW, c, n_quads, in_off0, out_off0, in_step, out_step, out_buf) };
            }
            tx0 = tx1;
        }
    }

    /// Sliding-register AVX2+FMA `5x5`/`7x7`/`1x5`/`1x7` depthwise kernel (`KW <= 7` weights + 4 inputs + 4 accs <= 15 YMMs).
    #[inline(never)] #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn dw_ptrs_tile_kw<const KW: usize>(row_ptrs: &[Option<*const f32>], ky_first: usize, ky_last: usize, w_ptr: *const f32, b_ptr: Option<*const f32>, c: usize, pad_left: usize, x0: usize, int0: usize, quad_end: usize, out_buf: *mut f32) {
        #[repr(C, align(32))] struct DwStripAcc([f32; 64 * 8]);
        let mut strip = std::mem::MaybeUninit::<DwStripAcc>::uninit();
        let (acc_base, mut tx0) = (strip.as_mut_ptr() as *mut f32, int0);
        while tx0 < quad_end {
            let tx1 = (tx0 + 64).min(quad_end);
            let (tile_w, ix_tile) = (tx1 - tx0, tx0 - pad_left);
            for ch in (0..c).step_by(8) {
                let (bvec, out_base) = (unsafe { load_bias(b_ptr, ch) }, unsafe { out_buf.add((tx0 - x0) * c + ch) });
                for dx in 0..tile_w { unsafe { _mm256_store_ps(acc_base.add(dx * 8), bvec) }; }
                for (ky, &rp_opt) in row_ptrs.iter().enumerate().take(ky_last + 1).skip(ky_first) {
                    let Some(rp) = rp_opt else { continue };
                    let (in_row, w_ky) = unsafe { (rp.add(ix_tile * c + ch), w_ptr.add(ky * KW * c + ch)) };
                    let (dst_base, dst_stride) = if ky == ky_last { (out_base, c) } else { (acc_base, 8) };
                    let w: [__m256; KW] = std::array::from_fn(|k| unsafe { _mm256_loadu_ps(w_ky.add(k * c)) });
                    for dx in (0..tile_w).step_by(4) {
                        let mut a: [__m256; 4] = std::array::from_fn(|i| unsafe { _mm256_load_ps(acc_base.add((dx + i) * 8)) });
                        let p = unsafe { in_row.add(dx * c) };
                        let mut x: [__m256; 4] = std::array::from_fn(|i| unsafe { _mm256_loadu_ps(p.add(i * c)) });
                        for (kx, &wk) in w.iter().enumerate() {
                            if kx > 0 { x[(kx - 1) & 3] = unsafe { _mm256_loadu_ps(p.add((kx + 3) * c)) }; }
                            for i in 0..4 { a[i] = _mm256_fmadd_ps(x[(kx + i) & 3], wk, a[i]); }
                        }
                        for (i, &v) in a.iter().enumerate() { unsafe { _mm256_storeu_ps(dst_base.add((dx + i) * dst_stride), v) }; }
                    }
                }
            }
            tx0 = tx1;
        }
    }

    #[inline(never)] #[target_feature(enable = "avx2")]
    pub(super) unsafe fn maxpool2x2_row(row0: *const f32, row1: Option<*const f32>, w: usize, c: usize, out_row: *mut f32, out_stride: usize, has_right_edge: bool) {
        let r1 = row1.unwrap_or(row0);
        for ox in 0..w {
            let (off, off_r, dst) = (ox * c, if has_right_edge || ox + 1 < w { (ox + 1) * c } else { ox * c }, unsafe { out_row.add(ox * out_stride) });
            for ch in (0..c).step_by(8) {
                unsafe {
                    let m0 = _mm256_max_ps(_mm256_loadu_ps(row0.add(off + ch)), _mm256_loadu_ps(row0.add(off_r + ch)));
                    let m1 = _mm256_max_ps(_mm256_loadu_ps(r1.add(off + ch)), _mm256_loadu_ps(r1.add(off_r + ch)));
                    _mm256_storeu_ps(dst.add(ch), _mm256_max_ps(m0, m1));
                }
            }
        }
    }

    #[inline(never)] #[target_feature(enable = "avx2,fma")]
    unsafe fn sigmoid_store_row(src: *const f32, dst: *mut f32, n8: usize, vb2: __m256) {
        for x in (0..n8).step_by(8) { unsafe { _mm256_storeu_ps(dst.add(x), avx2_sigmoid_ps(_mm256_add_ps(_mm256_load_ps(src.add(x)), vb2))) }; }
    }

    /// Unified AVX2+FMA `DualConvTranspose` CT2: 4x4 dot products + vectorized `avx2_sigmoid_ps` store.
    #[inline(never)] #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn ct2_sigmoid_scatter(mid_buf: *const f32, w_rm: *const f32, b2: f32, c: usize, w4: usize, r: [*mut f32; 4]) {
        #[repr(C, align(32))] struct Ct2Chunk([[f32; 128]; 4]);
        let mut tmp = std::mem::MaybeUninit::<Ct2Chunk>::uninit();
        let (base, vb2) = (tmp.as_mut_ptr() as *mut f32, _mm256_set1_ps(b2));
        let (l, wp): ([*mut f32; 4], [*const f32; 4]) = (std::array::from_fn(|q| unsafe { base.add(q * 128) }), std::array::from_fn(|q| unsafe { w_rm.add(q * c) }));
        let dot_pair = |pa: *const f32, pb: *const f32| -> (__m128, __m128) {
            let (mut a, mut b) = ([_mm256_setzero_ps(); 4], [_mm256_setzero_ps(); 4]);
            for ch in (0..c).step_by(8) {
                unsafe {
                    let (xa, xb) = (_mm256_loadu_ps(pa.add(ch)), _mm256_loadu_ps(pb.add(ch)));
                    for q in 0..4 { let wq = _mm256_loadu_ps(wp[q].add(ch)); a[q] = _mm256_fmadd_ps(xa, wq, a[q]); b[q] = _mm256_fmadd_ps(xb, wq, b[q]); }
                }
            }
            let (va, vb) = unsafe { (hsum4_ps(a[0], a[1], a[2], a[3]), hsum4_ps(b[0], b[1], b[2], b[3])) };
            (_mm_movelh_ps(va, vb), _mm_movehl_ps(vb, va))
        };
        let mut ox = 0usize;
        while ox < w4 {
            let (n_ox, x0) = ((w4 - ox).min(32), 4 * ox);
            if c == 16 {
                // Pin all 8 weight vectors (4 outputs x 16 channels) in YMMs outside `for dx`.
                let w: [[__m256; 2]; 4] = std::array::from_fn(|q| unsafe { [_mm256_loadu_ps(wp[q]), _mm256_loadu_ps(wp[q].add(8))] });
                let dot1 = |p: *const f32| -> __m128 {
                    let (x0, x1) = unsafe { (_mm256_loadu_ps(p), _mm256_loadu_ps(p.add(8))) };
                    unsafe { hsum4_ps(_mm256_fmadd_ps(x1, w[0][1], _mm256_mul_ps(x0, w[0][0])), _mm256_fmadd_ps(x1, w[1][1], _mm256_mul_ps(x0, w[1][0])), _mm256_fmadd_ps(x1, w[2][1], _mm256_mul_ps(x0, w[2][0])), _mm256_fmadd_ps(x1, w[3][1], _mm256_mul_ps(x0, w[3][0]))) }
                };
                for dx in 0..n_ox {
                    let p = unsafe { mid_buf.add((ox + dx) * 64) };
                    let (va, vb, vc, vd) = (dot1(p), dot1(unsafe { p.add(16) }), dot1(unsafe { p.add(32) }), dot1(unsafe { p.add(48) }));
                    for (q, v) in [_mm_movelh_ps(va, vb), _mm_movehl_ps(vb, va), _mm_movelh_ps(vc, vd), _mm_movehl_ps(vd, vc)].into_iter().enumerate() {
                        unsafe { _mm_storeu_ps(l[q].add(4 * dx), v) };
                    }
                }
            } else {
                for dx in 0..n_ox {
                    let p = unsafe { mid_buf.add((ox + dx) * 4 * c) };
                    let ((t0, b0), (t1, b1)) = (dot_pair(p, unsafe { p.add(c) }), dot_pair(unsafe { p.add(2 * c) }, unsafe { p.add(3 * c) }));
                    for (q, v) in [t0, b0, t1, b1].into_iter().enumerate() { unsafe { _mm_storeu_ps(l[q].add(4 * dx), v) }; }
                }
            }
            let (n_px, n8) = (n_ox * 4, (n_ox * 4) & !7);
            for q in 0..4 { unsafe { sigmoid_store_row(l[q], r[q].add(x0), n8, vb2) }; }
            if n8 < n_px {
                for pair in [0, 2] {
                    unsafe {
                        let v = avx2_sigmoid_ps(_mm256_add_ps(_mm256_insertf128_ps(_mm256_castps128_ps256(_mm_load_ps(l[pair].add(n8))), _mm_load_ps(l[pair + 1].add(n8)), 1), vb2));
                        _mm_storeu_ps(r[pair].add(x0 + n8), _mm256_castps256_ps128(v));
                        _mm_storeu_ps(r[pair + 1].add(x0 + n8), _mm256_extractf128_ps(v, 1));
                    }
                }
            }
            ox += n_ox;
        }
    }

    #[inline(never)] #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn layernorm_rows(inp: &[f32], rows: usize, d: usize, gamma: &[f32], beta: &[f32], eps: f32, out: &mut [f32]) {
        let (inv_d, gp, bp) = (1.0f32 / d as f32, gamma.as_ptr(), beta.as_ptr());
        for r in 0..rows {
            let (src, dst, mut vsum) = (unsafe { inp.as_ptr().add(r * d) }, unsafe { out.as_mut_ptr().add(r * d) }, _mm256_setzero_ps());
            for i in (0..d).step_by(8) { vsum = _mm256_add_ps(vsum, unsafe { _mm256_loadu_ps(src.add(i)) }); }
            let (vmean, mut vvar) = (_mm256_set1_ps(unsafe { hsum256_ps(vsum) } * inv_d), _mm256_setzero_ps());
            for i in (0..d).step_by(8) { let diff = _mm256_sub_ps(unsafe { _mm256_loadu_ps(src.add(i)) }, vmean); vvar = _mm256_fmadd_ps(diff, diff, vvar); }
            let vinv = _mm256_set1_ps(1.0 / (unsafe { hsum256_ps(vvar) } * inv_d + eps).sqrt());
            for i in (0..d).step_by(8) {
                let norm = _mm256_mul_ps(_mm256_sub_ps(unsafe { _mm256_loadu_ps(src.add(i)) }, vmean), vinv);
                unsafe { _mm256_storeu_ps(dst.add(i), _mm256_fmadd_ps(norm, _mm256_loadu_ps(gp.add(i)), _mm256_loadu_ps(bp.add(i)))) };
            }
        }
    }

    /// Fast path for `d_pad == 16` (`PP-OCRv6_small_rec` `head_dim = 15`): 4-way blocked `Q*K^T` + 4-row `P*V`.
    #[inline(never)] #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn svtr_mha_head_d16(qh: *const f32, kh: *const f32, vh: *const f32, t_len: usize, head_dim: usize, scores: &mut [f32], out_b: *mut f32, c: usize, h: usize) {
        let compute_row_scores = |qp: *const f32, dst: &mut [f32]| {
            let (q0, q1, sp) = unsafe { (_mm256_loadu_ps(qp), _mm256_loadu_ps(qp.add(8)), dst.as_mut_ptr()) };
            let dot = |t: usize| unsafe { let kp = kh.add(t * 16); _mm256_fmadd_ps(q1, _mm256_loadu_ps(kp.add(8)), _mm256_mul_ps(q0, _mm256_loadu_ps(kp))) };
            let mut t2 = 0usize;
            while t2 + 4 <= t_len { unsafe { _mm_storeu_ps(sp.add(t2), hsum4_ps(dot(t2), dot(t2 + 1), dot(t2 + 2), dot(t2 + 3))) }; t2 += 4; }
            while t2 < t_len { dst[t2] = unsafe { hsum256_ps(dot(t2)) }; t2 += 1; }
            if t_len > 0 { unsafe { softmax_inplace_avx2(&mut dst[..t_len]) }; }
        };
        let (mut tmp, mut t1) = ([0.0f32; 16], 0usize);
        while t1 < t_len {
            let rows = (t_len - t1).min(4);
            for dr in 0..rows { compute_row_scores(unsafe { qh.add((t1 + dr) * 16) }, &mut scores[dr * t_len..(dr + 1) * t_len]); }
            let (mut al, mut ah, sp) = ([_mm256_setzero_ps(); 4], [_mm256_setzero_ps(); 4], scores.as_ptr());
            for t2 in 0..t_len {
                unsafe {
                    let (vl, vh_v) = (_mm256_loadu_ps(vh.add(t2 * 16)), _mm256_loadu_ps(vh.add(t2 * 16 + 8)));
                    for dr in 0..rows { let w = _mm256_broadcast_ss(&*sp.add(dr * t_len + t2)); al[dr] = _mm256_fmadd_ps(w, vl, al[dr]); ah[dr] = _mm256_fmadd_ps(w, vh_v, ah[dr]); }
                }
            }
            for dr in 0..rows { unsafe { _mm256_storeu_ps(tmp.as_mut_ptr(), al[dr]); _mm256_storeu_ps(tmp.as_mut_ptr().add(8), ah[dr]); std::ptr::copy_nonoverlapping(tmp.as_ptr(), out_b.add((t1 + dr) * c + h * head_dim), head_dim); } }
            t1 += rows;
        }
    }
}
