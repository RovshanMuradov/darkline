//! NHWC direct dense convolution, register-tiled AVX2+FMA depthwise convolution,
//! tile-pipelined fused FFN, pooling, nearest resize, fused dual-ConvTranspose,
//! LayerNorm, and SVTR multi-head attention (each paired with a portable scalar oracle).

use std::ops::Range;

#[cfg(target_arch = "x86_64")]
use crate::native::gemm::apply_act_avx2;
use crate::native::gemm::{
    apply_act_scalar, gemm_packed_multi_k, gemm_packed_tile, has_avx2_fma, Activation, Epilogue,
    PackedB, PanelWidth, MC,
};
use crate::native::math::softmax_inplace;
use crate::native::pool::{par_or_single_with, AlignedBuf, EnginePool, ThreadScratch};

// ---------- Depthwise weights ([KH, KW, C] NHWC) ----------

pub(crate) struct DwWeights {
    pub data: AlignedBuf,
    pub bias: Option<AlignedBuf>,
    pub kh: usize,
    pub kw: usize,
    pub c: usize,
}

impl DwWeights {
    /// Convert ONNX depthwise weights `[C, 1, KH, KW]` into contiguous `[KH, KW, C]`.
    pub fn from_oihw(w: &[f32], bias: Option<&[f32]>, c: usize, kh: usize, kw: usize) -> Self {
        let mut data = AlignedBuf::zeroed(kh * kw * c);
        let dst = data.as_mut_slice();
        for ch in 0..c {
            for ky in 0..kh {
                for kx in 0..kw {
                    dst[(ky * kw + kx) * c + ch] = w[(ch * kh + ky) * kw + kx];
                }
            }
        }
        DwWeights { data, bias: bias.map(AlignedBuf::from_slice), kh, kw, c }
    }
}

// ---------- Direct NHWC Dense Conv (zero im2col) ----------

/// Compute output columns `ox_range` of one dense NHWC conv row from explicit per-`ky` input
/// row pointers (`rows[ky]` points to global column `in_x_offset`, or `None` if vertically OOB).
/// Writes `ox_range.len()` pixels starting at `out_row` with stride `out_stride`.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn conv_dense_row_ptrs_xrange(
    rows: &[Option<*const f32>],
    in_w_global: usize,
    in_x_offset: usize,
    ic: usize,
    w: &PackedB,
    kw: usize,
    sw: usize,
    pad_left: usize,
    ox_range: Range<usize>,
    out_row: *mut f32,
    out_stride: usize,
    epi: Epilogue<'_>,
) {
    let (ox0, ox1) = (ox_range.start, ox_range.end);
    if ox0 >= ox1 {
        return;
    }
    let kh = rows.len();
    let ox_start = pad_left.div_ceil(sw).clamp(ox0, ox1);
    let ox_end = if in_w_global + pad_left >= kw {
        ((in_w_global + pad_left - kw) / sw + 1).clamp(ox0, ox1)
    } else {
        ox0
    };
    let has_interior = ox_start < ox_end;

    // 1. Interior pixels: call `gemm_packed_multi_k` across valid `ky` rows directly on NHWC.
    if has_interior {
        let mut slices = [(std::ptr::null::<f32>(), 0usize, 0usize); 4];
        let mut ns = 0usize;
        let ix0_local = (ox_start * sw - pad_left) - in_x_offset;
        for (ky, &row_opt) in rows.iter().enumerate() {
            if let Some(row_ptr) = row_opt {
                slices[ns] = (unsafe { row_ptr.add(ix0_local * ic) }, ky * kw * ic, kw * ic);
                ns += 1;
            }
        }
        unsafe {
            gemm_packed_multi_k(
                &slices[..ns],
                sw * ic,
                w,
                out_row.add((ox_start - ox0) * out_stride),
                out_stride,
                ox_end - ox_start,
                epi,
            );
        }
    }

    // 2. Border pixels: pack single-pixel zero-padded patch on stack and call `gemm_packed_tile`.
    let border_ranges = if has_interior { [(ox0, ox_start), (ox_end, ox1)] } else { [(ox0, ox1), (0, 0)] };
    if border_ranges[0].0 < border_ranges[0].1 || border_ranges[1].0 < border_ranges[1].1 {
        let k_total = kh * kw * ic;
        let mut patch_stack = [std::mem::MaybeUninit::<f32>::uninit(); 1024];
        let mut patch_heap = Vec::new();
        let patch_ptr = if k_total <= patch_stack.len() {
            patch_stack.as_mut_ptr() as *mut f32
        } else {
            patch_heap.resize(k_total, 0.0);
            patch_heap.as_mut_ptr()
        };

        for (bx0, bx1) in border_ranges {
            for ox in bx0..bx1 {
                unsafe { std::ptr::write_bytes(patch_ptr, 0, k_total) };
                let ix_base = ox as isize * sw as isize - pad_left as isize;
                for (ky, &row_opt) in rows.iter().enumerate() {
                    let Some(row_ptr) = row_opt else { continue };
                    for kx in 0..kw {
                        let ix = ix_base + kx as isize;
                        if ix >= 0 && (ix as usize) < in_w_global {
                            unsafe {
                                std::ptr::copy_nonoverlapping(
                                    row_ptr.add((ix as usize - in_x_offset) * ic),
                                    patch_ptr.add((ky * kw + kx) * ic),
                                    ic,
                                );
                            }
                        }
                    }
                }
                unsafe {
                    gemm_packed_tile(patch_ptr, k_total, w, out_row.add((ox - ox0) * out_stride), out_stride, 1, epi);
                }
            }
        }
    }
}

/// Compute one full output row `oy` of a dense NHWC convolution directly on unpacked NHWC input.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn conv_dense_row(
    inp: *const f32,
    in_h_global: usize,
    in_y_offset: usize,
    in_w: usize,
    ic: usize,
    w: &PackedB,
    kh: usize,
    kw: usize,
    sh: usize,
    sw: usize,
    pad_top: usize,
    pad_left: usize,
    oy: usize,
    out_w: usize,
    out_row: *mut f32,
    out_stride: usize,
    epi: Epilogue<'_>,
) {
    let mut rows = [None; 4];
    let iy_base = oy as isize * sh as isize - pad_top as isize;
    for (ky, slot) in rows.iter_mut().enumerate().take(kh) {
        let iy = iy_base + ky as isize;
        if iy >= 0 && (iy as usize) < in_h_global {
            *slot = Some(unsafe { inp.add((iy as usize - in_y_offset) * in_w * ic) });
        }
    }
    unsafe {
        conv_dense_row_ptrs_xrange(&rows[..kh], in_w, 0, ic, w, kw, sw, pad_left, 0..out_w, out_row, out_stride, epi);
    }
}

/// Scalar oracle for dense NHWC conv (full image, `in_y_offset = 0`).
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn conv_dense_nhwc_scalar(
    inp: &[f32],
    in_h: usize,
    in_w: usize,
    ic: usize,
    w_oihw: &[f32],
    bias: Option<&[f32]>,
    oc: usize,
    kh: usize,
    kw: usize,
    sh: usize,
    sw: usize,
    pad_top: usize,
    pad_left: usize,
    out_h: usize,
    out_w: usize,
    out: &mut [f32],
    out_stride: usize,
    act: Activation,
) {
    for oy in 0..out_h {
        let iy_base = oy as isize * sh as isize - pad_top as isize;
        for ox in 0..out_w {
            let ix_base = ox as isize * sw as isize - pad_left as isize;
            let o_base = (oy * out_w + ox) * out_stride;
            for o in 0..oc {
                let mut acc = bias.map_or(0.0, |b| b[o]);
                for ky in 0..kh {
                    let iy = iy_base + ky as isize;
                    if iy < 0 || (iy as usize) >= in_h { continue; }
                    for kx in 0..kw {
                        let ix = ix_base + kx as isize;
                        if ix < 0 || (ix as usize) >= in_w { continue; }
                        let in_off = (iy as usize * in_w + ix as usize) * ic;
                        for c in 0..ic {
                            acc += inp[in_off + c] * w_oihw[((o * ic + c) * kh + ky) * kw + kx];
                        }
                    }
                }
                out[o_base + o] = apply_act_scalar(acc, act);
            }
        }
    }
}

// ---------- Single-Pass AVX2+FMA NHWC Depthwise Conv ----------

#[inline]
#[allow(clippy::too_many_arguments)]
unsafe fn resolve_dw_row_ptrs(
    inp: *const f32,
    in_h: usize,
    in_w: usize,
    c: usize,
    kh: usize,
    sh: usize,
    pad_top: usize,
    oy: usize,
) -> [Option<*const f32>; 7] {
    let mut rows = [None; 7];
    let iy_base = oy as isize * sh as isize - pad_top as isize;
    for (ky, slot) in rows.iter_mut().enumerate().take(kh) {
        let iy = iy_base + ky as isize;
        if iy >= 0 && (iy as usize) < in_h {
            *slot = Some(unsafe { inp.add(iy as usize * in_w * c) });
        }
    }
    rows
}

/// Unified portable scalar oracle for one depthwise row sub-range `x0..x1` from explicit row pointers.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn dw_conv_row_ptrs_xrange_scalar(
    row_ptrs: &[Option<*const f32>],
    in_w: usize,
    w: &DwWeights,
    sw: usize,
    pad_left: usize,
    x0: usize,
    x1: usize,
    out_buf: *mut f32,
    act: Activation,
    gap_acc: Option<*mut f32>,
) {
    let (c, kw) = (w.c, w.kw);
    let w_ptr = w.data.as_ptr();
    let b_ptr = w.bias.as_ref().map(|b| b.as_ptr());

    for ox in x0..x1 {
        let ix_base = ox as isize * sw as isize - pad_left as isize;
        let dst = unsafe { out_buf.add((ox - x0) * c) };
        if let Some(bp) = b_ptr {
            unsafe { std::ptr::copy_nonoverlapping(bp, dst, c) };
        } else {
            unsafe { std::ptr::write_bytes(dst, 0, c) };
        }
        for (ky, &rp_opt) in row_ptrs.iter().enumerate() {
            let Some(in_y) = rp_opt else { continue };
            for kx in 0..kw {
                let ix = ix_base + kx as isize;
                if ix < 0 || (ix as usize) >= in_w {
                    continue;
                }
                let src = unsafe { in_y.add(ix as usize * c) };
                let wp = unsafe { w_ptr.add((ky * kw + kx) * c) };
                for ch in 0..c {
                    unsafe { *dst.add(ch) += *src.add(ch) * *wp.add(ch) };
                }
            }
        }
        if act != Activation::None {
            for ch in 0..c {
                unsafe { *dst.add(ch) = apply_act_scalar(*dst.add(ch), act) };
            }
        }
        if let Some(gp) = gap_acc {
            for ch in 0..c {
                unsafe { *gp.add(ch) += *dst.add(ch) };
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn dw_conv_row_xrange_scalar(
    inp: *const f32,
    in_h: usize,
    in_w: usize,
    w: &DwWeights,
    sh: usize,
    sw: usize,
    pad_top: usize,
    pad_left: usize,
    oy: usize,
    x0: usize,
    x1: usize,
    out_buf: *mut f32,
    act: Activation,
    gap_acc: Option<*mut f32>,
) {
    let rows = unsafe { resolve_dw_row_ptrs(inp, in_h, in_w, w.c, w.kh, sh, pad_top, oy) };
    unsafe { dw_conv_row_ptrs_xrange_scalar(&rows[..w.kh], in_w, w, sw, pad_left, x0, x1, out_buf, act, gap_acc) };
}

fn reset_scratch_gaps(scratch: &mut [ThreadScratch], nt: usize, c: usize) {
    for s in scratch.iter_mut().take(nt) {
        s.gap.clear();
        s.gap.resize(c, 0.0);
    }
}

fn reduce_gap(gap: &mut [f32], scratch: &[ThreadScratch], nt: usize, pixels: usize) {
    gap.fill(0.0);
    for s in scratch.iter().take(nt) {
        for (d, &v) in gap.iter_mut().zip(&s.gap) {
            *d += v;
        }
    }
    let inv = 1.0 / pixels as f32;
    for d in gap {
        *d *= inv;
    }
}

#[derive(Clone, Copy)]
pub(crate) struct DwInput<'a> {
    pub inp: &'a [f32],
    pub in_h: usize,
    pub in_w: usize,
    pub dw: &'a DwWeights,
    pub sh: usize,
    pub sw: usize,
    pub out_w: usize,
}

impl DwInput<'_> {
    #[inline]
    unsafe fn row(&self, pad: (usize, usize), oy: usize, out: *mut f32, act: Activation, gap: Option<*mut f32>, use_avx2: bool) {
        let Self { inp, in_h, in_w, dw, sh, sw, out_w } = *self;
        #[cfg(target_arch = "x86_64")]
        if use_avx2 {
            unsafe { dw_conv_row_avx2(inp.as_ptr(), in_h, in_w, dw, sh, sw, pad.0, pad.1, oy, out_w, out, act, gap) };
            return;
        }
        let _ = use_avx2;
        unsafe { dw_conv_row_xrange_scalar(inp.as_ptr(), in_h, in_w, dw, sh, sw, pad.0, pad.1, oy, 0, out_w, out, act, gap) };
    }
}

/// Run NHWC depthwise convolution `[in_h, in_w, C]` -> `[out_h, out_w, C]`,
/// optionally accumulating channel means (`gap_out`) in the same pass.
/// Runs parallel across `pool` when `Some`, or single-threaded without touching `scratch` when `None`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn dw_conv_nhwc(
    pool: Option<&EnginePool>,
    inp: &[f32],
    in_h: usize,
    in_w: usize,
    w: &DwWeights,
    sh: usize,
    sw: usize,
    pad_top: usize,
    pad_left: usize,
    out_h: usize,
    out_w: usize,
    out: &mut [f32],
    act: Activation,
    mut gap_out: Option<&mut [f32]>,
    scratch: &mut [ThreadScratch],
) {
    let c = w.c;
    let use_avx2 = has_avx2_fma();
    let input = DwInput { inp, in_h, in_w, dw: w, sh, sw, out_w };
    let Some(pool) = pool else {
        if let Some(g) = gap_out.as_deref_mut() {
            g.fill(0.0);
        }
        let gap_ptr = gap_out.as_deref_mut().map(|g| g.as_mut_ptr());
        for oy in 0..out_h {
            unsafe { input.row((pad_top, pad_left), oy, out.as_mut_ptr().add(oy * out_w * c), act, gap_ptr, use_avx2) };
        }
        if let Some(gap) = gap_out {
            let inv = 1.0 / (out_h * out_w) as f32;
            for d in gap {
                *d *= inv;
            }
        }
        return;
    };

    let nt = pool.num_threads();
    let compute_gap = gap_out.is_some();
    if compute_gap {
        reset_scratch_gaps(scratch, nt, c);
    }
    let out_addr = out.as_mut_ptr() as usize;
    let rows_per_task = (out_h / (nt * 4)).clamp(1, 16);
    pool.par_for_with(scratch, out_h.div_ceil(rows_per_task), |sc, task| {
        let y0 = task * rows_per_task;
        let y1 = (y0 + rows_per_task).min(out_h);
        let gap_ptr = compute_gap.then_some(sc.gap.as_mut_ptr());
        for oy in y0..y1 {
            unsafe { input.row((pad_top, pad_left), oy, (out_addr as *mut f32).add(oy * out_w * c), act, gap_ptr, use_avx2) };
        }
    });
    if let Some(gap) = gap_out {
        reduce_gap(gap, scratch, nt, out_h * out_w);
    }
}

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn dw_conv_nhwc_scalar(
    inp: &[f32], in_h: usize, in_w: usize, w: &DwWeights, sh: usize, sw: usize,
    pad_top: usize, pad_left: usize, out_h: usize, out_w: usize, out: &mut [f32],
    act: Activation, mut gap_out: Option<&mut [f32]>,
) {
    if let Some(g) = gap_out.as_deref_mut() { g.fill(0.0); }
    let gap_ptr = gap_out.as_deref_mut().map(|g| g.as_mut_ptr());
    for oy in 0..out_h {
        unsafe { dw_conv_row_xrange_scalar(inp.as_ptr(), in_h, in_w, w, sh, sw, pad_top, pad_left, oy, 0, out_w, out.as_mut_ptr().add(oy * out_w * w.c), act, gap_ptr) };
    }
    if let Some(gap) = gap_out {
        let inv = 1.0 / (out_h * out_w) as f32;
        for d in gap { *d *= inv; }
    }
}

#[cfg(target_arch = "x86_64")]
#[repr(C, align(32))]
struct DwStripAcc([f32; 64 * 8]);

/// Dispatch `3x3` pad-1 depthwise conv for sub-range `x0..x1` of row `oy` into `out_buf`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn dw3x3_row_range(
    inp: *const f32,
    in_h: usize,
    in_w: usize,
    w: &DwWeights,
    sh: usize,
    sw: usize,
    oy: usize,
    x0: usize,
    x1: usize,
    out_buf: *mut f32,
    act: Activation,
    gap_acc: Option<*mut f32>,
) {
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() && (sw == 1 || sw == 2) && w.c.is_multiple_of(8) && w.c > 0 {
        unsafe { dw3x3_row_range_avx2(inp, in_h, in_w, w, sh, sw, oy, x0, x1, out_buf, act, gap_acc) };
        return;
    }
    unsafe { dw_conv_row_xrange_scalar(inp, in_h, in_w, w, sh, sw, 1, 1, oy, x0, x1, out_buf, act, gap_acc) };
}

/// Tight zero-spill interior `3x3` stride-1 depthwise kernel (`Activation::None`, no GAP):
/// Pins all 9 weights (`w00..w22`) + `bvec` + 4 accumulators + 1 sliding input in 15 YMMs.
#[cfg(target_arch = "x86_64")]
#[inline(never)]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn dw3x3_interior_s1_plain_avx2(
    r0_base: *const f32,
    r1_base: *const f32,
    r2_base: *const f32,
    w_ptr: *const f32,
    b_ptr: Option<*const f32>,
    c: usize,
    x0: usize,
    tx0: usize,
    tx1: usize,
    out_buf: *mut f32,
) {
    use std::arch::x86_64::*;
    let n_quads = (tx1 - tx0) >> 2;
    let in_off0 = (tx0 - 1) * c;
    let out_off0 = (tx0 - x0) * c;
    let (c2, c3, c4, c5) = (2 * c, 3 * c, 4 * c, 5 * c);
    let mut ch = 0usize;
    while ch < c {
        let bvec = b_ptr.map_or_else(|| _mm256_setzero_ps(), |bp| unsafe { _mm256_loadu_ps(bp.add(ch)) });
        let (wr0, wr1, wr2) = unsafe { (w_ptr.add(ch), w_ptr.add(c3 + ch), w_ptr.add(6 * c + ch)) };
        let (w00, w01, w02) = unsafe { (_mm256_loadu_ps(wr0), _mm256_loadu_ps(wr0.add(c)), _mm256_loadu_ps(wr0.add(c2))) };
        let (w10, w11, w12) = unsafe { (_mm256_loadu_ps(wr1), _mm256_loadu_ps(wr1.add(c)), _mm256_loadu_ps(wr1.add(c2))) };
        let (w20, w21, w22) = unsafe { (_mm256_loadu_ps(wr2), _mm256_loadu_ps(wr2.add(c)), _mm256_loadu_ps(wr2.add(c2))) };

        let (mut p0, mut p1, mut p2) = unsafe {
            (r0_base.add(in_off0 + ch), r1_base.add(in_off0 + ch), r2_base.add(in_off0 + ch))
        };
        let mut dst = unsafe { out_buf.add(out_off0 + ch) };
        let mut rem = n_quads;

        macro_rules! row_accum {
            ($p:expr, $wa:expr, $wb:expr, $wc:expr, $a0:expr, $a1:expr, $a2:expr, $a3:expr) => {{
                let p = $p;
                let v = unsafe { _mm256_loadu_ps(p) };
                $a0 = _mm256_fmadd_ps(v, $wa, $a0);
                let v = unsafe { _mm256_loadu_ps(p.add(c)) };
                $a0 = _mm256_fmadd_ps(v, $wb, $a0); $a1 = _mm256_fmadd_ps(v, $wa, $a1);
                let v = unsafe { _mm256_loadu_ps(p.add(c2)) };
                $a0 = _mm256_fmadd_ps(v, $wc, $a0); $a1 = _mm256_fmadd_ps(v, $wb, $a1); $a2 = _mm256_fmadd_ps(v, $wa, $a2);
                let v = unsafe { _mm256_loadu_ps(p.add(c3)) };
                $a1 = _mm256_fmadd_ps(v, $wc, $a1); $a2 = _mm256_fmadd_ps(v, $wb, $a2); $a3 = _mm256_fmadd_ps(v, $wa, $a3);
                let v = unsafe { _mm256_loadu_ps(p.add(c4)) };
                $a2 = _mm256_fmadd_ps(v, $wc, $a2); $a3 = _mm256_fmadd_ps(v, $wb, $a3);
                let v = unsafe { _mm256_loadu_ps(p.add(c5)) };
                $a3 = _mm256_fmadd_ps(v, $wc, $a3);
            }};
        }

        while rem > 0 {
            let (mut a0, mut a1, mut a2, mut a3) = (bvec, bvec, bvec, bvec);
            row_accum!(p0, w00, w01, w02, a0, a1, a2, a3);
            row_accum!(p1, w10, w11, w12, a0, a1, a2, a3);
            row_accum!(p2, w20, w21, w22, a0, a1, a2, a3);
            unsafe {
                _mm256_storeu_ps(dst, a0);
                _mm256_storeu_ps(dst.add(c), a1);
                _mm256_storeu_ps(dst.add(c2), a2);
                _mm256_storeu_ps(dst.add(c3), a3);
                p0 = p0.add(c4); p1 = p1.add(c4); p2 = p2.add(c4); dst = dst.add(c4);
            }
            rem -= 1;
        }
        ch += 8;
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn dw3x3_accum_row<const SW: usize>(
    ptr: *const f32,
    wb_ptr: *const f32,
    c: usize,
    a: &mut [std::arch::x86_64::__m256; 4],
) {
    use std::arch::x86_64::*;
    let (wa, wb, wc) = unsafe { (_mm256_loadu_ps(wb_ptr), _mm256_loadu_ps(wb_ptr.add(c)), _mm256_loadu_ps(wb_ptr.add(2 * c))) };
    if SW == 1 {
        let v = unsafe { _mm256_loadu_ps(ptr) };
        a[0] = _mm256_fmadd_ps(v, wa, a[0]);
        let v = unsafe { _mm256_loadu_ps(ptr.add(c)) };
        a[0] = _mm256_fmadd_ps(v, wb, a[0]); a[1] = _mm256_fmadd_ps(v, wa, a[1]);
        let v = unsafe { _mm256_loadu_ps(ptr.add(2 * c)) };
        a[0] = _mm256_fmadd_ps(v, wc, a[0]); a[1] = _mm256_fmadd_ps(v, wb, a[1]); a[2] = _mm256_fmadd_ps(v, wa, a[2]);
        let v = unsafe { _mm256_loadu_ps(ptr.add(3 * c)) };
        a[1] = _mm256_fmadd_ps(v, wc, a[1]); a[2] = _mm256_fmadd_ps(v, wb, a[2]); a[3] = _mm256_fmadd_ps(v, wa, a[3]);
        let v = unsafe { _mm256_loadu_ps(ptr.add(4 * c)) };
        a[2] = _mm256_fmadd_ps(v, wc, a[2]); a[3] = _mm256_fmadd_ps(v, wb, a[3]);
        let v = unsafe { _mm256_loadu_ps(ptr.add(5 * c)) };
        a[3] = _mm256_fmadd_ps(v, wc, a[3]);
    } else {
        for p in 0..4 {
            let x = unsafe { _mm256_loadu_ps(ptr.add(2 * p * c)) };
            let y = unsafe { _mm256_loadu_ps(ptr.add((2 * p + 1) * c)) };
            if p > 0 {
                a[p - 1] = _mm256_fmadd_ps(x, wc, a[p - 1]);
            }
            a[p] = _mm256_fmadd_ps(x, wa, a[p]);
            a[p] = _mm256_fmadd_ps(y, wb, a[p]);
        }
        let last = unsafe { _mm256_loadu_ps(ptr.add(8 * c)) };
        a[3] = _mm256_fmadd_ps(last, wc, a[3]);
    }
}

#[cfg(target_arch = "x86_64")]
#[inline(never)]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn dw3x3_interior_tile_avx2<const SW: usize, const ALL3: bool, const HAS_ACT: bool>(
    rows: [Option<*const f32>; 3],
    w_ptr: *const f32,
    b_ptr: Option<*const f32>,
    c: usize,
    x0: usize,
    tx0: usize,
    tx1: usize,
    out_buf: *mut f32,
    act: Activation,
    gap_acc: Option<*mut f32>,
) {
    use std::arch::x86_64::*;
    let mut ch = 0usize;
    while ch < c {
        let bvec = b_ptr.map_or_else(|| _mm256_setzero_ps(), |bp| unsafe { _mm256_loadu_ps(bp.add(ch)) });
        let mut gsum = _mm256_setzero_ps();
        let (wr0, wr1, wr2) = unsafe { (w_ptr.add(ch), w_ptr.add(3 * c + ch), w_ptr.add(6 * c + ch)) };
        let mut ox = tx0;
        while ox < tx1 {
            let ix_off = (ox * SW - 1) * c + ch;
            let mut a = [bvec; 4];
            for (row_opt, wr) in [(rows[0], wr0), (rows[1], wr1), (rows[2], wr2)] {
                if ALL3 {
                    unsafe { dw3x3_accum_row::<SW>(row_opt.unwrap_unchecked().add(ix_off), wr, c, &mut a) };
                } else if let Some(r) = row_opt {
                    unsafe { dw3x3_accum_row::<SW>(r.add(ix_off), wr, c, &mut a) };
                }
            }
            if HAS_ACT {
                for v in &mut a {
                    *v = unsafe { apply_act_avx2(*v, act) };
                }
            }
            let d0 = unsafe { out_buf.add((ox - x0) * c + ch) };
            for (p, &v) in a.iter().enumerate() {
                unsafe { _mm256_storeu_ps(d0.add(p * c), v) };
            }
            if gap_acc.is_some() {
                gsum = _mm256_add_ps(gsum, _mm256_add_ps(_mm256_add_ps(a[0], a[1]), _mm256_add_ps(a[2], a[3])));
            }
            ox += 4;
        }
        if let Some(gp) = gap_acc {
            unsafe { _mm256_storeu_ps(gp.add(ch), _mm256_add_ps(_mm256_loadu_ps(gp.add(ch)), gsum)) };
        }
        ch += 8;
    }
}

/// Zero-stack direct 3-row AVX2+FMA `3x3` pad-1 depthwise kernel (`sw in {1, 2}`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn dw3x3_row_range_avx2(
    inp: *const f32,
    in_h: usize,
    in_w: usize,
    w: &DwWeights,
    sh: usize,
    sw: usize,
    oy: usize,
    x0: usize,
    x1: usize,
    out_buf: *mut f32,
    act: Activation,
    gap_acc: Option<*mut f32>,
) {
    if x0 >= x1 {
        return;
    }
    let c = w.c;
    let w_ptr = w.data.as_ptr();
    let b_ptr = w.bias.as_ref().map(|b| b.as_ptr());
    let rows_all = unsafe { resolve_dw_row_ptrs(inp, in_h, in_w, c, 3, sh, 1, oy) };
    let rows = [rows_all[0], rows_all[1], rows_all[2]];

    let g_int1 = if in_w >= 2 { (in_w - 2) / sw + 1 } else { 0 };
    let int0 = 1usize.clamp(x0, x1);
    let int1 = g_int1.clamp(int0, x1);
    let quad_end = int0 + ((int1 - int0) & !3);

    if x0 < int0 {
        unsafe { dw_conv_row_ptrs_xrange_scalar(&rows, in_w, w, sw, 1, x0, int0, out_buf, act, gap_acc) };
    }
    if int0 < quad_end {
        let all3 = rows[0].is_some() && rows[1].is_some() && rows[2].is_some();
        let has_act = act != Activation::None;
        let plain = !has_act && gap_acc.is_none();
        let tx_step = (2048 / c.max(1)).clamp(4, 32) & !3;
        let mut tx0 = int0;
        while tx0 < quad_end {
            let tx1 = (tx0 + tx_step).min(quad_end);
            unsafe {
                match (sw, all3, plain, has_act) {
                    (1, true, true, false) => dw3x3_interior_s1_plain_avx2(
                        rows[0].unwrap_unchecked(), rows[1].unwrap_unchecked(), rows[2].unwrap_unchecked(),
                        w_ptr, b_ptr, c, x0, tx0, tx1, out_buf,
                    ),
                    (1, true, _, false) => dw3x3_interior_tile_avx2::<1, true, false>(rows, w_ptr, b_ptr, c, x0, tx0, tx1, out_buf, act, gap_acc),
                    (1, false, _, false) => dw3x3_interior_tile_avx2::<1, false, false>(rows, w_ptr, b_ptr, c, x0, tx0, tx1, out_buf, act, gap_acc),
                    (1, _, _, true) => dw3x3_interior_tile_avx2::<1, false, true>(rows, w_ptr, b_ptr, c, x0, tx0, tx1, out_buf, act, gap_acc),
                    (_, true, _, false) => dw3x3_interior_tile_avx2::<2, true, false>(rows, w_ptr, b_ptr, c, x0, tx0, tx1, out_buf, act, gap_acc),
                    (_, false, _, false) => dw3x3_interior_tile_avx2::<2, false, false>(rows, w_ptr, b_ptr, c, x0, tx0, tx1, out_buf, act, gap_acc),
                    (_, _, _, true) => dw3x3_interior_tile_avx2::<2, false, true>(rows, w_ptr, b_ptr, c, x0, tx0, tx1, out_buf, act, gap_acc),
                }
            }
            tx0 = tx1;
        }
    }
    if quad_end < x1 {
        unsafe { dw_conv_row_ptrs_xrange_scalar(&rows, in_w, w, sw, 1, quad_end, x1, out_buf.add((quad_end - x0) * c), act, gap_acc) };
    }
}

/// Const-generic sliding-register AVX2+FMA pass for one `ky` row of `dw_conv_row_ptrs_avx2` (`KW in {3,5,7}`).
/// Keeps `KW <= 7` weights + 4 rotating inputs + 4 accumulators = `<= 15` YMMs (zero stack spills).
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn dw_ptrs_ky_pass<const KW: usize, const IS_FIRST: bool, const IS_LAST: bool, const PLAIN: bool>(
    in_row: *const f32,
    w_ky: *const f32,
    bvec: std::arch::x86_64::__m256,
    c: usize,
    tile_w: usize,
    acc_base: *mut f32,
    out_row: *mut f32,
    tx0: usize,
    ch: usize,
    act: Activation,
    has_gap: bool,
    gsum: &mut std::arch::x86_64::__m256,
) {
    use std::arch::x86_64::*;
    let w: [__m256; KW] = std::array::from_fn(|k| unsafe { _mm256_loadu_ps(w_ky.add(k * c)) });
    let mut dx = 0usize;
    while dx < tile_w {
        let (mut a0, mut a1, mut a2, mut a3) = if IS_FIRST {
            (bvec, bvec, bvec, bvec)
        } else {
            let ap = unsafe { acc_base.add(dx * 8) };
            unsafe { (_mm256_load_ps(ap), _mm256_load_ps(ap.add(8)), _mm256_load_ps(ap.add(16)), _mm256_load_ps(ap.add(24))) }
        };
        let p = unsafe { in_row.add(dx * c) };
        let mut x: [__m256; 4] = std::array::from_fn(|i| unsafe { _mm256_loadu_ps(p.add(i * c)) });
        for (kx, &wk) in w.iter().enumerate() {
            if kx > 0 {
                x[(kx - 1) & 3] = unsafe { _mm256_loadu_ps(p.add((kx + 3) * c)) };
            }
            a0 = _mm256_fmadd_ps(x[kx & 3], wk, a0);
            a1 = _mm256_fmadd_ps(x[(kx + 1) & 3], wk, a1);
            a2 = _mm256_fmadd_ps(x[(kx + 2) & 3], wk, a2);
            a3 = _mm256_fmadd_ps(x[(kx + 3) & 3], wk, a3);
        }
        if IS_LAST {
            if !PLAIN && act != Activation::None {
                a0 = unsafe { apply_act_avx2(a0, act) };
                a1 = unsafe { apply_act_avx2(a1, act) };
                a2 = unsafe { apply_act_avx2(a2, act) };
                a3 = unsafe { apply_act_avx2(a3, act) };
            }
            let d0 = unsafe { out_row.add((tx0 + dx) * c + ch) };
            unsafe {
                _mm256_storeu_ps(d0, a0);
                _mm256_storeu_ps(d0.add(c), a1);
                _mm256_storeu_ps(d0.add(2 * c), a2);
                _mm256_storeu_ps(d0.add(3 * c), a3);
            }
            if !PLAIN && has_gap {
                *gsum = _mm256_add_ps(*gsum, _mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3)));
            }
        } else {
            let ap = unsafe { acc_base.add(dx * 8) };
            unsafe {
                _mm256_store_ps(ap, a0);
                _mm256_store_ps(ap.add(8), a1);
                _mm256_store_ps(ap.add(16), a2);
                _mm256_store_ps(ap.add(24), a3);
            }
        }
        dx += 4;
    }
}

#[cfg(target_arch = "x86_64")]
#[inline(never)]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn dw_ptrs_tile_kw<const KW: usize, const PLAIN: bool>(
    row_ptrs: &[Option<*const f32>],
    ky_first: usize,
    ky_last: usize,
    w_ptr: *const f32,
    b_ptr: Option<*const f32>,
    c: usize,
    tx0: usize,
    tile_w: usize,
    ix_tile: usize,
    acc_base: *mut f32,
    out_row: *mut f32,
    act: Activation,
    gap_acc: Option<*mut f32>,
) {
    use std::arch::x86_64::*;
    let has_gap = !PLAIN && gap_acc.is_some();
    let mut ch = 0usize;
    while ch < c {
        let bvec = b_ptr.map_or_else(|| _mm256_setzero_ps(), |bp| unsafe { _mm256_loadu_ps(bp.add(ch)) });
        let mut gsum = _mm256_setzero_ps();
        for (ky, &rp_opt) in row_ptrs.iter().enumerate().take(ky_last + 1).skip(ky_first) {
            let Some(rp) = rp_opt else { continue };
            let in_row = unsafe { rp.add(ix_tile * c + ch) };
            let w_ky = unsafe { w_ptr.add(ky * KW * c + ch) };
            unsafe {
                match (ky == ky_first, ky == ky_last) {
                    (true, true) => dw_ptrs_ky_pass::<KW, true, true, PLAIN>(in_row, w_ky, bvec, c, tile_w, acc_base, out_row, tx0, ch, act, has_gap, &mut gsum),
                    (true, false) => dw_ptrs_ky_pass::<KW, true, false, true>(in_row, w_ky, bvec, c, tile_w, acc_base, out_row, tx0, ch, act, false, &mut gsum),
                    (false, true) => dw_ptrs_ky_pass::<KW, false, true, PLAIN>(in_row, w_ky, bvec, c, tile_w, acc_base, out_row, tx0, ch, act, has_gap, &mut gsum),
                    (false, false) => dw_ptrs_ky_pass::<KW, false, false, true>(in_row, w_ky, bvec, c, tile_w, acc_base, out_row, tx0, ch, act, false, &mut gsum),
                }
            }
        }
        if !PLAIN && let Some(gp) = gap_acc {
            unsafe { _mm256_storeu_ps(gp.add(ch), _mm256_add_ps(_mm256_loadu_ps(gp.add(ch)), gsum)) };
        }
        ch += 8;
    }
}

/// Zero-4K-aliasing `ky`-outer sliding-register AVX2+FMA depthwise row kernel for `sw == 1`
/// and `kw in {3, 5, 7}` reading from explicit row pointers `row_ptrs[0..kh]`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn dw_conv_row_ptrs_avx2(
    row_ptrs: &[Option<*const f32>],
    in_w: usize,
    w: &DwWeights,
    pad_left: usize,
    out_w: usize,
    out_row: *mut f32,
    act: Activation,
    gap_acc: Option<*mut f32>,
) {
    let (c, kh, kw) = (w.c, w.kh, w.kw);
    let ox_start = pad_left.min(out_w);
    let ox_end = if in_w + pad_left >= kw { (in_w + pad_left - kw + 1).min(out_w) } else { 0 };
    let ky_first = row_ptrs.iter().take(kh).position(Option::is_some).unwrap_or(kh);
    let ky_last = row_ptrs.iter().take(kh).rposition(Option::is_some).unwrap_or(0);

    if ox_start + 4 <= ox_end && c.is_multiple_of(8) && c > 0 && ky_first < kh && matches!(kw, 5 | 7) {
        let mut strip = std::mem::MaybeUninit::<DwStripAcc>::uninit();
        let acc_base = strip.as_mut_ptr() as *mut f32;
        let ox_quad_end = ox_start + ((ox_end - ox_start) & !3);
        let w_ptr = w.data.as_ptr();
        let b_ptr = w.bias.as_ref().map(|b| b.as_ptr());
        let plain = act == Activation::None && gap_acc.is_none();

        let mut tx0 = ox_start;
        while tx0 < ox_quad_end {
            let tx1 = (tx0 + 64).min(ox_quad_end);
            let (tile_w, ix_tile) = (tx1 - tx0, tx0 - pad_left);
            unsafe {
                match (kw, plain) {
                    (7, true) => dw_ptrs_tile_kw::<7, true>(row_ptrs, ky_first, ky_last, w_ptr, b_ptr, c, tx0, tile_w, ix_tile, acc_base, out_row, act, gap_acc),
                    (7, false) => dw_ptrs_tile_kw::<7, false>(row_ptrs, ky_first, ky_last, w_ptr, b_ptr, c, tx0, tile_w, ix_tile, acc_base, out_row, act, gap_acc),
                    (_, true) => dw_ptrs_tile_kw::<5, true>(row_ptrs, ky_first, ky_last, w_ptr, b_ptr, c, tx0, tile_w, ix_tile, acc_base, out_row, act, gap_acc),
                    (_, false) => dw_ptrs_tile_kw::<5, false>(row_ptrs, ky_first, ky_last, w_ptr, b_ptr, c, tx0, tile_w, ix_tile, acc_base, out_row, act, gap_acc),
                }
            }
            tx0 = tx1;
        }
        if ox_start > 0 {
            unsafe { dw_conv_row_ptrs_xrange_scalar(row_ptrs, in_w, w, 1, pad_left, 0, ox_start, out_row, act, gap_acc) };
        }
        if ox_quad_end < out_w {
            unsafe { dw_conv_row_ptrs_xrange_scalar(row_ptrs, in_w, w, 1, pad_left, ox_quad_end, out_w, out_row.add(ox_quad_end * c), act, gap_acc) };
        }
        return;
    }
    unsafe { dw_conv_row_ptrs_xrange_scalar(row_ptrs, in_w, w, 1, pad_left, 0, out_w, out_row, act, gap_acc) };
}

#[allow(clippy::too_many_arguments)]
unsafe fn dw_conv_row_ptrs(
    row_ptrs: &[Option<*const f32>],
    in_w: usize,
    w: &DwWeights,
    pad_left: usize,
    out_w: usize,
    out_row: *mut f32,
    act: Activation,
    gap_acc: Option<*mut f32>,
    use_avx2: bool,
) {
    #[cfg(target_arch = "x86_64")]
    if use_avx2 && matches!(w.kw, 5 | 7) && w.c.is_multiple_of(8) && w.c > 0 {
        unsafe { dw_conv_row_ptrs_avx2(row_ptrs, in_w, w, pad_left, out_w, out_row, act, gap_acc) };
        return;
    }
    let _ = use_avx2;
    unsafe { dw_conv_row_ptrs_xrange_scalar(row_ptrs, in_w, w, 1, pad_left, 0, out_w, out_row, act, gap_acc) };
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn dw_conv_row_avx2(
    inp: *const f32,
    in_h: usize,
    in_w: usize,
    w: &DwWeights,
    sh: usize,
    sw: usize,
    pad_top: usize,
    pad_left: usize,
    oy: usize,
    out_w: usize,
    out_row: *mut f32,
    act: Activation,
    gap_acc: Option<*mut f32>,
) {
    if w.kh == 3 && w.kw == 3 && pad_top == 1 && pad_left == 1 && (sw == 1 || sw == 2) && w.c.is_multiple_of(8) && w.c > 0 {
        unsafe { dw3x3_row_range_avx2(inp, in_h, in_w, w, sh, sw, oy, 0, out_w, out_row, act, gap_acc) };
        return;
    }
    if sw == 1 && matches!(w.kw, 5 | 7) && w.kh <= 7 && w.c.is_multiple_of(8) && w.c > 0 {
        let rows = unsafe { resolve_dw_row_ptrs(inp, in_h, in_w, w.c, w.kh, sh, pad_top, oy) };
        unsafe { dw_conv_row_ptrs_avx2(&rows[..w.kh], in_w, w, pad_left, out_w, out_row, act, gap_acc) };
        return;
    }
    unsafe { dw_conv_row_xrange_scalar(inp, in_h, in_w, w, sh, sw, pad_top, pad_left, oy, 0, out_w, out_row, act, gap_acc) };
}

// ---------- Tile-Pipelined Fused FFN ----------

pub(crate) unsafe fn scale_channels_strip(src: *const f32, dst: *mut f32, m: usize, c: usize, scale: &[f32]) {
    for r in 0..m {
        let (s, d) = unsafe { (std::slice::from_raw_parts(src.add(r * c), c), std::slice::from_raw_parts_mut(dst.add(r * c), c)) };
        for ((out, &inp), &sv) in d.iter_mut().zip(s).zip(scale) {
            *out = inp * sv;
        }
    }
}

#[derive(Clone, Copy)]
pub(crate) struct FfnSpec<'a> {
    pub pw1: &'a PackedB,
    pub b1: &'a [f32],
    pub act1: Activation,
    pub pw2: &'a PackedB,
    pub b2: &'a [f32],
    pub has_res: bool,
}

impl FfnSpec<'_> {
    #[inline]
    unsafe fn tile(&self, input: *const f32, c_in: usize, hidden: *mut f32, out: *mut f32, rm: usize, gap_acc: Option<*mut f32>) {
        let c_exp = self.pw1.n;
        unsafe {
            gemm_packed_tile(input, c_in, self.pw1, hidden, c_exp, rm, Epilogue::bias_act(Some(self.b1), self.act1));
            gemm_packed_tile(
                hidden, c_exp, self.pw2, out, self.pw2.n, rm,
                Epilogue { bias: Some(self.b2), se_scale: None, residual: self.has_res.then_some((input, c_in)), act: Activation::None, gap_acc },
            );
        }
    }

    #[inline]
    unsafe fn dw3x3_rows(&self, input: &DwInput<'_>, rows: Range<usize>, chunk_w: Option<usize>, sc: &mut ThreadScratch, out: *mut f32, compute_gap: bool) {
        let DwInput { inp, in_h, in_w, dw, sh, sw, out_w } = *input;
        let (inp, dw_buf, hidden) = (inp.as_ptr(), sc.buf_a.as_mut_ptr(), sc.buf_b.as_mut_ptr());
        let gap = compute_gap.then_some(sc.gap.as_mut_ptr());
        let c_out = self.pw2.n;
        if let Some(chunk_w) = chunk_w {
            for oy in rows {
                let out_row = unsafe { out.add(oy * out_w * c_out) };
                let mut x0 = 0;
                while x0 < out_w {
                    let x1 = (x0 + chunk_w).min(out_w);
                    unsafe {
                        dw3x3_row_range(inp, in_h, in_w, dw, sh, sw, oy, x0, x1, dw_buf, Activation::None, None);
                        self.tile(dw_buf, dw.c, hidden, out_row.add(x0 * c_out), x1 - x0, gap);
                    }
                    x0 = x1;
                }
            }
        } else {
            let n_rows = rows.len();
            for dy in 0..n_rows {
                unsafe {
                    dw3x3_row_range(inp, in_h, in_w, dw, sh, sw, rows.start + dy, 0, out_w, dw_buf.add(dy * out_w * dw.c), Activation::None, None);
                }
            }
            unsafe { self.tile(dw_buf, dw.c, hidden, out.add(rows.start * out_w * c_out), n_rows * out_w, gap) };
        }
    }
}

fn ffn_chunk_width(out_w: usize, mc_eff: usize) -> Option<usize> {
    (out_w >= mc_eff).then(|| {
        let n_x = out_w.div_ceil(mc_eff);
        (out_w.div_ceil(n_x).div_ceil(12) * 12).min(mc_eff)
    })
}

#[inline]
fn ffn_mc(c_exp: usize) -> usize {
    if c_exp >= 512 { 48 } else if c_exp >= 256 { 72 } else { MC }
}

/// Tile-pipelined L2-resident fused FFN (`optional SE scale -> PW1+act1 -> PW2+ResAdd+GAP`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn ffn_fused(
    pool: Option<&EnginePool>,
    inp: &[f32],
    m: usize,
    c_in: usize,
    se_scale: Option<&[f32]>,
    ffn: FfnSpec<'_>,
    out: &mut [f32],
    gap_out: Option<&mut [f32]>,
    scratch: &mut [ThreadScratch],
) {
    let (c_exp, c_out) = (ffn.pw1.n, ffn.pw2.n);
    debug_assert_eq!(ffn.pw1.k, c_in);
    debug_assert_eq!(ffn.pw2.k, c_exp);
    if ffn.has_res { debug_assert_eq!(c_out, c_in); }

    let nt = pool.map_or(1, EnginePool::num_threads);
    let compute_gap = gap_out.is_some();
    let mc_eff = ffn_mc(c_exp);
    for s in scratch.iter_mut().take(nt) {
        if se_scale.is_some() { s.buf_a.ensure_len(mc_eff * c_in); }
        s.buf_b.ensure_len(mc_eff * c_exp);
    }
    if compute_gap {
        reset_scratch_gaps(scratch, nt, c_out);
    }

    let out_addr = out.as_mut_ptr() as usize;
    par_or_single_with(pool, scratch, m.div_ceil(mc_eff), |sc, ti| {
        let r0 = ti * mc_eff;
        let rm = (m - r0).min(mc_eff);
        let in_ptr = inp[r0 * c_in..].as_ptr();
        let x_mid_ptr = if let Some(scale) = se_scale {
            let dst = sc.buf_a.as_mut_ptr();
            unsafe { scale_channels_strip(in_ptr, dst, rm, c_in, scale) };
            dst as *const f32
        } else {
            in_ptr
        };
        let gap_ptr = compute_gap.then_some(sc.gap.as_mut_ptr());
        unsafe { ffn.tile(x_mid_ptr, c_in, sc.buf_b.as_mut_ptr(), (out_addr as *mut f32).add(r0 * c_out), rm, gap_ptr) };
    });
    if let Some(gap) = gap_out {
        reduce_gap(gap, scratch, nt, m);
    }
}

/// Fused single-pass `DW 3x3 (pad=1) -> PW1+act1 -> PW2+ResAdd+GAP` in L2 (parallel or single).
#[allow(clippy::too_many_arguments)]
pub(crate) fn dw3x3_ffn_fused(
    pool: Option<&EnginePool>,
    inp: &[f32],
    in_h: usize,
    in_w: usize,
    dw: &DwWeights,
    sh: usize,
    sw: usize,
    ffn: FfnSpec<'_>,
    out: &mut [f32],
    gap_out: Option<&mut [f32]>,
    scratch: &mut [ThreadScratch],
) {
    let out_h = in_h.div_ceil(sh);
    let out_w = in_w.div_ceil(sw);
    let (c_in, c_exp, c_out) = (dw.c, ffn.pw1.n, ffn.pw2.n);
    let nt = pool.map_or(1, EnginePool::num_threads);
    let compute_gap = gap_out.is_some();
    // Preserve exact L2 tile sizing: `det` (parallel) uses `MC = 96`, `rec` (single) uses `48/72/96`.
    let mc_eff = if pool.is_some() { MC } else { ffn_mc(c_exp) };
    for s in scratch.iter_mut().take(nt) {
        s.buf_a.ensure_len(mc_eff * c_in);
        s.buf_b.ensure_len(mc_eff * c_exp);
    }
    if compute_gap {
        reset_scratch_gaps(scratch, nt, c_out);
    }

    let input = DwInput { inp, in_h, in_w, dw, sh, sw, out_w };
    let out_addr = out.as_mut_ptr() as usize;
    let chunk_w = ffn_chunk_width(out_w, mc_eff);
    let rows_per_task = if pool.is_some() {
        if chunk_w.is_some() { (out_h / (nt * 4)).clamp(1, 4) } else { (mc_eff / out_w.max(1)).clamp(1, (out_h / nt).max(1)) }
    } else if chunk_w.is_some() {
        out_h.max(1)
    } else {
        (mc_eff / out_w.max(1)).clamp(1, out_h.max(1))
    };
    par_or_single_with(pool, scratch, out_h.div_ceil(rows_per_task), |sc, ti| {
        let y0 = ti * rows_per_task;
        let y1 = (y0 + rows_per_task).min(out_h);
        unsafe { ffn.dw3x3_rows(&input, y0..y1, chunk_w, sc, out_addr as *mut f32, compute_gap) };
    });
    if let Some(gap) = gap_out {
        reduce_gap(gap, scratch, nt, out_h * out_w);
    }
}

// ---------- MaxPool 2x2 s1 SAME_UPPER (exact ONNX pad exclusion) ----------

/// Compute one output row of `MaxPool(2x2, stride=1, auto_pad=SAME_UPPER)` into `out_row`.
/// When `has_right_edge` is true (X-tiled stem), column `w` exists in `row0`/`row1`.
pub(crate) unsafe fn maxpool2x2_same_upper_row_ext(
    row0: *const f32,
    row1: Option<*const f32>,
    w: usize,
    c: usize,
    out_row: *mut f32,
    out_stride: usize,
    has_right_edge: bool,
) {
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() && c.is_multiple_of(8) {
        unsafe { maxpool2x2_same_upper_row_avx2(row0, row1, w, c, out_row, out_stride, has_right_edge) };
        return;
    }
    unsafe { maxpool2x2_same_upper_row_scalar_ext(row0, row1, w, c, out_row, out_stride, has_right_edge) };
}

pub(crate) unsafe fn maxpool2x2_same_upper_row_scalar_ext(
    row0: *const f32,
    row1: Option<*const f32>,
    w: usize,
    c: usize,
    out_row: *mut f32,
    out_stride: usize,
    has_right_edge: bool,
) {
    let r1 = row1.unwrap_or(row0);
    for ox in 0..w {
        let off = ox * c;
        let off_r = if has_right_edge || ox + 1 < w { off + c } else { off };
        let dst = unsafe { out_row.add(ox * out_stride) };
        for ch in 0..c {
            unsafe {
                let m0 = (*row0.add(off + ch)).max(*row0.add(off_r + ch));
                let m1 = (*r1.add(off + ch)).max(*r1.add(off_r + ch));
                *dst.add(ch) = m0.max(m1);
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn maxpool2x2_same_upper_row_avx2(
    row0: *const f32,
    row1: Option<*const f32>,
    w: usize,
    c: usize,
    out_row: *mut f32,
    out_stride: usize,
    has_right_edge: bool,
) {
    use std::arch::x86_64::*;
    let r1 = row1.unwrap_or(row0);
    let pair_end = if has_right_edge { w } else { w.saturating_sub(1) };
    for ox in 0..pair_end {
        let off = ox * c;
        let (p00, p01, p10, p11, dst) = unsafe {
            (row0.add(off), row0.add(off + c), r1.add(off), r1.add(off + c), out_row.add(ox * out_stride))
        };
        let mut ch = 0usize;
        while ch < c {
            let m0 = _mm256_max_ps(unsafe { _mm256_loadu_ps(p00.add(ch)) }, unsafe { _mm256_loadu_ps(p01.add(ch)) });
            let m1 = _mm256_max_ps(unsafe { _mm256_loadu_ps(p10.add(ch)) }, unsafe { _mm256_loadu_ps(p11.add(ch)) });
            unsafe { _mm256_storeu_ps(dst.add(ch), _mm256_max_ps(m0, m1)) };
            ch += 8;
        }
    }
    if !has_right_edge && w > 0 {
        let ox = w - 1;
        let (p00, p10, dst) = unsafe { (row0.add(ox * c), r1.add(ox * c), out_row.add(ox * out_stride)) };
        let mut ch = 0usize;
        while ch < c {
            unsafe { _mm256_storeu_ps(dst.add(ch), _mm256_max_ps(_mm256_loadu_ps(p00.add(ch)), _mm256_loadu_ps(p10.add(ch)))) };
            ch += 8;
        }
    }
}

// ---------- AveragePool 3x2 stride (3,2) ----------

pub(crate) fn avgpool_3x2_nhwc(inp: &[f32], in_w: usize, c: usize, out: &mut [f32]) {
    let out_w = in_w / 2;
    assert!(in_w.checked_mul(c).is_some_and(|row| row <= inp.len() / 3));
    assert!(out.len() >= out_w * c);
    let inv6 = 1.0f32 / 6.0;
    let (r0, r1, r2) = (&inp[0..in_w * c], &inp[in_w * c..2 * in_w * c], &inp[2 * in_w * c..3 * in_w * c]);
    for ox in 0..out_w {
        let (i0, i1) = (2 * ox * c, (2 * ox + 1) * c);
        let dst = &mut out[ox * c..(ox + 1) * c];
        for ch in 0..c {
            dst[ch] = (r0[i0 + ch] + r0[i1 + ch] + r1[i0 + ch] + r1[i1 + ch] + r2[i0 + ch] + r2[i1 + ch]) * inv6;
        }
    }
}

// ---------- Exact Algebraic FPN GAP + Fused FPN Kernels ----------

/// Partition `0..len` into maximal 1D bands of constant valid kernel tap range `(pixel_range, k_range)`.
/// Automatically handles tiny images (`len <= 2 * pad`) with zero separate fallback!
fn dw_gap_bands(len: usize, k: usize, pad: usize) -> Vec<(Range<usize>, Range<usize>)> {
    let mut bands = Vec::with_capacity(2 * pad + 1);
    let push_pt = |bands: &mut Vec<(Range<usize>, Range<usize>)>, i: usize| {
        bands.push((i..i + 1, (i + pad + 1).saturating_sub(len)..(i + pad + 1).min(k)));
    };
    if len > 2 * pad {
        for i in 0..pad { push_pt(&mut bands, i); }
        bands.push((pad..len - pad, 0..k));
        for i in len - pad..len { push_pt(&mut bands, i); }
    } else {
        for i in 0..len { push_pt(&mut bands, i); }
    }
    bands
}

fn sum_dw_window(dw: &DwWeights, ky_r: Range<usize>, kx_r: Range<usize>, out: &mut [f32]) {
    let (c, kw, w_data) = (dw.c, dw.kw, dw.data.as_slice());
    out.fill(0.0);
    for ky in ky_r {
        for kx in kx_r.clone() {
            let wp = &w_data[(ky * kw + kx) * c..(ky * kw + kx + 1) * c];
            for (d, &v) in out.iter_mut().zip(wp) {
                *d += v;
            }
        }
    }
}

fn add_pixels_to_acc(pixels: &[f32], n_px: usize, c: usize, acc: &mut [f32], use_avx2: bool) {
    #[cfg(target_arch = "x86_64")]
    if use_avx2 {
        unsafe { add_pixels_to_acc_avx2(pixels.as_ptr(), n_px, c, acc.as_mut_ptr()) };
        return;
    }
    let _ = use_avx2;
    for p in 0..n_px {
        for (d, &v) in acc.iter_mut().zip(&pixels[p * c..(p + 1) * c]) {
            *d += v;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn add_pixels_to_acc_avx2(pixels: *const f32, n_px: usize, c: usize, acc: *mut f32) {
    use std::arch::x86_64::*;
    let mut ch = 0usize;
    while ch + 8 <= c {
        let mut s = unsafe { _mm256_loadu_ps(acc.add(ch)) };
        let mut p = unsafe { pixels.add(ch) };
        for _ in 0..n_px {
            s = _mm256_add_ps(s, unsafe { _mm256_loadu_ps(p) });
            p = unsafe { p.add(c) };
        }
        unsafe { _mm256_storeu_ps(acc.add(ch), s) };
        ch += 8;
    }
    while ch < c {
        let mut s = unsafe { *acc.add(ch) };
        for px in 0..n_px {
            s += unsafe { *pixels.add(px * c + ch) };
        }
        unsafe { *acc.add(ch) = s };
        ch += 1;
    }
}

/// Sum NHWC rectangle `y_r x x_r` into `out[..c]` (parallel AVX2 when large, direct on thin borders).
#[allow(clippy::too_many_arguments)]
fn sum_rect_nhwc(
    pool: &EnginePool,
    inp: &[f32],
    w: usize,
    c: usize,
    y_r: Range<usize>,
    x_r: Range<usize>,
    out: &mut [f32],
    scratch: &mut [ThreadScratch],
    use_avx2: bool,
) {
    out.fill(0.0);
    let (bh, bw) = (y_r.len(), x_r.len());
    if bh * bw >= 4096 && bh >= 4 {
        let nt = pool.num_threads();
        reset_scratch_gaps(scratch, nt, c);
        let rows_per_task = (bh / (nt * 4)).clamp(1, 32);
        let inp_addr = inp.as_ptr() as usize;
        pool.par_for_with(scratch, bh.div_ceil(rows_per_task), |sc, t| {
            let y0 = y_r.start + t * rows_per_task;
            let y1 = (y0 + rows_per_task).min(y_r.end);
            for iy in y0..y1 {
                let row = unsafe { std::slice::from_raw_parts((inp_addr as *const f32).add((iy * w + x_r.start) * c), bw * c) };
                add_pixels_to_acc(row, bw, c, &mut sc.gap[..c], use_avx2);
            }
        });
        for s in scratch.iter().take(nt) {
            for (d, &v) in out.iter_mut().zip(&s.gap) {
                *d += v;
            }
        }
    } else {
        for iy in y_r {
            let row = &inp[(iy * w + x_r.start) * c..(iy * w + x_r.end) * c];
            add_pixels_to_acc(row, bw, c, out, use_avx2);
        }
    }
}

fn finalize_dw_gap(acc: &[f32], dw: &DwWeights, pixels: usize, out_gap: &mut [f32]) {
    let inv = 1.0 / pixels as f32;
    let bias = dw.bias.as_ref().map(AlignedBuf::as_slice);
    for (ch, dst) in out_gap.iter_mut().enumerate().take(dw.c) {
        *dst = acc[ch] * inv + bias.map_or(0.0, |b| b[ch]);
    }
}

/// Exact algebraic `GAP(DW(inp))` for stride-1 zero-padded depthwise conv without materializing `DW(inp)`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn compute_dw_gap_exact(
    pool: &EnginePool,
    inp: &[f32],
    h: usize,
    w: usize,
    dw: &DwWeights,
    pad: usize,
    out_gap: &mut [f32],
    scratch: &mut [ThreadScratch],
) {
    let c = dw.c;
    let use_avx2 = has_avx2_fma();
    let y_bands = dw_gap_bands(h, dw.kh, pad);
    let x_bands = dw_gap_bands(w, dw.kw, pad);
    let (mut acc, mut w_eff, mut rect) = (vec![0.0f32; c], vec![0.0f32; c], vec![0.0f32; c]);
    for (yr, kyr) in &y_bands {
        for (xr, kxr) in &x_bands {
            sum_dw_window(dw, kyr.clone(), kxr.clone(), &mut w_eff);
            sum_rect_nhwc(pool, inp, w, c, yr.clone(), xr.clone(), &mut rect, scratch, use_avx2);
            for ch in 0..c {
                acc[ch] += rect[ch] * w_eff[ch];
            }
        }
    }
    finalize_dw_gap(&acc, dw, h * w, out_gap);
}

/// Exact algebraic `GAP(DW(p2 @ W_lat_scaled + up2(out3)))` without ever materializing `out2`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn compute_fused_lat_dw_gap_exact(
    pool: &EnginePool,
    p2: &[f32],
    h0: usize,
    w0: usize,
    scaled_lat_w: &PackedB,
    out3: &[f32],
    h1: usize,
    w1: usize,
    dw: &DwWeights,
    pad: usize,
    out_gap: &mut [f32],
    scratch: &mut [ThreadScratch],
) {
    use crate::native::blocks::matvec_packed;
    let (in_c, fpn_c) = (scaled_lat_w.k, dw.c);
    let use_avx2 = has_avx2_fma();
    let y_bands = dw_gap_bands(h0, dw.kh, pad);
    let x_bands = dw_gap_bands(w0, dw.kw, pad);
    let mut acc = vec![0.0f32; fpn_c];
    let mut w_eff = vec![0.0f32; fpn_c];
    let mut p2_sum = vec![0.0f32; in_c];
    let mut tmp_lat = vec![0.0f32; fpn_c];
    let mut o3_sum = vec![0.0f32; fpn_c];
    let mut row_o3 = vec![0.0f32; fpn_c];
    let mut wy = vec![0u32; h1];
    let mut wx = vec![0u32; w1];

    for (yr, kyr) in &y_bands {
        wy.fill(0);
        for iy in yr.clone() { wy[(iy / 2).min(h1 - 1)] += 1; }
        for (xr, kxr) in &x_bands {
            sum_dw_window(dw, kyr.clone(), kxr.clone(), &mut w_eff);
            sum_rect_nhwc(pool, p2, w0, in_c, yr.clone(), xr.clone(), &mut p2_sum, scratch, use_avx2);
            matvec_packed(&p2_sum, scaled_lat_w, &mut tmp_lat);
            wx.fill(0);
            for ix in xr.clone() { wx[(ix / 2).min(w1 - 1)] += 1; }
            o3_sum.fill(0.0);
            // Parallel AVX2 fast path for the interior `(wy == 2) x (wx == 2)` rectangle of `out3`.
            let cy2_0 = wy.iter().position(|&m| m == 2).unwrap_or(h1);
            let cy2_1 = wy[cy2_0..].iter().position(|&m| m != 2).map_or(h1, |k| cy2_0 + k);
            let cx2_0 = wx.iter().position(|&m| m == 2).unwrap_or(w1);
            let cx2_1 = wx[cx2_0..].iter().position(|&m| m != 2).map_or(w1, |k| cx2_0 + k);
            let has_rect2 = cy2_0 < cy2_1 && cx2_0 < cx2_1;
            if has_rect2 {
                sum_rect_nhwc(pool, out3, w1, fpn_c, cy2_0..cy2_1, cx2_0..cx2_1, &mut row_o3, scratch, use_avx2);
                for ch in 0..fpn_c { o3_sum[ch] += row_o3[ch] * 4.0; }
            }
            for (cy, &my) in wy.iter().enumerate() {
                if my == 0 { continue; }
                let in_y2 = has_rect2 && cy >= cy2_0 && cy < cy2_1;
                row_o3.fill(0.0);
                let c_row = &out3[cy * w1 * fpn_c..(cy + 1) * w1 * fpn_c];
                for (cx, &mx) in wx.iter().enumerate() {
                    if mx == 0 || (in_y2 && cx >= cx2_0 && cx < cx2_1) { continue; }
                    let (px, f) = (&c_row[cx * fpn_c..(cx + 1) * fpn_c], mx as f32);
                    for ch in 0..fpn_c { row_o3[ch] += px[ch] * f; }
                }
                let fy = my as f32;
                for ch in 0..fpn_c { o3_sum[ch] += row_o3[ch] * fy; }
            }
            for ch in 0..fpn_c {
                acc[ch] += (tmp_lat[ch] + o3_sum[ch]) * w_eff[ch];
            }
        }
    }
    finalize_dw_gap(&acc, dw, h0 * w0, out_gap);
}

#[inline]
unsafe fn upsample_nearest_2x_row(coarse: *const f32, cy: usize, cw: usize, fw: usize, c: usize, dst: *mut f32) {
    let c_row = unsafe { coarse.add(cy * cw * c) };
    for fx in 0..fw {
        let cx = (fx / 2).min(cw - 1);
        unsafe { std::ptr::copy_nonoverlapping(c_row.add(cx * c), dst.add(fx * c), c) };
    }
}

/// Fused L2-resident FPN PAN Head: runs `DW(kxk)` row-by-row into L2 scratch and feeds `PW(1x1)`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn dw_then_pw_se_fused(
    pool: &EnginePool,
    inp: &[f32],
    h: usize,
    w: usize,
    dw: &DwWeights,
    pad: usize,
    pw: &PackedB,
    se_scale: Option<&[f32]>,
    out: &mut [f32],
    scratch: &mut [ThreadScratch],
) {
    let (fpn_c, c_head, nt) = (dw.c, pw.n, pool.num_threads());
    for s in scratch.iter_mut().take(nt) {
        s.buf_a.ensure_len(w * fpn_c);
    }
    let input = DwInput { inp, in_h: h, in_w: w, dw, sh: 1, sw: 1, out_w: w };
    let out_addr = out.as_mut_ptr() as usize;
    let rows_per_task = (h / (nt * 4)).clamp(1, 8);
    let use_avx2 = has_avx2_fma();
    let epi = Epilogue { se_scale, ..Epilogue::bias_act(None, Activation::None) };
    pool.par_for_with(scratch, h.div_ceil(rows_per_task), |sc, t| {
        let y0 = t * rows_per_task;
        let y1 = (y0 + rows_per_task).min(h);
        let row_buf = sc.buf_a.as_mut_ptr();
        for oy in y0..y1 {
            unsafe {
                input.row((pad, pad), oy, row_buf, Activation::None, None, use_avx2);
                gemm_packed_tile(row_buf, fpn_c, pw, (out_addr as *mut f32).add(oy * w * c_head), c_head, w, epi);
            }
        }
    });
}

/// Fused FPN Lateral + Nearest-2x Upsample Add: `out = (inp @ W) * se_scale + up2(coarse)`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn lateral_se_plus_up2_fused(
    pool: &EnginePool,
    inp: &[f32],
    fh: usize,
    fw: usize,
    w: &PackedB,
    se_scale: Option<&[f32]>,
    coarse: &[f32],
    ch: usize,
    cw: usize,
    out: &mut [f32],
    scratch: &mut [ThreadScratch],
) {
    let (fpn_c, in_c, nt) = (w.n, w.k, pool.num_threads());
    for s in scratch.iter_mut().take(nt) {
        s.buf_a.ensure_len(fw * fpn_c);
    }
    let (coarse_addr, out_addr) = (coarse.as_ptr() as usize, out.as_mut_ptr() as usize);
    let rows_per_task = (fh / (nt * 4)).clamp(1, 8);
    pool.par_for_with(scratch, fh.div_ceil(rows_per_task), |sc, t| {
        let y0 = t * rows_per_task;
        let y1 = (y0 + rows_per_task).min(fh);
        let up_row = sc.buf_a.as_mut_ptr();
        let mut last_cy = usize::MAX;
        for fy in y0..y1 {
            let cy = (fy / 2).min(ch - 1);
            if cy != last_cy {
                unsafe { upsample_nearest_2x_row(coarse_addr as *const f32, cy, cw, fw, fpn_c, up_row) };
                last_cy = cy;
            }
            unsafe {
                gemm_packed_tile(
                    inp.as_ptr().add(fy * fw * in_c), in_c, w,
                    (out_addr as *mut f32).add(fy * fw * fpn_c), fpn_c, fw,
                    Epilogue { se_scale, residual: Some((up_row, fpn_c)), ..Epilogue::bias_act(None, Activation::None) },
                );
            }
        }
    });
}

/// Fused rolling-ring Level-2 FPN (`lat[3] + up2(out3) -> 8-row ring -> DW -> PW_scaled -> pan2`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn fused_lat_up2_pan_head(
    pool: &EnginePool,
    p2: &[f32],
    h0: usize,
    w0: usize,
    scaled_lat_w: &PackedB,
    out3: &[f32],
    h1: usize,
    w1: usize,
    dw: &DwWeights,
    pad: usize,
    scaled_pw: &PackedB,
    pan_out: &mut [f32],
    scratch: &mut [ThreadScratch],
) {
    if h0 == 0 || w0 == 0 {
        return;
    }
    let (in_c, fpn_c, c_head, kh) = (scaled_lat_w.k, dw.c, scaled_pw.n, dw.kh);
    debug_assert!(kh <= 7);
    let nt = pool.num_threads();
    for s in scratch.iter_mut().take(nt) {
        s.buf_a.ensure_len(w0 * fpn_c);
        s.buf_b.ensure_len(8 * w0 * fpn_c); // 8-row rolling ring (`y & 7` fits `kh <= 7`)
        s.buf_c.ensure_len(w0 * fpn_c);
    }

    let (p2_addr, o3_addr, pan_addr) = (p2.as_ptr() as usize, out3.as_ptr() as usize, pan_out.as_mut_ptr() as usize);
    let strip_h = h0.div_ceil(nt).clamp(16, 64);
    let use_avx2 = has_avx2_fma();
    let epi_pw = Epilogue::bias_act(None, Activation::None);

    pool.par_for_with(scratch, h0.div_ceil(strip_h), |sc, si| {
        let y0 = si * strip_h;
        let y1 = (y0 + strip_h).min(h0);
        let (up_row, ring, dw_row) = (sc.buf_a.as_mut_ptr(), sc.buf_b.as_mut_ptr(), sc.buf_c.as_mut_ptr());
        let mut next_iy = y0.saturating_sub(pad);
        let mut last_cy = usize::MAX;

        for oy in y0..y1 {
            let need_end = (oy + pad + 1).min(h0);
            while next_iy < need_end {
                let cy = (next_iy / 2).min(h1 - 1);
                if cy != last_cy {
                    unsafe { upsample_nearest_2x_row(o3_addr as *const f32, cy, w1, w0, fpn_c, up_row) };
                    last_cy = cy;
                }
                unsafe {
                    gemm_packed_tile(
                        (p2_addr as *const f32).add(next_iy * w0 * in_c), in_c, scaled_lat_w,
                        ring.add((next_iy & 7) * w0 * fpn_c), fpn_c, w0,
                        Epilogue { residual: Some((up_row, fpn_c)), ..Epilogue::bias_act(None, Activation::None) },
                    );
                }
                next_iy += 1;
            }
            let mut rptrs = [None; 7];
            let iy_base = oy as isize - pad as isize;
            for (ky, slot) in rptrs.iter_mut().enumerate().take(kh) {
                let iy = iy_base + ky as isize;
                if iy >= 0 && (iy as usize) < h0 {
                    *slot = Some(unsafe { ring.add(((iy as usize) & 7) * w0 * fpn_c) as *const f32 });
                }
            }
            unsafe {
                dw_conv_row_ptrs(&rptrs[..kh], w0, dw, pad, w0, dw_row, Activation::None, None, use_avx2);
                gemm_packed_tile(dw_row, fpn_c, scaled_pw, (pan_addr as *mut f32).add(oy * w0 * c_head), c_head, w0, epi_pw);
            }
        }
    });
}

// ---------- Fused Dual-ConvTranspose 2x2 s2 (DB Head) ----------

/// Prepacked weights for the two back-to-back `ConvTranspose(2x2, stride=2, pad=0)` layers:
/// `x[C] -> ReLU(W1[C, 4*C] + b1) -> Sigmoid(W2[C, 4] + b2)` producing a `4x4` block in `prob`.
pub(crate) struct DualConvTranspose {
    pub c_head: usize,
    pub ct1_w: PackedB,
    pub ct1_b4: AlignedBuf,
    pub ct2_w: PackedB,
    #[cfg(target_arch = "x86_64")]
    pub ct2_w_rm: AlignedBuf,
    pub ct2_b4: [f32; 4],
}

impl DualConvTranspose {
    pub fn new(w1: &[f32], b1: &[f32], w2: &[f32], b2: f32, c_head: usize) -> Self {
        let n1 = 4 * c_head;
        let mut mat1 = vec![0.0f32; c_head * n1];
        for ic in 0..c_head {
            for oc in 0..c_head {
                for q in 0..4 {
                    mat1[ic * n1 + q * c_head + oc] = w1[(ic * c_head + oc) * 4 + q];
                }
            }
        }
        let ct1_w = PackedB::from_matmul_kn(&mat1, c_head, n1, PanelWidth::auto_kn(c_head, n1));
        let mut ct1_b4 = AlignedBuf::zeroed(n1);
        for q in 0..4 {
            ct1_b4.as_mut_slice()[q * c_head..(q + 1) * c_head].copy_from_slice(b1);
        }
        let w2 = &w2[..4 * c_head];
        let ct2_w = PackedB::from_matmul_kn(w2, c_head, 4, PanelWidth::N16);
        #[cfg(target_arch = "x86_64")]
        let ct2_w_rm = {
            let mut tr = AlignedBuf::zeroed(4 * c_head);
            for ic in 0..c_head {
                for q in 0..4 {
                    tr.as_mut_slice()[q * c_head + ic] = w2[ic * 4 + q];
                }
            }
            tr
        };
        DualConvTranspose {
            c_head, ct1_w, ct1_b4, ct2_w,
            #[cfg(target_arch = "x86_64")]
            ct2_w_rm,
            ct2_b4: [b2; 4],
        }
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn run_row_inner(&self, in_row: *const f32, w4: usize, oy: usize, prob_w: usize, prob: *mut f32, mid_buf: *mut f32, out4_buf: *mut f32, use_simd: bool) {
        let (c, n1) = (self.c_head, 4 * self.c_head);
        let epi1 = Epilogue::bias_act(Some(self.ct1_b4.as_slice()), Activation::Relu);
        let rows: [*mut f32; 4] = std::array::from_fn(|r| unsafe { prob.add((4 * oy + r) * prob_w) });
        if use_simd {
            unsafe { gemm_packed_tile(in_row, c, &self.ct1_w, mid_buf, n1, w4, epi1) };
            #[cfg(target_arch = "x86_64")]
            if has_avx2_fma() && c.is_multiple_of(8) && c > 0 {
                unsafe { ct2_sigmoid_scatter_avx2(mid_buf, self.ct2_w_rm.as_ptr(), self.ct2_b4[0], c, w4, rows) };
                return;
            }
            unsafe {
                gemm_packed_tile(mid_buf, c, &self.ct2_w, out4_buf, 4, w4 * 4, Epilogue::bias_act(Some(&self.ct2_b4), Activation::Sigmoid));
                scatter_ct2_4x4(out4_buf, w4, rows);
            }
        } else {
            use crate::native::gemm::gemm_packed_tile_scalar;
            unsafe {
                gemm_packed_tile_scalar(in_row, c, &self.ct1_w, mid_buf, n1, w4, epi1);
                gemm_packed_tile_scalar(mid_buf, c, &self.ct2_w, out4_buf, 4, w4 * 4, Epilogue::bias_act(Some(&self.ct2_b4), Activation::Sigmoid));
                scatter_ct2_4x4(out4_buf, w4, rows);
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn run_row(&self, in_row: *const f32, w4: usize, oy: usize, prob_w: usize, prob: *mut f32, mid_buf: *mut f32, out4_buf: *mut f32) {
        unsafe { self.run_row_inner(in_row, w4, oy, prob_w, prob, mid_buf, out4_buf, true) };
    }

    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn run_row_scalar(&self, in_row: *const f32, w4: usize, oy: usize, prob_w: usize, prob: *mut f32, mid_buf: *mut f32, out4_buf: *mut f32) {
        unsafe { self.run_row_inner(in_row, w4, oy, prob_w, prob, mid_buf, out4_buf, false) };
    }
}

unsafe fn scatter_ct2_4x4(out4_buf: *const f32, w4: usize, r: [*mut f32; 4]) {
    for ox in 0..w4 {
        let p = unsafe { out4_buf.add(ox * 16) };
        let x = 4 * ox;
        for qy in 0..2 {
            for qx in 0..2 {
                let qp = unsafe { p.add((qy * 2 + qx) * 4) };
                unsafe {
                    *r[2 * qy].add(x + 2 * qx) = *qp;
                    *r[2 * qy].add(x + 2 * qx + 1) = *qp.add(1);
                    *r[2 * qy + 1].add(x + 2 * qx) = *qp.add(2);
                    *r[2 * qy + 1].add(x + 2 * qx + 1) = *qp.add(3);
                }
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn hsum4_ps(a0: std::arch::x86_64::__m256, a1: std::arch::x86_64::__m256, a2: std::arch::x86_64::__m256, a3: std::arch::x86_64::__m256) -> std::arch::x86_64::__m128 {
    use std::arch::x86_64::*;
    let s = _mm256_hadd_ps(_mm256_hadd_ps(a0, a1), _mm256_hadd_ps(a2, a3));
    _mm_add_ps(_mm256_castps256_ps128(s), _mm256_extractf128_ps(s, 1))
}

/// Pass 1 of fused `DualConvTranspose` CT2 (`C_CHUNKS = 2` for `c=16`, `3` for `c=24`, `0` dynamic).
#[cfg(target_arch = "x86_64")]
#[inline(never)]
#[target_feature(enable = "avx2,fma")]
unsafe fn ct2_dots_chunk_avx2<const C_CHUNKS: usize>(mid_buf: *const f32, w_rm: *const f32, c: usize, n_ox: usize, l: [*mut f32; 4]) {
    use std::arch::x86_64::*;
    let wp: [*const f32; 4] = std::array::from_fn(|q| unsafe { w_rm.add(q * c) });
    if C_CHUNKS == 2 {
        // Pin all 8 weight vectors (4 outputs x 16 channels) in YMMs outside `for ox` (14 YMMs, zero spills).
        let w: [[__m256; 2]; 4] = std::array::from_fn(|q| unsafe { [_mm256_loadu_ps(wp[q]), _mm256_loadu_ps(wp[q].add(8))] });
        let dot1 = |p: *const f32| -> __m128 {
            let (x0, x1) = unsafe { (_mm256_loadu_ps(p), _mm256_loadu_ps(p.add(8))) };
            let a0 = _mm256_fmadd_ps(x1, w[0][1], _mm256_mul_ps(x0, w[0][0]));
            let a1 = _mm256_fmadd_ps(x1, w[1][1], _mm256_mul_ps(x0, w[1][0]));
            let a2 = _mm256_fmadd_ps(x1, w[2][1], _mm256_mul_ps(x0, w[2][0]));
            let a3 = _mm256_fmadd_ps(x1, w[3][1], _mm256_mul_ps(x0, w[3][0]));
            unsafe { hsum4_ps(a0, a1, a2, a3) }
        };
        for ox in 0..n_ox {
            let base = unsafe { mid_buf.add(ox * 64) };
            let (va, vb, vc, vd) = (dot1(base), dot1(unsafe { base.add(16) }), dot1(unsafe { base.add(32) }), dot1(unsafe { base.add(48) }));
            let x = 4 * ox;
            unsafe {
                _mm_storeu_ps(l[0].add(x), _mm_movelh_ps(va, vb));
                _mm_storeu_ps(l[1].add(x), _mm_movehl_ps(vb, va));
                _mm_storeu_ps(l[2].add(x), _mm_movelh_ps(vc, vd));
                _mm_storeu_ps(l[3].add(x), _mm_movehl_ps(vd, vc));
            }
        }
        return;
    }
    let dot_pair = |p_a: *const f32, p_b: *const f32| -> (__m128, __m128) {
        let (mut a0, mut a1, mut a2, mut a3) = (_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps());
        let (mut b0, mut b1, mut b2, mut b3) = (_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps());
        let mut step = |ch: usize| unsafe {
            let (w0, w1, w2, w3) = (_mm256_loadu_ps(wp[0].add(ch)), _mm256_loadu_ps(wp[1].add(ch)), _mm256_loadu_ps(wp[2].add(ch)), _mm256_loadu_ps(wp[3].add(ch)));
            let (xa, xb) = (_mm256_loadu_ps(p_a.add(ch)), _mm256_loadu_ps(p_b.add(ch)));
            a0 = _mm256_fmadd_ps(xa, w0, a0); b0 = _mm256_fmadd_ps(xb, w0, b0);
            a1 = _mm256_fmadd_ps(xa, w1, a1); b1 = _mm256_fmadd_ps(xb, w1, b1);
            a2 = _mm256_fmadd_ps(xa, w2, a2); b2 = _mm256_fmadd_ps(xb, w2, b2);
            a3 = _mm256_fmadd_ps(xa, w3, a3); b3 = _mm256_fmadd_ps(xb, w3, b3);
        };
        if C_CHUNKS > 0 {
            for k in 0..C_CHUNKS { step(k * 8); }
        } else {
            let mut ch = 0usize;
            while ch < c { step(ch); ch += 8; }
        }
        let va = unsafe { hsum4_ps(a0, a1, a2, a3) };
        let vb = unsafe { hsum4_ps(b0, b1, b2, b3) };
        (_mm_movelh_ps(va, vb), _mm_movehl_ps(vb, va))
    };

    for ox in 0..n_ox {
        let base = unsafe { mid_buf.add(ox * 4 * c) };
        let x = 4 * ox;
        let (t0, b0) = dot_pair(base, unsafe { base.add(c) });
        let (t1, b1) = dot_pair(unsafe { base.add(2 * c) }, unsafe { base.add(3 * c) });
        unsafe {
            _mm_storeu_ps(l[0].add(x), t0);
            _mm_storeu_ps(l[1].add(x), b0);
            _mm_storeu_ps(l[2].add(x), t1);
            _mm_storeu_ps(l[3].add(x), b1);
        }
    }
}

/// Pass 2 of fused `DualConvTranspose` CT2: vectorized `avx2_sigmoid_ps(logit + b2)` across 4 rows.
#[cfg(target_arch = "x86_64")]
#[inline(never)]
#[target_feature(enable = "avx2,fma")]
unsafe fn ct2_sigmoid_store_4rows_avx2(l: [*const f32; 4], b2: f32, n_px: usize, r: [*mut f32; 4]) {
    use crate::native::math::avx2_sigmoid_ps;
    use std::arch::x86_64::*;
    let vb2 = _mm256_set1_ps(b2);
    let n8 = n_px & !7;
    for q in 0..4 {
        let mut x = 0usize;
        while x < n8 {
            let v = unsafe { avx2_sigmoid_ps(_mm256_add_ps(_mm256_load_ps(l[q].add(x)), vb2)) };
            unsafe { _mm256_storeu_ps(r[q].add(x), v) };
            x += 8;
        }
    }
    if n8 < n_px {
        for pair in [0, 2] {
            let v = unsafe {
                let lo = _mm_load_ps(l[pair].add(n8));
                let hi = _mm_load_ps(l[pair + 1].add(n8));
                avx2_sigmoid_ps(_mm256_add_ps(_mm256_insertf128_ps(_mm256_castps128_ps256(lo), hi, 1), vb2))
            };
            unsafe {
                _mm_storeu_ps(r[pair].add(n8), _mm256_castps256_ps128(v));
                _mm_storeu_ps(r[pair + 1].add(n8), _mm256_extractf128_ps(v, 1));
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn ct2_sigmoid_scatter_avx2(mid_buf: *const f32, w_rm: *const f32, b2: f32, c: usize, w4: usize, r: [*mut f32; 4]) {
    #[repr(C, align(32))]
    struct Ct2Chunk([[f32; 128]; 4]);
    let mut tmp = std::mem::MaybeUninit::<Ct2Chunk>::uninit();
    let base = tmp.as_mut_ptr() as *mut f32;
    let l: [*mut f32; 4] = std::array::from_fn(|q| unsafe { base.add(q * 128) });
    let lc: [*const f32; 4] = l.map(|p| p as *const f32);

    let mut ox = 0usize;
    while ox < w4 {
        let n_ox = (w4 - ox).min(32);
        let x = 4 * ox;
        let mp = unsafe { mid_buf.add(ox * 4 * c) };
        unsafe {
            match c {
                16 => ct2_dots_chunk_avx2::<2>(mp, w_rm, 16, n_ox, l),
                24 => ct2_dots_chunk_avx2::<3>(mp, w_rm, 24, n_ox, l),
                _ => ct2_dots_chunk_avx2::<0>(mp, w_rm, c, n_ox, l),
            }
            ct2_sigmoid_store_4rows_avx2(lc, b2, n_ox * 4, r.map(|p| p.add(x)));
        }
        ox += n_ox;
    }
}

// ---------- LayerNorm ----------

pub(crate) fn layernorm_rows(inp: &[f32], rows: usize, d: usize, gamma: &[f32], beta: &[f32], eps: f32, out: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() && d.is_multiple_of(8) {
        unsafe { layernorm_rows_avx2(inp, rows, d, gamma, beta, eps, out) };
        return;
    }
    layernorm_rows_scalar(inp, rows, d, gamma, beta, eps, out);
}

pub(crate) fn layernorm_rows_scalar(inp: &[f32], rows: usize, d: usize, gamma: &[f32], beta: &[f32], eps: f32, out: &mut [f32]) {
    let inv_d = 1.0f32 / d as f32;
    for r in 0..rows {
        let (src, dst) = (&inp[r * d..(r + 1) * d], &mut out[r * d..(r + 1) * d]);
        let mean = src.iter().copied().sum::<f32>() * inv_d;
        let vsum: f32 = src.iter().map(|&v| { let diff = v - mean; diff * diff }).sum();
        let inv_std = 1.0 / (vsum * inv_d + eps).sqrt();
        for i in 0..d {
            dst[i] = (src[i] - mean) * inv_std * gamma[i] + beta[i];
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn layernorm_rows_avx2(inp: &[f32], rows: usize, d: usize, gamma: &[f32], beta: &[f32], eps: f32, out: &mut [f32]) {
    use crate::native::math::hsum256_ps;
    use std::arch::x86_64::*;
    let (inv_d, gp, bp) = (1.0f32 / d as f32, gamma.as_ptr(), beta.as_ptr());
    for r in 0..rows {
        let (src, dst) = unsafe { (inp.as_ptr().add(r * d), out.as_mut_ptr().add(r * d)) };
        let mut vsum = _mm256_setzero_ps();
        for i in (0..d).step_by(8) { vsum = _mm256_add_ps(vsum, unsafe { _mm256_loadu_ps(src.add(i)) }); }
        let mean = unsafe { hsum256_ps(vsum) } * inv_d;
        let (vmean, mut vvar) = (_mm256_set1_ps(mean), _mm256_setzero_ps());
        for i in (0..d).step_by(8) {
            let diff = _mm256_sub_ps(unsafe { _mm256_loadu_ps(src.add(i)) }, vmean);
            vvar = _mm256_fmadd_ps(diff, diff, vvar);
        }
        let vinv = _mm256_set1_ps(1.0 / (unsafe { hsum256_ps(vvar) } * inv_d + eps).sqrt());
        for i in (0..d).step_by(8) {
            let norm = _mm256_mul_ps(_mm256_sub_ps(unsafe { _mm256_loadu_ps(src.add(i)) }, vmean), vinv);
            let val = _mm256_fmadd_ps(norm, unsafe { _mm256_loadu_ps(gp.add(i)) }, unsafe { _mm256_loadu_ps(bp.add(i)) });
            unsafe { _mm256_storeu_ps(dst.add(i), val) };
        }
    }
}

// ---------- SVTR Multi-Head Attention ----------

/// Gather `Q*scale`, `K`, `V` for head `h` into `[T, d_pad]` inside `scratch_buf`
/// (`3 * t_len * d_pad + 4 * t_len` floats) and compute attention into `out_b`.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn svtr_mha_head_from_qkv(
    qkv_b: *const f32,
    t_len: usize,
    c: usize,
    h: usize,
    head_dim: usize,
    d_pad: usize,
    scale: f32,
    scratch_buf: *mut f32,
    out_b: *mut f32,
    use_avx2: bool,
) {
    let qh = scratch_buf;
    let kh = unsafe { scratch_buf.add(t_len * d_pad) };
    let vh = unsafe { scratch_buf.add(2 * t_len * d_pad) };
    let scores = unsafe { std::slice::from_raw_parts_mut(scratch_buf.add(3 * t_len * d_pad), 4 * t_len) };

    for t in 0..t_len {
        let tok = unsafe { qkv_b.add(t * 3 * c + h * head_dim) };
        let (qd, kd, vd) = unsafe { (qh.add(t * d_pad), kh.add(t * d_pad), vh.add(t * d_pad)) };
        for i in 0..head_dim {
            unsafe {
                *qd.add(i) = *tok.add(i) * scale;
                *kd.add(i) = *tok.add(c + i);
                *vd.add(i) = *tok.add(2 * c + i);
            }
        }
        for i in head_dim..d_pad {
            unsafe { *qd.add(i) = 0.0; *kd.add(i) = 0.0; *vd.add(i) = 0.0; }
        }
    }

    #[cfg(target_arch = "x86_64")]
    if use_avx2 && d_pad == 16 {
        unsafe { svtr_mha_head_d16_avx2(qh, kh, vh, t_len, head_dim, scores, out_b, c, h) };
        return;
    }
    let _ = use_avx2;
    unsafe { svtr_mha_head_scalar(qh, kh, vh, t_len, head_dim, d_pad, scores, out_b, c, h) };
}

#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn svtr_mha_head_scalar(
    qh: *const f32,
    kh: *const f32,
    vh: *const f32,
    t_len: usize,
    head_dim: usize,
    d_pad: usize,
    scores: &mut [f32],
    out_b: *mut f32,
    c: usize,
    h: usize,
) {
    for t1 in 0..t_len {
        let qp = unsafe { qh.add(t1 * d_pad) };
        for (t2, sc) in scores.iter_mut().enumerate().take(t_len) {
            let kp = unsafe { kh.add(t2 * d_pad) };
            *sc = (0..head_dim).map(|i| unsafe { *qp.add(i) * *kp.add(i) }).sum();
        }
        softmax_inplace(&mut scores[..t_len]);
        let dst = unsafe { out_b.add(t1 * c + h * head_dim) };
        unsafe { std::ptr::write_bytes(dst, 0, head_dim) };
        for (t2, &w) in scores.iter().enumerate().take(t_len) {
            let vp = unsafe { vh.add(t2 * d_pad) };
            for i in 0..head_dim {
                unsafe { *dst.add(i) += w * *vp.add(i) };
            }
        }
    }
}

/// Fast path for `d_pad == 16` (`PP-OCRv6_small_rec` `head_dim = 15`): 4-way blocked `Q*K^T` + 4-row `P*V`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn svtr_mha_head_d16_avx2(
    qh: *const f32,
    kh: *const f32,
    vh: *const f32,
    t_len: usize,
    head_dim: usize,
    scores: &mut [f32],
    out_b: *mut f32,
    c: usize,
    h: usize,
) {
    use crate::native::math::hsum256_ps;
    use std::arch::x86_64::*;

    let compute_row_scores = |q_ptr: *const f32, dst_scores: &mut [f32]| {
        let (q0, q1) = unsafe { (_mm256_loadu_ps(q_ptr), _mm256_loadu_ps(q_ptr.add(8))) };
        let sp = dst_scores.as_mut_ptr();
        let mut t2 = 0usize;
        while t2 + 4 <= t_len {
            unsafe {
                let p = |d: usize| {
                    let kp = kh.add((t2 + d) * 16);
                    _mm256_fmadd_ps(q1, _mm256_loadu_ps(kp.add(8)), _mm256_mul_ps(q0, _mm256_loadu_ps(kp)))
                };
                _mm_storeu_ps(sp.add(t2), hsum4_ps(p(0), p(1), p(2), p(3)));
            }
            t2 += 4;
        }
        while t2 < t_len {
            let kp = unsafe { kh.add(t2 * 16) };
            let prod = _mm256_fmadd_ps(q1, unsafe { _mm256_loadu_ps(kp.add(8)) }, _mm256_mul_ps(q0, unsafe { _mm256_loadu_ps(kp) }));
            dst_scores[t2] = unsafe { hsum256_ps(prod) };
            t2 += 1;
        }
        softmax_inplace(&mut dst_scores[..t_len]);
    };

    let mut tmp = [0.0f32; 16];
    let mut t1 = 0usize;
    while t1 < t_len {
        let rows = (t_len - t1).min(4);
        for dr in 0..rows {
            compute_row_scores(unsafe { qh.add((t1 + dr) * 16) }, &mut scores[dr * t_len..(dr + 1) * t_len]);
        }
        let (mut al, mut ah) = ([_mm256_setzero_ps(); 4], [_mm256_setzero_ps(); 4]);
        let sp = scores.as_ptr();
        for t2 in 0..t_len {
            unsafe {
                let vp = vh.add(t2 * 16);
                let (vl, vh_v) = (_mm256_loadu_ps(vp), _mm256_loadu_ps(vp.add(8)));
                for dr in 0..rows {
                    let w = _mm256_broadcast_ss(&*sp.add(dr * t_len + t2));
                    al[dr] = _mm256_fmadd_ps(w, vl, al[dr]);
                    ah[dr] = _mm256_fmadd_ps(w, vh_v, ah[dr]);
                }
            }
        }
        for dr in 0..rows {
            unsafe {
                _mm256_storeu_ps(tmp.as_mut_ptr(), al[dr]);
                _mm256_storeu_ps(tmp.as_mut_ptr().add(8), ah[dr]);
                std::ptr::copy_nonoverlapping(tmp.as_ptr(), out_b.add((t1 + dr) * c + h * head_dim), head_dim);
            }
        }
        t1 += rows;
    }
}
