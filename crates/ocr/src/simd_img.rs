//! Bit-exact SIMD preprocessing and postprocessing kernels with portable scalar oracles.
//!
//! Every kernel keeps its exact scalar oracle intact as both the cross-platform fallback and
//! `checkasm` ground truth, with runtime CPU dispatch on x86/x86_64.

#[cfg(target_arch = "x86")]
use std::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

/// Precomputed 1D bilinear sampling coordinates `(x0, x1, tx)` shared by `ResizePlan::Up` and `GrayImage::marks`.
pub(crate) struct BilerpAxis {
    pub x0s: Vec<u32>,
    pub x1s: Vec<u32>,
    pub txs: Vec<f32>,
}

impl BilerpAxis {
    pub(crate) fn new(dst_len: usize, src_len: usize, scale: f32) -> Self {
        let mut x0s = Vec::with_capacity(dst_len);
        let mut x1s = Vec::with_capacity(dst_len);
        let mut txs = Vec::with_capacity(dst_len);
        let last = (src_len - 1) as u32;
        let max_f = last as f32;
        for ox in 0..dst_len {
            let fx = ((ox as f32 + 0.5) * scale - 0.5).clamp(0.0, max_f);
            let x0 = (fx as u32).min(last);
            x0s.push(x0);
            x1s.push((x0 + 1).min(last));
            txs.push(fx - x0 as f32);
        }
        BilerpAxis { x0s, x1s, txs }
    }
}

// ---------- Shared non-FMA AVX2 image primitives ----------
// Strictly `enable = "avx2"` WITHOUT `fma` so `(a * (1 - t) + b * t)` matches scalar IEEE rounding bit-for-bit.

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[inline]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn bilerp_ps(
    p00: __m256,
    p10: __m256,
    p01: __m256,
    p11: __m256,
    tx: __m256,
    omt_x: __m256,
    ty: __m256,
    omt_y: __m256,
) -> __m256 {
    let top = _mm256_add_ps(_mm256_mul_ps(p00, omt_x), _mm256_mul_ps(p10, tx));
    let bot = _mm256_add_ps(_mm256_mul_ps(p01, omt_x), _mm256_mul_ps(p11, tx));
    _mm256_add_ps(_mm256_mul_ps(top, omt_y), _mm256_mul_ps(bot, ty))
}

#[cfg(all(feature = "paddle", any(target_arch = "x86", target_arch = "x86_64")))]
#[inline]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn bilerp_rgba8_avx2(
    g00: __m256i,
    g10: __m256i,
    g01: __m256i,
    g11: __m256i,
    tx: __m256,
    omt_x: __m256,
    ty: __m256,
    omt_y: __m256,
) -> (__m256, __m256, __m256) {
    let mask_ff = _mm256_set1_epi32(0xff);
    let ch = |c00: __m256i, c10: __m256i, c01: __m256i, c11: __m256i| unsafe {
        bilerp_ps(
            _mm256_cvtepi32_ps(_mm256_and_si256(c00, mask_ff)),
            _mm256_cvtepi32_ps(_mm256_and_si256(c10, mask_ff)),
            _mm256_cvtepi32_ps(_mm256_and_si256(c01, mask_ff)),
            _mm256_cvtepi32_ps(_mm256_and_si256(c11, mask_ff)),
            tx, omt_x, ty, omt_y,
        )
    };
    let r = ch(g00, g10, g01, g11);
    let g = ch(_mm256_srli_epi32::<8>(g00), _mm256_srli_epi32::<8>(g10), _mm256_srli_epi32::<8>(g01), _mm256_srli_epi32::<8>(g11));
    let b = ch(_mm256_srli_epi32::<16>(g00), _mm256_srli_epi32::<16>(g10), _mm256_srli_epi32::<16>(g01), _mm256_srli_epi32::<16>(g11));
    (r, g, b)
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[inline]
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn store_u32x8_as_u8x8(v: __m256i, dst: *mut u8) {
    let p16 = _mm_packus_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    let p8 = _mm_packus_epi16(p16, p16);
    unsafe { _mm_storel_epi64(dst as *mut __m128i, p8) };
}

// ---------- Bit-exact kernels ----------

/// Bit-exact NaN-safe threshold mask (`ABS`: compare `v.abs() > thr` else `v > thr`;
/// `ONE`: write `1`/`0` else `0xFF`/`0x00`).
#[inline]
pub(crate) fn gt_mask_f32<const ABS: bool, const ONE: bool>(src: &[f32], thr: f32, out: &mut [u8]) {
    assert_eq!(src.len(), out.len());
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if std::arch::is_x86_feature_detected!("avx2") {
        unsafe { gt_mask_f32_avx2::<ABS, ONE>(src, thr, out) };
        return;
    }
    gt_mask_f32_scalar::<ABS, ONE>(src, thr, out);
}

pub(crate) fn gt_mask_f32_scalar<const ABS: bool, const ONE: bool>(src: &[f32], thr: f32, out: &mut [u8]) {
    let on = if ONE { 1u8 } else { 0xFFu8 };
    for (o, &v) in out.iter_mut().zip(src.iter()) {
        let lhs = if ABS { v.abs() } else { v };
        *o = if lhs > thr { on } else { 0 };
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn gt_mask_f32_avx2<const ABS: bool, const ONE: bool>(src: &[f32], thr: f32, out: &mut [u8]) {
    let n = src.len();
    let v_thr = _mm256_set1_ps(thr);
    let abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fff_ffffu32 as i32));
    let ones16 = _mm_set1_epi8(1);
    let (sp, dp) = (src.as_ptr(), out.as_mut_ptr());
    let mut i = 0usize;
    while i + 16 <= n {
        let mut v0 = unsafe { _mm256_loadu_ps(sp.add(i)) };
        let mut v1 = unsafe { _mm256_loadu_ps(sp.add(i + 8)) };
        if ABS {
            v0 = _mm256_and_ps(v0, abs_mask);
            v1 = _mm256_and_ps(v1, abs_mask);
        }
        // Ordered quiet comparison ensures NaN > thr evaluates to 0.
        let c0 = _mm256_castps_si256(_mm256_cmp_ps(v0, v_thr, _CMP_GT_OQ));
        let c1 = _mm256_castps_si256(_mm256_cmp_ps(v1, v_thr, _CMP_GT_OQ));
        let p0 = _mm_packs_epi32(_mm256_castsi256_si128(c0), _mm256_extracti128_si256(c0, 1));
        let p1 = _mm_packs_epi32(_mm256_castsi256_si128(c1), _mm256_extracti128_si256(c1, 1));
        let mut b16 = _mm_packs_epi16(p0, p1);
        if ONE {
            b16 = _mm_and_si128(b16, ones16);
        }
        unsafe { _mm_storeu_si128(dp.add(i) as *mut __m128i, b16) };
        i += 16;
    }
    gt_mask_f32_scalar::<ABS, ONE>(&src[i..], thr, &mut out[i..]);
}

/// Find the first index `i >= start` with `mask[i] != 0` (or `mask.len()`).
#[inline]
pub(crate) fn find_next_nonzero_u8(mask: &[u8], start: usize) -> usize {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if std::arch::is_x86_feature_detected!("avx2") {
        return unsafe { find_next_nonzero_u8_avx2(mask, start) };
    }
    find_next_nonzero_u8_scalar(mask, start)
}

pub(crate) fn find_next_nonzero_u8_scalar(mask: &[u8], mut i: usize) -> usize {
    let n = mask.len();
    while i < n {
        if mask[i] != 0 {
            return i;
        }
        i += 1;
    }
    n
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn find_next_nonzero_u8_avx2(mask: &[u8], mut i: usize) -> usize {
    let n = mask.len();
    let zero = _mm256_setzero_si256();
    let ptr = mask.as_ptr();
    while i + 32 <= n {
        let v = unsafe { _mm256_loadu_si256(ptr.add(i) as *const __m256i) };
        let nz = !(_mm256_movemask_epi8(_mm256_cmpeq_epi8(v, zero)) as u32);
        if nz != 0 {
            return i + nz.trailing_zeros() as usize;
        }
        i += 32;
    }
    find_next_nonzero_u8_scalar(mask, i)
}

/// Bit-exact `GrayImage::marks` background subtraction row:
/// `diff[x] = half[x] as f32 - bilerp(bg, x, y)` using non-FMA mul+add matching scalar bit-for-bit.
#[allow(clippy::too_many_arguments)]
pub(crate) fn marks_diff_row(
    half_row: &[u8],
    bg_y0: &[f32],
    bg_y1: &[f32],
    x_axis: &BilerpAxis,
    ty: f32,
    out_diff: &mut [f32],
) {
    debug_assert_eq!(half_row.len(), out_diff.len());
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if std::arch::is_x86_feature_detected!("avx2") {
        unsafe { marks_diff_row_avx2(half_row, bg_y0, bg_y1, &x_axis.x0s, &x_axis.x1s, &x_axis.txs, ty, out_diff) };
        return;
    }
    marks_diff_row_scalar(half_row, bg_y0, bg_y1, &x_axis.x0s, &x_axis.x1s, &x_axis.txs, ty, out_diff);
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn marks_diff_row_scalar(
    half_row: &[u8],
    bg_y0: &[f32],
    bg_y1: &[f32],
    x0s: &[u32],
    x1s: &[u32],
    txs: &[f32],
    ty: f32,
    out_diff: &mut [f32],
) {
    let inv_ty = 1.0 - ty;
    for x in 0..out_diff.len() {
        let (x0, x1, tx) = (x0s[x] as usize, x1s[x] as usize, txs[x]);
        let inv_tx = 1.0 - tx;
        let top = bg_y0[x0] * inv_tx + bg_y0[x1] * tx;
        let bot = bg_y1[x0] * inv_tx + bg_y1[x1] * tx;
        out_diff[x] = half_row[x] as f32 - (top * inv_ty + bot * ty);
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn marks_diff_row_avx2(
    half_row: &[u8],
    bg_y0: &[f32],
    bg_y1: &[f32],
    x0s: &[u32],
    x1s: &[u32],
    txs: &[f32],
    ty: f32,
    out_diff: &mut [f32],
) {
    let hw = out_diff.len();
    let (v_one, v_ty, v_inv_ty) = (_mm256_set1_ps(1.0), _mm256_set1_ps(ty), _mm256_set1_ps(1.0 - ty));
    let (p0, p1, hp, dp) = (bg_y0.as_ptr(), bg_y1.as_ptr(), half_row.as_ptr(), out_diff.as_mut_ptr());
    let mut x = 0usize;
    while x + 8 <= hw {
        let idx0 = unsafe { _mm256_loadu_si256(x0s.as_ptr().add(x) as *const __m256i) };
        let idx1 = unsafe { _mm256_loadu_si256(x1s.as_ptr().add(x) as *const __m256i) };
        let v_tx = unsafe { _mm256_loadu_ps(txs.as_ptr().add(x)) };
        let v_inv_tx = _mm256_sub_ps(v_one, v_tx);
        let bg = unsafe {
            bilerp_ps(
                _mm256_i32gather_ps(p0, idx0, 4), _mm256_i32gather_ps(p0, idx1, 4),
                _mm256_i32gather_ps(p1, idx0, 4), _mm256_i32gather_ps(p1, idx1, 4),
                v_tx, v_inv_tx, v_ty, v_inv_ty,
            )
        };
        let hf = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(unsafe { _mm_loadl_epi64(hp.add(x) as *const __m128i) }));
        unsafe { _mm256_storeu_ps(dp.add(x), _mm256_sub_ps(hf, bg)) };
        x += 8;
    }
    if x < hw {
        marks_diff_row_scalar(&half_row[x..], bg_y0, bg_y1, &x0s[x..], &x1s[x..], &txs[x..], ty, &mut out_diff[x..]);
    }
}

/// Bit-exact interior bilinear grayscale row sampling for `snap_to_ink`:
/// computes `gray.sample(top_x[x] + dx[x] * t, top_y[x] + dy[x] * t).round().clamp(0.0, 255.0) as u8`.
/// Caller guarantees every sampled `(px, py)` lies in `[0.5, w - 1.5] x [0.5, h - 1.5]`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn sample_gray_row_interior(
    gray: &[u8],
    w: usize,
    top_x: &[f32],
    top_y: &[f32],
    dx: &[f32],
    dy: &[f32],
    t: f32,
    out: &mut [u8],
) {
    let cw = out.len();
    debug_assert!(top_x.len() >= cw && top_y.len() >= cw && dx.len() >= cw && dy.len() >= cw);
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if std::arch::is_x86_feature_detected!("avx2") {
        unsafe { sample_gray_row_interior_avx2(gray, w, top_x, top_y, dx, dy, t, out) };
        return;
    }
    sample_gray_row_interior_scalar(gray, w, top_x, top_y, dx, dy, t, out);
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn sample_gray_row_interior_scalar(
    gray: &[u8],
    w: usize,
    top_x: &[f32],
    top_y: &[f32],
    dx: &[f32],
    dy: &[f32],
    t: f32,
    out: &mut [u8],
) {
    for (x, dst) in out.iter_mut().enumerate() {
        let (fx, fy) = ((top_x[x] + dx[x] * t) - 0.5, (top_y[x] + dy[x] * t) - 0.5);
        let (x0, y0) = (fx as usize, fy as usize);
        let (tx, ty) = (fx - x0 as f32, fy - y0 as f32);
        let (o0, o1) = (y0 * w + x0, (y0 + 1) * w + x0);
        let top = gray[o0] as f32 * (1.0 - tx) + gray[o0 + 1] as f32 * tx;
        let bot = gray[o1] as f32 * (1.0 - tx) + gray[o1 + 1] as f32 * tx;
        *dst = (top * (1.0 - ty) + bot * ty).round().clamp(0.0, 255.0) as u8;
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn sample_gray_row_interior_avx2(
    gray: &[u8],
    w: usize,
    top_x: &[f32],
    top_y: &[f32],
    dx: &[f32],
    dy: &[f32],
    t: f32,
    out: &mut [u8],
) {
    let cw = out.len();
    let (v_t, v_half, v_one) = (_mm256_set1_ps(t), _mm256_set1_ps(0.5), _mm256_set1_ps(1.0));
    let (v_w, mask_ff) = (_mm256_set1_epi32(w as i32), _mm256_set1_epi32(0xff));
    let (gp, txp, typ, dxp, dyp, dp) = (gray.as_ptr(), top_x.as_ptr(), top_y.as_ptr(), dx.as_ptr(), dy.as_ptr(), out.as_mut_ptr());

    let mut x = 0usize;
    while x + 8 <= cw {
        let px = _mm256_add_ps(unsafe { _mm256_loadu_ps(txp.add(x)) }, _mm256_mul_ps(unsafe { _mm256_loadu_ps(dxp.add(x)) }, v_t));
        let py = _mm256_add_ps(unsafe { _mm256_loadu_ps(typ.add(x)) }, _mm256_mul_ps(unsafe { _mm256_loadu_ps(dyp.add(x)) }, v_t));
        let (fx, fy) = (_mm256_sub_ps(px, v_half), _mm256_sub_ps(py, v_half));
        let (x0, y0) = (_mm256_cvttps_epi32(fx), _mm256_cvttps_epi32(fy));
        let (tx, ty) = (_mm256_sub_ps(fx, _mm256_cvtepi32_ps(x0)), _mm256_sub_ps(fy, _mm256_cvtepi32_ps(y0)));
        let (inv_tx, inv_ty) = (_mm256_sub_ps(v_one, tx), _mm256_sub_ps(v_one, ty));

        let mut offs = [0i32; 8];
        unsafe { _mm256_storeu_si256(offs.as_mut_ptr() as *mut __m256i, _mm256_add_epi32(_mm256_mullo_epi32(y0, v_w), x0)) };
        let (mut pair0, mut pair1) = ([0i32; 8], [0i32; 8]);
        for i in 0..8 {
            let o = offs[i] as usize;
            pair0[i] = unsafe { std::ptr::read_unaligned(gp.add(o) as *const u16) } as i32;
            pair1[i] = unsafe { std::ptr::read_unaligned(gp.add(o + w) as *const u16) } as i32;
        }
        let g0 = unsafe { _mm256_loadu_si256(pair0.as_ptr() as *const __m256i) };
        let g1 = unsafe { _mm256_loadu_si256(pair1.as_ptr() as *const __m256i) };
        let val = unsafe {
            bilerp_ps(
                _mm256_cvtepi32_ps(_mm256_and_si256(g0, mask_ff)),
                _mm256_cvtepi32_ps(_mm256_srli_epi32(g0, 8)),
                _mm256_cvtepi32_ps(_mm256_and_si256(g1, mask_ff)),
                _mm256_cvtepi32_ps(_mm256_srli_epi32(g1, 8)),
                tx, inv_tx, ty, inv_ty,
            )
        };
        // Exact round-half-away-from-zero matching `f32::round()` on `[0.0, 255.0]`.
        let fl = _mm256_floor_ps(val);
        let bump = _mm256_and_ps(_mm256_cmp_ps(_mm256_sub_ps(val, fl), v_half, _CMP_GE_OQ), v_one);
        let rounded = _mm256_min_epi32(_mm256_cvttps_epi32(_mm256_add_ps(fl, bump)), mask_ff);
        unsafe { store_u32x8_as_u8x8(rounded, dp.add(x)) };
        x += 8;
    }
    if x < cw {
        sample_gray_row_interior_scalar(gray, w, &top_x[x..], &top_y[x..], &dx[x..], &dy[x..], t, &mut out[x..]);
    }
}

/// Bit-exact ink pixel count in a grayscale crop row (`v <= thr` if `ink_dark`, else `v > thr`).
#[inline]
pub(crate) fn count_ink_row(row: &[u8], thr: u8, ink_dark: bool) -> usize {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if std::arch::is_x86_feature_detected!("avx2") {
        return unsafe { count_ink_row_avx2(row, thr, ink_dark) };
    }
    count_ink_row_scalar(row, thr, ink_dark)
}

pub(crate) fn count_ink_row_scalar(row: &[u8], thr: u8, ink_dark: bool) -> usize {
    if ink_dark { row.iter().filter(|&&v| v <= thr).count() } else { row.iter().filter(|&&v| v > thr).count() }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn count_ink_row_avx2(row: &[u8], thr: u8, ink_dark: bool) -> usize {
    let (n, ptr) = (row.len(), row.as_ptr());
    let (bias, v_thr_s) = (_mm256_set1_epi8(-128i8), _mm256_set1_epi8((thr ^ 0x80) as i8));
    let (mut total, mut i) = (0usize, 0usize);
    while i + 32 <= n {
        let v = _mm256_xor_si256(unsafe { _mm256_loadu_si256(ptr.add(i) as *const __m256i) }, bias);
        total += (_mm256_movemask_epi8(_mm256_cmpgt_epi8(v, v_thr_s)) as u32).count_ones() as usize;
        i += 32;
    }
    total += count_ink_row_scalar(&row[i..], thr, false);
    if ink_dark { n - total } else { total }
}

/// Bit-exact column-ink OR accumulation: sets `dst[x] |= 1` wherever `row[x]` is ink.
#[inline]
pub(crate) fn or_ink_row(row: &[u8], thr: u8, ink_dark: bool, dst: &mut [u8]) {
    debug_assert_eq!(row.len(), dst.len());
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if std::arch::is_x86_feature_detected!("avx2") {
        unsafe { or_ink_row_avx2(row, thr, ink_dark, dst) };
        return;
    }
    or_ink_row_scalar(row, thr, ink_dark, dst);
}

pub(crate) fn or_ink_row_scalar(row: &[u8], thr: u8, ink_dark: bool, dst: &mut [u8]) {
    for (d, &v) in dst.iter_mut().zip(row.iter()) {
        if if ink_dark { v <= thr } else { v > thr } {
            *d = 1;
        }
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn or_ink_row_avx2(row: &[u8], thr: u8, ink_dark: bool, dst: &mut [u8]) {
    let (n, sp, dp) = (row.len(), row.as_ptr(), dst.as_mut_ptr());
    let (bias, v_thr_s) = (_mm256_set1_epi8(-128i8), _mm256_set1_epi8((thr ^ 0x80) as i8));
    let (ones, all_ones) = (_mm256_set1_epi8(1), _mm256_set1_epi8(-1));
    let mut i = 0usize;
    while i + 32 <= n {
        let v = _mm256_xor_si256(unsafe { _mm256_loadu_si256(sp.add(i) as *const __m256i) }, bias);
        let gt = _mm256_cmpgt_epi8(v, v_thr_s);
        let bit = _mm256_and_si256(if ink_dark { _mm256_xor_si256(gt, all_ones) } else { gt }, ones);
        let cur = unsafe { _mm256_loadu_si256(dp.add(i) as *const __m256i) };
        unsafe { _mm256_storeu_si256(dp.add(i) as *mut __m256i, _mm256_or_si256(cur, bit)) };
        i += 32;
    }
    or_ink_row_scalar(&row[i..], thr, ink_dark, &mut dst[i..]);
}

// ---------- Direct-Resize Stem SIMD Helpers (bit-exact with scalar oracles) ----------

/// Check whether all `pixels` RGBA8 pixels in `rgba` have `alpha == 255`.
#[cfg(feature = "paddle")]
#[inline]
pub(crate) fn rgba_row_is_opaque(rgba: &[u8], pixels: usize) -> bool {
    debug_assert!(rgba.len() >= pixels * 4);
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if pixels >= 8 && std::arch::is_x86_feature_detected!("avx2") {
        return unsafe { rgba_row_is_opaque_avx2(rgba, pixels) };
    }
    rgba_row_is_opaque_scalar(rgba, pixels)
}

#[cfg(feature = "paddle")]
#[inline]
pub(crate) fn rgba_row_is_opaque_scalar(rgba: &[u8], pixels: usize) -> bool {
    (0..pixels).all(|i| rgba[i * 4 + 3] == 255)
}

#[cfg(all(feature = "paddle", any(target_arch = "x86", target_arch = "x86_64")))]
#[target_feature(enable = "avx2")]
unsafe fn rgba_row_is_opaque_avx2(rgba: &[u8], pixels: usize) -> bool {
    let ptr = rgba.as_ptr();
    let alpha_mask = _mm256_set1_epi32(0xFF00_0000u32 as i32);
    let (mut acc, mut i) = (alpha_mask, 0usize);
    while i + 32 <= pixels {
        let v0 = unsafe { _mm256_loadu_si256(ptr.add(i * 4) as *const __m256i) };
        let v1 = unsafe { _mm256_loadu_si256(ptr.add((i + 8) * 4) as *const __m256i) };
        let v2 = unsafe { _mm256_loadu_si256(ptr.add((i + 16) * 4) as *const __m256i) };
        let v3 = unsafe { _mm256_loadu_si256(ptr.add((i + 24) * 4) as *const __m256i) };
        acc = _mm256_and_si256(acc, _mm256_and_si256(_mm256_and_si256(v0, v1), _mm256_and_si256(v2, v3)));
        i += 32;
    }
    while i + 8 <= pixels {
        acc = _mm256_and_si256(acc, unsafe { _mm256_loadu_si256(ptr.add(i * 4) as *const __m256i) });
        i += 8;
    }
    _mm256_movemask_epi8(_mm256_cmpeq_epi8(acc, alpha_mask)) == -1
        && rgba_row_is_opaque_scalar(&rgba[i * 4..], pixels - i)
}

/// Vertically sum `rows` (`1..=8` opaque RGBA8 slices of `pixels` pixels each) into `out[x] = [sum_r, sum_g, sum_b, sum_a]`.
#[cfg(feature = "paddle")]
#[inline]
pub(crate) fn accumulate_rgba_rows_rgb(rows: &[&[u8]], pixels: usize, out: &mut [[u32; 4]]) {
    debug_assert!(rows.len() <= 8 && out.len() >= pixels);
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if !rows.is_empty() && pixels >= 8 && std::arch::is_x86_feature_detected!("avx2") {
        unsafe { accumulate_rgba_rows_rgb_avx2(rows, pixels, out) };
        return;
    }
    accumulate_rgba_rows_rgb_scalar(rows, pixels, out);
}

#[cfg(feature = "paddle")]
pub(crate) fn accumulate_rgba_rows_rgb_scalar(rows: &[&[u8]], pixels: usize, out: &mut [[u32; 4]]) {
    out[..pixels].fill([0; 4]);
    for row in rows {
        for (x, slot) in out.iter_mut().enumerate().take(pixels) {
            let o = x * 4;
            for c in 0..4 {
                slot[c] += row[o + c] as u32;
            }
        }
    }
}

#[cfg(all(feature = "paddle", any(target_arch = "x86", target_arch = "x86_64")))]
#[target_feature(enable = "avx2")]
unsafe fn accumulate_rgba_rows_rgb_avx2(rows: &[&[u8]], pixels: usize, out: &mut [[u32; 4]]) {
    let (zero, dp) = (_mm256_setzero_si256(), out.as_mut_ptr() as *mut i32);
    let mut x = 0usize;
    while x + 8 <= pixels {
        let (mut s_lo, mut s_hi) = (_mm256_setzero_si256(), _mm256_setzero_si256());
        let byte_off = x * 4;
        for row in rows {
            let v = unsafe { _mm256_loadu_si256(row.as_ptr().add(byte_off) as *const __m256i) };
            s_lo = _mm256_add_epi16(s_lo, _mm256_unpacklo_epi8(v, zero));
            s_hi = _mm256_add_epi16(s_hi, _mm256_unpackhi_epi8(v, zero));
        }
        let p = [
            _mm256_unpacklo_epi16(s_lo, zero), _mm256_unpackhi_epi16(s_lo, zero),
            _mm256_unpacklo_epi16(s_hi, zero), _mm256_unpackhi_epi16(s_hi, zero),
        ];
        unsafe {
            let d = dp.add(x * 4);
            for (k, &v) in p.iter().enumerate() {
                _mm_storeu_si128(d.add(k * 4) as *mut __m128i, _mm256_castsi256_si128(v));
                _mm_storeu_si128(d.add((k + 4) * 4) as *mut __m128i, _mm256_extracti128_si256(v, 1));
            }
        }
        x += 8;
    }
    if x < pixels {
        out[x..pixels].fill([0; 4]);
        for row in rows {
            for (xi, slot) in out[x..pixels].iter_mut().enumerate() {
                let o = (x + xi) * 4;
                for c in 0..4 { slot[c] += row[o + c] as u32; }
            }
        }
    }
}


