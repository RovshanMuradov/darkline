//! Bit-exact SIMD preprocessing and postprocessing kernels with portable scalar oracles.
//!
//! Every kernel keeps its exact scalar oracle intact as both the cross-platform fallback and
//! `checkasm` ground truth, with runtime CPU dispatch on x86/x86_64.

/// Bit-exact sum of a 16-byte row slice (for `16x16` block mean in `GrayImage::marks`).
#[inline]
pub(crate) fn sum_u8_16(slice: &[u8]) -> u32 {
    debug_assert!(slice.len() >= 16);
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if std::arch::is_x86_feature_detected!("sse2") {
        // SAFETY: SSE2 is baseline on x86_64 and checked on x86; `slice.len() >= 16`.
        return unsafe { sum_u8_16_sse2(slice) };
    }
    sum_u8_16_scalar(slice)
}

#[inline]
pub(crate) fn sum_u8_16_scalar(slice: &[u8]) -> u32 {
    slice[..16].iter().map(|&v| v as u32).sum()
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "sse2")]
unsafe fn sum_u8_16_sse2(slice: &[u8]) -> u32 {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let v = unsafe { _mm_loadu_si128(slice.as_ptr() as *const __m128i) };
    let sad = _mm_sad_epu8(v, _mm_setzero_si128());
    let hi = _mm_unpackhi_epi64(sad, sad);
    _mm_cvtsi128_si32(_mm_add_epi64(sad, hi)) as u32
}

/// Bit-exact threshold mask `out[i] = (diff[i].abs() > thr) as u8`.
#[inline]
pub(crate) fn abs_gt_mask_f32(diff: &[f32], thr: f32, out: &mut [u8]) {
    debug_assert_eq!(diff.len(), out.len());
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 verified at runtime; lengths match.
        unsafe { abs_gt_mask_f32_avx2(diff, thr, out) };
        return;
    }
    abs_gt_mask_f32_scalar(diff, thr, out);
}

pub(crate) fn abs_gt_mask_f32_scalar(diff: &[f32], thr: f32, out: &mut [u8]) {
    for (o, &d) in out.iter_mut().zip(diff.iter()) {
        *o = u8::from(d.abs() > thr);
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn abs_gt_mask_f32_avx2(diff: &[f32], thr: f32, out: &mut [u8]) {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let n = diff.len();
    let v_thr = _mm256_set1_ps(thr);
    let abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fff_ffffu32 as i32));
    let ones = _mm256_set1_epi32(1);
    let pack_shuf = _mm256_setr_epi8(
        0, 4, 8, 12, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
        0, 4, 8, 12, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
    );
    let sp = diff.as_ptr();
    let dp = out.as_mut_ptr();
    let mut i = 0usize;
    while i + 8 <= n {
        let v = _mm256_and_ps(unsafe { _mm256_loadu_ps(sp.add(i)) }, abs_mask);
        let cmp = _mm256_castps_si256(_mm256_cmp_ps(v, v_thr, _CMP_GT_OQ));
        let bit = _mm256_and_si256(cmp, ones);
        let packed = _mm256_shuffle_epi8(bit, pack_shuf);
        let lo = _mm256_castsi256_si128(packed);
        let hi = _mm256_extracti128_si256(packed, 1);
        unsafe { _mm_storel_epi64(dp.add(i) as *mut __m128i, _mm_unpacklo_epi32(lo, hi)) };
        i += 8;
    }
    while i < n {
        out[i] = u8::from(diff[i].abs() > thr);
        i += 1;
    }
}

/// Find the first index `i >= start` with `mask[i] != 0` (or `mask.len()`).
#[inline]
pub(crate) fn find_next_nonzero_u8(mask: &[u8], start: usize) -> usize {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 verified at runtime.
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
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let n = mask.len();
    let zero = _mm256_setzero_si256();
    let ptr = mask.as_ptr();
    while i + 32 <= n {
        let v = unsafe { _mm256_loadu_si256(ptr.add(i) as *const __m256i) };
        let eq = _mm256_movemask_epi8(_mm256_cmpeq_epi8(v, zero)) as u32;
        let nz = !eq;
        if nz != 0 {
            return i + nz.trailing_zeros() as usize;
        }
        i += 32;
    }
    while i < n {
        if mask[i] != 0 {
            return i;
        }
        i += 1;
    }
    n
}

/// Bit-exact `GrayImage::marks` background subtraction row:
/// `diff[x] = half[x] as f32 - bilerp(bg, x, y)` using non-FMA mul+add matching scalar bit-for-bit.
#[allow(clippy::too_many_arguments)]
pub(crate) fn marks_diff_row(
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
    debug_assert_eq!(half_row.len(), hw);
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 verified at runtime; lengths match and `x0s/x1s` are in bounds of `bg_y0/bg_y1`.
        unsafe { marks_diff_row_avx2(half_row, bg_y0, bg_y1, x0s, x1s, txs, ty, out_diff) };
        return;
    }
    marks_diff_row_scalar(half_row, bg_y0, bg_y1, x0s, x1s, txs, ty, out_diff);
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
        let x0 = x0s[x] as usize;
        let x1 = x1s[x] as usize;
        let tx = txs[x];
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
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let hw = out_diff.len();
    let v_one = _mm256_set1_ps(1.0);
    let v_ty = _mm256_set1_ps(ty);
    let v_inv_ty = _mm256_set1_ps(1.0 - ty);
    let p0 = bg_y0.as_ptr();
    let p1 = bg_y1.as_ptr();
    let hp = half_row.as_ptr();
    let dp = out_diff.as_mut_ptr();

    let mut x = 0usize;
    while x + 8 <= hw {
        let idx0 = unsafe { _mm256_loadu_si256(x0s.as_ptr().add(x) as *const __m256i) };
        let idx1 = unsafe { _mm256_loadu_si256(x1s.as_ptr().add(x) as *const __m256i) };
        let v_tx = unsafe { _mm256_loadu_ps(txs.as_ptr().add(x)) };
        let v_inv_tx = _mm256_sub_ps(v_one, v_tx);

        let b00 = unsafe { _mm256_i32gather_ps(p0, idx0, 4) };
        let b01 = unsafe { _mm256_i32gather_ps(p0, idx1, 4) };
        let b10 = unsafe { _mm256_i32gather_ps(p1, idx0, 4) };
        let b11 = unsafe { _mm256_i32gather_ps(p1, idx1, 4) };

        let top = _mm256_add_ps(_mm256_mul_ps(b00, v_inv_tx), _mm256_mul_ps(b01, v_tx));
        let bot = _mm256_add_ps(_mm256_mul_ps(b10, v_inv_tx), _mm256_mul_ps(b11, v_tx));
        let bg = _mm256_add_ps(_mm256_mul_ps(top, v_inv_ty), _mm256_mul_ps(bot, v_ty));

        let raw = unsafe { _mm_loadl_epi64(hp.add(x) as *const __m128i) };
        let hf = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(raw));
        let d = _mm256_sub_ps(hf, bg);
        unsafe { _mm256_storeu_ps(dp.add(x), d) };
        x += 8;
    }
    if x < hw {
        marks_diff_row_scalar(
            &half_row[x..],
            bg_y0,
            bg_y1,
            &x0s[x..],
            &x1s[x..],
            &txs[x..],
            ty,
            &mut out_diff[x..],
        );
    }
}

/// Bit-exact interior bilinear grayscale row sampling for `snap_to_ink`:
/// computes `gray.sample(top_x[x] + dx[x] * t, top_y[x] + dy[x] * t).round().clamp(0.0, 255.0) as u8`.
/// Caller guarantees every sampled `(px, py)` lies in `[0.5, w - 1.5] x [0.5, h - 1.5]` so 2-byte
/// loads at `y0 * w + x0` and `(y0 + 1) * w + x0` never read past `gray.len()`.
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
        // SAFETY: AVX2 verified at runtime; caller guarantees interior bounds.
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
        let fx = (top_x[x] + dx[x] * t) - 0.5;
        let fy = (top_y[x] + dy[x] * t) - 0.5;
        let x0 = fx as usize;
        let y0 = fy as usize;
        let tx = fx - x0 as f32;
        let ty = fy - y0 as f32;
        let o0 = y0 * w + x0;
        let o1 = o0 + w;
        let top = gray[o0] as f32 * (1.0 - tx) + gray[o0 + 1] as f32 * tx;
        let bot = gray[o1] as f32 * (1.0 - tx) + gray[o1 + 1] as f32 * tx;
        let val = top * (1.0 - ty) + bot * ty;
        *dst = val.round().clamp(0.0, 255.0) as u8;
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
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let cw = out.len();
    let v_t = _mm256_set1_ps(t);
    let v_half = _mm256_set1_ps(0.5);
    let v_one = _mm256_set1_ps(1.0);
    let v_w = _mm256_set1_epi32(w as i32);
    let mask_ff = _mm256_set1_epi32(0xff);
    let pack_shuf = _mm256_setr_epi8(
        0, 4, 8, 12, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
        0, 4, 8, 12, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
    );

    let gp = gray.as_ptr();
    let txp = top_x.as_ptr();
    let typ = top_y.as_ptr();
    let dxp = dx.as_ptr();
    let dyp = dy.as_ptr();
    let dp = out.as_mut_ptr();

    let mut x = 0usize;
    while x + 8 <= cw {
        let px = _mm256_add_ps(
            unsafe { _mm256_loadu_ps(txp.add(x)) },
            _mm256_mul_ps(unsafe { _mm256_loadu_ps(dxp.add(x)) }, v_t),
        );
        let py = _mm256_add_ps(
            unsafe { _mm256_loadu_ps(typ.add(x)) },
            _mm256_mul_ps(unsafe { _mm256_loadu_ps(dyp.add(x)) }, v_t),
        );
        let fx = _mm256_sub_ps(px, v_half);
        let fy = _mm256_sub_ps(py, v_half);
        let x0 = _mm256_cvttps_epi32(fx);
        let y0 = _mm256_cvttps_epi32(fy);
        let tx = _mm256_sub_ps(fx, _mm256_cvtepi32_ps(x0));
        let ty = _mm256_sub_ps(fy, _mm256_cvtepi32_ps(y0));
        let inv_tx = _mm256_sub_ps(v_one, tx);
        let inv_ty = _mm256_sub_ps(v_one, ty);

        // 8 scalar 16-bit loads outperform microcoded `vpgatherdd` on Zen 3 and never read past row+1.
        let o0_v = _mm256_add_epi32(_mm256_mullo_epi32(y0, v_w), x0);
        let mut offs = [0i32; 8];
        unsafe { _mm256_storeu_si256(offs.as_mut_ptr() as *mut __m256i, o0_v) };
        let mut pair0 = [0i32; 8];
        let mut pair1 = [0i32; 8];
        for i in 0..8 {
            let o = offs[i] as usize;
            // SAFETY: interior bounds guarantee `o + 1 < gray.len()` and `o + w + 1 < gray.len()`.
            pair0[i] = unsafe { std::ptr::read_unaligned(gp.add(o) as *const u16) } as i32;
            pair1[i] = unsafe { std::ptr::read_unaligned(gp.add(o + w) as *const u16) } as i32;
        }
        let g0 = unsafe { _mm256_loadu_si256(pair0.as_ptr() as *const __m256i) };
        let g1 = unsafe { _mm256_loadu_si256(pair1.as_ptr() as *const __m256i) };

        let p00 = _mm256_cvtepi32_ps(_mm256_and_si256(g0, mask_ff));
        let p10 = _mm256_cvtepi32_ps(_mm256_and_si256(_mm256_srli_epi32(g0, 8), mask_ff));
        let p01 = _mm256_cvtepi32_ps(_mm256_and_si256(g1, mask_ff));
        let p11 = _mm256_cvtepi32_ps(_mm256_and_si256(_mm256_srli_epi32(g1, 8), mask_ff));

        let top = _mm256_add_ps(_mm256_mul_ps(p00, inv_tx), _mm256_mul_ps(p10, tx));
        let bot = _mm256_add_ps(_mm256_mul_ps(p01, inv_tx), _mm256_mul_ps(p11, tx));
        let val = _mm256_add_ps(_mm256_mul_ps(top, inv_ty), _mm256_mul_ps(bot, ty));

        // Exact round-half-away-from-zero matching `f32::round()` on `[0.0, 255.0]`.
        let fl = _mm256_floor_ps(val);
        let frac = _mm256_sub_ps(val, fl);
        let bump = _mm256_and_ps(_mm256_cmp_ps(frac, v_half, _CMP_GE_OQ), v_one);
        let rounded = _mm256_min_epi32(_mm256_cvttps_epi32(_mm256_add_ps(fl, bump)), mask_ff);

        let packed = _mm256_shuffle_epi8(rounded, pack_shuf);
        let lo = _mm256_castsi256_si128(packed);
        let hi = _mm256_extracti128_si256(packed, 1);
        unsafe { _mm_storel_epi64(dp.add(x) as *mut __m128i, _mm_unpacklo_epi32(lo, hi)) };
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
        // SAFETY: AVX2 verified at runtime.
        return unsafe { count_ink_row_avx2(row, thr, ink_dark) };
    }
    count_ink_row_scalar(row, thr, ink_dark)
}

pub(crate) fn count_ink_row_scalar(row: &[u8], thr: u8, ink_dark: bool) -> usize {
    if ink_dark {
        row.iter().filter(|&&v| v <= thr).count()
    } else {
        row.iter().filter(|&&v| v > thr).count()
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn count_ink_row_avx2(row: &[u8], thr: u8, ink_dark: bool) -> usize {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let n = row.len();
    let ptr = row.as_ptr();
    // Unsigned compare via XOR 0x80 into signed `i8` domain: `a > b` iff `(a^0x80) >_s (b^0x80)`.
    let bias = _mm256_set1_epi8(-128i8);
    let v_thr_s = _mm256_set1_epi8((thr ^ 0x80) as i8);
    let mut total = 0usize;
    let mut i = 0usize;
    while i + 32 <= n {
        let v = _mm256_xor_si256(unsafe { _mm256_loadu_si256(ptr.add(i) as *const __m256i) }, bias);
        let gt_mask = _mm256_movemask_epi8(_mm256_cmpgt_epi8(v, v_thr_s)) as u32;
        let bits = if ink_dark { !gt_mask } else { gt_mask };
        total += bits.count_ones() as usize;
        i += 32;
    }
    total + count_ink_row_scalar(&row[i..], thr, ink_dark)
}

/// Bit-exact column-ink OR accumulation: sets `dst[x] |= 1` wherever `row[x]` is ink.
#[inline]
pub(crate) fn or_ink_row(row: &[u8], thr: u8, ink_dark: bool, dst: &mut [u8]) {
    debug_assert_eq!(row.len(), dst.len());
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 verified at runtime; slices have equal length.
        unsafe { or_ink_row_avx2(row, thr, ink_dark, dst) };
        return;
    }
    or_ink_row_scalar(row, thr, ink_dark, dst);
}

pub(crate) fn or_ink_row_scalar(row: &[u8], thr: u8, ink_dark: bool, dst: &mut [u8]) {
    if ink_dark {
        for (d, &v) in dst.iter_mut().zip(row.iter()) {
            if v <= thr {
                *d = 1;
            }
        }
    } else {
        for (d, &v) in dst.iter_mut().zip(row.iter()) {
            if v > thr {
                *d = 1;
            }
        }
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn or_ink_row_avx2(row: &[u8], thr: u8, ink_dark: bool, dst: &mut [u8]) {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let n = row.len();
    let sp = row.as_ptr();
    let dp = dst.as_mut_ptr();
    let bias = _mm256_set1_epi8(-128i8);
    let v_thr_s = _mm256_set1_epi8((thr ^ 0x80) as i8);
    let ones = _mm256_set1_epi8(1);
    let all_ones = _mm256_set1_epi8(-1);
    let mut i = 0usize;
    while i + 32 <= n {
        let v = _mm256_xor_si256(unsafe { _mm256_loadu_si256(sp.add(i) as *const __m256i) }, bias);
        let gt = _mm256_cmpgt_epi8(v, v_thr_s);
        let mask = if ink_dark { _mm256_xor_si256(gt, all_ones) } else { gt };
        let bit = _mm256_and_si256(mask, ones);
        let cur = unsafe { _mm256_loadu_si256(dp.add(i) as *const __m256i) };
        unsafe { _mm256_storeu_si256(dp.add(i) as *mut __m256i, _mm256_or_si256(cur, bit)) };
        i += 32;
    }
    or_ink_row_scalar(&row[i..], thr, ink_dark, &mut dst[i..]);
}

/// Fast AVX2 sum of a contiguous `f32` slice (used by analytical scanline `quad_mean_score`).
#[cfg(feature = "paddle")]
#[inline]
pub(crate) fn sum_f32_slice(xs: &[f32]) -> f32 {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if xs.len() >= 16 && std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 verified at runtime.
        return unsafe { sum_f32_slice_avx2(xs) };
    }
    sum_f32_slice_scalar(xs)
}

#[cfg(feature = "paddle")]
#[inline]
pub(crate) fn sum_f32_slice_scalar(xs: &[f32]) -> f32 {
    let mut s = 0.0f32;
    for &v in xs {
        s += v;
    }
    s
}

#[cfg(all(feature = "paddle", any(target_arch = "x86", target_arch = "x86_64")))]
#[target_feature(enable = "avx2")]
unsafe fn sum_f32_slice_avx2(xs: &[f32]) -> f32 {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let n = xs.len();
    let p = xs.as_ptr();
    let mut a0 = _mm256_setzero_ps();
    let mut a1 = _mm256_setzero_ps();
    let mut a2 = _mm256_setzero_ps();
    let mut a3 = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 32 <= n {
        a0 = _mm256_add_ps(a0, unsafe { _mm256_loadu_ps(p.add(i)) });
        a1 = _mm256_add_ps(a1, unsafe { _mm256_loadu_ps(p.add(i + 8)) });
        a2 = _mm256_add_ps(a2, unsafe { _mm256_loadu_ps(p.add(i + 16)) });
        a3 = _mm256_add_ps(a3, unsafe { _mm256_loadu_ps(p.add(i + 24)) });
        i += 32;
    }
    let mut acc = _mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3));
    while i + 8 <= n {
        acc = _mm256_add_ps(acc, unsafe { _mm256_loadu_ps(p.add(i)) });
        i += 8;
    }
    let lo = _mm256_castps256_ps128(acc);
    let hi = _mm256_extractf128_ps(acc, 1);
    let s4 = _mm_add_ps(lo, hi);
    let s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
    let s1 = _mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 0x55));
    let mut sum = _mm_cvtss_f32(s1);
    while i < n {
        sum += unsafe { *p.add(i) };
        i += 1;
    }
    sum
}

// ---------- Direct-Resize Stem SIMD Helpers (bit-exact with scalar oracles) ----------

/// Check whether all `pixels` RGBA8 pixels in `rgba` have `alpha == 255`.
#[cfg(feature = "paddle")]
#[inline]
pub(crate) fn rgba_row_is_opaque(rgba: &[u8], pixels: usize) -> bool {
    debug_assert!(rgba.len() >= pixels * 4);
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if pixels >= 8 && std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 verified at runtime; `rgba.len() >= pixels * 4`.
        return unsafe { rgba_row_is_opaque_avx2(rgba, pixels) };
    }
    rgba_row_is_opaque_scalar(rgba, pixels)
}

#[cfg(feature = "paddle")]
#[inline]
pub(crate) fn rgba_row_is_opaque_scalar(rgba: &[u8], pixels: usize) -> bool {
    let mut i = 0usize;
    while i < pixels {
        if rgba[i * 4 + 3] != 255 {
            return false;
        }
        i += 1;
    }
    true
}

#[cfg(all(feature = "paddle", any(target_arch = "x86", target_arch = "x86_64")))]
#[target_feature(enable = "avx2")]
unsafe fn rgba_row_is_opaque_avx2(rgba: &[u8], pixels: usize) -> bool {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let ptr = rgba.as_ptr();
    let alpha_mask = _mm256_set1_epi32(0xFF00_0000u32 as i32);
    let mut acc = alpha_mask;
    let mut i = 0usize;
    while i + 32 <= pixels {
        let v0 = unsafe { _mm256_loadu_si256(ptr.add(i * 4) as *const __m256i) };
        let v1 = unsafe { _mm256_loadu_si256(ptr.add((i + 8) * 4) as *const __m256i) };
        let v2 = unsafe { _mm256_loadu_si256(ptr.add((i + 16) * 4) as *const __m256i) };
        let v3 = unsafe { _mm256_loadu_si256(ptr.add((i + 24) * 4) as *const __m256i) };
        acc = _mm256_and_si256(acc, _mm256_and_si256(_mm256_and_si256(v0, v1), _mm256_and_si256(v2, v3)));
        i += 32;
    }
    while i + 8 <= pixels {
        let v = unsafe { _mm256_loadu_si256(ptr.add(i * 4) as *const __m256i) };
        acc = _mm256_and_si256(acc, v);
        i += 8;
    }
    if _mm256_movemask_epi8(_mm256_cmpeq_epi8(_mm256_and_si256(acc, alpha_mask), alpha_mask)) != -1i32 {
        return false;
    }
    while i < pixels {
        if unsafe { *ptr.add(i * 4 + 3) } != 255 {
            return false;
        }
        i += 1;
    }
    true
}

/// Vertically sum `rows` (`1..=8` opaque RGBA8 slices of `pixels` pixels each) into `out[x] = [sum_r, sum_g, sum_b, sum_a]`.
#[cfg(feature = "paddle")]
#[inline]
pub(crate) fn accumulate_rgba_rows_rgb(rows: &[&[u8]], pixels: usize, out: &mut [[u32; 4]]) {
    debug_assert!(rows.len() <= 8);
    debug_assert!(out.len() >= pixels);
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if !rows.is_empty() && pixels >= 8 && std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 verified at runtime; `rows.len() <= 8` so `u16` vertical sums never overflow (`8 * 255 = 2040`).
        unsafe { accumulate_rgba_rows_rgb_avx2(rows, pixels, out) };
        return;
    }
    accumulate_rgba_rows_rgb_scalar(rows, pixels, out);
}

#[cfg(feature = "paddle")]
pub(crate) fn accumulate_rgba_rows_rgb_scalar(rows: &[&[u8]], pixels: usize, out: &mut [[u32; 4]]) {
    for slot in out.iter_mut().take(pixels) {
        *slot = [0; 4];
    }
    for row in rows {
        for (x, slot) in out.iter_mut().enumerate().take(pixels) {
            let o = x * 4;
            slot[0] += row[o] as u32;
            slot[1] += row[o + 1] as u32;
            slot[2] += row[o + 2] as u32;
            slot[3] += row[o + 3] as u32;
        }
    }
}

#[cfg(all(feature = "paddle", any(target_arch = "x86", target_arch = "x86_64")))]
#[target_feature(enable = "avx2")]
unsafe fn accumulate_rgba_rows_rgb_avx2(rows: &[&[u8]], pixels: usize, out: &mut [[u32; 4]]) {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let zero = _mm256_setzero_si256();
    let dp = out.as_mut_ptr() as *mut i32;
    let mut x = 0usize;
    while x + 8 <= pixels {
        let mut s_lo = _mm256_setzero_si256();
        let mut s_hi = _mm256_setzero_si256();
        let byte_off = x * 4;
        for row in rows {
            let v = unsafe { _mm256_loadu_si256(row.as_ptr().add(byte_off) as *const __m256i) };
            // Each 128-bit lane holds 4 pixels = 16 bytes; unpack u8 -> u16 within lanes and add.
            s_lo = _mm256_add_epi16(s_lo, _mm256_unpacklo_epi8(v, zero));
            s_hi = _mm256_add_epi16(s_hi, _mm256_unpackhi_epi8(v, zero));
        }
        // Lane 0 of s_lo has pixels 0,1; Lane 0 of s_hi has pixels 2,3;
        // Lane 1 of s_lo has pixels 4,5; Lane 1 of s_hi has pixels 6,7.
        let p01_lo = _mm256_unpacklo_epi16(s_lo, zero); // lane0: px0, lane1: px4
        let p01_hi = _mm256_unpackhi_epi16(s_lo, zero); // lane0: px1, lane1: px5
        let p23_lo = _mm256_unpacklo_epi16(s_hi, zero); // lane0: px2, lane1: px6
        let p23_hi = _mm256_unpackhi_epi16(s_hi, zero); // lane0: px3, lane1: px7
        unsafe {
            let d = dp.add(x * 4);
            _mm_storeu_si128(d as *mut __m128i, _mm256_castsi256_si128(p01_lo));
            _mm_storeu_si128(d.add(4) as *mut __m128i, _mm256_castsi256_si128(p01_hi));
            _mm_storeu_si128(d.add(8) as *mut __m128i, _mm256_castsi256_si128(p23_lo));
            _mm_storeu_si128(d.add(12) as *mut __m128i, _mm256_castsi256_si128(p23_hi));
            _mm_storeu_si128(d.add(16) as *mut __m128i, _mm256_extracti128_si256(p01_lo, 1));
            _mm_storeu_si128(d.add(20) as *mut __m128i, _mm256_extracti128_si256(p01_hi, 1));
            _mm_storeu_si128(d.add(24) as *mut __m128i, _mm256_extracti128_si256(p23_lo, 1));
            _mm_storeu_si128(d.add(28) as *mut __m128i, _mm256_extracti128_si256(p23_hi, 1));
        }
        x += 8;
    }
    if x < pixels {
        for slot in &mut out[x..pixels] {
            *slot = [0; 4];
        }
        for row in rows {
            for (xi, slot) in out.iter_mut().enumerate().take(pixels).skip(x) {
                let o = xi * 4;
                slot[0] += row[o] as u32;
                slot[1] += row[o + 1] as u32;
                slot[2] += row[o + 2] as u32;
                slot[3] += row[o + 3] as u32;
            }
        }
    }
}

/// Bit-exact non-FMA bilinear upsample of two opaque RGBA8 rows -> `u8` truncation -> ImageNet BGR LUT NHWC.
#[cfg(feature = "paddle")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn bilinear_opaque_bgr_nhwc_row(
    r0: &[u8],
    r1: &[u8],
    x0s: &[u32],
    x1s: &[u32],
    txs: &[f32],
    ty: f32,
    lut: &[[f32; 256]; 3],
    out_bgr: &mut [f32],
) {
    let n = x0s.len();
    debug_assert!(x1s.len() >= n && txs.len() >= n && out_bgr.len() >= n * 3);
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if n >= 8 && std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 (non-FMA!) verified at runtime; indices are guaranteed in-bounds by `ResizePlan`.
        unsafe { bilinear_opaque_bgr_nhwc_row_avx2(r0, r1, x0s, x1s, txs, ty, lut, out_bgr) };
        return;
    }
    bilinear_opaque_bgr_nhwc_row_scalar(r0, r1, x0s, x1s, txs, ty, lut, out_bgr);
}

#[cfg(feature = "paddle")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn bilinear_opaque_bgr_nhwc_row_scalar(
    r0: &[u8],
    r1: &[u8],
    x0s: &[u32],
    x1s: &[u32],
    txs: &[f32],
    ty: f32,
    lut: &[[f32; 256]; 3],
    out_bgr: &mut [f32],
) {
    let lut_b = &lut[0];
    let lut_g = &lut[1];
    let lut_r = &lut[2];
    let omt_y = 1.0 - ty;
    for i in 0..x0s.len() {
        let o0 = x0s[i] as usize * 4;
        let o1 = x1s[i] as usize * 4;
        let tx = txs[i];
        let omt_x = 1.0 - tx;
        let rr = ((r0[o0] as f32 * omt_x + r0[o1] as f32 * tx) * omt_y
            + (r1[o0] as f32 * omt_x + r1[o1] as f32 * tx) * ty) as u8;
        let gg = ((r0[o0 + 1] as f32 * omt_x + r0[o1 + 1] as f32 * tx) * omt_y
            + (r1[o0 + 1] as f32 * omt_x + r1[o1 + 1] as f32 * tx) * ty) as u8;
        let bb = ((r0[o0 + 2] as f32 * omt_x + r0[o1 + 2] as f32 * tx) * omt_y
            + (r1[o0 + 2] as f32 * omt_x + r1[o1 + 2] as f32 * tx) * ty) as u8;
        let d = i * 3;
        out_bgr[d] = lut_b[bb as usize];
        out_bgr[d + 1] = lut_g[gg as usize];
        out_bgr[d + 2] = lut_r[rr as usize];
    }
}

/// Non-FMA AVX2 bilinear upsample so `(p00*omt_x + p10*tx)*omt_y + ...` matches scalar `as u8` bit-for-bit!
#[cfg(all(feature = "paddle", any(target_arch = "x86", target_arch = "x86_64")))]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn bilinear_opaque_bgr_nhwc_row_avx2(
    r0: &[u8],
    r1: &[u8],
    x0s: &[u32],
    x1s: &[u32],
    txs: &[f32],
    ty: f32,
    lut: &[[f32; 256]; 3],
    out_bgr: &mut [f32],
) {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let n = x0s.len();
    let p0 = r0.as_ptr() as *const u32;
    let p1 = r1.as_ptr() as *const u32;
    let lut_b = &lut[0];
    let lut_g = &lut[1];
    let lut_r = &lut[2];
    let v_one = _mm256_set1_ps(1.0);
    let v_ty = _mm256_set1_ps(ty);
    let v_omt_y = _mm256_set1_ps(1.0 - ty);
    let mask_ff = _mm256_set1_epi32(0xff);
    let dp = out_bgr.as_mut_ptr();

    let mut i = 0usize;
    while i + 8 <= n {
        let mut a00 = [0u32; 8];
        let mut a10 = [0u32; 8];
        let mut a01 = [0u32; 8];
        let mut a11 = [0u32; 8];
        for l in 0..8 {
            let i0 = x0s[i + l] as usize;
            let i1 = x1s[i + l] as usize;
            unsafe {
                a00[l] = *p0.add(i0);
                a10[l] = *p0.add(i1);
                a01[l] = *p1.add(i0);
                a11[l] = *p1.add(i1);
            }
        }
        let g00 = unsafe { _mm256_loadu_si256(a00.as_ptr() as *const __m256i) };
        let g10 = unsafe { _mm256_loadu_si256(a10.as_ptr() as *const __m256i) };
        let g01 = unsafe { _mm256_loadu_si256(a01.as_ptr() as *const __m256i) };
        let g11 = unsafe { _mm256_loadu_si256(a11.as_ptr() as *const __m256i) };
        let v_tx = unsafe { _mm256_loadu_ps(txs.as_ptr().add(i)) };
        let v_omt_x = _mm256_sub_ps(v_one, v_tx);

        let bilerp_u8 = |c00: __m256i, c10: __m256i, c01: __m256i, c11: __m256i| -> [i32; 8] {
            let top = _mm256_add_ps(
                _mm256_mul_ps(_mm256_cvtepi32_ps(c00), v_omt_x),
                _mm256_mul_ps(_mm256_cvtepi32_ps(c10), v_tx),
            );
            let bot = _mm256_add_ps(
                _mm256_mul_ps(_mm256_cvtepi32_ps(c01), v_omt_x),
                _mm256_mul_ps(_mm256_cvtepi32_ps(c11), v_tx),
            );
            let val = _mm256_add_ps(_mm256_mul_ps(top, v_omt_y), _mm256_mul_ps(bot, v_ty));
            let mut out = [0i32; 8];
            unsafe { _mm256_storeu_si256(out.as_mut_ptr() as *mut __m256i, _mm256_cvttps_epi32(val)) };
            out
        };

        let rs = bilerp_u8(
            _mm256_and_si256(g00, mask_ff),
            _mm256_and_si256(g10, mask_ff),
            _mm256_and_si256(g01, mask_ff),
            _mm256_and_si256(g11, mask_ff),
        );
        let gs = bilerp_u8(
            _mm256_and_si256(_mm256_srli_epi32::<8>(g00), mask_ff),
            _mm256_and_si256(_mm256_srli_epi32::<8>(g10), mask_ff),
            _mm256_and_si256(_mm256_srli_epi32::<8>(g01), mask_ff),
            _mm256_and_si256(_mm256_srli_epi32::<8>(g11), mask_ff),
        );
        let bs = bilerp_u8(
            _mm256_and_si256(_mm256_srli_epi32::<16>(g00), mask_ff),
            _mm256_and_si256(_mm256_srli_epi32::<16>(g10), mask_ff),
            _mm256_and_si256(_mm256_srli_epi32::<16>(g01), mask_ff),
            _mm256_and_si256(_mm256_srli_epi32::<16>(g11), mask_ff),
        );
        for l in 0..8 {
            unsafe {
                let d = dp.add((i + l) * 3);
                *d = *lut_b.get_unchecked(bs[l] as usize);
                *d.add(1) = *lut_g.get_unchecked(gs[l] as usize);
                *d.add(2) = *lut_r.get_unchecked(rs[l] as usize);
            }
        }
        i += 8;
    }
    if i < n {
        bilinear_opaque_bgr_nhwc_row_scalar(r0, r1, &x0s[i..], &x1s[i..], &txs[i..], ty, lut, &mut out_bgr[i * 3..]);
    }
}
