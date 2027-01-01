//! Bit-exact SIMD preprocessing and postprocessing kernels with portable scalar oracles.
//! Every kernel keeps its exact scalar oracle intact as both fallback and `checkasm` ground truth.
#![allow(clippy::too_many_arguments)]

macro_rules! dispatch_avx2 {
    ($avx2:expr, $scalar:expr) => {{
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        if std::arch::is_x86_feature_detected!("avx2") { return unsafe { $avx2 }; }
        $scalar
    }};
}

// ---------- Bit-exact dispatchers & portable scalar oracles ----------

/// Bit-exact NaN-safe threshold mask (`ABS`: `v.abs() > thr` else `v > thr`; `ONE`: `1`/`0` else `0xFF`/`0x00`).
#[inline(never)]
pub(crate) fn gt_mask_f32<const ABS: bool, const ONE: bool>(src: &[f32], thr: f32, out: &mut [u8]) {
    assert_eq!(src.len(), out.len());
    dispatch_avx2!(avx2::gt_mask_f32::<ABS, ONE>(src, thr, out), gt_mask_f32_scalar::<ABS, ONE>(src, thr, out))
}

#[inline(never)]
pub(crate) fn gt_mask_f32_scalar<const ABS: bool, const ONE: bool>(src: &[f32], thr: f32, out: &mut [u8]) {
    let on = if ONE { 1u8 } else { 0xFFu8 };
    for (o, &v) in out.iter_mut().zip(src) { *o = if (if ABS { v.abs() } else { v }) > thr { on } else { 0 }; }
}

/// Find the first index `i >= start` with `mask[i] != 0` (or `mask.len()`).
#[inline(never)]
pub(crate) fn find_next_nonzero_u8(mask: &[u8], start: usize) -> usize {
    dispatch_avx2!(avx2::find_next_nonzero_u8(mask, start), find_next_nonzero_u8_scalar(mask, start))
}

#[inline(never)]
pub(crate) fn find_next_nonzero_u8_scalar(mask: &[u8], mut i: usize) -> usize {
    while i < mask.len() && mask[i] == 0 { i += 1; }
    i
}

/// 8-connected DFS flood-fill from `start` over a `w x h` nonzero mask, clearing visited pixels.
#[inline]
pub(crate) fn flood_component_8(mask: &mut [u8], w: usize, h: usize, start: usize, stack: &mut Vec<(u32, u32)>, mut visit: impl FnMut(usize, usize, usize)) {
    assert_eq!(mask.len(), w * h);
    mask[start] = 0;
    stack.clear();
    stack.push(((start % w) as u32, (start / w) as u32));
    while let Some((xu, yu)) = stack.pop() {
        let (x, y) = (xu as usize, yu as usize);
        visit(x, y, y * w + x);
        let (nx0, nx1) = (x.saturating_sub(1), (x + 1).min(w - 1));
        for ny in y.saturating_sub(1)..=(y + 1).min(h - 1) {
            for (dx, m) in mask[ny * w + nx0..=ny * w + nx1].iter_mut().enumerate() {
                if *m != 0 { *m = 0; stack.push(((nx0 + dx) as u32, ny as u32)); }
            }
        }
    }
}

/// Bit-exact `GrayImage::marks` background subtraction row (`B = 16`, `0.0625 = 2^-4` exact).
#[inline(never)]
pub(crate) fn marks_diff_row(half_row: &[u8], bg_y0: &[f32], bg_y1: &[f32], ty: f32, out_diff: &mut [f32]) {
    assert!(half_row.len() == out_diff.len() && !bg_y0.is_empty() && bg_y0.len() == bg_y1.len());
    if out_diff.len() <= (1 << 23) {
        dispatch_avx2!(avx2::marks_diff_row(half_row, bg_y0, bg_y1, ty, out_diff), marks_diff_row_scalar(half_row, bg_y0, bg_y1, ty, out_diff))
    } else { marks_diff_row_scalar(half_row, bg_y0, bg_y1, ty, out_diff) }
}

pub(crate) fn marks_diff_row_scalar(half_row: &[u8], bg_y0: &[f32], bg_y1: &[f32], ty: f32, out_diff: &mut [f32]) {
    marks_diff_range_scalar(0, half_row, bg_y0, bg_y1, ty, out_diff);
}

#[inline(never)]
fn marks_diff_range_scalar(x_off: usize, half_row: &[u8], bg_y0: &[f32], bg_y1: &[f32], ty: f32, out_diff: &mut [f32]) {
    let (last, inv_ty) = (bg_y0.len() - 1, 1.0 - ty);
    for (i, (&h, d)) in half_row.iter().zip(out_diff).enumerate() {
        let fx = (((x_off + i) as f32 + 0.5) * 0.0625 - 0.5).clamp(0.0, last as f32);
        let (x0, x1) = ((fx as usize).min(last), ((fx as usize).min(last) + 1).min(last));
        let (tx, inv_tx) = (fx - x0 as f32, 1.0 - (fx - x0 as f32));
        let (top, bot) = (bg_y0[x0] * inv_tx + bg_y0[x1] * tx, bg_y1[x0] * inv_tx + bg_y1[x1] * tx);
        *d = h as f32 - (top * inv_ty + bot * ty);
    }
}

/// Bit-exact interior bilinear grayscale row sampling for `snap_to_ink` (`(px, py)` in `[0.5, w-1.5] x [0.5, h-1.5]`).
#[inline(never)]
pub(crate) fn sample_gray_row_interior(gray: &[u8], w: usize, rays: [&[f32]; 4], t: f32, out: &mut [u8]) {
    debug_assert!(rays.iter().all(|r| r.len() >= out.len()));
    dispatch_avx2!(avx2::sample_gray_row_interior(gray, w, rays, t, out), sample_gray_row_interior_scalar(gray, w, rays, t, out))
}

#[inline(never)]
pub(crate) fn sample_gray_row_interior_scalar(gray: &[u8], w: usize, rays: [&[f32]; 4], t: f32, out: &mut [u8]) {
    let [top_x, top_y, dx, dy] = rays;
    for (x, dst) in out.iter_mut().enumerate() {
        let (fx, fy) = ((top_x[x] + dx[x] * t) - 0.5, (top_y[x] + dy[x] * t) - 0.5);
        let (x0, y0) = (fx as usize, fy as usize);
        let (tx, ty, o0, o1) = (fx - x0 as f32, fy - y0 as f32, y0 * w + x0, (y0 + 1) * w + x0);
        let top = gray[o0] as f32 * (1.0 - tx) + gray[o0 + 1] as f32 * tx;
        let bot = gray[o1] as f32 * (1.0 - tx) + gray[o1 + 1] as f32 * tx;
        *dst = (top * (1.0 - ty) + bot * ty).round().clamp(0.0, 255.0) as u8;
    }
}

/// Vertically sum `1..=8` RGBA8 slices into `out[x] = [sum_r, sum_g, sum_b, sum_a]`, returning `false` if any `alpha != 255`.
#[cfg(feature = "paddle")]
#[inline(never)]
pub(crate) fn accumulate_rgba_rows_if_opaque(rows: &[&[u8]], pixels: usize, out: &mut [[u32; 4]]) -> bool {
    assert!(rows.len() <= 8 && out.len() >= pixels && rows.iter().all(|r| r.len() >= pixels * 4));
    if !rows.is_empty() && pixels >= 8 {
        dispatch_avx2!(avx2::accumulate_rgba_rows_if_opaque(rows, pixels, out), accumulate_rgba_rows_if_opaque_scalar(rows, pixels, out))
    } else { accumulate_rgba_rows_if_opaque_scalar(rows, pixels, out) }
}

#[cfg(feature = "paddle")]
pub(crate) fn accumulate_rgba_rows_if_opaque_scalar(rows: &[&[u8]], pixels: usize, out: &mut [[u32; 4]]) -> bool {
    accumulate_rgba_rows_tail(rows, 0, pixels, out)
}

#[cfg(feature = "paddle")]
#[inline(never)]
fn accumulate_rgba_rows_tail(rows: &[&[u8]], x0: usize, pixels: usize, out: &mut [[u32; 4]]) -> bool {
    out[x0..pixels].fill([0; 4]);
    let mut alpha_and = 0xFFu8;
    for row in rows {
        for (xi, slot) in out[x0..pixels].iter_mut().enumerate() {
            let o = (x0 + xi) * 4;
            alpha_and &= row[o + 3];
            for c in 0..4 { slot[c] += row[o + c] as u32; }
        }
    }
    alpha_and == 0xFF
}

/// Bit-exact bilinear upsample of opaque RGBA rows `(row0, row1)` to BGR-LUT NHWC `out_bgr`.
/// Returns `false` if any sampled pixel has `alpha != 255`.
#[cfg(feature = "paddle")]
#[inline(never)]
pub(crate) fn resize_up_rgba_to_bgr_if_opaque(
    row0: &[u8], row1: &[u8], x0: &[u32], x1: &[u32], tx: &[f32], ty: f32,
    lut: &[[f32; 256]; 3], out_bgr: &mut [f32],
) -> bool {
    let n = x0.len();
    assert!(x1.len() == n && tx.len() == n && out_bgr.len() >= n * 3);
    dispatch_avx2!(
        avx2::resize_up_rgba_to_bgr_if_opaque(row0, row1, x0, x1, tx, ty, lut, out_bgr),
        resize_up_rgba_to_bgr_if_opaque_scalar(row0, row1, x0, x1, tx, ty, lut, out_bgr)
    )
}

#[cfg(feature = "paddle")]
#[inline(never)]
pub(crate) fn resize_up_rgba_to_bgr_if_opaque_scalar(
    row0: &[u8], row1: &[u8], x0: &[u32], x1: &[u32], tx: &[f32], ty: f32,
    lut: &[[f32; 256]; 3], out_bgr: &mut [f32],
) -> bool {
    let (omt_y, mut alpha_and) = (1.0 - ty, 0xFFu8);
    for (dst, ((&ax0, &ax1), &txv)) in out_bgr[..x0.len() * 3].as_chunks_mut::<3>().0.iter_mut().zip(x0.iter().zip(x1).zip(tx)) {
        let (b0, b1, omt_x) = (ax0 as usize * 4, ax1 as usize * 4, 1.0 - txv);
        alpha_and &= row0[b0 + 3] & row0[b1 + 3] & row1[b0 + 3] & row1[b1 + 3];
        let ch = |c: usize| -> usize {
            let top = row0[b0 + c] as f32 * omt_x + row0[b1 + c] as f32 * txv;
            let bot = row1[b0 + c] as f32 * omt_x + row1[b1 + c] as f32 * txv;
            (top * omt_y + bot * ty) as u8 as usize
        };
        *dst = [lut[0][ch(2)], lut[1][ch(1)], lut[2][ch(0)]];
    }
    alpha_and == 0xFF
}

// ---------- Non-FMA AVX2 kernels (strictly `enable = "avx2"` WITHOUT `fma` for bit-exact IEEE parity) ----------

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
mod avx2 {
    #[cfg(target_arch = "x86")] use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")] use std::arch::x86_64::*;

    use super::{find_next_nonzero_u8_scalar, gt_mask_f32_scalar, marks_diff_range_scalar, sample_gray_row_interior_scalar};

    #[inline] #[target_feature(enable = "avx2")]
    pub(crate) unsafe fn bilerp_ps(p00: __m256, p10: __m256, p01: __m256, p11: __m256, tx: __m256, omt_x: __m256, ty: __m256, omt_y: __m256) -> __m256 {
        let top = _mm256_add_ps(_mm256_mul_ps(p00, omt_x), _mm256_mul_ps(p10, tx));
        let bot = _mm256_add_ps(_mm256_mul_ps(p01, omt_x), _mm256_mul_ps(p11, tx));
        _mm256_add_ps(_mm256_mul_ps(top, omt_y), _mm256_mul_ps(bot, ty))
    }

    #[cfg(feature = "paddle")]
    #[inline] #[target_feature(enable = "avx2")]
    pub(crate) unsafe fn bilerp_rgba8_avx2(g00: __m256i, g10: __m256i, g01: __m256i, g11: __m256i, tx: __m256, omt_x: __m256, ty: __m256, omt_y: __m256) -> (__m256, __m256, __m256) {
        let (mask_ff, g) = (_mm256_set1_epi32(0xff), [g00, g10, g01, g11]);
        let ch = |[a, b, c, d]: [__m256i; 4]| unsafe {
            let f = |v| _mm256_cvtepi32_ps(_mm256_and_si256(v, mask_ff));
            bilerp_ps(f(a), f(b), f(c), f(d), tx, omt_x, ty, omt_y)
        };
        (ch(g), ch(g.map(|v| _mm256_srli_epi32::<8>(v))), ch(g.map(|v| _mm256_srli_epi32::<16>(v))))
    }

    #[inline] #[target_feature(enable = "avx2")]
    pub(crate) unsafe fn store_u32x8_as_u8x8(v: __m256i, dst: *mut u8) {
        let p16 = _mm_packus_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
        unsafe { _mm_storel_epi64(dst as *mut __m128i, _mm_packus_epi16(p16, p16)) };
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn gt_mask_f32<const ABS: bool, const ONE: bool>(src: &[f32], thr: f32, out: &mut [u8]) {
        let (n, sp, dp, mut i) = (src.len(), src.as_ptr(), out.as_mut_ptr(), 0usize);
        let (v_thr, abs_mask, ones16) = (_mm256_set1_ps(thr), _mm256_castsi256_ps(_mm256_set1_epi32(0x7fff_ffff)), _mm_set1_epi8(1));
        while i + 16 <= n {
            let (mut v0, mut v1) = unsafe { (_mm256_loadu_ps(sp.add(i)), _mm256_loadu_ps(sp.add(i + 8))) };
            if ABS { (v0, v1) = (_mm256_and_ps(v0, abs_mask), _mm256_and_ps(v1, abs_mask)); }
            // Ordered quiet comparison ensures NaN > thr evaluates to 0.
            let (c0, c1) = (_mm256_castps_si256(_mm256_cmp_ps(v0, v_thr, _CMP_GT_OQ)), _mm256_castps_si256(_mm256_cmp_ps(v1, v_thr, _CMP_GT_OQ)));
            let mut b16 = _mm_packs_epi16(_mm_packs_epi32(_mm256_castsi256_si128(c0), _mm256_extracti128_si256(c0, 1)), _mm_packs_epi32(_mm256_castsi256_si128(c1), _mm256_extracti128_si256(c1, 1)));
            if ONE { b16 = _mm_and_si128(b16, ones16); }
            unsafe { _mm_storeu_si128(dp.add(i) as *mut __m128i, b16) };
            i += 16;
        }
        gt_mask_f32_scalar::<ABS, ONE>(&src[i..], thr, &mut out[i..]);
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn find_next_nonzero_u8(mask: &[u8], mut i: usize) -> usize {
        let (n, ptr, zero) = (mask.len(), mask.as_ptr(), _mm256_setzero_si256());
        while i + 32 <= n {
            let nz = !(_mm256_movemask_epi8(_mm256_cmpeq_epi8(unsafe { _mm256_loadu_si256(ptr.add(i) as *const __m256i) }, zero)) as u32);
            if nz != 0 { return i + nz.trailing_zeros() as usize; }
            i += 32;
        }
        find_next_nonzero_u8_scalar(mask, i)
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn marks_diff_row(half_row: &[u8], bg_y0: &[f32], bg_y1: &[f32], ty: f32, out_diff: &mut [f32]) {
        // B = 16 and x < 2^23: each aligned 8-pixel block maps to 1 `(x0, x1)` pair and 1 of 3 exact power-of-two `tx` vectors.
        let (hw, last) = (out_diff.len(), bg_y0.len() - 1);
        let (v_ty, v_inv_ty, v_zero, v_one) = (_mm256_set1_ps(ty), _mm256_set1_ps(1.0 - ty), _mm256_setzero_ps(), _mm256_set1_ps(1.0));
        let tx_lo = _mm256_setr_ps(1.0 / 32.0, 3.0 / 32.0, 5.0 / 32.0, 7.0 / 32.0, 9.0 / 32.0, 11.0 / 32.0, 13.0 / 32.0, 15.0 / 32.0);
        let tx_hi = _mm256_setr_ps(17.0 / 32.0, 19.0 / 32.0, 21.0 / 32.0, 23.0 / 32.0, 25.0 / 32.0, 27.0 / 32.0, 29.0 / 32.0, 31.0 / 32.0);
        let (inv_lo, inv_hi, hp, dp, mut x) = (_mm256_sub_ps(v_one, tx_lo), _mm256_sub_ps(v_one, tx_hi), half_row.as_ptr(), out_diff.as_mut_ptr(), 0usize);
        while x + 8 <= hw {
            let k = x >> 3;
            let (x0, x1, v_tx, v_inv_tx) = if k == 0 { (0, 1.min(last), v_zero, v_one) }
                else if (k - 1) >> 1 < last { let j = (k - 1) >> 1; if k & 1 == 1 { (j, j + 1, tx_lo, inv_lo) } else { (j, j + 1, tx_hi, inv_hi) } }
                else { (last, last, v_zero, v_one) };
            let bg = unsafe { bilerp_ps(_mm256_set1_ps(bg_y0[x0]), _mm256_set1_ps(bg_y0[x1]), _mm256_set1_ps(bg_y1[x0]), _mm256_set1_ps(bg_y1[x1]), v_tx, v_inv_tx, v_ty, v_inv_ty) };
            let hf = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(unsafe { _mm_loadl_epi64(hp.add(x) as *const __m128i) }));
            unsafe { _mm256_storeu_ps(dp.add(x), _mm256_sub_ps(hf, bg)) };
            x += 8;
        }
        if x < hw { marks_diff_range_scalar(x, &half_row[x..], bg_y0, bg_y1, ty, &mut out_diff[x..]); }
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn sample_gray_row_interior(gray: &[u8], w: usize, rays: [&[f32]; 4], t: f32, out: &mut [u8]) {
        let (cw, gp, dp, mut x) = (out.len(), gray.as_ptr(), out.as_mut_ptr(), 0usize);
        let (v_t, v_half, v_one, v_w, mask_ff) = (_mm256_set1_ps(t), _mm256_set1_ps(0.5), _mm256_set1_ps(1.0), _mm256_set1_epi32(w as i32), _mm256_set1_epi32(0xff));
        let [txp, typ, dxp, dyp] = rays.map(<[f32]>::as_ptr);
        while x + 8 <= cw {
            let px = _mm256_add_ps(unsafe { _mm256_loadu_ps(txp.add(x)) }, _mm256_mul_ps(unsafe { _mm256_loadu_ps(dxp.add(x)) }, v_t));
            let py = _mm256_add_ps(unsafe { _mm256_loadu_ps(typ.add(x)) }, _mm256_mul_ps(unsafe { _mm256_loadu_ps(dyp.add(x)) }, v_t));
            let (fx, fy) = (_mm256_sub_ps(px, v_half), _mm256_sub_ps(py, v_half));
            let (x0, y0) = (_mm256_cvttps_epi32(fx), _mm256_cvttps_epi32(fy));
            let (tx, ty) = (_mm256_sub_ps(fx, _mm256_cvtepi32_ps(x0)), _mm256_sub_ps(fy, _mm256_cvtepi32_ps(y0)));
            let (mut offs, mut p0, mut p1) = ([0i32; 8], [0i32; 8], [0i32; 8]);
            unsafe { _mm256_storeu_si256(offs.as_mut_ptr().cast(), _mm256_add_epi32(_mm256_mullo_epi32(y0, v_w), x0)) };
            for i in 0..8 {
                let o = offs[i] as usize;
                (p0[i], p1[i]) = unsafe { (std::ptr::read_unaligned(gp.add(o) as *const u16) as i32, std::ptr::read_unaligned(gp.add(o + w) as *const u16) as i32) };
            }
            let (g0, g1) = unsafe { (_mm256_loadu_si256(p0.as_ptr().cast()), _mm256_loadu_si256(p1.as_ptr().cast())) };
            let val = unsafe { bilerp_ps(_mm256_cvtepi32_ps(_mm256_and_si256(g0, mask_ff)), _mm256_cvtepi32_ps(_mm256_srli_epi32(g0, 8)), _mm256_cvtepi32_ps(_mm256_and_si256(g1, mask_ff)), _mm256_cvtepi32_ps(_mm256_srli_epi32(g1, 8)), tx, _mm256_sub_ps(v_one, tx), ty, _mm256_sub_ps(v_one, ty)) };
            // Exact round-half-away-from-zero matching `f32::round()` on `[0.0, 255.0]`.
            let fl = _mm256_floor_ps(val);
            let bump = _mm256_and_ps(_mm256_cmp_ps(_mm256_sub_ps(val, fl), v_half, _CMP_GE_OQ), v_one);
            unsafe { store_u32x8_as_u8x8(_mm256_min_epi32(_mm256_cvttps_epi32(_mm256_add_ps(fl, bump)), mask_ff), dp.add(x)) };
            x += 8;
        }
        if x < cw { sample_gray_row_interior_scalar(gray, w, rays.map(|r| &r[x..]), t, &mut out[x..]); }
    }

    #[cfg(feature = "paddle")]
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn accumulate_rgba_rows_if_opaque(rows: &[&[u8]], pixels: usize, out: &mut [[u32; 4]]) -> bool {
        let (zero, dp, alpha_mask) = (_mm256_setzero_si256(), out.as_mut_ptr() as *mut i32, _mm256_set1_epi32(0xFF00_0000u32 as i32));
        let (mut alpha_and, mut x) = (alpha_mask, 0usize);
        while x + 8 <= pixels {
            let (mut s_lo, mut s_hi) = (_mm256_setzero_si256(), _mm256_setzero_si256());
            for row in rows {
                let v = unsafe { _mm256_loadu_si256(row.as_ptr().add(x * 4) as *const __m256i) };
                alpha_and = _mm256_and_si256(alpha_and, v);
                s_lo = _mm256_add_epi16(s_lo, _mm256_unpacklo_epi8(v, zero));
                s_hi = _mm256_add_epi16(s_hi, _mm256_unpackhi_epi8(v, zero));
            }
            let p = [_mm256_unpacklo_epi16(s_lo, zero), _mm256_unpackhi_epi16(s_lo, zero), _mm256_unpacklo_epi16(s_hi, zero), _mm256_unpackhi_epi16(s_hi, zero)];
            unsafe {
                let d = dp.add(x * 4);
                for (k, &v) in p.iter().enumerate() {
                    _mm_storeu_si128(d.add(k * 4) as *mut __m128i, _mm256_castsi256_si128(v));
                    _mm_storeu_si128(d.add((k + 4) * 4) as *mut __m128i, _mm256_extracti128_si256(v, 1));
                }
            }
            x += 8;
        }
        _mm256_movemask_epi8(_mm256_cmpeq_epi8(alpha_and, alpha_mask)) == -1
            && (x == pixels || super::accumulate_rgba_rows_tail(rows, x, pixels, out))
    }

    #[cfg(feature = "paddle")]
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn resize_up_rgba_to_bgr_if_opaque(
        row0: &[u8], row1: &[u8], x0: &[u32], x1: &[u32], tx: &[f32], ty: f32,
        lut: &[[f32; 256]; 3], out_bgr: &mut [f32],
    ) -> bool {
        let (n, r0, r1) = (x0.len(), row0.as_ptr() as *const i32, row1.as_ptr() as *const i32);
        let (x0p, x1p, txp, dp) = (x0.as_ptr() as *const i32, x1.as_ptr() as *const i32, tx.as_ptr(), out_bgr.as_mut_ptr());
        let (v_one, v_ty, v_omty) = (_mm256_set1_ps(1.0), _mm256_set1_ps(ty), _mm256_set1_ps(1.0 - ty));
        let alpha_mask = _mm256_set1_epi32(0xFF00_0000u32 as i32);
        let (mut alpha_and, mut i) = (alpha_mask, 0usize);
        let (l0, l1, l2) = (lut[0].as_ptr(), lut[1].as_ptr(), lut[2].as_ptr());
        while i + 8 <= n {
            let (vx0, vx1, vtx) = unsafe { (_mm256_loadu_si256(x0p.add(i) as *const __m256i), _mm256_loadu_si256(x1p.add(i) as *const __m256i), _mm256_loadu_ps(txp.add(i))) };
            let (g00, g10) = unsafe { (_mm256_i32gather_epi32::<4>(r0, vx0), _mm256_i32gather_epi32::<4>(r0, vx1)) };
            let (g01, g11) = unsafe { (_mm256_i32gather_epi32::<4>(r1, vx0), _mm256_i32gather_epi32::<4>(r1, vx1)) };
            alpha_and = _mm256_and_si256(alpha_and, _mm256_and_si256(_mm256_and_si256(g00, g10), _mm256_and_si256(g01, g11)));
            let (rf, gf, bf) = unsafe { bilerp_rgba8_avx2(g00, g10, g01, g11, vtx, _mm256_sub_ps(v_one, vtx), v_ty, v_omty) };
            let (mut ri, mut gi, mut bi) = ([0i32; 8], [0i32; 8], [0i32; 8]);
            unsafe {
                _mm256_storeu_si256(ri.as_mut_ptr().cast(), _mm256_cvttps_epi32(rf));
                _mm256_storeu_si256(gi.as_mut_ptr().cast(), _mm256_cvttps_epi32(gf));
                _mm256_storeu_si256(bi.as_mut_ptr().cast(), _mm256_cvttps_epi32(bf));
                let d = dp.add(i * 3);
                for k in 0..8 {
                    *d.add(k * 3) = *l0.add((bi[k] as u8) as usize);
                    *d.add(k * 3 + 1) = *l1.add((gi[k] as u8) as usize);
                    *d.add(k * 3 + 2) = *l2.add((ri[k] as u8) as usize);
                }
            }
            i += 8;
        }
        _mm256_movemask_epi8(_mm256_cmpeq_epi8(alpha_and, alpha_mask)) == -1
            && (i == n || super::resize_up_rgba_to_bgr_if_opaque_scalar(row0, row1, &x0[i..], &x1[i..], &tx[i..], ty, lut, &mut out_bgr[i * 3..]))
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
pub(crate) use avx2::store_u32x8_as_u8x8;
#[cfg(all(feature = "paddle", any(target_arch = "x86", target_arch = "x86_64")))]
pub(crate) use avx2::bilerp_rgba8_avx2;
