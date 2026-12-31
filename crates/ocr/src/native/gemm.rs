//! Hand-tuned AVX2+FMA zero-branch specialized inline `asm!` GEMM microkernels (`6x16`, `4x24`,
//! `2x24`), single-call fused `6x16` Bias+GELU inline ASM, `aarch64` NEON (`4x16` & `4x12`) and
//! `wasm32` SIMD128 (`4x8`) parity kernels, weight prepacker, page-wide zero-logit `MC=96` CTC,
//! and portable scalar oracle.

use crate::native::math::{
    gelu_scalar, hardswish_scalar, sigmoid_scalar, silu_scalar, sum_exp_shifted,
};
use crate::native::pool::{AlignedBuf, EnginePool, ThreadScratch};

#[cfg(target_arch = "x86_64")]
use crate::native::math::{
    avx2_bias_gelu_2x16_store_asm, avx2_exp_ps, avx2_gelu_32_inplace_asm, avx2_gelu_ps,
    avx2_hardswish_ps, avx2_sigmoid_ps, avx2_silu_ps, hsum256_ps, GeluConsts, GELU_CONSTS,
};

/// Blocking parameters tuned for Zen 3 (32 KB L1d, 512 KB L2, 32 MB L3).
/// `MC = 96` is divisible by both `MR=6` and `MR=4`.
/// `KC_N16 = 384` (`384 * 16 * 4 = 24 KB`) and `KC_N24 = 256` (`256 * 24 * 4 = 24 KB`) keep one
/// B-panel plus the `48`-row accumulator strip (`<= 4.5 KB`) 100% resident in 32 KB Zen 3 L1d!
pub(crate) const MC: usize = 96;
#[cfg(target_arch = "x86_64")]
pub(crate) const KC_N16: usize = 384;
#[cfg(target_arch = "x86_64")]
pub(crate) const KC_N24: usize = 256;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PanelWidth {
    N16,
    N24,
}

impl PanelWidth {
    #[inline]
    pub fn nr(self) -> usize {
        match self {
            PanelWidth::N16 => 16,
            PanelWidth::N24 => 24,
        }
    }

    /// Choose `N24` (`4x24`: 1.71 FMAs/load, -33% A traffic) for widths that divide 24 evenly
    /// without dividing 16 (e.g. `24, 120, 360`), and `N16` (`6x16`: single-call fused Bias+GELU
    /// ASM + L1d-pinned `KC_N16 = 384`) for widths divisible by 16 (`16, 48, 96, 192, 384, 768`).
    #[inline]
    pub fn auto(n: usize) -> Self {
        if n == 24 || (n >= 24 && n.is_multiple_of(24) && !n.is_multiple_of(16)) {
            PanelWidth::N24
        } else {
            PanelWidth::N16
        }
    }

    /// Hybrid `(K, N)` selector for non-GELU layers: picks `N24` (`4x24`, 1.71 FMAs/load) when
    /// `n` divides 24 and the B-panel fits Zen 3 L1d (`k <= 256` -> `<= 24 KB`), and `N16` (`6x16`,
    /// 24 KB L1d at `k = 384`) when `k > 256` and `n` divides 16.
    #[inline]
    pub fn auto_kn(k: usize, n: usize) -> Self {
        if k > 256 && n >= 16 && n.is_multiple_of(16) {
            PanelWidth::N16
        } else if n >= 24 && n.is_multiple_of(24) {
            PanelWidth::N24
        } else {
            PanelWidth::N16
        }
    }
}

/// Prepacked weight matrix stored in 64-byte-aligned `[ceil(N/NR), K, NR]` panels.
pub(crate) struct PackedB {
    pub data: AlignedBuf,
    pub k: usize,
    pub n: usize,
    pub panel: PanelWidth,
}

impl PackedB {
    /// Pack ONNX `Conv` weights of shape `[O, I, KH, KW]` into `[N/NR, KH*KW*I, NR]`
    /// with K ordered as `((ky * kw + kx) * ic + c)` so each kernel row `ky` is a
    /// contiguous `kw * ic` slice matching unpacked NHWC input rows.
    pub fn from_conv_oihw(w: &[f32], oc: usize, ic: usize, kh: usize, kw: usize, panel: PanelWidth) -> Self {
        let nr = panel.nr();
        let k = kh * kw * ic;
        let n_panels = oc.div_ceil(nr);
        let mut data = AlignedBuf::zeroed(n_panels * k * nr);
        let dst = data.as_mut_slice();
        for o in 0..oc {
            let pb = o / nr;
            let lane = o % nr;
            let base = pb * k * nr + lane;
            for ky in 0..kh {
                for kx in 0..kw {
                    let k_xy = (ky * kw + kx) * ic;
                    for c in 0..ic {
                        let kk = k_xy + c;
                        let src_idx = ((o * ic + c) * kh + ky) * kw + kx;
                        dst[base + kk * nr] = w[src_idx];
                    }
                }
            }
        }
        PackedB { data, k, n: oc, panel }
    }

    /// Pack ONNX `MatMul` weights of shape `[K, N]` (row-major) into `[N/NR, K, NR]`.
    pub fn from_matmul_kn(w: &[f32], k: usize, n: usize, panel: PanelWidth) -> Self {
        let nr = panel.nr();
        let n_panels = n.div_ceil(nr);
        let mut data = AlignedBuf::zeroed(n_panels * k * nr);
        let dst = data.as_mut_slice();
        for kk in 0..k {
            let row = &w[kk * n..(kk + 1) * n];
            for pb in 0..n_panels {
                let n0 = pb * nr;
                let n_len = (n - n0).min(nr);
                let d_off = (pb * k + kk) * nr;
                dst[d_off..d_off + n_len].copy_from_slice(&row[n0..n0 + n_len]);
            }
        }
        PackedB { data, k, n, panel }
    }

    #[inline]
    pub fn panel_ptr(&self, pb: usize, k_offset: usize) -> *const f32 {
        let nr = self.panel.nr();
        unsafe { self.data.as_ptr().add((pb * self.k + k_offset) * nr) }
    }

    pub fn empty() -> Self {
        PackedB { data: AlignedBuf::new(), k: 0, n: 0, panel: PanelWidth::N16 }
    }

    /// Multiply every output column `n` of `self` by `scale[n]` into reusable `dst`
    /// so `se_scale` disappears from the GEMM epilogue and enables zero-spill fused ASM.
    pub fn scale_cols_into(&self, scale: &[f32], dst: &mut PackedB) {
        debug_assert!(scale.len() >= self.n);
        let nr = self.panel.nr();
        let n_panels = self.n.div_ceil(nr);
        let total = n_panels * self.k * nr;
        dst.data.ensure_len(total);
        dst.k = self.k;
        dst.n = self.n;
        dst.panel = self.panel;
        #[cfg(target_arch = "x86_64")]
        if has_avx2_fma() {
            unsafe {
                scale_packed_b_avx2(self.data.as_ptr(), dst.data.as_mut_ptr(), self.k, self.n, nr, scale);
            }
            return;
        }
        scale_packed_b_scalar(self.data.as_slice(), dst.data.as_mut_slice(), self.k, self.n, nr, scale);
    }
}

impl Default for PackedB {
    fn default() -> Self {
        Self::empty()
    }
}

fn scale_packed_b_scalar(src: &[f32], dst: &mut [f32], k: usize, n: usize, nr: usize, scale: &[f32]) {
    let n_panels = n.div_ceil(nr);
    for pb in 0..n_panels {
        let n0 = pb * nr;
        let n_len = (n - n0).min(nr);
        let mut s_pad = [0.0f32; 24];
        s_pad[..n_len].copy_from_slice(&scale[n0..n0 + n_len]);
        let base = pb * k * nr;
        for kk in 0..k {
            let off = base + kk * nr;
            for l in 0..nr {
                dst[off + l] = src[off + l] * s_pad[l];
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn scale_packed_b_avx2(
    src: *const f32,
    dst: *mut f32,
    k: usize,
    n: usize,
    nr: usize,
    scale: &[f32],
) {
    use std::arch::x86_64::*;
    let n_panels = n.div_ceil(nr);
    for pb in 0..n_panels {
        let n0 = pb * nr;
        let n_len = (n - n0).min(nr);
        let mut s_pad = [0.0f32; 24];
        s_pad[..n_len].copy_from_slice(&scale[n0..n0 + n_len]);
        let s0 = unsafe { _mm256_loadu_ps(s_pad.as_ptr()) };
        let s1 = unsafe { _mm256_loadu_ps(s_pad.as_ptr().add(8)) };
        let base = pb * k * nr;
        if nr == 16 {
            for kk in 0..k {
                let off = base + kk * 16;
                unsafe {
                    _mm256_store_ps(dst.add(off), _mm256_mul_ps(_mm256_load_ps(src.add(off)), s0));
                    _mm256_store_ps(dst.add(off + 8), _mm256_mul_ps(_mm256_load_ps(src.add(off + 8)), s1));
                }
            }
        } else {
            let s2 = unsafe { _mm256_loadu_ps(s_pad.as_ptr().add(16)) };
            for kk in 0..k {
                let off = base + kk * 24;
                unsafe {
                    _mm256_store_ps(dst.add(off), _mm256_mul_ps(_mm256_load_ps(src.add(off)), s0));
                    _mm256_store_ps(dst.add(off + 8), _mm256_mul_ps(_mm256_load_ps(src.add(off + 8)), s1));
                    _mm256_store_ps(dst.add(off + 16), _mm256_mul_ps(_mm256_load_ps(src.add(off + 16)), s2));
                }
            }
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Activation {
    None,
    Relu,
    Gelu,
    Silu,
    Sigmoid,
    HardSwish { alpha: f32, beta: f32 },
}

#[inline]
pub(crate) fn apply_act_scalar(x: f32, act: Activation) -> f32 {
    match act {
        Activation::None => x,
        Activation::Relu => x.max(0.0),
        Activation::Gelu => gelu_scalar(x),
        Activation::Silu => silu_scalar(x),
        Activation::Sigmoid => sigmoid_scalar(x),
        Activation::HardSwish { alpha, beta } => hardswish_scalar(x, alpha, beta),
    }
}

/// Fused output epilogue applied directly to tile accumulators before writing to `out`.
///
/// Order of operations:
/// `v = acc + bias[n]` -> `v *= se_scale[n]` -> `v += residual[r, n]` -> `v = act(v)`
/// -> `gap_acc[n] += v` -> `out[r * ldc + n] = v`.
#[derive(Clone, Copy)]
pub(crate) struct Epilogue<'a> {
    pub bias: Option<&'a [f32]>,
    pub se_scale: Option<&'a [f32]>,
    pub residual: Option<(*const f32, usize)>,
    pub act: Activation,
    pub gap_acc: Option<*mut f32>,
}

unsafe impl Sync for Epilogue<'_> {}
unsafe impl Send for Epilogue<'_> {}

impl<'a> Epilogue<'a> {
    pub const fn bias_act(bias: Option<&'a [f32]>, act: Activation) -> Self {
        Epilogue { bias, se_scale: None, residual: None, act, gap_acc: None }
    }

    #[inline]
    pub fn offset_rows(&self, row_offset: usize) -> Self {
        let residual = self.residual.map(|(p, ldr)| (unsafe { p.add(row_offset * ldr) }, ldr));
        Epilogue { bias: self.bias, se_scale: self.se_scale, residual, act: self.act, gap_acc: self.gap_acc }
    }
}

/// 32-byte aligned stack tile for microkernel accumulation (`6 * 16 = 96` and `4 * 24 = 96` floats).
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64", all(target_arch = "wasm32", target_feature = "simd128")))]
#[repr(C, align(32))]
pub(crate) struct AccTile {
    pub data: [f32; 96],
}

/// 32-byte aligned stack scratch for single-call fused `6x16` Bias+GELU ASM:
/// `[0..96]` = 6×16 bias-added `x` (384 B), `[96..128]` = 32-float clamped `|x|` (128 B).
#[cfg(target_arch = "x86_64")]
#[repr(C, align(32))]
struct Gelu6x16Scratch {
    _data: [f32; 128],
}

/// 32-byte aligned L1d-resident strip accumulator for `kk`-outer blocking when `K > KC` (`48 * 24 = 4.5 KB`).
#[cfg(target_arch = "x86_64")]
#[repr(C, align(32))]
struct AccStrip {
    data: [f32; 48 * 24],
}

#[cfg(target_arch = "x86_64")]
#[repr(C)]
#[derive(Clone, Copy)]
struct MultiKSlice {
    a_ptr: *const f32, // +0
    b_ptr: *const f32, // +8
    k_len: usize,      // +16
}

#[cfg(target_arch = "x86_64")]
#[repr(C)]
struct CtcMicroArgs {
    bias: *const f32,   // +0 (16 floats)
    thresh: *const f32, // +8 (6 floats: max_val[r..r+6] - 24.0)
    tile_out: *mut f32, // +16 (96 floats, 32B-aligned, written ONLY if hit != 0)
}

/// Zero-branch epilogue specialization tag resolved ONCE outside the `pb` and `r` loops!
#[cfg(target_arch = "x86_64")]
#[derive(Clone, Copy, PartialEq, Eq)]
enum FastEpi {
    Raw,
    Bias,
    BiasRelu,
    BiasRes,
    Res,
    BiasGelu,
    General,
}

#[cfg(target_arch = "x86_64")]
#[inline]
fn classify_epi(epi: &Epilogue<'_>) -> FastEpi {
    if epi.gap_acc.is_some() || epi.se_scale.is_some() {
        return FastEpi::General;
    }
    match (epi.bias.is_some(), epi.residual.is_some(), epi.act) {
        (false, false, Activation::None) => FastEpi::Raw,
        (true, false, Activation::None) => FastEpi::Bias,
        (true, false, Activation::Relu) => FastEpi::BiasRelu,
        (true, true, Activation::None) => FastEpi::BiasRes,
        (false, true, Activation::None) => FastEpi::Res,
        (true, false, Activation::Gelu) => FastEpi::BiasGelu,
        _ => FastEpi::General,
    }
}

// ---------- Runtime CPU dispatch ----------

#[inline]
pub(crate) fn has_avx2_fma() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Execute `C[0..m, 0..N] = epilogue(A[0..m, 0..K] * B_packed[0..K, 0..N])` on the current thread.
/// `a` has row stride `lda` (floats), `c` has row stride `ldc` (floats).
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn gemm_packed_tile(
    a: *const f32,
    lda: usize,
    b: &PackedB,
    c: *mut f32,
    ldc: usize,
    m: usize,
    epi: Epilogue<'_>,
) {
    if m == 0 || b.n == 0 || b.k == 0 {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2_fma() {
            unsafe { gemm_packed_tile_avx2(a, lda, b, c, ldc, m, epi) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        unsafe { gemm_packed_tile_neon(a, lda, b, c, ldc, m, epi) };
        return;
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        unsafe { gemm_packed_tile_wasm(a, lda, b, c, ldc, m, epi) };
        return;
    }
    #[allow(unreachable_code)]
    unsafe { gemm_packed_tile_scalar(a, lda, b, c, ldc, m, epi) };
}

/// Parallel GEMM over `M` rows on `EnginePool` (no `gap_acc`; use `gemm_packed_par_gap` if GAP is needed).
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemm_packed_par(
    pool: &EnginePool,
    a: &[f32],
    lda: usize,
    b: &PackedB,
    c: &mut [f32],
    ldc: usize,
    m: usize,
    epi: Epilogue<'_>,
) {
    debug_assert!(epi.gap_acc.is_none());
    if m == 0 || b.n == 0 {
        return;
    }
    let tiles = m.div_ceil(MC);
    let a_addr = a.as_ptr() as usize;
    let c_addr = c.as_mut_ptr() as usize;
    pool.par_for(tiles, |_tid, t| {
        let r0 = t * MC;
        let rm = (m - r0).min(MC);
        unsafe {
            gemm_packed_tile(
                (a_addr as *const f32).add(r0 * lda),
                lda,
                b,
                (c_addr as *mut f32).add(r0 * ldc),
                ldc,
                rm,
                epi.offset_rows(r0),
            );
        }
    });
}

/// Portable scalar oracle for `gemm_packed_tile`. Always kept intact as fallback + checkasm oracle.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn gemm_packed_tile_scalar(
    a: *const f32,
    lda: usize,
    b: &PackedB,
    c: *mut f32,
    ldc: usize,
    m: usize,
    epi: Epilogue<'_>,
) {
    let nr = b.panel.nr();
    let n_panels = b.n.div_ceil(nr);
    for r in 0..m {
        let a_row = unsafe { a.add(r * lda) };
        let c_row = unsafe { c.add(r * ldc) };
        let res_row = epi.residual.map(|(p, ldr)| unsafe { p.add(r * ldr) });
        for pb in 0..n_panels {
            let n0 = pb * nr;
            let n_len = (b.n - n0).min(nr);
            let mut acc = [0.0f32; 24];
            let b_base = b.panel_ptr(pb, 0);
            for kk in 0..b.k {
                let av = unsafe { *a_row.add(kk) };
                let bp = unsafe { b_base.add(kk * nr) };
                for (l, acc_l) in acc.iter_mut().enumerate().take(n_len) {
                    *acc_l += av * unsafe { *bp.add(l) };
                }
            }
            for (l, &acc_l) in acc.iter().enumerate().take(n_len) {
                let col = n0 + l;
                let mut v = acc_l;
                if let Some(bias) = epi.bias {
                    v += bias[col];
                }
                if let Some(se) = epi.se_scale {
                    v *= se[col];
                }
                if let Some(rp) = res_row {
                    v += unsafe { *rp.add(col) };
                }
                v = apply_act_scalar(v, epi.act);
                if let Some(gp) = epi.gap_acc {
                    unsafe { *gp.add(col) += v };
                }
                unsafe { *c_row.add(col) = v };
            }
        }
    }
}

/// Multi-slice K-accumulation helper for direct NHWC convolutions (`3x3` / `2x2`):
/// accumulates `num_slices` contiguous `(a_ptr[s], k_offset[s], k_len[s])` slices into one
/// `[m, N]` output strip with ZERO im2col and ONE fused epilogue at the end!
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn gemm_packed_multi_k(
    slices: &[(*const f32, usize, usize)], // (a_ptr, k_offset_in_b, k_len)
    lda: usize,
    b: &PackedB,
    c: *mut f32,
    ldc: usize,
    m: usize,
    epi: Epilogue<'_>,
) {
    if m == 0 || b.n == 0 {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2_fma() {
            unsafe { gemm_packed_multi_k_avx2(slices, lda, b, c, ldc, m, epi) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        unsafe { gemm_packed_multi_k_neon(slices, lda, b, c, ldc, m, epi) };
        return;
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        unsafe { gemm_packed_multi_k_wasm(slices, lda, b, c, ldc, m, epi) };
        return;
    }
    #[allow(unreachable_code)]
    unsafe { gemm_packed_multi_k_scalar(slices, lda, b, c, ldc, m, epi) };
}

#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn gemm_packed_multi_k_scalar(
    slices: &[(*const f32, usize, usize)],
    lda: usize,
    b: &PackedB,
    c: *mut f32,
    ldc: usize,
    m: usize,
    epi: Epilogue<'_>,
) {
    let nr = b.panel.nr();
    let n_panels = b.n.div_ceil(nr);
    for r in 0..m {
        let c_row = unsafe { c.add(r * ldc) };
        let res_row = epi.residual.map(|(p, ldr)| unsafe { p.add(r * ldr) });
        for pb in 0..n_panels {
            let n0 = pb * nr;
            let n_len = (b.n - n0).min(nr);
            let mut acc = [0.0f32; 24];
            for &(a_base, k_off, k_len) in slices {
                let a_row = unsafe { a_base.add(r * lda) };
                let b_base = b.panel_ptr(pb, k_off);
                for kk in 0..k_len {
                    let av = unsafe { *a_row.add(kk) };
                    let bp = unsafe { b_base.add(kk * nr) };
                    for (l, acc_l) in acc.iter_mut().enumerate().take(n_len) {
                        *acc_l += av * unsafe { *bp.add(l) };
                    }
                }
            }
            for (l, &acc_l) in acc.iter().enumerate().take(n_len) {
                let col = n0 + l;
                let mut v = acc_l;
                if let Some(bias) = epi.bias {
                    v += bias[col];
                }
                if let Some(se) = epi.se_scale {
                    v *= se[col];
                }
                if let Some(rp) = res_row {
                    v += unsafe { *rp.add(col) };
                }
                v = apply_act_scalar(v, epi.act);
                if let Some(gp) = epi.gap_acc {
                    unsafe { *gp.add(col) += v };
                }
                unsafe { *c_row.add(col) = v };
            }
        }
    }
}

// ---------- Hand-tuned AVX2+FMA Zero-Branch Inline ASM Microkernels ----------

#[cfg(target_arch = "x86_64")]
macro_rules! asm_zero_ymm0_11 {
    () => {
        "vxorps ymm0, ymm0, ymm0\n\
         vxorps ymm1, ymm1, ymm1\n\
         vxorps ymm2, ymm2, ymm2\n\
         vxorps ymm3, ymm3, ymm3\n\
         vxorps ymm4, ymm4, ymm4\n\
         vxorps ymm5, ymm5, ymm5\n\
         vxorps ymm6, ymm6, ymm6\n\
         vxorps ymm7, ymm7, ymm7\n\
         vxorps ymm8, ymm8, ymm8\n\
         vxorps ymm9, ymm9, ymm9\n\
         vxorps ymm10, ymm10, ymm10\n\
         vxorps ymm11, ymm11, ymm11\n"
    };
}

#[cfg(target_arch = "x86_64")]
macro_rules! asm_load_ymm0_11_from_a3 {
    () => {
        "vmovaps ymm0,  [{a3} + 0]\n\
         vmovaps ymm1,  [{a3} + 32]\n\
         vmovaps ymm2,  [{a3} + 64]\n\
         vmovaps ymm3,  [{a3} + 96]\n\
         vmovaps ymm4,  [{a3} + 128]\n\
         vmovaps ymm5,  [{a3} + 160]\n\
         vmovaps ymm6,  [{a3} + 192]\n\
         vmovaps ymm7,  [{a3} + 224]\n\
         vmovaps ymm8,  [{a3} + 256]\n\
         vmovaps ymm9,  [{a3} + 288]\n\
         vmovaps ymm10, [{a3} + 320]\n\
         vmovaps ymm11, [{a3} + 352]\n"
    };
}

/// 4x K-unrolled `6x16` FMA body (uses labels 4, 5, 6, 7). Expects `lda2 = 2*lda`, `a3 = a0 + 3*lda`.
#[cfg(target_arch = "x86_64")]
macro_rules! asm_kloop_6x16 {
    ($done_label:literal) => {
        concat!(
            "cmp {k}, 4\n\
             jb 5f\n\
             4:\n\
             prefetcht0 [{b} + 512]\n\
             vmovaps ymm12, [{b} + 0]\n\
             vmovaps ymm13, [{b} + 32]\n\
             vbroadcastss ymm14, dword ptr [{a0}]\n\
             vbroadcastss ymm15, dword ptr [{a0} + {lda}]\n\
             vfmadd231ps ymm0, ymm14, ymm12\n\
             vfmadd231ps ymm1, ymm14, ymm13\n\
             vbroadcastss ymm14, dword ptr [{a0} + {lda2}]\n\
             vfmadd231ps ymm2, ymm15, ymm12\n\
             vfmadd231ps ymm3, ymm15, ymm13\n\
             vbroadcastss ymm15, dword ptr [{a3}]\n\
             vfmadd231ps ymm4, ymm14, ymm12\n\
             vfmadd231ps ymm5, ymm14, ymm13\n\
             vbroadcastss ymm14, dword ptr [{a3} + {lda}]\n\
             vfmadd231ps ymm6, ymm15, ymm12\n\
             vfmadd231ps ymm7, ymm15, ymm13\n\
             vbroadcastss ymm15, dword ptr [{a3} + {lda2}]\n\
             vfmadd231ps ymm8, ymm14, ymm12\n\
             vfmadd231ps ymm9, ymm14, ymm13\n\
             vfmadd231ps ymm10, ymm15, ymm12\n\
             vfmadd231ps ymm11, ymm15, ymm13\n\
             vmovaps ymm12, [{b} + 64]\n\
             vmovaps ymm13, [{b} + 96]\n\
             vbroadcastss ymm14, dword ptr [{a0} + 4]\n\
             vbroadcastss ymm15, dword ptr [{a0} + {lda} + 4]\n\
             vfmadd231ps ymm0, ymm14, ymm12\n\
             vfmadd231ps ymm1, ymm14, ymm13\n\
             vbroadcastss ymm14, dword ptr [{a0} + {lda2} + 4]\n\
             vfmadd231ps ymm2, ymm15, ymm12\n\
             vfmadd231ps ymm3, ymm15, ymm13\n\
             vbroadcastss ymm15, dword ptr [{a3} + 4]\n\
             vfmadd231ps ymm4, ymm14, ymm12\n\
             vfmadd231ps ymm5, ymm14, ymm13\n\
             vbroadcastss ymm14, dword ptr [{a3} + {lda} + 4]\n\
             vfmadd231ps ymm6, ymm15, ymm12\n\
             vfmadd231ps ymm7, ymm15, ymm13\n\
             vbroadcastss ymm15, dword ptr [{a3} + {lda2} + 4]\n\
             vfmadd231ps ymm8, ymm14, ymm12\n\
             vfmadd231ps ymm9, ymm14, ymm13\n\
             vfmadd231ps ymm10, ymm15, ymm12\n\
             vfmadd231ps ymm11, ymm15, ymm13\n\
             vmovaps ymm12, [{b} + 128]\n\
             vmovaps ymm13, [{b} + 160]\n\
             vbroadcastss ymm14, dword ptr [{a0} + 8]\n\
             vbroadcastss ymm15, dword ptr [{a0} + {lda} + 8]\n\
             vfmadd231ps ymm0, ymm14, ymm12\n\
             vfmadd231ps ymm1, ymm14, ymm13\n\
             vbroadcastss ymm14, dword ptr [{a0} + {lda2} + 8]\n\
             vfmadd231ps ymm2, ymm15, ymm12\n\
             vfmadd231ps ymm3, ymm15, ymm13\n\
             vbroadcastss ymm15, dword ptr [{a3} + 8]\n\
             vfmadd231ps ymm4, ymm14, ymm12\n\
             vfmadd231ps ymm5, ymm14, ymm13\n\
             vbroadcastss ymm14, dword ptr [{a3} + {lda} + 8]\n\
             vfmadd231ps ymm6, ymm15, ymm12\n\
             vfmadd231ps ymm7, ymm15, ymm13\n\
             vbroadcastss ymm15, dword ptr [{a3} + {lda2} + 8]\n\
             vfmadd231ps ymm8, ymm14, ymm12\n\
             vfmadd231ps ymm9, ymm14, ymm13\n\
             vfmadd231ps ymm10, ymm15, ymm12\n\
             vfmadd231ps ymm11, ymm15, ymm13\n\
             vmovaps ymm12, [{b} + 192]\n\
             vmovaps ymm13, [{b} + 224]\n\
             vbroadcastss ymm14, dword ptr [{a0} + 12]\n\
             vbroadcastss ymm15, dword ptr [{a0} + {lda} + 12]\n\
             vfmadd231ps ymm0, ymm14, ymm12\n\
             vfmadd231ps ymm1, ymm14, ymm13\n\
             vbroadcastss ymm14, dword ptr [{a0} + {lda2} + 12]\n\
             vfmadd231ps ymm2, ymm15, ymm12\n\
             vfmadd231ps ymm3, ymm15, ymm13\n\
             vbroadcastss ymm15, dword ptr [{a3} + 12]\n\
             vfmadd231ps ymm4, ymm14, ymm12\n\
             vfmadd231ps ymm5, ymm14, ymm13\n\
             vbroadcastss ymm14, dword ptr [{a3} + {lda} + 12]\n\
             vfmadd231ps ymm6, ymm15, ymm12\n\
             vfmadd231ps ymm7, ymm15, ymm13\n\
             vbroadcastss ymm15, dword ptr [{a3} + {lda2} + 12]\n\
             vfmadd231ps ymm8, ymm14, ymm12\n\
             vfmadd231ps ymm9, ymm14, ymm13\n\
             vfmadd231ps ymm10, ymm15, ymm12\n\
             vfmadd231ps ymm11, ymm15, ymm13\n\
             add {a0}, 16\n\
             add {a3}, 16\n\
             add {b}, 256\n\
             sub {k}, 4\n\
             cmp {k}, 4\n\
             jae 4b\n\
             5:\n\
             test {k}, {k}\n\
             jz ", $done_label, "\n\
             7:\n\
             vmovaps ymm12, [{b} + 0]\n\
             vmovaps ymm13, [{b} + 32]\n\
             vbroadcastss ymm14, dword ptr [{a0}]\n\
             vbroadcastss ymm15, dword ptr [{a0} + {lda}]\n\
             vfmadd231ps ymm0, ymm14, ymm12\n\
             vfmadd231ps ymm1, ymm14, ymm13\n\
             vbroadcastss ymm14, dword ptr [{a0} + {lda2}]\n\
             vfmadd231ps ymm2, ymm15, ymm12\n\
             vfmadd231ps ymm3, ymm15, ymm13\n\
             vbroadcastss ymm15, dword ptr [{a3}]\n\
             vfmadd231ps ymm4, ymm14, ymm12\n\
             vfmadd231ps ymm5, ymm14, ymm13\n\
             vbroadcastss ymm14, dword ptr [{a3} + {lda}]\n\
             vfmadd231ps ymm6, ymm15, ymm12\n\
             vfmadd231ps ymm7, ymm15, ymm13\n\
             vbroadcastss ymm15, dword ptr [{a3} + {lda2}]\n\
             vfmadd231ps ymm8, ymm14, ymm12\n\
             vfmadd231ps ymm9, ymm14, ymm13\n\
             vfmadd231ps ymm10, ymm15, ymm12\n\
             vfmadd231ps ymm11, ymm15, ymm13\n\
             add {a0}, 4\n\
             add {a3}, 4\n\
             add {b}, 64\n\
             dec {k}\n\
             jnz 7b\n"
        )
    };
}

/// 4x K-unrolled `4x24` FMA body (uses labels 4, 5, 7). Expects `lda2 = 2*lda`, `a3 = a0 + 3*lda`.
#[cfg(target_arch = "x86_64")]
macro_rules! asm_kloop_4x24 {
    ($done_label:literal) => {
        concat!(
            "cmp {k}, 4\n\
             jb 5f\n\
             4:\n\
             prefetcht0 [{b} + 768]\n\
             vmovaps ymm12, [{b} + 0]\n\
             vmovaps ymm13, [{b} + 32]\n\
             vmovaps ymm14, [{b} + 64]\n\
             vbroadcastss ymm15, dword ptr [{a0}]\n\
             vfmadd231ps ymm0, ymm15, ymm12\n\
             vfmadd231ps ymm1, ymm15, ymm13\n\
             vfmadd231ps ymm2, ymm15, ymm14\n\
             vbroadcastss ymm15, dword ptr [{a0} + {lda}]\n\
             vfmadd231ps ymm3, ymm15, ymm12\n\
             vfmadd231ps ymm4, ymm15, ymm13\n\
             vfmadd231ps ymm5, ymm15, ymm14\n\
             vbroadcastss ymm15, dword ptr [{a0} + {lda2}]\n\
             vfmadd231ps ymm6, ymm15, ymm12\n\
             vfmadd231ps ymm7, ymm15, ymm13\n\
             vfmadd231ps ymm8, ymm15, ymm14\n\
             vbroadcastss ymm15, dword ptr [{a3}]\n\
             vfmadd231ps ymm9,  ymm15, ymm12\n\
             vfmadd231ps ymm10, ymm15, ymm13\n\
             vfmadd231ps ymm11, ymm15, ymm14\n\
             vmovaps ymm12, [{b} + 96]\n\
             vmovaps ymm13, [{b} + 128]\n\
             vmovaps ymm14, [{b} + 160]\n\
             vbroadcastss ymm15, dword ptr [{a0} + 4]\n\
             vfmadd231ps ymm0, ymm15, ymm12\n\
             vfmadd231ps ymm1, ymm15, ymm13\n\
             vfmadd231ps ymm2, ymm15, ymm14\n\
             vbroadcastss ymm15, dword ptr [{a0} + {lda} + 4]\n\
             vfmadd231ps ymm3, ymm15, ymm12\n\
             vfmadd231ps ymm4, ymm15, ymm13\n\
             vfmadd231ps ymm5, ymm15, ymm14\n\
             vbroadcastss ymm15, dword ptr [{a0} + {lda2} + 4]\n\
             vfmadd231ps ymm6, ymm15, ymm12\n\
             vfmadd231ps ymm7, ymm15, ymm13\n\
             vfmadd231ps ymm8, ymm15, ymm14\n\
             vbroadcastss ymm15, dword ptr [{a3} + 4]\n\
             vfmadd231ps ymm9,  ymm15, ymm12\n\
             vfmadd231ps ymm10, ymm15, ymm13\n\
             vfmadd231ps ymm11, ymm15, ymm14\n\
             vmovaps ymm12, [{b} + 192]\n\
             vmovaps ymm13, [{b} + 224]\n\
             vmovaps ymm14, [{b} + 256]\n\
             vbroadcastss ymm15, dword ptr [{a0} + 8]\n\
             vfmadd231ps ymm0, ymm15, ymm12\n\
             vfmadd231ps ymm1, ymm15, ymm13\n\
             vfmadd231ps ymm2, ymm15, ymm14\n\
             vbroadcastss ymm15, dword ptr [{a0} + {lda} + 8]\n\
             vfmadd231ps ymm3, ymm15, ymm12\n\
             vfmadd231ps ymm4, ymm15, ymm13\n\
             vfmadd231ps ymm5, ymm15, ymm14\n\
             vbroadcastss ymm15, dword ptr [{a0} + {lda2} + 8]\n\
             vfmadd231ps ymm6, ymm15, ymm12\n\
             vfmadd231ps ymm7, ymm15, ymm13\n\
             vfmadd231ps ymm8, ymm15, ymm14\n\
             vbroadcastss ymm15, dword ptr [{a3} + 8]\n\
             vfmadd231ps ymm9,  ymm15, ymm12\n\
             vfmadd231ps ymm10, ymm15, ymm13\n\
             vfmadd231ps ymm11, ymm15, ymm14\n\
             vmovaps ymm12, [{b} + 288]\n\
             vmovaps ymm13, [{b} + 320]\n\
             vmovaps ymm14, [{b} + 352]\n\
             vbroadcastss ymm15, dword ptr [{a0} + 12]\n\
             vfmadd231ps ymm0, ymm15, ymm12\n\
             vfmadd231ps ymm1, ymm15, ymm13\n\
             vfmadd231ps ymm2, ymm15, ymm14\n\
             vbroadcastss ymm15, dword ptr [{a0} + {lda} + 12]\n\
             vfmadd231ps ymm3, ymm15, ymm12\n\
             vfmadd231ps ymm4, ymm15, ymm13\n\
             vfmadd231ps ymm5, ymm15, ymm14\n\
             vbroadcastss ymm15, dword ptr [{a0} + {lda2} + 12]\n\
             vfmadd231ps ymm6, ymm15, ymm12\n\
             vfmadd231ps ymm7, ymm15, ymm13\n\
             vfmadd231ps ymm8, ymm15, ymm14\n\
             vbroadcastss ymm15, dword ptr [{a3} + 12]\n\
             vfmadd231ps ymm9,  ymm15, ymm12\n\
             vfmadd231ps ymm10, ymm15, ymm13\n\
             vfmadd231ps ymm11, ymm15, ymm14\n\
             add {a0}, 16\n\
             add {a3}, 16\n\
             add {b}, 384\n\
             sub {k}, 4\n\
             cmp {k}, 4\n\
             jae 4b\n\
             5:\n\
             test {k}, {k}\n\
             jz ", $done_label, "\n\
             7:\n\
             vmovaps ymm12, [{b} + 0]\n\
             vmovaps ymm13, [{b} + 32]\n\
             vmovaps ymm14, [{b} + 64]\n\
             vbroadcastss ymm15, dword ptr [{a0}]\n\
             vfmadd231ps ymm0, ymm15, ymm12\n\
             vfmadd231ps ymm1, ymm15, ymm13\n\
             vfmadd231ps ymm2, ymm15, ymm14\n\
             vbroadcastss ymm15, dword ptr [{a0} + {lda}]\n\
             vfmadd231ps ymm3, ymm15, ymm12\n\
             vfmadd231ps ymm4, ymm15, ymm13\n\
             vfmadd231ps ymm5, ymm15, ymm14\n\
             vbroadcastss ymm15, dword ptr [{a0} + {lda2}]\n\
             vfmadd231ps ymm6, ymm15, ymm12\n\
             vfmadd231ps ymm7, ymm15, ymm13\n\
             vfmadd231ps ymm8, ymm15, ymm14\n\
             vbroadcastss ymm15, dword ptr [{a3}]\n\
             vfmadd231ps ymm9,  ymm15, ymm12\n\
             vfmadd231ps ymm10, ymm15, ymm13\n\
             vfmadd231ps ymm11, ymm15, ymm14\n\
             add {a0}, 4\n\
             add {a3}, 4\n\
             add {b}, 96\n\
             dec {k}\n\
             jnz 7b\n"
        )
    };
}

#[cfg(target_arch = "x86_64")]
macro_rules! asm_epi_bias_6x16 {
    () => {
        "vmovups ymm12, [{bias} + 0]\n\
         vmovups ymm13, [{bias} + 32]\n\
         vaddps ymm0,  ymm0,  ymm12\n\
         vaddps ymm1,  ymm1,  ymm13\n\
         vaddps ymm2,  ymm2,  ymm12\n\
         vaddps ymm3,  ymm3,  ymm13\n\
         vaddps ymm4,  ymm4,  ymm12\n\
         vaddps ymm5,  ymm5,  ymm13\n\
         vaddps ymm6,  ymm6,  ymm12\n\
         vaddps ymm7,  ymm7,  ymm13\n\
         vaddps ymm8,  ymm8,  ymm12\n\
         vaddps ymm9,  ymm9,  ymm13\n\
         vaddps ymm10, ymm10, ymm12\n\
         vaddps ymm11, ymm11, ymm13\n"
    };
}

#[cfg(target_arch = "x86_64")]
macro_rules! asm_epi_res_6x16 {
    () => {
        "lea {lda2}, [{ldr} + {ldr}]\n\
         lea {a3}, [{res} + {lda2}]\n\
         add {a3}, {ldr}\n\
         vaddps ymm0,  ymm0,  ymmword ptr [{res}]\n\
         vaddps ymm1,  ymm1,  ymmword ptr [{res} + 32]\n\
         vaddps ymm2,  ymm2,  ymmword ptr [{res} + {ldr}]\n\
         vaddps ymm3,  ymm3,  ymmword ptr [{res} + {ldr} + 32]\n\
         vaddps ymm4,  ymm4,  ymmword ptr [{res} + {lda2}]\n\
         vaddps ymm5,  ymm5,  ymmword ptr [{res} + {lda2} + 32]\n\
         vaddps ymm6,  ymm6,  ymmword ptr [{a3}]\n\
         vaddps ymm7,  ymm7,  ymmword ptr [{a3} + 32]\n\
         vaddps ymm8,  ymm8,  ymmword ptr [{a3} + {ldr}]\n\
         vaddps ymm9,  ymm9,  ymmword ptr [{a3} + {ldr} + 32]\n\
         vaddps ymm10, ymm10, ymmword ptr [{a3} + {lda2}]\n\
         vaddps ymm11, ymm11, ymmword ptr [{a3} + {lda2} + 32]\n"
    };
}

#[cfg(target_arch = "x86_64")]
macro_rules! asm_epi_relu_ymm0_11 {
    () => {
        "vxorps ymm14, ymm14, ymm14\n\
         vmaxps ymm0,  ymm0,  ymm14\n\
         vmaxps ymm1,  ymm1,  ymm14\n\
         vmaxps ymm2,  ymm2,  ymm14\n\
         vmaxps ymm3,  ymm3,  ymm14\n\
         vmaxps ymm4,  ymm4,  ymm14\n\
         vmaxps ymm5,  ymm5,  ymm14\n\
         vmaxps ymm6,  ymm6,  ymm14\n\
         vmaxps ymm7,  ymm7,  ymm14\n\
         vmaxps ymm8,  ymm8,  ymm14\n\
         vmaxps ymm9,  ymm9,  ymm14\n\
         vmaxps ymm10, ymm10, ymm14\n\
         vmaxps ymm11, ymm11, ymm14\n"
    };
}

#[cfg(target_arch = "x86_64")]
macro_rules! asm_store_6x16 {
    () => {
        "lea {lda2}, [{ldc} + {ldc}]\n\
         lea {a3}, [{out} + {lda2}]\n\
         add {a3}, {ldc}\n\
         vmovups [{out}],               ymm0\n\
         vmovups [{out} + 32],          ymm1\n\
         vmovups [{out} + {ldc}],       ymm2\n\
         vmovups [{out} + {ldc} + 32],  ymm3\n\
         vmovups [{out} + {lda2}],      ymm4\n\
         vmovups [{out} + {lda2} + 32], ymm5\n\
         vmovups [{a3}],                ymm6\n\
         vmovups [{a3} + 32],           ymm7\n\
         vmovups [{a3} + {ldc}],        ymm8\n\
         vmovups [{a3} + {ldc} + 32],   ymm9\n\
         vmovups [{a3} + {lda2}],       ymm10\n\
         vmovups [{a3} + {lda2} + 32],  ymm11\n"
    };
}

#[cfg(target_arch = "x86_64")]
macro_rules! asm_epi_bias_4x24 {
    () => {
        "vmovups ymm12, [{bias} + 0]\n\
         vmovups ymm13, [{bias} + 32]\n\
         vmovups ymm14, [{bias} + 64]\n\
         vaddps ymm0,  ymm0,  ymm12\n\
         vaddps ymm1,  ymm1,  ymm13\n\
         vaddps ymm2,  ymm2,  ymm14\n\
         vaddps ymm3,  ymm3,  ymm12\n\
         vaddps ymm4,  ymm4,  ymm13\n\
         vaddps ymm5,  ymm5,  ymm14\n\
         vaddps ymm6,  ymm6,  ymm12\n\
         vaddps ymm7,  ymm7,  ymm13\n\
         vaddps ymm8,  ymm8,  ymm14\n\
         vaddps ymm9,  ymm9,  ymm12\n\
         vaddps ymm10, ymm10, ymm13\n\
         vaddps ymm11, ymm11, ymm14\n"
    };
}

#[cfg(target_arch = "x86_64")]
macro_rules! asm_epi_res_4x24 {
    () => {
        "lea {lda2}, [{ldr} + {ldr}]\n\
         lea {a3}, [{res} + {lda2}]\n\
         add {a3}, {ldr}\n\
         vaddps ymm0,  ymm0,  ymmword ptr [{res}]\n\
         vaddps ymm1,  ymm1,  ymmword ptr [{res} + 32]\n\
         vaddps ymm2,  ymm2,  ymmword ptr [{res} + 64]\n\
         vaddps ymm3,  ymm3,  ymmword ptr [{res} + {ldr}]\n\
         vaddps ymm4,  ymm4,  ymmword ptr [{res} + {ldr} + 32]\n\
         vaddps ymm5,  ymm5,  ymmword ptr [{res} + {ldr} + 64]\n\
         vaddps ymm6,  ymm6,  ymmword ptr [{res} + {lda2}]\n\
         vaddps ymm7,  ymm7,  ymmword ptr [{res} + {lda2} + 32]\n\
         vaddps ymm8,  ymm8,  ymmword ptr [{res} + {lda2} + 64]\n\
         vaddps ymm9,  ymm9,  ymmword ptr [{a3}]\n\
         vaddps ymm10, ymm10, ymmword ptr [{a3} + 32]\n\
         vaddps ymm11, ymm11, ymmword ptr [{a3} + 64]\n"
    };
}

#[cfg(target_arch = "x86_64")]
macro_rules! asm_store_4x24 {
    () => {
        "lea {lda2}, [{ldc} + {ldc}]\n\
         lea {a3}, [{out} + {lda2}]\n\
         add {a3}, {ldc}\n\
         vmovups [{out}],               ymm0\n\
         vmovups [{out} + 32],          ymm1\n\
         vmovups [{out} + 64],          ymm2\n\
         vmovups [{out} + {ldc}],       ymm3\n\
         vmovups [{out} + {ldc} + 32],  ymm4\n\
         vmovups [{out} + {ldc} + 64],  ymm5\n\
         vmovups [{out} + {lda2}],      ymm6\n\
         vmovups [{out} + {lda2} + 32], ymm7\n\
         vmovups [{out} + {lda2} + 64], ymm8\n\
         vmovups [{a3}],                ymm9\n\
         vmovups [{a3} + 32],           ymm10\n\
         vmovups [{a3} + 64],           ymm11\n"
    };
}

/// Aligned tile store for intermediate KC chunks and general epilogue fallback (`6x16`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn ukernel_6x16_asm(
    a_ptr: *const f32,
    lda_bytes: usize,
    b_ptr: *const f32,
    k: usize,
    c_ptr: *mut f32,
    accumulate: usize,
) {
    let a0 = a_ptr;
    let b = b_ptr;
    let k_rem = k;
    unsafe {
        core::arch::asm!(
            "test {acc}, {acc}",
            "jnz 2f",
            asm_zero_ymm0_11!(),
            "jmp 3f",
            "2:",
            "vmovaps ymm0,  [{c} + 0]",
            "vmovaps ymm1,  [{c} + 32]",
            "vmovaps ymm2,  [{c} + 64]",
            "vmovaps ymm3,  [{c} + 96]",
            "vmovaps ymm4,  [{c} + 128]",
            "vmovaps ymm5,  [{c} + 160]",
            "vmovaps ymm6,  [{c} + 192]",
            "vmovaps ymm7,  [{c} + 224]",
            "vmovaps ymm8,  [{c} + 256]",
            "vmovaps ymm9,  [{c} + 288]",
            "vmovaps ymm10, [{c} + 320]",
            "vmovaps ymm11, [{c} + 352]",
            "3:",
            "lea {lda2}, [{lda} + {lda}]",
            "lea {a3}, [{a0} + {lda2}]",
            "add {a3}, {lda}",
            asm_kloop_6x16!("6f"),
            "6:",
            "vmovaps [{c} + 0],   ymm0",
            "vmovaps [{c} + 32],  ymm1",
            "vmovaps [{c} + 64],  ymm2",
            "vmovaps [{c} + 96],  ymm3",
            "vmovaps [{c} + 128], ymm4",
            "vmovaps [{c} + 160], ymm5",
            "vmovaps [{c} + 192], ymm6",
            "vmovaps [{c} + 224], ymm7",
            "vmovaps [{c} + 256], ymm8",
            "vmovaps [{c} + 288], ymm9",
            "vmovaps [{c} + 320], ymm10",
            "vmovaps [{c} + 352], ymm11",
            a0 = inout(reg) a0 => _,
            b = inout(reg) b => _,
            k = inout(reg) k_rem => _,
            lda = in(reg) lda_bytes,
            c = in(reg) c_ptr,
            acc = in(reg) accumulate,
            lda2 = out(reg) _,
            a3 = out(reg) _,
            out("ymm0") _, out("ymm1") _, out("ymm2") _, out("ymm3") _,
            out("ymm4") _, out("ymm5") _, out("ymm6") _, out("ymm7") _,
            out("ymm8") _, out("ymm9") _, out("ymm10") _, out("ymm11") _,
            out("ymm12") _, out("ymm13") _, out("ymm14") _, out("ymm15") _,
            options(nostack),
        );
    }
}

/// Aligned tile store for intermediate KC chunks and general epilogue fallback (`4x24`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn ukernel_4x24_asm(
    a_ptr: *const f32,
    lda_bytes: usize,
    b_ptr: *const f32,
    k: usize,
    c_ptr: *mut f32,
    accumulate: usize,
) {
    let a0 = a_ptr;
    let b = b_ptr;
    let k_rem = k;
    unsafe {
        core::arch::asm!(
            "test {acc}, {acc}",
            "jnz 2f",
            asm_zero_ymm0_11!(),
            "jmp 3f",
            "2:",
            "vmovaps ymm0,  [{c} + 0]",
            "vmovaps ymm1,  [{c} + 32]",
            "vmovaps ymm2,  [{c} + 64]",
            "vmovaps ymm3,  [{c} + 96]",
            "vmovaps ymm4,  [{c} + 128]",
            "vmovaps ymm5,  [{c} + 160]",
            "vmovaps ymm6,  [{c} + 192]",
            "vmovaps ymm7,  [{c} + 224]",
            "vmovaps ymm8,  [{c} + 256]",
            "vmovaps ymm9,  [{c} + 288]",
            "vmovaps ymm10, [{c} + 320]",
            "vmovaps ymm11, [{c} + 352]",
            "3:",
            "lea {lda2}, [{lda} + {lda}]",
            "lea {a3}, [{a0} + {lda2}]",
            "add {a3}, {lda}",
            asm_kloop_4x24!("6f"),
            "6:",
            "vmovaps [{c} + 0],   ymm0",
            "vmovaps [{c} + 32],  ymm1",
            "vmovaps [{c} + 64],  ymm2",
            "vmovaps [{c} + 96],  ymm3",
            "vmovaps [{c} + 128], ymm4",
            "vmovaps [{c} + 160], ymm5",
            "vmovaps [{c} + 192], ymm6",
            "vmovaps [{c} + 224], ymm7",
            "vmovaps [{c} + 256], ymm8",
            "vmovaps [{c} + 288], ymm9",
            "vmovaps [{c} + 320], ymm10",
            "vmovaps [{c} + 352], ymm11",
            a0 = inout(reg) a0 => _,
            b = inout(reg) b => _,
            k = inout(reg) k_rem => _,
            lda = in(reg) lda_bytes,
            c = in(reg) c_ptr,
            acc = in(reg) accumulate,
            lda2 = out(reg) _,
            a3 = out(reg) _,
            out("ymm0") _, out("ymm1") _, out("ymm2") _, out("ymm3") _,
            out("ymm4") _, out("ymm5") _, out("ymm6") _, out("ymm7") _,
            out("ymm8") _, out("ymm9") _, out("ymm10") _, out("ymm11") _,
            out("ymm12") _, out("ymm13") _, out("ymm14") _, out("ymm15") _,
            options(nostack),
        );
    }
}

/// 4x K-unrolled `2x24` inline ASM tail kernel (used for `rm == 2` on `N24` panels).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn ukernel_2x24_asm(
    a_ptr: *const f32,
    lda_bytes: usize,
    b_ptr: *const f32,
    k: usize,
    c_ptr: *mut f32,
    accumulate: usize,
) {
    let a0 = a_ptr;
    let b = b_ptr;
    let k_rem = k;
    unsafe {
        core::arch::asm!(
            "test {acc}, {acc}",
            "jnz 2f",
            "vxorps ymm0, ymm0, ymm0",
            "vxorps ymm1, ymm1, ymm1",
            "vxorps ymm2, ymm2, ymm2",
            "vxorps ymm3, ymm3, ymm3",
            "vxorps ymm4, ymm4, ymm4",
            "vxorps ymm5, ymm5, ymm5",
            "jmp 3f",
            "2:",
            "vmovaps ymm0, [{c} + 0]",
            "vmovaps ymm1, [{c} + 32]",
            "vmovaps ymm2, [{c} + 64]",
            "vmovaps ymm3, [{c} + 96]",
            "vmovaps ymm4, [{c} + 128]",
            "vmovaps ymm5, [{c} + 160]",
            "3:",
            "cmp {k}, 4",
            "jb 5f",
            "4:",
            "vmovaps ymm12, [{b} + 0]",
            "vmovaps ymm13, [{b} + 32]",
            "vmovaps ymm14, [{b} + 64]",
            "vbroadcastss ymm15, dword ptr [{a0}]",
            "vfmadd231ps ymm0, ymm15, ymm12",
            "vfmadd231ps ymm1, ymm15, ymm13",
            "vfmadd231ps ymm2, ymm15, ymm14",
            "vbroadcastss ymm15, dword ptr [{a0} + {lda}]",
            "vfmadd231ps ymm3, ymm15, ymm12",
            "vfmadd231ps ymm4, ymm15, ymm13",
            "vfmadd231ps ymm5, ymm15, ymm14",
            "vmovaps ymm12, [{b} + 96]",
            "vmovaps ymm13, [{b} + 128]",
            "vmovaps ymm14, [{b} + 160]",
            "vbroadcastss ymm15, dword ptr [{a0} + 4]",
            "vfmadd231ps ymm0, ymm15, ymm12",
            "vfmadd231ps ymm1, ymm15, ymm13",
            "vfmadd231ps ymm2, ymm15, ymm14",
            "vbroadcastss ymm15, dword ptr [{a0} + {lda} + 4]",
            "vfmadd231ps ymm3, ymm15, ymm12",
            "vfmadd231ps ymm4, ymm15, ymm13",
            "vfmadd231ps ymm5, ymm15, ymm14",
            "vmovaps ymm12, [{b} + 192]",
            "vmovaps ymm13, [{b} + 224]",
            "vmovaps ymm14, [{b} + 256]",
            "vbroadcastss ymm15, dword ptr [{a0} + 8]",
            "vfmadd231ps ymm0, ymm15, ymm12",
            "vfmadd231ps ymm1, ymm15, ymm13",
            "vfmadd231ps ymm2, ymm15, ymm14",
            "vbroadcastss ymm15, dword ptr [{a0} + {lda} + 8]",
            "vfmadd231ps ymm3, ymm15, ymm12",
            "vfmadd231ps ymm4, ymm15, ymm13",
            "vfmadd231ps ymm5, ymm15, ymm14",
            "vmovaps ymm12, [{b} + 288]",
            "vmovaps ymm13, [{b} + 320]",
            "vmovaps ymm14, [{b} + 352]",
            "vbroadcastss ymm15, dword ptr [{a0} + 12]",
            "vfmadd231ps ymm0, ymm15, ymm12",
            "vfmadd231ps ymm1, ymm15, ymm13",
            "vfmadd231ps ymm2, ymm15, ymm14",
            "vbroadcastss ymm15, dword ptr [{a0} + {lda} + 12]",
            "vfmadd231ps ymm3, ymm15, ymm12",
            "vfmadd231ps ymm4, ymm15, ymm13",
            "vfmadd231ps ymm5, ymm15, ymm14",
            "add {a0}, 16",
            "add {b}, 384",
            "sub {k}, 4",
            "cmp {k}, 4",
            "jae 4b",
            "5:",
            "test {k}, {k}",
            "jz 6f",
            "7:",
            "vmovaps ymm12, [{b} + 0]",
            "vmovaps ymm13, [{b} + 32]",
            "vmovaps ymm14, [{b} + 64]",
            "vbroadcastss ymm15, dword ptr [{a0}]",
            "vfmadd231ps ymm0, ymm15, ymm12",
            "vfmadd231ps ymm1, ymm15, ymm13",
            "vfmadd231ps ymm2, ymm15, ymm14",
            "vbroadcastss ymm15, dword ptr [{a0} + {lda}]",
            "vfmadd231ps ymm3, ymm15, ymm12",
            "vfmadd231ps ymm4, ymm15, ymm13",
            "vfmadd231ps ymm5, ymm15, ymm14",
            "add {a0}, 4",
            "add {b}, 96",
            "dec {k}",
            "jnz 7b",
            "6:",
            "vmovaps [{c} + 0],   ymm0",
            "vmovaps [{c} + 32],  ymm1",
            "vmovaps [{c} + 64],  ymm2",
            "vmovaps [{c} + 96],  ymm3",
            "vmovaps [{c} + 128], ymm4",
            "vmovaps [{c} + 160], ymm5",
            a0 = inout(reg) a0 => _,
            b = inout(reg) b => _,
            k = inout(reg) k_rem => _,
            lda = in(reg) lda_bytes,
            c = in(reg) c_ptr,
            acc = in(reg) accumulate,
            out("ymm0") _, out("ymm1") _, out("ymm2") _,
            out("ymm3") _, out("ymm4") _, out("ymm5") _,
            out("ymm12") _, out("ymm13") _, out("ymm14") _, out("ymm15") _,
            options(nostack),
        );
    }
}

/// Macro generating ZERO-BRANCH specialized fused-epilogue inline ASM microkernels (`raw`, `bias`,
/// `bias_relu`, `bias_res`, `res`) in both zero-init (single-KC) and acc-init (multi-KC) forms,
/// with ZERO `FusedStoreArgs` struct indirection and ZERO epilogue branches!
#[cfg(target_arch = "x86_64")]
macro_rules! define_specialized_ukernels {
    ($kloop:ident, $bias_m:ident, $res_m:ident, $store_m:ident,
     $fn_raw:ident, $fn_raw_acc:ident,
     $fn_bias:ident, $fn_bias_acc:ident,
     $fn_brelu:ident, $fn_brelu_acc:ident,
     $fn_bres:ident, $fn_bres_acc:ident,
     $fn_res:ident, $fn_res_acc:ident) => {
        #[target_feature(enable = "avx2,fma")]
        unsafe fn $fn_raw(a_ptr: *const f32, lda_bytes: usize, b_ptr: *const f32, k: usize, out_ptr: *mut f32, ldc_bytes: usize) {
            unsafe {
                core::arch::asm!(
                    asm_zero_ymm0_11!(),
                    "lea {lda2}, [{lda} + {lda}]",
                    "lea {a3}, [{a0} + {lda2}]",
                    "add {a3}, {lda}",
                    $kloop!("6f"),
                    "6:",
                    $store_m!(),
                    a0 = inout(reg) a_ptr => _,
                    b = inout(reg) b_ptr => _,
                    k = inout(reg) k => _,
                    lda = in(reg) lda_bytes,
                    out = in(reg) out_ptr,
                    ldc = in(reg) ldc_bytes,
                    lda2 = out(reg) _,
                    a3 = out(reg) _,
                    out("ymm0") _, out("ymm1") _, out("ymm2") _, out("ymm3") _,
                    out("ymm4") _, out("ymm5") _, out("ymm6") _, out("ymm7") _,
                    out("ymm8") _, out("ymm9") _, out("ymm10") _, out("ymm11") _,
                    out("ymm12") _, out("ymm13") _, out("ymm14") _, out("ymm15") _,
                    options(nostack),
                );
            }
        }

        #[target_feature(enable = "avx2,fma")]
        unsafe fn $fn_raw_acc(a_ptr: *const f32, lda_bytes: usize, b_ptr: *const f32, k: usize, acc_in: *const f32, out_ptr: *mut f32, ldc_bytes: usize) {
            unsafe {
                core::arch::asm!(
                    asm_load_ymm0_11_from_a3!(),
                    "lea {lda2}, [{lda} + {lda}]",
                    "lea {a3}, [{a0} + {lda2}]",
                    "add {a3}, {lda}",
                    $kloop!("6f"),
                    "6:",
                    $store_m!(),
                    a0 = inout(reg) a_ptr => _,
                    b = inout(reg) b_ptr => _,
                    k = inout(reg) k => _,
                    lda = in(reg) lda_bytes,
                    a3 = inout(reg) acc_in => _,
                    out = in(reg) out_ptr,
                    ldc = in(reg) ldc_bytes,
                    lda2 = out(reg) _,
                    out("ymm0") _, out("ymm1") _, out("ymm2") _, out("ymm3") _,
                    out("ymm4") _, out("ymm5") _, out("ymm6") _, out("ymm7") _,
                    out("ymm8") _, out("ymm9") _, out("ymm10") _, out("ymm11") _,
                    out("ymm12") _, out("ymm13") _, out("ymm14") _, out("ymm15") _,
                    options(nostack),
                );
            }
        }

        #[target_feature(enable = "avx2,fma")]
        unsafe fn $fn_bias(a_ptr: *const f32, lda_bytes: usize, b_ptr: *const f32, k: usize, bias_ptr: *const f32, out_ptr: *mut f32, ldc_bytes: usize) {
            unsafe {
                core::arch::asm!(
                    asm_zero_ymm0_11!(),
                    "lea {lda2}, [{lda} + {lda}]",
                    "lea {a3}, [{a0} + {lda2}]",
                    "add {a3}, {lda}",
                    $kloop!("6f"),
                    "6:",
                    $bias_m!(),
                    $store_m!(),
                    a0 = inout(reg) a_ptr => _,
                    b = inout(reg) b_ptr => _,
                    k = inout(reg) k => _,
                    lda = in(reg) lda_bytes,
                    bias = in(reg) bias_ptr,
                    out = in(reg) out_ptr,
                    ldc = in(reg) ldc_bytes,
                    lda2 = out(reg) _,
                    a3 = out(reg) _,
                    out("ymm0") _, out("ymm1") _, out("ymm2") _, out("ymm3") _,
                    out("ymm4") _, out("ymm5") _, out("ymm6") _, out("ymm7") _,
                    out("ymm8") _, out("ymm9") _, out("ymm10") _, out("ymm11") _,
                    out("ymm12") _, out("ymm13") _, out("ymm14") _, out("ymm15") _,
                    options(nostack),
                );
            }
        }

        #[target_feature(enable = "avx2,fma")]
        #[allow(clippy::too_many_arguments)]
        unsafe fn $fn_bias_acc(a_ptr: *const f32, lda_bytes: usize, b_ptr: *const f32, k: usize, acc_in: *const f32, bias_ptr: *const f32, out_ptr: *mut f32, ldc_bytes: usize) {
            unsafe {
                core::arch::asm!(
                    asm_load_ymm0_11_from_a3!(),
                    "lea {lda2}, [{lda} + {lda}]",
                    "lea {a3}, [{a0} + {lda2}]",
                    "add {a3}, {lda}",
                    $kloop!("6f"),
                    "6:",
                    $bias_m!(),
                    $store_m!(),
                    a0 = inout(reg) a_ptr => _,
                    b = inout(reg) b_ptr => _,
                    k = inout(reg) k => _,
                    lda = in(reg) lda_bytes,
                    a3 = inout(reg) acc_in => _,
                    bias = in(reg) bias_ptr,
                    out = in(reg) out_ptr,
                    ldc = in(reg) ldc_bytes,
                    lda2 = out(reg) _,
                    out("ymm0") _, out("ymm1") _, out("ymm2") _, out("ymm3") _,
                    out("ymm4") _, out("ymm5") _, out("ymm6") _, out("ymm7") _,
                    out("ymm8") _, out("ymm9") _, out("ymm10") _, out("ymm11") _,
                    out("ymm12") _, out("ymm13") _, out("ymm14") _, out("ymm15") _,
                    options(nostack),
                );
            }
        }

        #[target_feature(enable = "avx2,fma")]
        unsafe fn $fn_brelu(a_ptr: *const f32, lda_bytes: usize, b_ptr: *const f32, k: usize, bias_ptr: *const f32, out_ptr: *mut f32, ldc_bytes: usize) {
            unsafe {
                core::arch::asm!(
                    asm_zero_ymm0_11!(),
                    "lea {lda2}, [{lda} + {lda}]",
                    "lea {a3}, [{a0} + {lda2}]",
                    "add {a3}, {lda}",
                    $kloop!("6f"),
                    "6:",
                    $bias_m!(),
                    asm_epi_relu_ymm0_11!(),
                    $store_m!(),
                    a0 = inout(reg) a_ptr => _,
                    b = inout(reg) b_ptr => _,
                    k = inout(reg) k => _,
                    lda = in(reg) lda_bytes,
                    bias = in(reg) bias_ptr,
                    out = in(reg) out_ptr,
                    ldc = in(reg) ldc_bytes,
                    lda2 = out(reg) _,
                    a3 = out(reg) _,
                    out("ymm0") _, out("ymm1") _, out("ymm2") _, out("ymm3") _,
                    out("ymm4") _, out("ymm5") _, out("ymm6") _, out("ymm7") _,
                    out("ymm8") _, out("ymm9") _, out("ymm10") _, out("ymm11") _,
                    out("ymm12") _, out("ymm13") _, out("ymm14") _, out("ymm15") _,
                    options(nostack),
                );
            }
        }

        #[target_feature(enable = "avx2,fma")]
        #[allow(clippy::too_many_arguments)]
        unsafe fn $fn_brelu_acc(a_ptr: *const f32, lda_bytes: usize, b_ptr: *const f32, k: usize, acc_in: *const f32, bias_ptr: *const f32, out_ptr: *mut f32, ldc_bytes: usize) {
            unsafe {
                core::arch::asm!(
                    asm_load_ymm0_11_from_a3!(),
                    "lea {lda2}, [{lda} + {lda}]",
                    "lea {a3}, [{a0} + {lda2}]",
                    "add {a3}, {lda}",
                    $kloop!("6f"),
                    "6:",
                    $bias_m!(),
                    asm_epi_relu_ymm0_11!(),
                    $store_m!(),
                    a0 = inout(reg) a_ptr => _,
                    b = inout(reg) b_ptr => _,
                    k = inout(reg) k => _,
                    lda = in(reg) lda_bytes,
                    a3 = inout(reg) acc_in => _,
                    bias = in(reg) bias_ptr,
                    out = in(reg) out_ptr,
                    ldc = in(reg) ldc_bytes,
                    lda2 = out(reg) _,
                    out("ymm0") _, out("ymm1") _, out("ymm2") _, out("ymm3") _,
                    out("ymm4") _, out("ymm5") _, out("ymm6") _, out("ymm7") _,
                    out("ymm8") _, out("ymm9") _, out("ymm10") _, out("ymm11") _,
                    out("ymm12") _, out("ymm13") _, out("ymm14") _, out("ymm15") _,
                    options(nostack),
                );
            }
        }

        #[target_feature(enable = "avx2,fma")]
        #[allow(clippy::too_many_arguments)]
        unsafe fn $fn_bres(a_ptr: *const f32, lda_bytes: usize, b_ptr: *const f32, k: usize, bias_ptr: *const f32, res_ptr: *const f32, ldr_bytes: usize, out_ptr: *mut f32, ldc_bytes: usize) {
            unsafe {
                core::arch::asm!(
                    asm_zero_ymm0_11!(),
                    "lea {lda2}, [{lda} + {lda}]",
                    "lea {a3}, [{a0} + {lda2}]",
                    "add {a3}, {lda}",
                    $kloop!("6f"),
                    "6:",
                    $bias_m!(),
                    $res_m!(),
                    $store_m!(),
                    a0 = inout(reg) a_ptr => _,
                    b = inout(reg) b_ptr => _,
                    k = inout(reg) k => _,
                    lda = in(reg) lda_bytes,
                    bias = in(reg) bias_ptr,
                    res = in(reg) res_ptr,
                    ldr = in(reg) ldr_bytes,
                    out = in(reg) out_ptr,
                    ldc = in(reg) ldc_bytes,
                    lda2 = out(reg) _,
                    a3 = out(reg) _,
                    out("ymm0") _, out("ymm1") _, out("ymm2") _, out("ymm3") _,
                    out("ymm4") _, out("ymm5") _, out("ymm6") _, out("ymm7") _,
                    out("ymm8") _, out("ymm9") _, out("ymm10") _, out("ymm11") _,
                    out("ymm12") _, out("ymm13") _, out("ymm14") _, out("ymm15") _,
                    options(nostack),
                );
            }
        }

        #[target_feature(enable = "avx2,fma")]
        #[allow(clippy::too_many_arguments)]
        unsafe fn $fn_bres_acc(a_ptr: *const f32, lda_bytes: usize, b_ptr: *const f32, k: usize, acc_in: *const f32, bias_ptr: *const f32, res_ptr: *const f32, ldr_bytes: usize, out_ptr: *mut f32, ldc_bytes: usize) {
            unsafe {
                core::arch::asm!(
                    asm_load_ymm0_11_from_a3!(),
                    "lea {lda2}, [{lda} + {lda}]",
                    "lea {a3}, [{a0} + {lda2}]",
                    "add {a3}, {lda}",
                    $kloop!("6f"),
                    "6:",
                    $bias_m!(),
                    $res_m!(),
                    $store_m!(),
                    a0 = inout(reg) a_ptr => _,
                    b = inout(reg) b_ptr => _,
                    k = inout(reg) k => _,
                    lda = in(reg) lda_bytes,
                    a3 = inout(reg) acc_in => _,
                    bias = in(reg) bias_ptr,
                    res = in(reg) res_ptr,
                    ldr = in(reg) ldr_bytes,
                    out = in(reg) out_ptr,
                    ldc = in(reg) ldc_bytes,
                    lda2 = out(reg) _,
                    out("ymm0") _, out("ymm1") _, out("ymm2") _, out("ymm3") _,
                    out("ymm4") _, out("ymm5") _, out("ymm6") _, out("ymm7") _,
                    out("ymm8") _, out("ymm9") _, out("ymm10") _, out("ymm11") _,
                    out("ymm12") _, out("ymm13") _, out("ymm14") _, out("ymm15") _,
                    options(nostack),
                );
            }
        }

        #[target_feature(enable = "avx2,fma")]
        #[allow(clippy::too_many_arguments)]
        unsafe fn $fn_res(a_ptr: *const f32, lda_bytes: usize, b_ptr: *const f32, k: usize, res_ptr: *const f32, ldr_bytes: usize, out_ptr: *mut f32, ldc_bytes: usize) {
            unsafe {
                core::arch::asm!(
                    asm_zero_ymm0_11!(),
                    "lea {lda2}, [{lda} + {lda}]",
                    "lea {a3}, [{a0} + {lda2}]",
                    "add {a3}, {lda}",
                    $kloop!("6f"),
                    "6:",
                    $res_m!(),
                    $store_m!(),
                    a0 = inout(reg) a_ptr => _,
                    b = inout(reg) b_ptr => _,
                    k = inout(reg) k => _,
                    lda = in(reg) lda_bytes,
                    res = in(reg) res_ptr,
                    ldr = in(reg) ldr_bytes,
                    out = in(reg) out_ptr,
                    ldc = in(reg) ldc_bytes,
                    lda2 = out(reg) _,
                    a3 = out(reg) _,
                    out("ymm0") _, out("ymm1") _, out("ymm2") _, out("ymm3") _,
                    out("ymm4") _, out("ymm5") _, out("ymm6") _, out("ymm7") _,
                    out("ymm8") _, out("ymm9") _, out("ymm10") _, out("ymm11") _,
                    out("ymm12") _, out("ymm13") _, out("ymm14") _, out("ymm15") _,
                    options(nostack),
                );
            }
        }

        #[target_feature(enable = "avx2,fma")]
        #[allow(clippy::too_many_arguments)]
        unsafe fn $fn_res_acc(a_ptr: *const f32, lda_bytes: usize, b_ptr: *const f32, k: usize, acc_in: *const f32, res_ptr: *const f32, ldr_bytes: usize, out_ptr: *mut f32, ldc_bytes: usize) {
            unsafe {
                core::arch::asm!(
                    asm_load_ymm0_11_from_a3!(),
                    "lea {lda2}, [{lda} + {lda}]",
                    "lea {a3}, [{a0} + {lda2}]",
                    "add {a3}, {lda}",
                    $kloop!("6f"),
                    "6:",
                    $res_m!(),
                    $store_m!(),
                    a0 = inout(reg) a_ptr => _,
                    b = inout(reg) b_ptr => _,
                    k = inout(reg) k => _,
                    lda = in(reg) lda_bytes,
                    a3 = inout(reg) acc_in => _,
                    res = in(reg) res_ptr,
                    ldr = in(reg) ldr_bytes,
                    out = in(reg) out_ptr,
                    ldc = in(reg) ldc_bytes,
                    lda2 = out(reg) _,
                    out("ymm0") _, out("ymm1") _, out("ymm2") _, out("ymm3") _,
                    out("ymm4") _, out("ymm5") _, out("ymm6") _, out("ymm7") _,
                    out("ymm8") _, out("ymm9") _, out("ymm10") _, out("ymm11") _,
                    out("ymm12") _, out("ymm13") _, out("ymm14") _, out("ymm15") _,
                    options(nostack),
                );
            }
        }
    };
}

#[cfg(target_arch = "x86_64")]
define_specialized_ukernels!(
    asm_kloop_6x16, asm_epi_bias_6x16, asm_epi_res_6x16, asm_store_6x16,
    ukernel_6x16_raw_asm, ukernel_6x16_raw_acc_asm,
    ukernel_6x16_bias_asm, ukernel_6x16_bias_acc_asm,
    ukernel_6x16_bias_relu_asm, ukernel_6x16_bias_relu_acc_asm,
    ukernel_6x16_bias_res_asm, ukernel_6x16_bias_res_acc_asm,
    ukernel_6x16_res_asm, ukernel_6x16_res_acc_asm
);

#[cfg(target_arch = "x86_64")]
define_specialized_ukernels!(
    asm_kloop_4x24, asm_epi_bias_4x24, asm_epi_res_4x24, asm_store_4x24,
    ukernel_4x24_raw_asm, ukernel_4x24_raw_acc_asm,
    ukernel_4x24_bias_asm, ukernel_4x24_bias_acc_asm,
    ukernel_4x24_bias_relu_asm, ukernel_4x24_bias_relu_acc_asm,
    ukernel_4x24_bias_res_asm, ukernel_4x24_bias_res_acc_asm,
    ukernel_4x24_res_asm, ukernel_4x24_res_acc_asm
);

/// Single-call fused `6x16` GEMM + Bias + 8-chain direct-in-`x` GELU + store ASM (`bb_pw1` hot path!):
/// - Adds `bias[0..16]` in-register to all 6 rows (loads bias ONCE instead of 3x!)
/// - Never spills raw accumulators; keeps rows 0..1 live in `ymm0..ymm3` into pair 0
/// - Pins `abs_mask` (`ymm15`) and `sat_x` (`ymm14`) across all 3 row-pairs
/// - Eliminates `inv_sqrt2` multiply by using direct-in-`x` `[5/5]` minimax coefficients (`GELU_CONSTS`)
#[cfg(target_arch = "x86_64")]
macro_rules! asm_epilogue_6x16_bias_gelu {
    () => {
        concat!(
            asm_epi_bias_6x16!(),
            "vmovaps [{buf} + 0],   ymm0\n\
             vmovaps [{buf} + 32],  ymm1\n\
             vmovaps [{buf} + 64],  ymm2\n\
             vmovaps [{buf} + 96],  ymm3\n\
             vmovaps [{buf} + 128], ymm4\n\
             vmovaps [{buf} + 160], ymm5\n\
             vmovaps [{buf} + 192], ymm6\n\
             vmovaps [{buf} + 224], ymm7\n\
             vmovaps [{buf} + 256], ymm8\n\
             vmovaps [{buf} + 288], ymm9\n\
             vmovaps [{buf} + 320], ymm10\n\
             vmovaps [{buf} + 352], ymm11\n\
             lea {a3}, [{buf} + 384]\n\
             lea {lda2}, [{ldc} + {ldc}]\n\
             vbroadcastss ymm15, dword ptr [{c} + 4]\n\
             vbroadcastss ymm14, dword ptr [{c} + 8]\n\
             mov {k}, 3\n\
             jmp 8f\n\
             7:\n\
             vmovaps ymm0, [{buf} + 0]\n\
             vmovaps ymm1, [{buf} + 32]\n\
             vmovaps ymm2, [{buf} + 64]\n\
             vmovaps ymm3, [{buf} + 96]\n\
             8:\n\
             vandps ymm0, ymm0, ymm15\n\
             vandps ymm1, ymm1, ymm15\n\
             vandps ymm2, ymm2, ymm15\n\
             vandps ymm3, ymm3, ymm15\n\
             vminps ymm0, ymm0, ymm14\n\
             vminps ymm1, ymm1, ymm14\n\
             vminps ymm2, ymm2, ymm14\n\
             vminps ymm3, ymm3, ymm14\n\
             vmovaps [{a3} + 0],  ymm0\n\
             vmovaps [{a3} + 32], ymm1\n\
             vmovaps [{a3} + 64], ymm2\n\
             vmovaps [{a3} + 96], ymm3\n\
             vmulps ymm0, ymm0, ymm0\n\
             vmulps ymm1, ymm1, ymm1\n\
             vmulps ymm2, ymm2, ymm2\n\
             vmulps ymm3, ymm3, ymm3\n\
             vbroadcastss ymm4,  dword ptr [{c} + 16]\n\
             vbroadcastss ymm12, dword ptr [{c} + 20]\n\
             vbroadcastss ymm8,  dword ptr [{c} + 40]\n\
             vbroadcastss ymm13, dword ptr [{c} + 44]\n\
             vmovaps ymm5, ymm4\n\
             vmovaps ymm6, ymm4\n\
             vmovaps ymm7, ymm4\n\
             vmovaps ymm9, ymm8\n\
             vmovaps ymm10, ymm8\n\
             vmovaps ymm11, ymm8\n\
             vfmadd213ps ymm4,  ymm0, ymm12\n\
             vfmadd213ps ymm5,  ymm1, ymm12\n\
             vfmadd213ps ymm6,  ymm2, ymm12\n\
             vfmadd213ps ymm7,  ymm3, ymm12\n\
             vfmadd213ps ymm8,  ymm0, ymm13\n\
             vfmadd213ps ymm9,  ymm1, ymm13\n\
             vfmadd213ps ymm10, ymm2, ymm13\n\
             vfmadd213ps ymm11, ymm3, ymm13\n\
             vbroadcastss ymm12, dword ptr [{c} + 24]\n\
             vbroadcastss ymm13, dword ptr [{c} + 48]\n\
             vfmadd213ps ymm4,  ymm0, ymm12\n\
             vfmadd213ps ymm5,  ymm1, ymm12\n\
             vfmadd213ps ymm6,  ymm2, ymm12\n\
             vfmadd213ps ymm7,  ymm3, ymm12\n\
             vfmadd213ps ymm8,  ymm0, ymm13\n\
             vfmadd213ps ymm9,  ymm1, ymm13\n\
             vfmadd213ps ymm10, ymm2, ymm13\n\
             vfmadd213ps ymm11, ymm3, ymm13\n\
             vbroadcastss ymm12, dword ptr [{c} + 28]\n\
             vbroadcastss ymm13, dword ptr [{c} + 52]\n\
             vfmadd213ps ymm4,  ymm0, ymm12\n\
             vfmadd213ps ymm5,  ymm1, ymm12\n\
             vfmadd213ps ymm6,  ymm2, ymm12\n\
             vfmadd213ps ymm7,  ymm3, ymm12\n\
             vfmadd213ps ymm8,  ymm0, ymm13\n\
             vfmadd213ps ymm9,  ymm1, ymm13\n\
             vfmadd213ps ymm10, ymm2, ymm13\n\
             vfmadd213ps ymm11, ymm3, ymm13\n\
             vbroadcastss ymm12, dword ptr [{c} + 32]\n\
             vbroadcastss ymm13, dword ptr [{c} + 56]\n\
             vfmadd213ps ymm4,  ymm0, ymm12\n\
             vfmadd213ps ymm5,  ymm1, ymm12\n\
             vfmadd213ps ymm6,  ymm2, ymm12\n\
             vfmadd213ps ymm7,  ymm3, ymm12\n\
             vfmadd213ps ymm8,  ymm0, ymm13\n\
             vfmadd213ps ymm9,  ymm1, ymm13\n\
             vfmadd213ps ymm10, ymm2, ymm13\n\
             vfmadd213ps ymm11, ymm3, ymm13\n\
             vbroadcastss ymm12, dword ptr [{c} + 36]\n\
             vbroadcastss ymm13, dword ptr [{c} + 60]\n\
             vfmadd213ps ymm4,  ymm0, ymm12\n\
             vfmadd213ps ymm5,  ymm1, ymm12\n\
             vfmadd213ps ymm6,  ymm2, ymm12\n\
             vfmadd213ps ymm7,  ymm3, ymm12\n\
             vfmadd213ps ymm8,  ymm0, ymm13\n\
             vfmadd213ps ymm9,  ymm1, ymm13\n\
             vfmadd213ps ymm10, ymm2, ymm13\n\
             vfmadd213ps ymm11, ymm3, ymm13\n\
             vbroadcastss ymm12, dword ptr [{c} + 12]\n\
             vrcpps ymm0, ymm8\n\
             vrcpps ymm1, ymm9\n\
             vrcpps ymm2, ymm10\n\
             vrcpps ymm3, ymm11\n\
             vfnmadd213ps ymm8,  ymm0, ymm12\n\
             vfnmadd213ps ymm9,  ymm1, ymm12\n\
             vfnmadd213ps ymm10, ymm2, ymm12\n\
             vfnmadd213ps ymm11, ymm3, ymm12\n\
             vmulps ymm0, ymm0, ymm8\n\
             vmulps ymm1, ymm1, ymm9\n\
             vmulps ymm2, ymm2, ymm10\n\
             vmulps ymm3, ymm3, ymm11\n\
             vmulps ymm4, ymm4, ymm0\n\
             vmulps ymm5, ymm5, ymm1\n\
             vmulps ymm6, ymm6, ymm2\n\
             vmulps ymm7, ymm7, ymm3\n\
             vmulps ymm4, ymm4, ymmword ptr [{a3} + 0]\n\
             vmulps ymm5, ymm5, ymmword ptr [{a3} + 32]\n\
             vmulps ymm6, ymm6, ymmword ptr [{a3} + 64]\n\
             vmulps ymm7, ymm7, ymmword ptr [{a3} + 96]\n\
             vminps ymm4, ymm4, ymm13\n\
             vminps ymm5, ymm5, ymm13\n\
             vminps ymm6, ymm6, ymm13\n\
             vminps ymm7, ymm7, ymm13\n\
             vbroadcastss ymm12, dword ptr [{c} + 0]\n\
             vmulps ymm8,  ymm12, ymmword ptr [{buf} + 0]\n\
             vmulps ymm9,  ymm12, ymmword ptr [{buf} + 32]\n\
             vmulps ymm10, ymm12, ymmword ptr [{buf} + 64]\n\
             vmulps ymm11, ymm12, ymmword ptr [{buf} + 96]\n\
             vandps ymm0,  ymm8,  ymm15\n\
             vandps ymm1,  ymm9,  ymm15\n\
             vandps ymm2,  ymm10, ymm15\n\
             vandps ymm3,  ymm11, ymm15\n\
             vfmadd213ps ymm4, ymm0, ymm8\n\
             vfmadd213ps ymm5, ymm1, ymm9\n\
             vfmadd213ps ymm6, ymm2, ymm10\n\
             vfmadd213ps ymm7, ymm3, ymm11\n\
             vmovups [{out} + 0],         ymm4\n\
             vmovups [{out} + 32],        ymm5\n\
             vmovups [{out} + {ldc} + 0], ymm6\n\
             vmovups [{out} + {ldc} + 32], ymm7\n\
             add {buf}, 128\n\
             add {out}, {lda2}\n\
             dec {k}\n\
             jnz 7b\n"
        )
    };
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn ukernel_6x16_bias_gelu_store_asm(
    a_ptr: *const f32,
    lda_bytes: usize,
    b_ptr: *const f32,
    k: usize,
    bias_ptr: *const f32,
    out_ptr: *mut f32,
    ldc_bytes: usize,
    scratch: *mut f32,
) {
    let c_ptr = &GELU_CONSTS as *const GeluConsts;
    unsafe {
        core::arch::asm!(
            asm_zero_ymm0_11!(),
            "lea {lda2}, [{lda} + {lda}]",
            "lea {a3}, [{a0} + {lda2}]",
            "add {a3}, {lda}",
            asm_kloop_6x16!("6f"),
            "6:",
            asm_epilogue_6x16_bias_gelu!(),
            a0 = inout(reg) a_ptr => _,
            b = inout(reg) b_ptr => _,
            k = inout(reg) k => _,
            lda = in(reg) lda_bytes,
            bias = in(reg) bias_ptr,
            out = inout(reg) out_ptr => _,
            ldc = in(reg) ldc_bytes,
            buf = inout(reg) scratch => _,
            c = in(reg) c_ptr,
            lda2 = out(reg) _,
            a3 = out(reg) _,
            out("ymm0") _, out("ymm1") _, out("ymm2") _, out("ymm3") _,
            out("ymm4") _, out("ymm5") _, out("ymm6") _, out("ymm7") _,
            out("ymm8") _, out("ymm9") _, out("ymm10") _, out("ymm11") _,
            out("ymm12") _, out("ymm13") _, out("ymm14") _, out("ymm15") _,
            options(nostack),
        );
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn ukernel_6x16_bias_gelu_acc_store_asm(
    a_ptr: *const f32,
    lda_bytes: usize,
    b_ptr: *const f32,
    k: usize,
    acc_in: *const f32,
    bias_ptr: *const f32,
    out_ptr: *mut f32,
    ldc_bytes: usize,
    scratch: *mut f32,
) {
    let c_ptr = &GELU_CONSTS as *const GeluConsts;
    unsafe {
        core::arch::asm!(
            asm_load_ymm0_11_from_a3!(),
            "lea {lda2}, [{lda} + {lda}]",
            "lea {a3}, [{a0} + {lda2}]",
            "add {a3}, {lda}",
            asm_kloop_6x16!("6f"),
            "6:",
            asm_epilogue_6x16_bias_gelu!(),
            a0 = inout(reg) a_ptr => _,
            b = inout(reg) b_ptr => _,
            k = inout(reg) k => _,
            lda = in(reg) lda_bytes,
            a3 = inout(reg) acc_in => _,
            bias = in(reg) bias_ptr,
            out = inout(reg) out_ptr => _,
            ldc = in(reg) ldc_bytes,
            buf = inout(reg) scratch => _,
            c = in(reg) c_ptr,
            lda2 = out(reg) _,
            out("ymm0") _, out("ymm1") _, out("ymm2") _, out("ymm3") _,
            out("ymm4") _, out("ymm5") _, out("ymm6") _, out("ymm7") _,
            out("ymm8") _, out("ymm9") _, out("ymm10") _, out("ymm11") _,
            out("ymm12") _, out("ymm13") _, out("ymm14") _, out("ymm15") _,
            options(nostack),
        );
    }
}

/// Zero-branch multi-slice `6x16` & `4x24` inline ASM kernels for StemV6 and DB head direct convs.
#[cfg(target_arch = "x86_64")]
macro_rules! define_multi_k_ukernels {
    ($kloop:ident, $bias_m:ident, $store_m:ident, $fn_raw:ident, $fn_bias:ident, $fn_brelu:ident) => {
        #[target_feature(enable = "avx2,fma")]
        unsafe fn $fn_raw(slices: *const MultiKSlice, nslices: usize, lda_bytes: usize, out_ptr: *mut f32, ldc_bytes: usize) {
            unsafe {
                core::arch::asm!(
                    asm_zero_ymm0_11!(),
                    "lea {lda2}, [{lda} + {lda}]",
                    "test {ns}, {ns}",
                    "jz 6f",
                    "21:",
                    "mov {a0}, [{sl} + 0]",
                    "mov {b},  [{sl} + 8]",
                    "mov {k},  [{sl} + 16]",
                    "add {sl}, 24",
                    "lea {a3}, [{a0} + {lda2}]",
                    "add {a3}, {lda}",
                    $kloop!("2f"),
                    "2:",
                    "dec {ns}",
                    "jnz 21b",
                    "6:",
                    $store_m!(),
                    sl = inout(reg) slices => _,
                    ns = inout(reg) nslices => _,
                    lda = in(reg) lda_bytes,
                    out = in(reg) out_ptr,
                    ldc = in(reg) ldc_bytes,
                    a0 = out(reg) _,
                    b = out(reg) _,
                    k = out(reg) _,
                    lda2 = out(reg) _,
                    a3 = out(reg) _,
                    out("ymm0") _, out("ymm1") _, out("ymm2") _, out("ymm3") _,
                    out("ymm4") _, out("ymm5") _, out("ymm6") _, out("ymm7") _,
                    out("ymm8") _, out("ymm9") _, out("ymm10") _, out("ymm11") _,
                    out("ymm12") _, out("ymm13") _, out("ymm14") _, out("ymm15") _,
                    options(nostack),
                );
            }
        }

        #[target_feature(enable = "avx2,fma")]
        unsafe fn $fn_bias(slices: *const MultiKSlice, nslices: usize, lda_bytes: usize, bias_ptr: *const f32, out_ptr: *mut f32, ldc_bytes: usize) {
            unsafe {
                core::arch::asm!(
                    asm_zero_ymm0_11!(),
                    "lea {lda2}, [{lda} + {lda}]",
                    "test {ns}, {ns}",
                    "jz 6f",
                    "21:",
                    "mov {a0}, [{sl} + 0]",
                    "mov {b},  [{sl} + 8]",
                    "mov {k},  [{sl} + 16]",
                    "add {sl}, 24",
                    "lea {a3}, [{a0} + {lda2}]",
                    "add {a3}, {lda}",
                    $kloop!("2f"),
                    "2:",
                    "dec {ns}",
                    "jnz 21b",
                    "6:",
                    $bias_m!(),
                    $store_m!(),
                    sl = inout(reg) slices => _,
                    ns = inout(reg) nslices => _,
                    lda = in(reg) lda_bytes,
                    bias = in(reg) bias_ptr,
                    out = in(reg) out_ptr,
                    ldc = in(reg) ldc_bytes,
                    a0 = out(reg) _,
                    b = out(reg) _,
                    k = out(reg) _,
                    lda2 = out(reg) _,
                    a3 = out(reg) _,
                    out("ymm0") _, out("ymm1") _, out("ymm2") _, out("ymm3") _,
                    out("ymm4") _, out("ymm5") _, out("ymm6") _, out("ymm7") _,
                    out("ymm8") _, out("ymm9") _, out("ymm10") _, out("ymm11") _,
                    out("ymm12") _, out("ymm13") _, out("ymm14") _, out("ymm15") _,
                    options(nostack),
                );
            }
        }

        #[target_feature(enable = "avx2,fma")]
        unsafe fn $fn_brelu(slices: *const MultiKSlice, nslices: usize, lda_bytes: usize, bias_ptr: *const f32, out_ptr: *mut f32, ldc_bytes: usize) {
            unsafe {
                core::arch::asm!(
                    asm_zero_ymm0_11!(),
                    "lea {lda2}, [{lda} + {lda}]",
                    "test {ns}, {ns}",
                    "jz 6f",
                    "21:",
                    "mov {a0}, [{sl} + 0]",
                    "mov {b},  [{sl} + 8]",
                    "mov {k},  [{sl} + 16]",
                    "add {sl}, 24",
                    "lea {a3}, [{a0} + {lda2}]",
                    "add {a3}, {lda}",
                    $kloop!("2f"),
                    "2:",
                    "dec {ns}",
                    "jnz 21b",
                    "6:",
                    $bias_m!(),
                    asm_epi_relu_ymm0_11!(),
                    $store_m!(),
                    sl = inout(reg) slices => _,
                    ns = inout(reg) nslices => _,
                    lda = in(reg) lda_bytes,
                    bias = in(reg) bias_ptr,
                    out = in(reg) out_ptr,
                    ldc = in(reg) ldc_bytes,
                    a0 = out(reg) _,
                    b = out(reg) _,
                    k = out(reg) _,
                    lda2 = out(reg) _,
                    a3 = out(reg) _,
                    out("ymm0") _, out("ymm1") _, out("ymm2") _, out("ymm3") _,
                    out("ymm4") _, out("ymm5") _, out("ymm6") _, out("ymm7") _,
                    out("ymm8") _, out("ymm9") _, out("ymm10") _, out("ymm11") _,
                    out("ymm12") _, out("ymm13") _, out("ymm14") _, out("ymm15") _,
                    options(nostack),
                );
            }
        }
    };
}

#[cfg(target_arch = "x86_64")]
define_multi_k_ukernels!(
    asm_kloop_6x16, asm_epi_bias_6x16, asm_store_6x16,
    ukernel_6x16_multi_k_raw_asm, ukernel_6x16_multi_k_bias_asm, ukernel_6x16_multi_k_bias_relu_asm
);

#[cfg(target_arch = "x86_64")]
define_multi_k_ukernels!(
    asm_kloop_4x24, asm_epi_bias_4x24, asm_store_4x24,
    ukernel_4x24_multi_k_raw_asm, ukernel_4x24_multi_k_bias_asm, ukernel_4x24_multi_k_bias_relu_asm
);

/// Zero-logit `6x16` CTC inline ASM microkernel: computes `A[6,K] @ B[K,16] + bias[16]` in registers,
/// tests all 6 rows against `thresh[r] = max_val[r] - 24.0`, and writes `tile_out` ONLY if at least
/// one lane exceeds its threshold (~97%+ of tiles perform ZERO memory stores!).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn ukernel_6x16_ctc_asm(
    a_ptr: *const f32,
    lda_bytes: usize,
    b_ptr: *const f32,
    k: usize,
    args: &CtcMicroArgs,
) -> bool {
    let args_ptr = args as *const CtcMicroArgs;
    let hit: u64;
    unsafe {
        core::arch::asm!(
            asm_zero_ymm0_11!(),
            "lea {lda2}, [{lda} + {lda}]",
            "lea {a3}, [{a0} + {lda2}]",
            "add {a3}, {lda}",
            asm_kloop_6x16!("6f"),
            "6:",
            "mov {a0}, [{args} + 0]",
            "vmovups ymm12, [{a0}]",
            "vmovups ymm13, [{a0} + 32]",
            "vaddps ymm0,  ymm0,  ymm12",
            "vaddps ymm1,  ymm1,  ymm13",
            "vaddps ymm2,  ymm2,  ymm12",
            "vaddps ymm3,  ymm3,  ymm13",
            "vaddps ymm4,  ymm4,  ymm12",
            "vaddps ymm5,  ymm5,  ymm13",
            "vaddps ymm6,  ymm6,  ymm12",
            "vaddps ymm7,  ymm7,  ymm13",
            "vaddps ymm8,  ymm8,  ymm12",
            "vaddps ymm9,  ymm9,  ymm13",
            "vaddps ymm10, ymm10, ymm12",
            "vaddps ymm11, ymm11, ymm13",

            "mov {b}, [{args} + 8]",
            "vmaxps ymm12, ymm0, ymm1",
            "vbroadcastss ymm13, dword ptr [{b} + 0]",
            "vcmpps ymm15, ymm12, ymm13, 14",

            "vmaxps ymm12, ymm2, ymm3",
            "vbroadcastss ymm13, dword ptr [{b} + 4]",
            "vcmpps ymm12, ymm12, ymm13, 14",
            "vorps ymm15, ymm15, ymm12",

            "vmaxps ymm12, ymm4, ymm5",
            "vbroadcastss ymm13, dword ptr [{b} + 8]",
            "vcmpps ymm12, ymm12, ymm13, 14",
            "vorps ymm15, ymm15, ymm12",

            "vmaxps ymm12, ymm6, ymm7",
            "vbroadcastss ymm13, dword ptr [{b} + 12]",
            "vcmpps ymm12, ymm12, ymm13, 14",
            "vorps ymm15, ymm15, ymm12",

            "vmaxps ymm12, ymm8, ymm9",
            "vbroadcastss ymm13, dword ptr [{b} + 16]",
            "vcmpps ymm12, ymm12, ymm13, 14",
            "vorps ymm15, ymm15, ymm12",

            "vmaxps ymm12, ymm10, ymm11",
            "vbroadcastss ymm13, dword ptr [{b} + 20]",
            "vcmpps ymm12, ymm12, ymm13, 14",
            "vorps ymm15, ymm15, ymm12",

            "vmovmskps {hit:e}, ymm15",
            "test {hit:e}, {hit:e}",
            "jz 9f",

            "mov {a0}, [{args} + 16]",
            "vmovaps [{a0} + 0],   ymm0",
            "vmovaps [{a0} + 32],  ymm1",
            "vmovaps [{a0} + 64],  ymm2",
            "vmovaps [{a0} + 96],  ymm3",
            "vmovaps [{a0} + 128], ymm4",
            "vmovaps [{a0} + 160], ymm5",
            "vmovaps [{a0} + 192], ymm6",
            "vmovaps [{a0} + 224], ymm7",
            "vmovaps [{a0} + 256], ymm8",
            "vmovaps [{a0} + 288], ymm9",
            "vmovaps [{a0} + 320], ymm10",
            "vmovaps [{a0} + 352], ymm11",
            "9:",

            a0 = inout(reg) a_ptr => _,
            b = inout(reg) b_ptr => _,
            k = inout(reg) k => _,
            lda = in(reg) lda_bytes,
            args = in(reg) args_ptr,
            lda2 = out(reg) _,
            a3 = out(reg) _,
            hit = out(reg) hit,
            out("ymm0") _, out("ymm1") _, out("ymm2") _, out("ymm3") _,
            out("ymm4") _, out("ymm5") _, out("ymm6") _, out("ymm7") _,
            out("ymm8") _, out("ymm9") _, out("ymm10") _, out("ymm11") _,
            out("ymm12") _, out("ymm13") _, out("ymm14") _, out("ymm15") _,
            options(nostack),
        );
    }
    hit != 0
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn ukernel_mx16_avx2(
    m: usize,
    a_ptr: *const f32,
    lda: usize,
    b_ptr: *const f32,
    k: usize,
    c_ptr: *mut f32,
    accumulate: bool,
) {
    use std::arch::x86_64::*;
    debug_assert!((1..6).contains(&m));
    let mut a0 = _mm256_setzero_ps();
    let mut b0 = _mm256_setzero_ps();
    let mut a1 = _mm256_setzero_ps();
    let mut b1 = _mm256_setzero_ps();
    let mut a2 = _mm256_setzero_ps();
    let mut b2 = _mm256_setzero_ps();
    let mut a3 = _mm256_setzero_ps();
    let mut b3 = _mm256_setzero_ps();
    let mut a4 = _mm256_setzero_ps();
    let mut b4 = _mm256_setzero_ps();
    if accumulate {
        unsafe {
            a0 = _mm256_load_ps(c_ptr);
            b0 = _mm256_load_ps(c_ptr.add(8));
            if m > 1 { a1 = _mm256_load_ps(c_ptr.add(16)); b1 = _mm256_load_ps(c_ptr.add(24)); }
            if m > 2 { a2 = _mm256_load_ps(c_ptr.add(32)); b2 = _mm256_load_ps(c_ptr.add(40)); }
            if m > 3 { a3 = _mm256_load_ps(c_ptr.add(48)); b3 = _mm256_load_ps(c_ptr.add(56)); }
            if m > 4 { a4 = _mm256_load_ps(c_ptr.add(64)); b4 = _mm256_load_ps(c_ptr.add(72)); }
        }
    }
    match m {
        1 => {
            for kk in 0..k {
                unsafe {
                    let bp = b_ptr.add(kk * 16);
                    let w0 = _mm256_load_ps(bp);
                    let w1 = _mm256_load_ps(bp.add(8));
                    let v0 = _mm256_broadcast_ss(&*a_ptr.add(kk));
                    a0 = _mm256_fmadd_ps(v0, w0, a0);
                    b0 = _mm256_fmadd_ps(v0, w1, b0);
                }
            }
        }
        2 => {
            let p1 = unsafe { a_ptr.add(lda) };
            for kk in 0..k {
                unsafe {
                    let bp = b_ptr.add(kk * 16);
                    let w0 = _mm256_load_ps(bp);
                    let w1 = _mm256_load_ps(bp.add(8));
                    let v0 = _mm256_broadcast_ss(&*a_ptr.add(kk));
                    let v1 = _mm256_broadcast_ss(&*p1.add(kk));
                    a0 = _mm256_fmadd_ps(v0, w0, a0);
                    b0 = _mm256_fmadd_ps(v0, w1, b0);
                    a1 = _mm256_fmadd_ps(v1, w0, a1);
                    b1 = _mm256_fmadd_ps(v1, w1, b1);
                }
            }
        }
        3 => {
            let p1 = unsafe { a_ptr.add(lda) };
            let p2 = unsafe { a_ptr.add(2 * lda) };
            for kk in 0..k {
                unsafe {
                    let bp = b_ptr.add(kk * 16);
                    let w0 = _mm256_load_ps(bp);
                    let w1 = _mm256_load_ps(bp.add(8));
                    let v0 = _mm256_broadcast_ss(&*a_ptr.add(kk));
                    let v1 = _mm256_broadcast_ss(&*p1.add(kk));
                    let v2 = _mm256_broadcast_ss(&*p2.add(kk));
                    a0 = _mm256_fmadd_ps(v0, w0, a0);
                    b0 = _mm256_fmadd_ps(v0, w1, b0);
                    a1 = _mm256_fmadd_ps(v1, w0, a1);
                    b1 = _mm256_fmadd_ps(v1, w1, b1);
                    a2 = _mm256_fmadd_ps(v2, w0, a2);
                    b2 = _mm256_fmadd_ps(v2, w1, b2);
                }
            }
        }
        4 => {
            let p1 = unsafe { a_ptr.add(lda) };
            let p2 = unsafe { a_ptr.add(2 * lda) };
            let p3 = unsafe { a_ptr.add(3 * lda) };
            for kk in 0..k {
                unsafe {
                    let bp = b_ptr.add(kk * 16);
                    let w0 = _mm256_load_ps(bp);
                    let w1 = _mm256_load_ps(bp.add(8));
                    let v0 = _mm256_broadcast_ss(&*a_ptr.add(kk));
                    let v1 = _mm256_broadcast_ss(&*p1.add(kk));
                    let v2 = _mm256_broadcast_ss(&*p2.add(kk));
                    let v3 = _mm256_broadcast_ss(&*p3.add(kk));
                    a0 = _mm256_fmadd_ps(v0, w0, a0);
                    b0 = _mm256_fmadd_ps(v0, w1, b0);
                    a1 = _mm256_fmadd_ps(v1, w0, a1);
                    b1 = _mm256_fmadd_ps(v1, w1, b1);
                    a2 = _mm256_fmadd_ps(v2, w0, a2);
                    b2 = _mm256_fmadd_ps(v2, w1, b2);
                    a3 = _mm256_fmadd_ps(v3, w0, a3);
                    b3 = _mm256_fmadd_ps(v3, w1, b3);
                }
            }
        }
        _ => {
            let p1 = unsafe { a_ptr.add(lda) };
            let p2 = unsafe { a_ptr.add(2 * lda) };
            let p3 = unsafe { a_ptr.add(3 * lda) };
            let p4 = unsafe { a_ptr.add(4 * lda) };
            for kk in 0..k {
                unsafe {
                    let bp = b_ptr.add(kk * 16);
                    let w0 = _mm256_load_ps(bp);
                    let w1 = _mm256_load_ps(bp.add(8));
                    let v0 = _mm256_broadcast_ss(&*a_ptr.add(kk));
                    let v1 = _mm256_broadcast_ss(&*p1.add(kk));
                    let v2 = _mm256_broadcast_ss(&*p2.add(kk));
                    let v3 = _mm256_broadcast_ss(&*p3.add(kk));
                    let v4 = _mm256_broadcast_ss(&*p4.add(kk));
                    a0 = _mm256_fmadd_ps(v0, w0, a0);
                    b0 = _mm256_fmadd_ps(v0, w1, b0);
                    a1 = _mm256_fmadd_ps(v1, w0, a1);
                    b1 = _mm256_fmadd_ps(v1, w1, b1);
                    a2 = _mm256_fmadd_ps(v2, w0, a2);
                    b2 = _mm256_fmadd_ps(v2, w1, b2);
                    a3 = _mm256_fmadd_ps(v3, w0, a3);
                    b3 = _mm256_fmadd_ps(v3, w1, b3);
                    a4 = _mm256_fmadd_ps(v4, w0, a4);
                    b4 = _mm256_fmadd_ps(v4, w1, b4);
                }
            }
        }
    }
    unsafe {
        _mm256_store_ps(c_ptr, a0);
        _mm256_store_ps(c_ptr.add(8), b0);
        if m > 1 { _mm256_store_ps(c_ptr.add(16), a1); _mm256_store_ps(c_ptr.add(24), b1); }
        if m > 2 { _mm256_store_ps(c_ptr.add(32), a2); _mm256_store_ps(c_ptr.add(40), b2); }
        if m > 3 { _mm256_store_ps(c_ptr.add(48), a3); _mm256_store_ps(c_ptr.add(56), b3); }
        if m > 4 { _mm256_store_ps(c_ptr.add(64), a4); _mm256_store_ps(c_ptr.add(72), b4); }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn ukernel_mx24_avx2(
    m: usize,
    a_ptr: *const f32,
    lda: usize,
    b_ptr: *const f32,
    k: usize,
    c_ptr: *mut f32,
    accumulate: bool,
) {
    use std::arch::x86_64::*;
    debug_assert!((1..4).contains(&m));
    if m == 2 {
        unsafe { ukernel_2x24_asm(a_ptr, lda * 4, b_ptr, k, c_ptr, usize::from(accumulate)) };
        return;
    }
    let mut a0 = _mm256_setzero_ps();
    let mut b0 = _mm256_setzero_ps();
    let mut c0 = _mm256_setzero_ps();
    let mut a1 = _mm256_setzero_ps();
    let mut b1 = _mm256_setzero_ps();
    let mut c1 = _mm256_setzero_ps();
    let mut a2 = _mm256_setzero_ps();
    let mut b2 = _mm256_setzero_ps();
    let mut c2 = _mm256_setzero_ps();
    if accumulate {
        unsafe {
            a0 = _mm256_load_ps(c_ptr);
            b0 = _mm256_load_ps(c_ptr.add(8));
            c0 = _mm256_load_ps(c_ptr.add(16));
            if m > 1 { a1 = _mm256_load_ps(c_ptr.add(24)); b1 = _mm256_load_ps(c_ptr.add(32)); c1 = _mm256_load_ps(c_ptr.add(40)); }
            if m > 2 { a2 = _mm256_load_ps(c_ptr.add(48)); b2 = _mm256_load_ps(c_ptr.add(56)); c2 = _mm256_load_ps(c_ptr.add(64)); }
        }
    }
    if m == 1 {
        for kk in 0..k {
            unsafe {
                let bp = b_ptr.add(kk * 24);
                let w0 = _mm256_load_ps(bp);
                let w1 = _mm256_load_ps(bp.add(8));
                let w2 = _mm256_load_ps(bp.add(16));
                let v0 = _mm256_broadcast_ss(&*a_ptr.add(kk));
                a0 = _mm256_fmadd_ps(v0, w0, a0);
                b0 = _mm256_fmadd_ps(v0, w1, b0);
                c0 = _mm256_fmadd_ps(v0, w2, c0);
            }
        }
    } else {
        let p1 = unsafe { a_ptr.add(lda) };
        let p2 = unsafe { a_ptr.add(2 * lda) };
        for kk in 0..k {
            unsafe {
                let bp = b_ptr.add(kk * 24);
                let w0 = _mm256_load_ps(bp);
                let w1 = _mm256_load_ps(bp.add(8));
                let w2 = _mm256_load_ps(bp.add(16));
                let v0 = _mm256_broadcast_ss(&*a_ptr.add(kk));
                let v1 = _mm256_broadcast_ss(&*p1.add(kk));
                let v2 = _mm256_broadcast_ss(&*p2.add(kk));
                a0 = _mm256_fmadd_ps(v0, w0, a0);
                b0 = _mm256_fmadd_ps(v0, w1, b0);
                c0 = _mm256_fmadd_ps(v0, w2, c0);
                a1 = _mm256_fmadd_ps(v1, w0, a1);
                b1 = _mm256_fmadd_ps(v1, w1, b1);
                c1 = _mm256_fmadd_ps(v1, w2, c1);
                a2 = _mm256_fmadd_ps(v2, w0, a2);
                b2 = _mm256_fmadd_ps(v2, w1, b2);
                c2 = _mm256_fmadd_ps(v2, w2, c2);
            }
        }
    }
    unsafe {
        _mm256_store_ps(c_ptr, a0);
        _mm256_store_ps(c_ptr.add(8), b0);
        _mm256_store_ps(c_ptr.add(16), c0);
        if m > 1 { _mm256_store_ps(c_ptr.add(24), a1); _mm256_store_ps(c_ptr.add(32), b1); _mm256_store_ps(c_ptr.add(40), c1); }
        if m > 2 { _mm256_store_ps(c_ptr.add(48), a2); _mm256_store_ps(c_ptr.add(56), b2); _mm256_store_ps(c_ptr.add(64), c2); }
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn apply_act_avx2(v: std::arch::x86_64::__m256, act: Activation) -> std::arch::x86_64::__m256 {
    use std::arch::x86_64::*;
    match act {
        Activation::None => v,
        Activation::Relu => _mm256_max_ps(v, _mm256_setzero_ps()),
        Activation::Gelu => unsafe { avx2_gelu_ps(v) },
        Activation::Silu => unsafe { avx2_silu_ps(v) },
        Activation::Sigmoid => unsafe { avx2_sigmoid_ps(v) },
        Activation::HardSwish { alpha, beta } => unsafe { avx2_hardswish_ps(v, alpha, beta) },
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn store_epilogue_avx2(
    tile: *mut f32,
    nr: usize,
    m_len: usize,
    n0: usize,
    n_len: usize,
    out: *mut f32,
    ldc: usize,
    epi: Epilogue<'_>,
) {
    use std::arch::x86_64::*;

    // Specialized zero-branch fast paths for the hottest PP-OCRv6 full-panel cases (n_len == 16 or 24):
    if (n_len == 16 || n_len == 24) && epi.gap_acc.is_none() && epi.se_scale.is_none() {
        let vecs = n_len / 8;
        if let Some(bias) = epi.bias {
            let bias_n0 = unsafe { bias.as_ptr().add(n0) };
            let b0 = unsafe { _mm256_loadu_ps(bias_n0) };
            let b1 = unsafe { _mm256_loadu_ps(bias_n0.add(8)) };
            let b2 = if vecs == 3 { unsafe { _mm256_loadu_ps(bias_n0.add(16)) } } else { _mm256_setzero_ps() };
            match (epi.residual, epi.act) {
                (None, Activation::Gelu) => {
                    if vecs == 2 && nr == 16 {
                        let mut r = 0usize;
                        while r + 2 <= m_len {
                            unsafe {
                                avx2_bias_gelu_2x16_store_asm(
                                    tile.add(r * 16),
                                    bias_n0,
                                    out.add(r * ldc + n0),
                                    out.add((r + 1) * ldc + n0),
                                );
                            }
                            r += 2;
                        }
                        if r < m_len {
                            let s = unsafe { tile.add(r * 16) };
                            let d = unsafe { out.add(r * ldc + n0) };
                            unsafe {
                                _mm256_storeu_ps(d, avx2_gelu_ps(_mm256_add_ps(_mm256_load_ps(s), b0)));
                                _mm256_storeu_ps(d.add(8), avx2_gelu_ps(_mm256_add_ps(_mm256_load_ps(s.add(8)), b1)));
                            }
                        }
                    } else if vecs == 2 {
                        for r in 0..m_len {
                            let s = unsafe { tile.add(r * nr) };
                            let d = unsafe { out.add(r * ldc + n0) };
                            unsafe {
                                _mm256_storeu_ps(d, avx2_gelu_ps(_mm256_add_ps(_mm256_load_ps(s), b0)));
                                _mm256_storeu_ps(d.add(8), avx2_gelu_ps(_mm256_add_ps(_mm256_load_ps(s.add(8)), b1)));
                            }
                        }
                    } else if m_len == 4 {
                        debug_assert_eq!(nr, 24);
                        unsafe {
                            for r in 0..4 {
                                let sr = tile.add(r * 24);
                                _mm256_store_ps(sr, _mm256_add_ps(_mm256_load_ps(sr), b0));
                                _mm256_store_ps(sr.add(8), _mm256_add_ps(_mm256_load_ps(sr.add(8)), b1));
                                _mm256_store_ps(sr.add(16), _mm256_add_ps(_mm256_load_ps(sr.add(16)), b2));
                            }
                            avx2_gelu_32_inplace_asm(tile);
                            avx2_gelu_32_inplace_asm(tile.add(32));
                            avx2_gelu_32_inplace_asm(tile.add(64));
                            for r in 0..4 {
                                let sr = tile.add(r * 24);
                                let dr = out.add(r * ldc + n0);
                                _mm256_storeu_ps(dr, _mm256_load_ps(sr));
                                _mm256_storeu_ps(dr.add(8), _mm256_load_ps(sr.add(8)));
                                _mm256_storeu_ps(dr.add(16), _mm256_load_ps(sr.add(16)));
                            }
                        }
                    } else {
                        for r in 0..m_len {
                            let s = unsafe { tile.add(r * nr) };
                            let d = unsafe { out.add(r * ldc + n0) };
                            unsafe {
                                _mm256_storeu_ps(d, avx2_gelu_ps(_mm256_add_ps(_mm256_load_ps(s), b0)));
                                _mm256_storeu_ps(d.add(8), avx2_gelu_ps(_mm256_add_ps(_mm256_load_ps(s.add(8)), b1)));
                                _mm256_storeu_ps(d.add(16), avx2_gelu_ps(_mm256_add_ps(_mm256_load_ps(s.add(16)), b2)));
                            }
                        }
                    }
                    return;
                }
                (Some((rp_base, ldr)), Activation::None) => {
                    for r in 0..m_len {
                        let s = unsafe { tile.add(r * nr) };
                        let d = unsafe { out.add(r * ldc + n0) };
                        let rp = unsafe { rp_base.add(r * ldr + n0) };
                        unsafe {
                            _mm256_storeu_ps(d, _mm256_add_ps(_mm256_add_ps(_mm256_load_ps(s), b0), _mm256_loadu_ps(rp)));
                            _mm256_storeu_ps(d.add(8), _mm256_add_ps(_mm256_add_ps(_mm256_load_ps(s.add(8)), b1), _mm256_loadu_ps(rp.add(8))));
                            if vecs == 3 {
                                _mm256_storeu_ps(d.add(16), _mm256_add_ps(_mm256_add_ps(_mm256_load_ps(s.add(16)), b2), _mm256_loadu_ps(rp.add(16))));
                            }
                        }
                    }
                    return;
                }
                (None, Activation::Relu) => {
                    let z = _mm256_setzero_ps();
                    for r in 0..m_len {
                        let s = unsafe { tile.add(r * nr) };
                        let d = unsafe { out.add(r * ldc + n0) };
                        unsafe {
                            _mm256_storeu_ps(d, _mm256_max_ps(_mm256_add_ps(_mm256_load_ps(s), b0), z));
                            _mm256_storeu_ps(d.add(8), _mm256_max_ps(_mm256_add_ps(_mm256_load_ps(s.add(8)), b1), z));
                            if vecs == 3 {
                                _mm256_storeu_ps(d.add(16), _mm256_max_ps(_mm256_add_ps(_mm256_load_ps(s.add(16)), b2), z));
                            }
                        }
                    }
                    return;
                }
                (None, Activation::None) => {
                    for r in 0..m_len {
                        let s = unsafe { tile.add(r * nr) };
                        let d = unsafe { out.add(r * ldc + n0) };
                        unsafe {
                            _mm256_storeu_ps(d, _mm256_add_ps(_mm256_load_ps(s), b0));
                            _mm256_storeu_ps(d.add(8), _mm256_add_ps(_mm256_load_ps(s.add(8)), b1));
                            if vecs == 3 {
                                _mm256_storeu_ps(d.add(16), _mm256_add_ps(_mm256_load_ps(s.add(16)), b2));
                            }
                        }
                    }
                    return;
                }
                _ => {}
            }
        }
    }

    let full_vecs = n_len / 8;
    let tail = n_len % 8;

    let mut b_vec = [_mm256_setzero_ps(); 3];
    let mut s_vec = [_mm256_set1_ps(1.0); 3];
    let has_bias = epi.bias.is_some();
    let has_se = epi.se_scale.is_some();
    if let Some(bias) = epi.bias {
        for (v, dst) in b_vec.iter_mut().enumerate().take(full_vecs) {
            *dst = unsafe { _mm256_loadu_ps(bias.as_ptr().add(n0 + v * 8)) };
        }
    }
    if let Some(se) = epi.se_scale {
        for (v, dst) in s_vec.iter_mut().enumerate().take(full_vecs) {
            *dst = unsafe { _mm256_loadu_ps(se.as_ptr().add(n0 + v * 8)) };
        }
    }

    for r in 0..m_len {
        let src_row = unsafe { tile.add(r * nr) };
        let dst_row = unsafe { out.add(r * ldc + n0) };
        let res_row = epi.residual.map(|(p, ldr)| unsafe { p.add(r * ldr + n0) });

        for v in 0..full_vecs {
            let off = v * 8;
            let mut val = unsafe { _mm256_load_ps(src_row.add(off)) };
            if has_bias {
                val = _mm256_add_ps(val, b_vec[v]);
            }
            if has_se {
                val = _mm256_mul_ps(val, s_vec[v]);
            }
            if let Some(rp) = res_row {
                val = _mm256_add_ps(val, unsafe { _mm256_loadu_ps(rp.add(off)) });
            }
            val = unsafe { apply_act_avx2(val, epi.act) };
            if let Some(gp) = epi.gap_acc {
                let g = unsafe { _mm256_loadu_ps(gp.add(n0 + off)) };
                unsafe { _mm256_storeu_ps(gp.add(n0 + off), _mm256_add_ps(g, val)) };
            }
            unsafe { _mm256_storeu_ps(dst_row.add(off), val) };
        }

        if tail > 0 {
            let off = full_vecs * 8;
            for l in 0..tail {
                let col = n0 + off + l;
                let mut val = unsafe { *src_row.add(off + l) };
                if let Some(bias) = epi.bias {
                    val += bias[col];
                }
                if let Some(se) = epi.se_scale {
                    val *= se[col];
                }
                if let Some(rp) = res_row {
                    val += unsafe { *rp.add(off + l) };
                }
                val = apply_act_scalar(val, epi.act);
                if let Some(gp) = epi.gap_acc {
                    unsafe { *gp.add(col) += val };
                }
                unsafe { *dst_row.add(off + l) = val };
            }
        }
    }
}

/// Dispatch helper for zero-branch `6x16` final-KC chunk (`LOAD_ACC = true`).
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn dispatch_6x16_acc_avx2(
    fast: FastEpi,
    ap: *const f32,
    lda_bytes: usize,
    bp: *const f32,
    kl: usize,
    slot: *mut f32,
    n0: usize,
    c_r: *mut f32,
    ldc: usize,
    ldc_bytes: usize,
    bias_ptr: *const f32,
    epi_r: Epilogue<'_>,
    gelu_scratch: *mut f32,
) {
    match fast {
        FastEpi::Raw => unsafe { ukernel_6x16_raw_acc_asm(ap, lda_bytes, bp, kl, slot, c_r.add(n0), ldc_bytes) },
        FastEpi::Bias => unsafe { ukernel_6x16_bias_acc_asm(ap, lda_bytes, bp, kl, slot, bias_ptr, c_r.add(n0), ldc_bytes) },
        FastEpi::BiasRelu => unsafe { ukernel_6x16_bias_relu_acc_asm(ap, lda_bytes, bp, kl, slot, bias_ptr, c_r.add(n0), ldc_bytes) },
        FastEpi::BiasRes => {
            let (rp, ldr) = epi_r.residual.unwrap();
            unsafe { ukernel_6x16_bias_res_acc_asm(ap, lda_bytes, bp, kl, slot, bias_ptr, rp.add(n0), ldr * 4, c_r.add(n0), ldc_bytes) };
        }
        FastEpi::Res => {
            let (rp, ldr) = epi_r.residual.unwrap();
            unsafe { ukernel_6x16_res_acc_asm(ap, lda_bytes, bp, kl, slot, rp.add(n0), ldr * 4, c_r.add(n0), ldc_bytes) };
        }
        FastEpi::BiasGelu => unsafe {
            ukernel_6x16_bias_gelu_acc_store_asm(ap, lda_bytes, bp, kl, slot, bias_ptr, c_r.add(n0), ldc_bytes, gelu_scratch);
        },
        FastEpi::General => unsafe {
            ukernel_6x16_asm(ap, lda_bytes, bp, kl, slot, 1);
            store_epilogue_avx2(slot, 16, 6, n0, 16, c_r, ldc, epi_r);
        },
    }
}

/// Dispatch helper for zero-branch `4x24` final-KC chunk (`LOAD_ACC = true`).
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn dispatch_4x24_acc_avx2(
    fast: FastEpi,
    ap: *const f32,
    lda_bytes: usize,
    bp: *const f32,
    kl: usize,
    slot: *mut f32,
    n0: usize,
    c_r: *mut f32,
    ldc: usize,
    ldc_bytes: usize,
    bias_ptr: *const f32,
    epi_r: Epilogue<'_>,
) {
    match fast {
        FastEpi::Raw => unsafe { ukernel_4x24_raw_acc_asm(ap, lda_bytes, bp, kl, slot, c_r.add(n0), ldc_bytes) },
        FastEpi::Bias => unsafe { ukernel_4x24_bias_acc_asm(ap, lda_bytes, bp, kl, slot, bias_ptr, c_r.add(n0), ldc_bytes) },
        FastEpi::BiasRelu => unsafe { ukernel_4x24_bias_relu_acc_asm(ap, lda_bytes, bp, kl, slot, bias_ptr, c_r.add(n0), ldc_bytes) },
        FastEpi::BiasRes => {
            let (rp, ldr) = epi_r.residual.unwrap();
            unsafe { ukernel_4x24_bias_res_acc_asm(ap, lda_bytes, bp, kl, slot, bias_ptr, rp.add(n0), ldr * 4, c_r.add(n0), ldc_bytes) };
        }
        FastEpi::Res => {
            let (rp, ldr) = epi_r.residual.unwrap();
            unsafe { ukernel_4x24_res_acc_asm(ap, lda_bytes, bp, kl, slot, rp.add(n0), ldr * 4, c_r.add(n0), ldc_bytes) };
        }
        FastEpi::BiasGelu | FastEpi::General => unsafe {
            ukernel_4x24_asm(ap, lda_bytes, bp, kl, slot, 1);
            store_epilogue_avx2(slot, 24, 4, n0, 24, c_r, ldc, epi_r);
        },
    }
}

/// Multi-KC L1d-blocked path for `PanelWidth::N16` when `k > KC_N16` (e.g., `PW2 K=768 / 1536`).
/// Out-of-line so the common `k <= KC_N16` path allocates zero `AccStrip` stack probe!
#[cfg(target_arch = "x86_64")]
#[inline(never)]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn gemm_packed_tile_multikc_n16_avx2(
    a: *const f32,
    lda: usize,
    b: &PackedB,
    c: *mut f32,
    ldc: usize,
    m: usize,
    epi: Epilogue<'_>,
) {
    let mut strip = std::mem::MaybeUninit::<AccStrip>::uninit();
    let strip_ptr = strip.as_mut_ptr() as *mut f32;
    let mut gscratch = std::mem::MaybeUninit::<Gelu6x16Scratch>::uninit();
    let gscratch_ptr = gscratch.as_mut_ptr() as *mut f32;
    let k = b.k;
    let n = b.n;
    let n_panels = n.div_ceil(16);
    let lda_bytes = lda * 4;
    let ldc_bytes = ldc * 4;
    let fast_epi = classify_epi(&epi);

    let mut m0 = 0usize;
    while m0 < m {
        let m_blk = (m - m0).min(48);
        let a_blk = unsafe { a.add(m0 * lda) };
        let c_blk = unsafe { c.add(m0 * ldc) };
        let epi_blk = epi.offset_rows(m0);

        for pb in 0..n_panels {
            let n0 = pb * 16;
            let n_len = (n - n0).min(16);
            let panel_fast = if n_len == 16 { fast_epi } else { FastEpi::General };
            let bias_ptr = epi.bias.map_or(std::ptr::null(), |bs| unsafe { bs.as_ptr().add(n0) });
            let mut kk = 0usize;
            while kk < k {
                let kl = (k - kk).min(KC_N16);
                let is_last = kk + kl == k;
                let acc = usize::from(kk > 0);
                let bp = b.panel_ptr(pb, kk);
                let mut r = 0usize;
                while r < m_blk {
                    let rm = (m_blk - r).min(6);
                    let ap = unsafe { a_blk.add(r * lda + kk) };
                    let slot = unsafe { strip_ptr.add(r * 16) };
                    if !is_last {
                        if rm == 6 {
                            unsafe { ukernel_6x16_asm(ap, lda_bytes, bp, kl, slot, acc) };
                        } else {
                            unsafe { ukernel_mx16_avx2(rm, ap, lda, bp, kl, slot, acc != 0) };
                        }
                    } else {
                        let c_r = unsafe { c_blk.add(r * ldc) };
                        let epi_r = epi_blk.offset_rows(r);
                        if rm == 6 && panel_fast != FastEpi::General {
                            unsafe {
                                dispatch_6x16_acc_avx2(
                                    panel_fast, ap, lda_bytes, bp, kl, slot, n0, c_r, ldc, ldc_bytes,
                                    bias_ptr, epi_r, gscratch_ptr,
                                );
                            }
                        } else {
                            if rm == 6 {
                                unsafe { ukernel_6x16_asm(ap, lda_bytes, bp, kl, slot, 1) };
                            } else {
                                unsafe { ukernel_mx16_avx2(rm, ap, lda, bp, kl, slot, true) };
                            }
                            unsafe {
                                store_epilogue_avx2(slot, 16, rm, n0, n_len, c_r, ldc, epi_r);
                            }
                        }
                    }
                    r += rm;
                }
                kk += kl;
            }
        }
        m0 += m_blk;
    }
}

/// Multi-KC L1d-blocked path for `PanelWidth::N24` when `k > KC_N24`.
#[cfg(target_arch = "x86_64")]
#[inline(never)]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn gemm_packed_tile_multikc_n24_avx2(
    a: *const f32,
    lda: usize,
    b: &PackedB,
    c: *mut f32,
    ldc: usize,
    m: usize,
    epi: Epilogue<'_>,
) {
    let mut strip = std::mem::MaybeUninit::<AccStrip>::uninit();
    let strip_ptr = strip.as_mut_ptr() as *mut f32;
    let k = b.k;
    let n = b.n;
    let n_panels = n.div_ceil(24);
    let lda_bytes = lda * 4;
    let ldc_bytes = ldc * 4;
    let fast_epi = classify_epi(&epi);

    let mut m0 = 0usize;
    while m0 < m {
        let m_blk = (m - m0).min(48);
        let a_blk = unsafe { a.add(m0 * lda) };
        let c_blk = unsafe { c.add(m0 * ldc) };
        let epi_blk = epi.offset_rows(m0);

        for pb in 0..n_panels {
            let n0 = pb * 24;
            let n_len = (n - n0).min(24);
            let panel_fast = if n_len == 24 { fast_epi } else { FastEpi::General };
            let bias_ptr = epi.bias.map_or(std::ptr::null(), |bs| unsafe { bs.as_ptr().add(n0) });
            let mut kk = 0usize;
            while kk < k {
                let kl = (k - kk).min(KC_N24);
                let is_last = kk + kl == k;
                let acc = usize::from(kk > 0);
                let bp = b.panel_ptr(pb, kk);
                let mut r = 0usize;
                while r < m_blk {
                    let rm = (m_blk - r).min(4);
                    let ap = unsafe { a_blk.add(r * lda + kk) };
                    let slot = unsafe { strip_ptr.add(r * 24) };
                    if !is_last {
                        if rm == 4 {
                            unsafe { ukernel_4x24_asm(ap, lda_bytes, bp, kl, slot, acc) };
                        } else {
                            unsafe { ukernel_mx24_avx2(rm, ap, lda, bp, kl, slot, acc != 0) };
                        }
                    } else {
                        let c_r = unsafe { c_blk.add(r * ldc) };
                        let epi_r = epi_blk.offset_rows(r);
                        if rm == 4 && !matches!(panel_fast, FastEpi::General | FastEpi::BiasGelu) {
                            unsafe {
                                dispatch_4x24_acc_avx2(
                                    panel_fast, ap, lda_bytes, bp, kl, slot, n0, c_r, ldc, ldc_bytes,
                                    bias_ptr, epi_r,
                                );
                            }
                        } else {
                            if rm == 4 {
                                unsafe { ukernel_4x24_asm(ap, lda_bytes, bp, kl, slot, 1) };
                            } else {
                                unsafe { ukernel_mx24_avx2(rm, ap, lda, bp, kl, slot, true) };
                            }
                            unsafe {
                                store_epilogue_avx2(slot, 24, rm, n0, n_len, c_r, ldc, epi_r);
                            }
                        }
                    }
                    r += rm;
                }
                kk += kl;
            }
        }
        m0 += m_blk;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn gemm_packed_tile_avx2(
    a: *const f32,
    lda: usize,
    b: &PackedB,
    c: *mut f32,
    ldc: usize,
    m: usize,
    epi: Epilogue<'_>,
) {
    let k = b.k;
    let n = b.n;
    match b.panel {
        PanelWidth::N16 if k > KC_N16 => {
            unsafe { gemm_packed_tile_multikc_n16_avx2(a, lda, b, c, ldc, m, epi) };
            return;
        }
        PanelWidth::N24 if k > KC_N24 => {
            unsafe { gemm_packed_tile_multikc_n24_avx2(a, lda, b, c, ldc, m, epi) };
            return;
        }
        _ => {}
    }

    let mut tile = std::mem::MaybeUninit::<AccTile>::uninit();
    let tile_ptr = tile.as_mut_ptr() as *mut f32;
    let mut gscratch = std::mem::MaybeUninit::<Gelu6x16Scratch>::uninit();
    let gscratch_ptr = gscratch.as_mut_ptr() as *mut f32;
    let lda_bytes = lda * 4;
    let ldc_bytes = ldc * 4;
    let fast_epi = classify_epi(&epi);

    match b.panel {
        PanelWidth::N16 => {
            let n_panels = n.div_ceil(16);
            let mut m0 = 0usize;
            while m0 < m {
                let m_blk = (m - m0).min(MC);
                let a_blk = unsafe { a.add(m0 * lda) };
                let c_blk = unsafe { c.add(m0 * ldc) };
                let epi_blk = epi.offset_rows(m0);

                for pb in 0..n_panels {
                    let n0 = pb * 16;
                    let n_len = (n - n0).min(16);
                    let bp = b.panel_ptr(pb, 0);
                    let bias_ptr = epi.bias.map_or(std::ptr::null(), |bs| unsafe { bs.as_ptr().add(n0) });
                    let panel_fast = if n_len == 16 { fast_epi } else { FastEpi::General };
                    let mut r = 0usize;

                    // Hoist epilogue switch OUTSIDE the `r += 6` hot loop -> ZERO branches per tile!
                    match panel_fast {
                        FastEpi::BiasGelu => {
                            while r + 6 <= m_blk {
                                unsafe {
                                    ukernel_6x16_bias_gelu_store_asm(
                                        a_blk.add(r * lda), lda_bytes, bp, k, bias_ptr,
                                        c_blk.add(r * ldc + n0), ldc_bytes, gscratch_ptr,
                                    );
                                }
                                r += 6;
                            }
                        }
                        FastEpi::BiasRes => {
                            let (rp_blk, ldr) = epi_blk.residual.unwrap();
                            let ldr_bytes = ldr * 4;
                            while r + 6 <= m_blk {
                                unsafe {
                                    ukernel_6x16_bias_res_asm(
                                        a_blk.add(r * lda), lda_bytes, bp, k, bias_ptr,
                                        rp_blk.add(r * ldr + n0), ldr_bytes,
                                        c_blk.add(r * ldc + n0), ldc_bytes,
                                    );
                                }
                                r += 6;
                            }
                        }
                        FastEpi::BiasRelu => {
                            while r + 6 <= m_blk {
                                unsafe {
                                    ukernel_6x16_bias_relu_asm(
                                        a_blk.add(r * lda), lda_bytes, bp, k, bias_ptr,
                                        c_blk.add(r * ldc + n0), ldc_bytes,
                                    );
                                }
                                r += 6;
                            }
                        }
                        FastEpi::Bias => {
                            while r + 6 <= m_blk {
                                unsafe {
                                    ukernel_6x16_bias_asm(
                                        a_blk.add(r * lda), lda_bytes, bp, k, bias_ptr,
                                        c_blk.add(r * ldc + n0), ldc_bytes,
                                    );
                                }
                                r += 6;
                            }
                        }
                        FastEpi::Raw => {
                            while r + 6 <= m_blk {
                                unsafe {
                                    ukernel_6x16_raw_asm(
                                        a_blk.add(r * lda), lda_bytes, bp, k,
                                        c_blk.add(r * ldc + n0), ldc_bytes,
                                    );
                                }
                                r += 6;
                            }
                        }
                        FastEpi::Res => {
                            let (rp_blk, ldr) = epi_blk.residual.unwrap();
                            let ldr_bytes = ldr * 4;
                            while r + 6 <= m_blk {
                                unsafe {
                                    ukernel_6x16_res_asm(
                                        a_blk.add(r * lda), lda_bytes, bp, k,
                                        rp_blk.add(r * ldr + n0), ldr_bytes,
                                        c_blk.add(r * ldc + n0), ldc_bytes,
                                    );
                                }
                                r += 6;
                            }
                        }
                        FastEpi::General => {
                            while r + 6 <= m_blk {
                                let epi_r = epi_blk.offset_rows(r);
                                unsafe {
                                    ukernel_6x16_asm(a_blk.add(r * lda), lda_bytes, bp, k, tile_ptr, 0);
                                    store_epilogue_avx2(tile_ptr, 16, 6, n0, n_len, c_blk.add(r * ldc), ldc, epi_r);
                                }
                                r += 6;
                            }
                        }
                    }
                    if r < m_blk {
                        let rm = m_blk - r;
                        let epi_r = epi_blk.offset_rows(r);
                        unsafe {
                            ukernel_mx16_avx2(rm, a_blk.add(r * lda), lda, bp, k, tile_ptr, false);
                            store_epilogue_avx2(tile_ptr, 16, rm, n0, n_len, c_blk.add(r * ldc), ldc, epi_r);
                        }
                    }
                }
                m0 += m_blk;
            }
        }
        PanelWidth::N24 => {
            let n_panels = n.div_ceil(24);
            let mut m0 = 0usize;
            while m0 < m {
                let m_blk = (m - m0).min(MC);
                let a_blk = unsafe { a.add(m0 * lda) };
                let c_blk = unsafe { c.add(m0 * ldc) };
                let epi_blk = epi.offset_rows(m0);

                for pb in 0..n_panels {
                    let n0 = pb * 24;
                    let n_len = (n - n0).min(24);
                    let bp = b.panel_ptr(pb, 0);
                    let bias_ptr = epi.bias.map_or(std::ptr::null(), |bs| unsafe { bs.as_ptr().add(n0) });
                    let panel_fast = if n_len == 24 { fast_epi } else { FastEpi::General };
                    let mut r = 0usize;

                    match panel_fast {
                        FastEpi::BiasRes => {
                            let (rp_blk, ldr) = epi_blk.residual.unwrap();
                            let ldr_bytes = ldr * 4;
                            while r + 4 <= m_blk {
                                unsafe {
                                    ukernel_4x24_bias_res_asm(
                                        a_blk.add(r * lda), lda_bytes, bp, k, bias_ptr,
                                        rp_blk.add(r * ldr + n0), ldr_bytes,
                                        c_blk.add(r * ldc + n0), ldc_bytes,
                                    );
                                }
                                r += 4;
                            }
                        }
                        FastEpi::BiasRelu => {
                            while r + 4 <= m_blk {
                                unsafe {
                                    ukernel_4x24_bias_relu_asm(
                                        a_blk.add(r * lda), lda_bytes, bp, k, bias_ptr,
                                        c_blk.add(r * ldc + n0), ldc_bytes,
                                    );
                                }
                                r += 4;
                            }
                        }
                        FastEpi::Bias => {
                            while r + 4 <= m_blk {
                                unsafe {
                                    ukernel_4x24_bias_asm(
                                        a_blk.add(r * lda), lda_bytes, bp, k, bias_ptr,
                                        c_blk.add(r * ldc + n0), ldc_bytes,
                                    );
                                }
                                r += 4;
                            }
                        }
                        FastEpi::Raw => {
                            while r + 4 <= m_blk {
                                unsafe {
                                    ukernel_4x24_raw_asm(
                                        a_blk.add(r * lda), lda_bytes, bp, k,
                                        c_blk.add(r * ldc + n0), ldc_bytes,
                                    );
                                }
                                r += 4;
                            }
                        }
                        FastEpi::Res => {
                            let (rp_blk, ldr) = epi_blk.residual.unwrap();
                            let ldr_bytes = ldr * 4;
                            while r + 4 <= m_blk {
                                unsafe {
                                    ukernel_4x24_res_asm(
                                        a_blk.add(r * lda), lda_bytes, bp, k,
                                        rp_blk.add(r * ldr + n0), ldr_bytes,
                                        c_blk.add(r * ldc + n0), ldc_bytes,
                                    );
                                }
                                r += 4;
                            }
                        }
                        FastEpi::BiasGelu | FastEpi::General => {
                            while r + 4 <= m_blk {
                                let epi_r = epi_blk.offset_rows(r);
                                unsafe {
                                    ukernel_4x24_asm(a_blk.add(r * lda), lda_bytes, bp, k, tile_ptr, 0);
                                    store_epilogue_avx2(tile_ptr, 24, 4, n0, n_len, c_blk.add(r * ldc), ldc, epi_r);
                                }
                                r += 4;
                            }
                        }
                    }
                    if r < m_blk {
                        let rm = m_blk - r;
                        let epi_r = epi_blk.offset_rows(r);
                        unsafe {
                            ukernel_mx24_avx2(rm, a_blk.add(r * lda), lda, bp, k, tile_ptr, false);
                            store_epilogue_avx2(tile_ptr, 24, rm, n0, n_len, c_blk.add(r * ldc), ldc, epi_r);
                        }
                    }
                }
                m0 += m_blk;
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn gemm_packed_multi_k_avx2(
    slices: &[(*const f32, usize, usize)],
    lda: usize,
    b: &PackedB,
    c: *mut f32,
    ldc: usize,
    m: usize,
    epi: Epilogue<'_>,
) {
    let mut tile = std::mem::MaybeUninit::<AccTile>::uninit();
    let tile_ptr = tile.as_mut_ptr() as *mut f32;
    let n = b.n;
    let lda_bytes = lda * 4;
    let ldc_bytes = ldc * 4;
    let fast_epi = classify_epi(&epi);
    let use_multi_asm = slices.len() <= 4;

    match b.panel {
        PanelWidth::N16 => {
            let n_panels = n.div_ceil(16);
            for pb in 0..n_panels {
                let n0 = pb * 16;
                let n_len = (n - n0).min(16);
                let bias_ptr = epi.bias.map_or(std::ptr::null(), |bs| unsafe { bs.as_ptr().add(n0) });
                let panel_fast = if n_len == 16 { fast_epi } else { FastEpi::General };
                let mut r = 0usize;
                while r < m {
                    let rm = (m - r).min(6);
                    let c_r = unsafe { c.add(r * ldc) };
                    let epi_r = epi.offset_rows(r);
                    if rm == 6 && use_multi_asm {
                        let mut msl = [MultiKSlice { a_ptr: std::ptr::null(), b_ptr: std::ptr::null(), k_len: 0 }; 4];
                        let mut ns = 0usize;
                        for &(a_base, k_off, k_len) in slices {
                            if k_len > 0 {
                                msl[ns] = MultiKSlice {
                                    a_ptr: unsafe { a_base.add(r * lda) },
                                    b_ptr: b.panel_ptr(pb, k_off),
                                    k_len,
                                };
                                ns += 1;
                            }
                        }
                        match panel_fast {
                            FastEpi::BiasRelu => unsafe {
                                ukernel_6x16_multi_k_bias_relu_asm(msl.as_ptr(), ns, lda_bytes, bias_ptr, c_r.add(n0), ldc_bytes);
                            },
                            FastEpi::Bias => unsafe {
                                ukernel_6x16_multi_k_bias_asm(msl.as_ptr(), ns, lda_bytes, bias_ptr, c_r.add(n0), ldc_bytes);
                            },
                            FastEpi::Raw => unsafe {
                                ukernel_6x16_multi_k_raw_asm(msl.as_ptr(), ns, lda_bytes, c_r.add(n0), ldc_bytes);
                            },
                            _ => unsafe {
                                ukernel_6x16_multi_k_raw_asm(msl.as_ptr(), ns, lda_bytes, tile_ptr, 16 * 4);
                                store_epilogue_avx2(tile_ptr, 16, rm, n0, n_len, c_r, ldc, epi_r);
                            },
                        }
                    } else {
                        let mut first = true;
                        for &(a_base, k_off, k_len) in slices {
                            if k_len == 0 {
                                continue;
                            }
                            let a_r = unsafe { a_base.add(r * lda) };
                            let bp = b.panel_ptr(pb, k_off);
                            if rm == 6 {
                                unsafe { ukernel_6x16_asm(a_r, lda_bytes, bp, k_len, tile_ptr, usize::from(!first)) };
                            } else {
                                unsafe { ukernel_mx16_avx2(rm, a_r, lda, bp, k_len, tile_ptr, !first) };
                            }
                            first = false;
                        }
                        if first {
                            unsafe { std::ptr::write_bytes(tile_ptr, 0, 96) };
                        }
                        unsafe {
                            store_epilogue_avx2(tile_ptr, 16, rm, n0, n_len, c_r, ldc, epi_r);
                        }
                    }
                    r += rm;
                }
            }
        }
        PanelWidth::N24 => {
            let n_panels = n.div_ceil(24);
            for pb in 0..n_panels {
                let n0 = pb * 24;
                let n_len = (n - n0).min(24);
                let bias_ptr = epi.bias.map_or(std::ptr::null(), |bs| unsafe { bs.as_ptr().add(n0) });
                let panel_fast = if n_len == 24 { fast_epi } else { FastEpi::General };
                let mut r = 0usize;
                while r < m {
                    let rm = (m - r).min(4);
                    let c_r = unsafe { c.add(r * ldc) };
                    let epi_r = epi.offset_rows(r);
                    if rm == 4 && use_multi_asm {
                        let mut msl = [MultiKSlice { a_ptr: std::ptr::null(), b_ptr: std::ptr::null(), k_len: 0 }; 4];
                        let mut ns = 0usize;
                        for &(a_base, k_off, k_len) in slices {
                            if k_len > 0 {
                                msl[ns] = MultiKSlice {
                                    a_ptr: unsafe { a_base.add(r * lda) },
                                    b_ptr: b.panel_ptr(pb, k_off),
                                    k_len,
                                };
                                ns += 1;
                            }
                        }
                        match panel_fast {
                            FastEpi::BiasRelu => unsafe {
                                ukernel_4x24_multi_k_bias_relu_asm(msl.as_ptr(), ns, lda_bytes, bias_ptr, c_r.add(n0), ldc_bytes);
                            },
                            FastEpi::Bias => unsafe {
                                ukernel_4x24_multi_k_bias_asm(msl.as_ptr(), ns, lda_bytes, bias_ptr, c_r.add(n0), ldc_bytes);
                            },
                            FastEpi::Raw => unsafe {
                                ukernel_4x24_multi_k_raw_asm(msl.as_ptr(), ns, lda_bytes, c_r.add(n0), ldc_bytes);
                            },
                            _ => unsafe {
                                ukernel_4x24_multi_k_raw_asm(msl.as_ptr(), ns, lda_bytes, tile_ptr, 24 * 4);
                                store_epilogue_avx2(tile_ptr, 24, rm, n0, n_len, c_r, ldc, epi_r);
                            },
                        }
                    } else {
                        let mut first = true;
                        for &(a_base, k_off, k_len) in slices {
                            if k_len == 0 {
                                continue;
                            }
                            let a_r = unsafe { a_base.add(r * lda) };
                            let bp = b.panel_ptr(pb, k_off);
                            if rm == 4 {
                                unsafe { ukernel_4x24_asm(a_r, lda_bytes, bp, k_len, tile_ptr, usize::from(!first)) };
                            } else {
                                unsafe { ukernel_mx24_avx2(rm, a_r, lda, bp, k_len, tile_ptr, !first) };
                            }
                            first = false;
                        }
                        if first {
                            unsafe { std::ptr::write_bytes(tile_ptr, 0, 96) };
                        }
                        unsafe {
                            store_epilogue_avx2(tile_ptr, 24, rm, n0, n_len, c_r, ldc, epi_r);
                        }
                    }
                    r += rm;
                }
            }
        }
    }
}

// ---------- Portable `aarch64` NEON GEMM Microkernels (`4x16` & `4x12` FMA) ----------

#[cfg(target_arch = "aarch64")]
#[allow(clippy::too_many_arguments)]
unsafe fn ukernel_4x16_neon(
    a_ptr: *const f32,
    lda: usize,
    b_ptr: *const f32,
    k: usize,
    c_ptr: *mut f32,
    accumulate: bool,
) {
    use std::arch::aarch64::*;
    let (mut c00, mut c01, mut c02, mut c03,
         mut c10, mut c11, mut c12, mut c13,
         mut c20, mut c21, mut c22, mut c23,
         mut c30, mut c31, mut c32, mut c33) = if accumulate {
        unsafe {
            (
                vld1q_f32(c_ptr), vld1q_f32(c_ptr.add(4)), vld1q_f32(c_ptr.add(8)), vld1q_f32(c_ptr.add(12)),
                vld1q_f32(c_ptr.add(16)), vld1q_f32(c_ptr.add(20)), vld1q_f32(c_ptr.add(24)), vld1q_f32(c_ptr.add(28)),
                vld1q_f32(c_ptr.add(32)), vld1q_f32(c_ptr.add(36)), vld1q_f32(c_ptr.add(40)), vld1q_f32(c_ptr.add(44)),
                vld1q_f32(c_ptr.add(48)), vld1q_f32(c_ptr.add(52)), vld1q_f32(c_ptr.add(56)), vld1q_f32(c_ptr.add(60)),
            )
        }
    } else {
        let z = unsafe { vdupq_n_f32(0.0) };
        (z, z, z, z, z, z, z, z, z, z, z, z, z, z, z, z)
    };
    let a1 = unsafe { a_ptr.add(lda) };
    let a2 = unsafe { a_ptr.add(2 * lda) };
    let a3 = unsafe { a_ptr.add(3 * lda) };
    for kk in 0..k {
        unsafe {
            let bp = b_ptr.add(kk * 16);
            let b0 = vld1q_f32(bp);
            let b1 = vld1q_f32(bp.add(4));
            let b2 = vld1q_f32(bp.add(8));
            let b3 = vld1q_f32(bp.add(12));
            let v0 = vdupq_n_f32(*a_ptr.add(kk));
            let v1 = vdupq_n_f32(*a1.add(kk));
            let v2 = vdupq_n_f32(*a2.add(kk));
            let v3 = vdupq_n_f32(*a3.add(kk));
            c00 = vfmaq_f32(c00, b0, v0); c01 = vfmaq_f32(c01, b1, v0); c02 = vfmaq_f32(c02, b2, v0); c03 = vfmaq_f32(c03, b3, v0);
            c10 = vfmaq_f32(c10, b0, v1); c11 = vfmaq_f32(c11, b1, v1); c12 = vfmaq_f32(c12, b2, v1); c13 = vfmaq_f32(c13, b3, v1);
            c20 = vfmaq_f32(c20, b0, v2); c21 = vfmaq_f32(c21, b1, v2); c22 = vfmaq_f32(c22, b2, v2); c23 = vfmaq_f32(c23, b3, v2);
            c30 = vfmaq_f32(c30, b0, v3); c31 = vfmaq_f32(c31, b1, v3); c32 = vfmaq_f32(c32, b2, v3); c33 = vfmaq_f32(c33, b3, v3);
        }
    }
    unsafe {
        vst1q_f32(c_ptr, c00); vst1q_f32(c_ptr.add(4), c01); vst1q_f32(c_ptr.add(8), c02); vst1q_f32(c_ptr.add(12), c03);
        vst1q_f32(c_ptr.add(16), c10); vst1q_f32(c_ptr.add(20), c11); vst1q_f32(c_ptr.add(24), c12); vst1q_f32(c_ptr.add(28), c13);
        vst1q_f32(c_ptr.add(32), c20); vst1q_f32(c_ptr.add(36), c21); vst1q_f32(c_ptr.add(40), c22); vst1q_f32(c_ptr.add(44), c23);
        vst1q_f32(c_ptr.add(48), c30); vst1q_f32(c_ptr.add(52), c31); vst1q_f32(c_ptr.add(56), c32); vst1q_f32(c_ptr.add(60), c33);
    }
}

#[cfg(target_arch = "aarch64")]
#[allow(clippy::too_many_arguments)]
unsafe fn ukernel_4x12_neon(
    a_ptr: *const f32,
    lda: usize,
    b_ptr: *const f32,
    b_stride: usize,
    k: usize,
    c_ptr: *mut f32,
    c_stride: usize,
    accumulate: bool,
) {
    use std::arch::aarch64::*;
    let (mut c00, mut c01, mut c02,
         mut c10, mut c11, mut c12,
         mut c20, mut c21, mut c22,
         mut c30, mut c31, mut c32) = if accumulate {
        unsafe {
            (
                vld1q_f32(c_ptr), vld1q_f32(c_ptr.add(4)), vld1q_f32(c_ptr.add(8)),
                vld1q_f32(c_ptr.add(c_stride)), vld1q_f32(c_ptr.add(c_stride + 4)), vld1q_f32(c_ptr.add(c_stride + 8)),
                vld1q_f32(c_ptr.add(2 * c_stride)), vld1q_f32(c_ptr.add(2 * c_stride + 4)), vld1q_f32(c_ptr.add(2 * c_stride + 8)),
                vld1q_f32(c_ptr.add(3 * c_stride)), vld1q_f32(c_ptr.add(3 * c_stride + 4)), vld1q_f32(c_ptr.add(3 * c_stride + 8)),
            )
        }
    } else {
        let z = unsafe { vdupq_n_f32(0.0) };
        (z, z, z, z, z, z, z, z, z, z, z, z)
    };
    let a1 = unsafe { a_ptr.add(lda) };
    let a2 = unsafe { a_ptr.add(2 * lda) };
    let a3 = unsafe { a_ptr.add(3 * lda) };
    for kk in 0..k {
        unsafe {
            let bp = b_ptr.add(kk * b_stride);
            let b0 = vld1q_f32(bp);
            let b1 = vld1q_f32(bp.add(4));
            let b2 = vld1q_f32(bp.add(8));
            let v0 = vdupq_n_f32(*a_ptr.add(kk));
            let v1 = vdupq_n_f32(*a1.add(kk));
            let v2 = vdupq_n_f32(*a2.add(kk));
            let v3 = vdupq_n_f32(*a3.add(kk));
            c00 = vfmaq_f32(c00, b0, v0); c01 = vfmaq_f32(c01, b1, v0); c02 = vfmaq_f32(c02, b2, v0);
            c10 = vfmaq_f32(c10, b0, v1); c11 = vfmaq_f32(c11, b1, v1); c12 = vfmaq_f32(c12, b2, v1);
            c20 = vfmaq_f32(c20, b0, v2); c21 = vfmaq_f32(c21, b1, v2); c22 = vfmaq_f32(c22, b2, v2);
            c30 = vfmaq_f32(c30, b0, v3); c31 = vfmaq_f32(c31, b1, v3); c32 = vfmaq_f32(c32, b2, v3);
        }
    }
    unsafe {
        vst1q_f32(c_ptr, c00); vst1q_f32(c_ptr.add(4), c01); vst1q_f32(c_ptr.add(8), c02);
        vst1q_f32(c_ptr.add(c_stride), c10); vst1q_f32(c_ptr.add(c_stride + 4), c11); vst1q_f32(c_ptr.add(c_stride + 8), c12);
        vst1q_f32(c_ptr.add(2 * c_stride), c20); vst1q_f32(c_ptr.add(2 * c_stride + 4), c21); vst1q_f32(c_ptr.add(2 * c_stride + 8), c22);
        vst1q_f32(c_ptr.add(3 * c_stride), c30); vst1q_f32(c_ptr.add(3 * c_stride + 4), c31); vst1q_f32(c_ptr.add(3 * c_stride + 8), c32);
    }
}

#[cfg(target_arch = "aarch64")]
#[allow(clippy::too_many_arguments)]
unsafe fn ukernel_mx_neon(
    rm: usize,
    nr: usize,
    a_ptr: *const f32,
    lda: usize,
    b_ptr: *const f32,
    k: usize,
    c_ptr: *mut f32,
    accumulate: bool,
) {
    use std::arch::aarch64::*;
    let vecs = nr / 4; // 4 for N16, 6 for N24
    for r in 0..rm {
        let a_row = unsafe { a_ptr.add(r * lda) };
        let c_row = unsafe { c_ptr.add(r * nr) };
        let mut acc = [unsafe { vdupq_n_f32(0.0) }; 6];
        if accumulate {
            for (v, slot) in acc.iter_mut().enumerate().take(vecs) {
                *slot = unsafe { vld1q_f32(c_row.add(v * 4)) };
            }
        }
        for kk in 0..k {
            unsafe {
                let va = vdupq_n_f32(*a_row.add(kk));
                let bp = b_ptr.add(kk * nr);
                for (v, slot) in acc.iter_mut().enumerate().take(vecs) {
                    *slot = vfmaq_f32(*slot, vld1q_f32(bp.add(v * 4)), va);
                }
            }
        }
        for (v, &val) in acc.iter().enumerate().take(vecs) {
            unsafe { vst1q_f32(c_row.add(v * 4), val) };
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[allow(clippy::too_many_arguments)]
unsafe fn store_epilogue_neon(
    tile: *const f32,
    nr: usize,
    m_len: usize,
    n0: usize,
    n_len: usize,
    out: *mut f32,
    ldc: usize,
    epi: Epilogue<'_>,
) {
    use std::arch::aarch64::*;
    let full_vecs = if matches!(epi.act, Activation::None | Activation::Relu) { n_len / 4 } else { 0 };
    let vec_cols = full_vecs * 4;
    let zero = unsafe { vdupq_n_f32(0.0) };
    let is_relu = epi.act == Activation::Relu;

    for r in 0..m_len {
        let src_row = unsafe { tile.add(r * nr) };
        let dst_row = unsafe { out.add(r * ldc + n0) };
        let res_row = epi.residual.map(|(p, ldr)| unsafe { p.add(r * ldr + n0) });
        for v in 0..full_vecs {
            let off = v * 4;
            unsafe {
                let mut val = vld1q_f32(src_row.add(off));
                if let Some(bias) = epi.bias {
                    val = vaddq_f32(val, vld1q_f32(bias.as_ptr().add(n0 + off)));
                }
                if let Some(se) = epi.se_scale {
                    val = vmulq_f32(val, vld1q_f32(se.as_ptr().add(n0 + off)));
                }
                if let Some(rp) = res_row {
                    val = vaddq_f32(val, vld1q_f32(rp.add(off)));
                }
                if is_relu {
                    val = vmaxq_f32(val, zero);
                }
                if let Some(gp) = epi.gap_acc {
                    let g = vld1q_f32(gp.add(n0 + off));
                    vst1q_f32(gp.add(n0 + off), vaddq_f32(g, val));
                }
                vst1q_f32(dst_row.add(off), val);
            }
        }
        for l in vec_cols..n_len {
            let col = n0 + l;
            let mut val = unsafe { *src_row.add(l) };
            if let Some(bias) = epi.bias {
                val += bias[col];
            }
            if let Some(se) = epi.se_scale {
                val *= se[col];
            }
            if let Some(rp) = res_row {
                val += unsafe { *rp.add(l) };
            }
            val = apply_act_scalar(val, epi.act);
            if let Some(gp) = epi.gap_acc {
                unsafe { *gp.add(col) += val };
            }
            unsafe { *dst_row.add(l) = val };
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[allow(clippy::too_many_arguments)]
unsafe fn gemm_packed_tile_neon(
    a: *const f32,
    lda: usize,
    b: &PackedB,
    c: *mut f32,
    ldc: usize,
    m: usize,
    epi: Epilogue<'_>,
) {
    let mut tile = std::mem::MaybeUninit::<AccTile>::uninit();
    let tile_ptr = tile.as_mut_ptr() as *mut f32;
    let nr = b.panel.nr();
    let n_panels = b.n.div_ceil(nr);
    let mut m0 = 0usize;
    while m0 < m {
        let m_blk = (m - m0).min(MC);
        let a_blk = unsafe { a.add(m0 * lda) };
        let c_blk = unsafe { c.add(m0 * ldc) };
        let epi_blk = epi.offset_rows(m0);
        for pb in 0..n_panels {
            let n0 = pb * nr;
            let n_len = (b.n - n0).min(nr);
            let bp = b.panel_ptr(pb, 0);
            let mut r = 0usize;
            while r < m_blk {
                let rm = (m_blk - r).min(4);
                let a_r = unsafe { a_blk.add(r * lda) };
                let c_r = unsafe { c_blk.add(r * ldc) };
                let epi_r = epi_blk.offset_rows(r);
                if rm == 4 {
                    if nr == 16 {
                        unsafe { ukernel_4x16_neon(a_r, lda, bp, b.k, tile_ptr, false) };
                    } else {
                        unsafe {
                            ukernel_4x12_neon(a_r, lda, bp, 24, b.k, tile_ptr, 24, false);
                            ukernel_4x12_neon(a_r, lda, bp.add(12), 24, b.k, tile_ptr.add(12), 24, false);
                        }
                    }
                } else {
                    unsafe { ukernel_mx_neon(rm, nr, a_r, lda, bp, b.k, tile_ptr, false) };
                }
                unsafe { store_epilogue_neon(tile_ptr, nr, rm, n0, n_len, c_r, ldc, epi_r) };
                r += rm;
            }
        }
        m0 += m_blk;
    }
}

#[cfg(target_arch = "aarch64")]
#[allow(clippy::too_many_arguments)]
unsafe fn gemm_packed_multi_k_neon(
    slices: &[(*const f32, usize, usize)],
    lda: usize,
    b: &PackedB,
    c: *mut f32,
    ldc: usize,
    m: usize,
    epi: Epilogue<'_>,
) {
    let mut tile = std::mem::MaybeUninit::<AccTile>::uninit();
    let tile_ptr = tile.as_mut_ptr() as *mut f32;
    let nr = b.panel.nr();
    let n_panels = b.n.div_ceil(nr);
    for pb in 0..n_panels {
        let n0 = pb * nr;
        let n_len = (b.n - n0).min(nr);
        let mut r = 0usize;
        while r < m {
            let rm = (m - r).min(4);
            let c_r = unsafe { c.add(r * ldc) };
            let epi_r = epi.offset_rows(r);
            let mut first = true;
            for &(a_base, k_off, k_len) in slices {
                if k_len == 0 {
                    continue;
                }
                let a_r = unsafe { a_base.add(r * lda) };
                let bp = b.panel_ptr(pb, k_off);
                if rm == 4 {
                    if nr == 16 {
                        unsafe { ukernel_4x16_neon(a_r, lda, bp, k_len, tile_ptr, !first) };
                    } else {
                        unsafe {
                            ukernel_4x12_neon(a_r, lda, bp, 24, k_len, tile_ptr, 24, !first);
                            ukernel_4x12_neon(a_r, lda, bp.add(12), 24, k_len, tile_ptr.add(12), 24, !first);
                        }
                    }
                } else {
                    unsafe { ukernel_mx_neon(rm, nr, a_r, lda, bp, k_len, tile_ptr, !first) };
                }
                first = false;
            }
            if first {
                unsafe { std::ptr::write_bytes(tile_ptr, 0, 96) };
            }
            unsafe { store_epilogue_neon(tile_ptr, nr, rm, n0, n_len, c_r, ldc, epi_r) };
            r += rm;
        }
    }
}

// ---------- Portable `wasm32` SIMD128 GEMM Microkernels (`4x8` `f32x4`) ----------

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[allow(clippy::too_many_arguments)]
unsafe fn ukernel_4x8_wasm(
    a_ptr: *const f32,
    lda: usize,
    b_ptr: *const f32,
    b_stride: usize,
    k: usize,
    c_ptr: *mut f32,
    c_stride: usize,
    accumulate: bool,
) {
    use core::arch::wasm32::*;
    let (mut c00, mut c01, mut c10, mut c11, mut c20, mut c21, mut c30, mut c31) = if accumulate {
        unsafe {
            (
                v128_load(c_ptr as *const v128),
                v128_load(c_ptr.add(4) as *const v128),
                v128_load(c_ptr.add(c_stride) as *const v128),
                v128_load(c_ptr.add(c_stride + 4) as *const v128),
                v128_load(c_ptr.add(2 * c_stride) as *const v128),
                v128_load(c_ptr.add(2 * c_stride + 4) as *const v128),
                v128_load(c_ptr.add(3 * c_stride) as *const v128),
                v128_load(c_ptr.add(3 * c_stride + 4) as *const v128),
            )
        }
    } else {
        let z = f32x4_splat(0.0);
        (z, z, z, z, z, z, z, z)
    };
    let a1 = unsafe { a_ptr.add(lda) };
    let a2 = unsafe { a_ptr.add(2 * lda) };
    let a3 = unsafe { a_ptr.add(3 * lda) };
    for kk in 0..k {
        unsafe {
            let bp = b_ptr.add(kk * b_stride);
            let b0 = v128_load(bp as *const v128);
            let b1 = v128_load(bp.add(4) as *const v128);
            let v0 = f32x4_splat(*a_ptr.add(kk));
            let v1 = f32x4_splat(*a1.add(kk));
            let v2 = f32x4_splat(*a2.add(kk));
            let v3 = f32x4_splat(*a3.add(kk));
            c00 = f32x4_add(c00, f32x4_mul(v0, b0));
            c01 = f32x4_add(c01, f32x4_mul(v0, b1));
            c10 = f32x4_add(c10, f32x4_mul(v1, b0));
            c11 = f32x4_add(c11, f32x4_mul(v1, b1));
            c20 = f32x4_add(c20, f32x4_mul(v2, b0));
            c21 = f32x4_add(c21, f32x4_mul(v2, b1));
            c30 = f32x4_add(c30, f32x4_mul(v3, b0));
            c31 = f32x4_add(c31, f32x4_mul(v3, b1));
        }
    }
    unsafe {
        v128_store(c_ptr as *mut v128, c00);
        v128_store(c_ptr.add(4) as *mut v128, c01);
        v128_store(c_ptr.add(c_stride) as *mut v128, c10);
        v128_store(c_ptr.add(c_stride + 4) as *mut v128, c11);
        v128_store(c_ptr.add(2 * c_stride) as *mut v128, c20);
        v128_store(c_ptr.add(2 * c_stride + 4) as *mut v128, c21);
        v128_store(c_ptr.add(3 * c_stride) as *mut v128, c30);
        v128_store(c_ptr.add(3 * c_stride + 4) as *mut v128, c31);
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[allow(clippy::too_many_arguments)]
unsafe fn ukernel_mx_wasm(
    rm: usize,
    nr: usize,
    a_ptr: *const f32,
    lda: usize,
    b_ptr: *const f32,
    k: usize,
    c_ptr: *mut f32,
    accumulate: bool,
) {
    use core::arch::wasm32::*;
    let vecs = nr / 4;
    for r in 0..rm {
        let a_row = unsafe { a_ptr.add(r * lda) };
        let c_row = unsafe { c_ptr.add(r * nr) };
        let mut acc = [f32x4_splat(0.0); 6];
        if accumulate {
            for (v, slot) in acc.iter_mut().enumerate().take(vecs) {
                *slot = unsafe { v128_load(c_row.add(v * 4) as *const v128) };
            }
        }
        for kk in 0..k {
            unsafe {
                let va = f32x4_splat(*a_row.add(kk));
                let bp = b_ptr.add(kk * nr);
                for (v, slot) in acc.iter_mut().enumerate().take(vecs) {
                    *slot = f32x4_add(*slot, f32x4_mul(va, v128_load(bp.add(v * 4) as *const v128)));
                }
            }
        }
        for (v, &val) in acc.iter().enumerate().take(vecs) {
            unsafe { v128_store(c_row.add(v * 4) as *mut v128, val) };
        }
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[allow(clippy::too_many_arguments)]
unsafe fn store_epilogue_wasm(
    tile: *const f32,
    nr: usize,
    m_len: usize,
    n0: usize,
    n_len: usize,
    out: *mut f32,
    ldc: usize,
    epi: Epilogue<'_>,
) {
    use core::arch::wasm32::*;
    let full_vecs = if matches!(epi.act, Activation::None | Activation::Relu) { n_len / 4 } else { 0 };
    let vec_cols = full_vecs * 4;
    let zero = f32x4_splat(0.0);
    let is_relu = epi.act == Activation::Relu;

    for r in 0..m_len {
        let src_row = unsafe { tile.add(r * nr) };
        let dst_row = unsafe { out.add(r * ldc + n0) };
        let res_row = epi.residual.map(|(p, ldr)| unsafe { p.add(r * ldr + n0) });
        for v in 0..full_vecs {
            let off = v * 4;
            unsafe {
                let mut val = v128_load(src_row.add(off) as *const v128);
                if let Some(bias) = epi.bias {
                    val = f32x4_add(val, v128_load(bias.as_ptr().add(n0 + off) as *const v128));
                }
                if let Some(se) = epi.se_scale {
                    val = f32x4_mul(val, v128_load(se.as_ptr().add(n0 + off) as *const v128));
                }
                if let Some(rp) = res_row {
                    val = f32x4_add(val, v128_load(rp.add(off) as *const v128));
                }
                if is_relu {
                    val = f32x4_pmax(zero, val);
                }
                if let Some(gp) = epi.gap_acc {
                    let g = v128_load(gp.add(n0 + off) as *const v128);
                    v128_store(gp.add(n0 + off) as *mut v128, f32x4_add(g, val));
                }
                v128_store(dst_row.add(off) as *mut v128, val);
            }
        }
        for l in vec_cols..n_len {
            let col = n0 + l;
            let mut val = unsafe { *src_row.add(l) };
            if let Some(bias) = epi.bias {
                val += bias[col];
            }
            if let Some(se) = epi.se_scale {
                val *= se[col];
            }
            if let Some(rp) = res_row {
                val += unsafe { *rp.add(l) };
            }
            val = apply_act_scalar(val, epi.act);
            if let Some(gp) = epi.gap_acc {
                unsafe { *gp.add(col) += val };
            }
            unsafe { *dst_row.add(l) = val };
        }
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[allow(clippy::too_many_arguments)]
unsafe fn gemm_packed_tile_wasm(
    a: *const f32,
    lda: usize,
    b: &PackedB,
    c: *mut f32,
    ldc: usize,
    m: usize,
    epi: Epilogue<'_>,
) {
    let mut tile = std::mem::MaybeUninit::<AccTile>::uninit();
    let tile_ptr = tile.as_mut_ptr() as *mut f32;
    let nr = b.panel.nr();
    let n_panels = b.n.div_ceil(nr);
    let mut m0 = 0usize;
    while m0 < m {
        let m_blk = (m - m0).min(MC);
        let a_blk = unsafe { a.add(m0 * lda) };
        let c_blk = unsafe { c.add(m0 * ldc) };
        let epi_blk = epi.offset_rows(m0);
        for pb in 0..n_panels {
            let n0 = pb * nr;
            let n_len = (b.n - n0).min(nr);
            let bp = b.panel_ptr(pb, 0);
            let mut r = 0usize;
            while r < m_blk {
                let rm = (m_blk - r).min(4);
                let a_r = unsafe { a_blk.add(r * lda) };
                let c_r = unsafe { c_blk.add(r * ldc) };
                let epi_r = epi_blk.offset_rows(r);
                if rm == 4 {
                    let mut col = 0usize;
                    while col < nr {
                        unsafe { ukernel_4x8_wasm(a_r, lda, bp.add(col), nr, b.k, tile_ptr.add(col), nr, false) };
                        col += 8;
                    }
                } else {
                    unsafe { ukernel_mx_wasm(rm, nr, a_r, lda, bp, b.k, tile_ptr, false) };
                }
                unsafe { store_epilogue_wasm(tile_ptr, nr, rm, n0, n_len, c_r, ldc, epi_r) };
                r += rm;
            }
        }
        m0 += m_blk;
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[allow(clippy::too_many_arguments)]
unsafe fn gemm_packed_multi_k_wasm(
    slices: &[(*const f32, usize, usize)],
    lda: usize,
    b: &PackedB,
    c: *mut f32,
    ldc: usize,
    m: usize,
    epi: Epilogue<'_>,
) {
    let mut tile = std::mem::MaybeUninit::<AccTile>::uninit();
    let tile_ptr = tile.as_mut_ptr() as *mut f32;
    let nr = b.panel.nr();
    let n_panels = b.n.div_ceil(nr);
    for pb in 0..n_panels {
        let n0 = pb * nr;
        let n_len = (b.n - n0).min(nr);
        let mut r = 0usize;
        while r < m {
            let rm = (m - r).min(4);
            let c_r = unsafe { c.add(r * ldc) };
            let epi_r = epi.offset_rows(r);
            let mut first = true;
            for &(a_base, k_off, k_len) in slices {
                if k_len == 0 {
                    continue;
                }
                let a_r = unsafe { a_base.add(r * lda) };
                let bp = b.panel_ptr(pb, k_off);
                if rm == 4 {
                    let mut col = 0usize;
                    while col < nr {
                        unsafe { ukernel_4x8_wasm(a_r, lda, bp.add(col), nr, k_len, tile_ptr.add(col), nr, !first) };
                        col += 8;
                    }
                } else {
                    unsafe { ukernel_mx_wasm(rm, nr, a_r, lda, bp, k_len, tile_ptr, !first) };
                }
                first = false;
            }
            if first {
                unsafe { std::ptr::write_bytes(tile_ptr, 0, 96) };
            }
            unsafe { store_epilogue_wasm(tile_ptr, nr, rm, n0, n_len, c_r, ldc, epi_r) };
            r += rm;
        }
    }
}

// ---------- Zero-Logit Page-Wide Blocked CTC GEMM + Online Softmax ----------

const MC_CTC_MAX: usize = 96;

/// Compute greedy CTC `(class, prob)` across ALL timesteps of a page in ONE page-wide GEMM:
/// - Processes up to `MC_CTC = 96` rows per parallel task (`5.3x` fewer `w_ctc` L3 reads!)
/// - ZERO logit buffer allocation (`-10.8 MiB` RSS vs materialized logits!)
/// - Fused inline ASM checks all 6 rows against `max_val[r] - 24.0` in registers, skipping `exp()`
///   and memory stores on `>97%` of tiles while maintaining exact online `(max, argmax, sum_exp)`!
#[allow(clippy::too_many_arguments)]
pub(crate) fn ctc_argmax_cond_softmax(
    pool: &EnginePool,
    hidden: &[f32],       // [total_t, K]
    w_ctc: &PackedB,      // [N/16, K, 16] with N = C_dict
    bias: &[f32],         // [C_dict]
    total_t: usize,
    is_line_start: &[bool],
    out_classes: &mut [u32],
    out_probs: &mut [f32],
    scratch: &mut [ThreadScratch],
) {
    if total_t == 0 {
        return;
    }
    let c_dict = w_ctc.n;
    debug_assert_eq!(w_ctc.panel, PanelWidth::N16);
    debug_assert_eq!(bias.len(), c_dict);
    debug_assert_eq!(out_classes.len(), total_t);
    debug_assert_eq!(out_probs.len(), total_t);

    let nt = pool.num_threads();
    let use_avx2 = has_avx2_fma();
    let mc_ctc = if total_t >= nt * MC_CTC_MAX {
        MC_CTC_MAX
    } else {
        (total_t.div_ceil(nt).div_ceil(6) * 6).clamp(6, MC_CTC_MAX)
    };

    if !use_avx2 {
        for s in scratch.iter_mut().take(nt) {
            s.buf_a.ensure_len(c_dict);
        }
    }

    let tiles = total_t.div_ceil(mc_ctc);
    let hidden_addr = hidden.as_ptr() as usize;
    let cls_addr = out_classes.as_mut_ptr() as usize;
    let prob_addr = out_probs.as_mut_ptr() as usize;
    let scratch_ptrs: Vec<usize> = if !use_avx2 {
        scratch.iter_mut().take(nt).map(|s| s.buf_a.as_mut_ptr() as usize).collect()
    } else {
        Vec::new()
    };

    pool.par_for(tiles, |tid, ti| {
        let m0 = ti * mc_ctc;
        let rm = (total_t - m0).min(mc_ctc);
        let a_ptr = unsafe { (hidden_addr as *const f32).add(m0 * w_ctc.k) };
        let cls_out = unsafe { std::slice::from_raw_parts_mut((cls_addr as *mut u32).add(m0), rm) };
        let prob_out = unsafe { std::slice::from_raw_parts_mut((prob_addr as *mut f32).add(m0), rm) };

        #[cfg(target_arch = "x86_64")]
        if use_avx2 {
            unsafe {
                ctc_tile_avx2(a_ptr, w_ctc, bias, rm, &is_line_start[m0..m0 + rm], cls_out, prob_out);
            }
            return;
        }
        let row_buf = scratch_ptrs[tid] as *mut f32;
        unsafe {
            ctc_tile_scalar(a_ptr, w_ctc, bias, rm, row_buf, &is_line_start[m0..m0 + rm], cls_out, prob_out);
        }
    });
}

/// Portable scalar oracle for CTC tile decoding (uses only a single `[C_dict]` row buffer).
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn ctc_tile_scalar(
    a_ptr: *const f32,
    w_ctc: &PackedB,
    bias: &[f32],
    rm: usize,
    row_buf: *mut f32,
    is_line_start: &[bool],
    cls_out: &mut [u32],
    prob_out: &mut [f32],
) {
    let c_dict = w_ctc.n;
    let k = w_ctc.k;
    for r in 0..rm {
        unsafe {
            gemm_packed_tile_scalar(
                a_ptr.add(r * k),
                k,
                w_ctc,
                row_buf,
                c_dict,
                1,
                Epilogue::bias_act(Some(bias), Activation::None),
            );
        }
        let row = unsafe { std::slice::from_raw_parts(row_buf, c_dict) };
        let mut best_c = 0usize;
        let mut best_v = f32::NEG_INFINITY;
        for (i, &v) in row.iter().enumerate() {
            if v > best_v {
                best_v = v;
                best_c = i;
            }
        }
        cls_out[r] = best_c as u32;
        if best_c != 0 && (r == 0 || is_line_start[r] || best_c as u32 != cls_out[r - 1]) {
            let se = sum_exp_shifted(row, best_v);
            prob_out[r] = 1.0 / se;
        } else {
            prob_out[r] = 0.0;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[cold]
#[target_feature(enable = "avx2,fma")]
unsafe fn ctc_update_rows_16_avx2(
    tile_ptr: *const f32,
    r_len: usize,
    n0: usize,
    max_vals: &mut [f32],
    thresh_vals: &mut [f32],
    argmax: &mut [u32],
    sum_exp: &mut [f32],
) {
    use std::arch::x86_64::*;
    for dr in 0..r_len {
        let src = unsafe { tile_ptr.add(dr * 16) };
        let v0 = unsafe { _mm256_load_ps(src) };
        let v1 = unsafe { _mm256_load_ps(src.add(8)) };
        let m01 = _mm256_max_ps(v0, v1);
        let gt = _mm256_movemask_ps(_mm256_cmp_ps(m01, _mm256_set1_ps(thresh_vals[dr]), _CMP_GT_OQ));
        if gt == 0 {
            continue;
        }
        let old_max = max_vals[dr];
        let mut new_max = old_max;
        let mut new_arg = argmax[dr];
        for l in 0..16 {
            let val = unsafe { *src.add(l) };
            if val > new_max {
                new_max = val;
                new_arg = (n0 + l) as u32;
            }
        }
        if new_max > old_max {
            if sum_exp[dr] > 0.0 {
                sum_exp[dr] *= (old_max - new_max).exp();
            }
            max_vals[dr] = new_max;
            thresh_vals[dr] = new_max - 24.0;
            argmax[dr] = new_arg;
        }
        let vm = _mm256_set1_ps(max_vals[dr]);
        let e0 = unsafe { avx2_exp_ps(_mm256_sub_ps(v0, vm)) };
        let e1 = unsafe { avx2_exp_ps(_mm256_sub_ps(v1, vm)) };
        sum_exp[dr] += unsafe { hsum256_ps(_mm256_add_ps(e0, e1)) };
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn ctc_tile_avx2(
    a_ptr: *const f32,
    w_ctc: &PackedB,
    bias: &[f32],
    rm: usize,
    is_line_start: &[bool],
    cls_out: &mut [u32],
    prob_out: &mut [f32],
) {
    use std::arch::x86_64::*;
    debug_assert!(rm <= MC_CTC_MAX);
    let c_dict = w_ctc.n;
    let k = w_ctc.k;
    let lda_bytes = k * 4;
    let n_panels = c_dict.div_ceil(16);
    let mut tile = std::mem::MaybeUninit::<AccTile>::uninit();
    let tile_ptr = tile.as_mut_ptr() as *mut f32;
    let mut max_vals = [f32::NEG_INFINITY; MC_CTC_MAX];
    let mut thresh_vals = [f32::NEG_INFINITY; MC_CTC_MAX];
    let mut argmax = [0u32; MC_CTC_MAX];
    let mut sum_exp = [0.0f32; MC_CTC_MAX];

    for pb in 0..n_panels {
        let n0 = pb * 16;
        let n_len = (c_dict - n0).min(16);
        let bp = w_ctc.panel_ptr(pb, 0);
        if n_len == 16 {
            let bias_p = unsafe { bias.as_ptr().add(n0) };
            let mut r = 0usize;
            while r + 6 <= rm {
                let a_r = unsafe { a_ptr.add(r * k) };
                let args = CtcMicroArgs {
                    bias: bias_p,
                    thresh: unsafe { thresh_vals.as_ptr().add(r) },
                    tile_out: tile_ptr,
                };
                if unsafe { ukernel_6x16_ctc_asm(a_r, lda_bytes, bp, k, &args) } {
                    unsafe {
                        ctc_update_rows_16_avx2(
                            tile_ptr,
                            6,
                            n0,
                            &mut max_vals[r..r + 6],
                            &mut thresh_vals[r..r + 6],
                            &mut argmax[r..r + 6],
                            &mut sum_exp[r..r + 6],
                        );
                    }
                }
                r += 6;
            }
            if r < rm {
                let r_len = rm - r;
                let a_r = unsafe { a_ptr.add(r * k) };
                let b0 = unsafe { _mm256_loadu_ps(bias_p) };
                let b1 = unsafe { _mm256_loadu_ps(bias_p.add(8)) };
                unsafe { ukernel_mx16_avx2(r_len, a_r, k, bp, k, tile_ptr, false) };
                let mut any_hit = false;
                for dr in 0..r_len {
                    let src = unsafe { tile_ptr.add(dr * 16) };
                    let v0 = _mm256_add_ps(unsafe { _mm256_load_ps(src) }, b0);
                    let v1 = _mm256_add_ps(unsafe { _mm256_load_ps(src.add(8)) }, b1);
                    unsafe {
                        _mm256_store_ps(src, v0);
                        _mm256_store_ps(src.add(8), v1);
                    }
                    let m01 = _mm256_max_ps(v0, v1);
                    if _mm256_movemask_ps(_mm256_cmp_ps(m01, _mm256_set1_ps(thresh_vals[r + dr]), _CMP_GT_OQ)) != 0 {
                        any_hit = true;
                    }
                }
                if any_hit {
                    unsafe {
                        ctc_update_rows_16_avx2(
                            tile_ptr,
                            r_len,
                            n0,
                            &mut max_vals[r..r + r_len],
                            &mut thresh_vals[r..r + r_len],
                            &mut argmax[r..r + r_len],
                            &mut sum_exp[r..r + r_len],
                        );
                    }
                }
            }
        } else {
            let mut r = 0usize;
            while r < rm {
                let r_len = (rm - r).min(6);
                let a_r = unsafe { a_ptr.add(r * k) };
                if r_len == 6 {
                    unsafe { ukernel_6x16_asm(a_r, lda_bytes, bp, k, tile_ptr, 0) };
                } else {
                    unsafe { ukernel_mx16_avx2(r_len, a_r, k, bp, k, tile_ptr, false) };
                }
                for dr in 0..r_len {
                    let rr = r + dr;
                    let src = unsafe { tile_ptr.add(dr * 16) };
                    let old_max = max_vals[rr];
                    let mut new_max = old_max;
                    let mut new_arg = argmax[rr];
                    let mut vals = [0.0f32; 16];
                    let mut any = false;
                    let thr = thresh_vals[rr];
                    for (l, dst_v) in vals.iter_mut().enumerate().take(n_len) {
                        let val = unsafe { *src.add(l) } + bias[n0 + l];
                        *dst_v = val;
                        if val > thr {
                            any = true;
                        }
                        if val > new_max {
                            new_max = val;
                            new_arg = (n0 + l) as u32;
                        }
                    }
                    if any {
                        if new_max > old_max {
                            if sum_exp[rr] > 0.0 {
                                sum_exp[rr] *= (old_max - new_max).exp();
                            }
                            max_vals[rr] = new_max;
                            thresh_vals[rr] = new_max - 24.0;
                            argmax[rr] = new_arg;
                        }
                        let mv = max_vals[rr];
                        let mut se = sum_exp[rr];
                        for &val in vals.iter().take(n_len) {
                            let d = val - mv;
                            if d > -24.0 {
                                se += d.exp();
                            }
                        }
                        sum_exp[rr] = se;
                    }
                }
                r += r_len;
            }
        }
    }

    for r in 0..rm {
        let c = argmax[r];
        cls_out[r] = c;
        if c != 0 && (r == 0 || is_line_start[r] || c != argmax[r - 1]) {
            prob_out[r] = 1.0 / sum_exp[r];
        } else {
            prob_out[r] = 0.0;
        }
    }
}
