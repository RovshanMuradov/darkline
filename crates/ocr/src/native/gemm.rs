//! Hand-tuned AVX2+FMA zero-branch specialized inline `asm!` GEMM microkernels (`6x16`, `4x24`),
//! single-call fused `6x16` Bias+GELU inline ASM, `aarch64` NEON (`4x16` & `4x12`) and `wasm32`
//! SIMD128 (`4x8`) parity kernels, weight prepacker, page-wide zero-logit `MC=96` CTC, and
//! portable scalar oracle.

use crate::native::math::{
    gelu_scalar, hardswish_scalar, sigmoid_scalar, silu_scalar, sum_exp_shifted_scalar,
};
use crate::native::pool::{AlignedBuf, EnginePool, ThreadScratch};

#[cfg(target_arch = "x86_64")]
use crate::native::math::{
    asm_gelu_4x8, asm_gelu_horner_step, avx2_gelu_ps, avx2_hardswish_ps,
    avx2_sigmoid_ps, avx2_silu_ps, exp_avx2, hsum256_ps, GeluConsts, GELU_CONSTS,
};

/// Blocking parameters tuned for Zen 3 (32 KB L1d, 512 KB L2, 32 MB L3).
/// `MC = 96` is divisible by both `MR=6` and `MR=4`.
/// `KC_N16 = 384` (`24 KB`) and `KC_N24 = 256` (`24 KB`) keep one B-panel plus the `48`-row
/// accumulator strip (`<= 4.5 KB`) 100% resident in 32 KB Zen 3 L1d.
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
    /// without dividing 16 (`24, 120, 360`), and `N16` (`6x16`: single-call fused Bias+GELU ASM
    /// + L1d-pinned `KC_N16 = 384`) for widths divisible by 16 (`16, 48, 96, 192, 384, 768`).
    #[inline]
    pub fn auto(n: usize) -> Self {
        if n.is_multiple_of(24) && !n.is_multiple_of(16) { PanelWidth::N24 } else { PanelWidth::N16 }
    }

    /// Hybrid `(K, N)` selector for non-GELU layers: picks `N24` when `n` divides 24 and the
    /// B-panel fits Zen 3 L1d (`k <= 256`), and `N16` when `k > 256` and `n` divides 16.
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
    /// Pack ONNX `Conv` weights `[O, I, KH, KW]` into `[N/NR, KH*KW*I, NR]`
    /// with K ordered as `((ky * kw + kx) * ic + c)` so each kernel row `ky` matches NHWC input.
    pub fn from_conv_oihw(w: &[f32], oc: usize, ic: usize, kh: usize, kw: usize, panel: PanelWidth) -> Self {
        let nr = panel.nr();
        let k = kh * kw * ic;
        let mut data = AlignedBuf::zeroed(oc.div_ceil(nr) * k * nr);
        let dst = data.as_mut_slice();
        for o in 0..oc {
            let base = (o / nr) * k * nr + (o % nr);
            for ky in 0..kh {
                for kx in 0..kw {
                    let k_xy = (ky * kw + kx) * ic;
                    for c in 0..ic {
                        dst[base + (k_xy + c) * nr] = w[((o * ic + c) * kh + ky) * kw + kx];
                    }
                }
            }
        }
        PackedB { data, k, n: oc, panel }
    }

    /// Pack ONNX `MatMul` weights `[K, N]` (row-major) into `[N/NR, K, NR]`.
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
        unsafe { self.data.as_ptr().add((pb * self.k + k_offset) * self.panel.nr()) }
    }

    pub fn empty() -> Self {
        PackedB { data: AlignedBuf::new(), k: 0, n: 0, panel: PanelWidth::N16 }
    }

    /// Multiply every output column `n` of `self` by `scale[n]` into reusable `dst`
    /// so `se_scale` disappears from the GEMM epilogue and enables zero-spill fused ASM.
    pub fn scale_cols_into(&self, scale: &[f32], dst: &mut PackedB) {
        debug_assert!(scale.len() >= self.n);
        let nr = self.panel.nr();
        dst.data.ensure_len(self.n.div_ceil(nr) * self.k * nr);
        dst.k = self.k;
        dst.n = self.n;
        dst.panel = self.panel;
        let src = self.data.as_slice();
        let out = dst.data.as_mut_slice();
        for (pb, panel) in scale[..self.n].chunks(nr).enumerate() {
            let mut padded = [0.0f32; 24];
            padded[..panel.len()].copy_from_slice(panel);
            let base = pb * self.k * nr;
            for kk in 0..self.k {
                let off = base + kk * nr;
                for l in 0..nr {
                    out[off + l] = src[off + l] * padded[l];
                }
            }
        }
    }
}

impl Default for PackedB {
    fn default() -> Self {
        Self::empty()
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

/// Fused output epilogue applied directly to tile accumulators before writing to `out`:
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
        Epilogue { residual, ..*self }
    }
}

/// 32-byte aligned stack tile for microkernel accumulation (`6*16 = 4*24 = 96` floats).
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64", all(target_arch = "wasm32", target_feature = "simd128")))]
#[repr(C, align(32))]
pub(crate) struct AccTile {
    pub data: [f32; 96],
}

/// 32-byte aligned stack scratch for single-call fused `6x16` Bias+GELU ASM:
/// `[0..96]` = 6×16 bias-added `x` (384 B), `[96..128]` = 32-float clamped `|x|` (128 B).
#[cfg(target_arch = "x86_64")]
#[repr(C, align(32))]
struct Gelu6x16Scratch([f32; 128]);

/// 32-byte aligned L1d-resident strip accumulator for `kk`-outer blocking when `K > KC` (`48*24 = 4.5 KB`).
#[cfg(target_arch = "x86_64")]
#[repr(C, align(32))]
struct AccStrip([f32; 48 * 24]);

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
    if has_avx2_fma() {
        unsafe { gemm_packed_tile_avx2(a, lda, b, c, ldc, m, epi) };
        return;
    }
    #[cfg(any(target_arch = "aarch64", all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        unsafe { gemm_packed_tile_simd(a, lda, b, c, ldc, m, epi) };
        return;
    }
    #[allow(unreachable_code)]
    unsafe { gemm_packed_tile_scalar(a, lda, b, c, ldc, m, epi) };
}

/// An in-place residual must be read through the same borrow that writes the output.
pub(crate) enum Output<'a> {
    Write(Option<&'a [f32]>, Activation),
    Add(&'a [f32]),
}

/// GEMM over contiguous rows. A worker already processing a line owns the full tile.
pub(crate) fn gemm_packed(
    pool: Option<&EnginePool>,
    a: &[f32],
    b: &PackedB,
    c: &mut [f32],
    m: usize,
    output: Output<'_>,
) {
    if m == 0 || b.n == 0 {
        return;
    }
    assert!(b.k > 0 && b.k <= a.len() / m && b.n <= c.len() / m);
    let a_addr = a.as_ptr() as usize;
    let dst = c.as_mut_ptr();
    let epi = match output {
        Output::Write(bias, act) => Epilogue::bias_act(bias, act),
        Output::Add(bias) => Epilogue { residual: Some((dst, b.n)), ..Epilogue::bias_act(Some(bias), Activation::None) },
    };
    assert!(epi.bias.is_none_or(|bias| bias.len() == b.n));
    let Some(pool) = pool else {
        unsafe { gemm_packed_tile(a.as_ptr(), b.k, b, dst, b.n, m, epi) };
        return;
    };
    let c_addr = dst as usize;
    pool.par_for(m.div_ceil(MC), |_tid, t| {
        let r0 = t * MC;
        let rm = (m - r0).min(MC);
        unsafe {
            gemm_packed_tile(
                (a_addr as *const f32).add(r0 * b.k),
                b.k,
                b,
                (c_addr as *mut f32).add(r0 * b.n),
                b.n,
                rm,
                epi.offset_rows(r0),
            );
        }
    });
}

#[inline]
unsafe fn store_scalar(
    mut v: f32,
    col: usize,
    row_offset: usize,
    dst_row: *mut f32,
    res_row: Option<*const f32>,
    epi: Epilogue<'_>,
) {
    if let Some(bias) = epi.bias {
        v += bias[col];
    }
    if let Some(se) = epi.se_scale {
        v *= se[col];
    }
    if let Some(rp) = res_row {
        v += unsafe { *rp.add(row_offset) };
    }
    v = apply_act_scalar(v, epi.act);
    if let Some(gp) = epi.gap_acc {
        unsafe { *gp.add(col) += v };
    }
    unsafe { *dst_row.add(row_offset) = v };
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
    unsafe { gemm_packed_multi_k_scalar(&[(a, 0, b.k)], lda, b, c, ldc, m, epi) };
}

/// Multi-slice K-accumulation for direct NHWC convolutions (`3x3` / `2x2`) with zero im2col.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn gemm_packed_multi_k(
    slices: &[(*const f32, usize, usize)],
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
    if has_avx2_fma() {
        unsafe { gemm_packed_multi_k_avx2(slices, lda, b, c, ldc, m, epi) };
        return;
    }
    #[cfg(any(target_arch = "aarch64", all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        unsafe { gemm_packed_multi_k_simd(slices, lda, b, c, ldc, m, epi) };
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
                unsafe { store_scalar(acc_l, col, col, c_row, res_row, epi) };
            }
        }
    }
}

// ---------- Hand-tuned AVX2+FMA Zero-Branch Inline ASM Microkernels ----------

#[cfg(target_arch = "x86_64")]
macro_rules! asm_ymm0_11 {
    (zero) => {
        "vxorps ymm0, ymm0, ymm0\nvxorps ymm1, ymm1, ymm1\nvxorps ymm2, ymm2, ymm2\n\
         vxorps ymm3, ymm3, ymm3\nvxorps ymm4, ymm4, ymm4\nvxorps ymm5, ymm5, ymm5\n\
         vxorps ymm6, ymm6, ymm6\nvxorps ymm7, ymm7, ymm7\nvxorps ymm8, ymm8, ymm8\n\
         vxorps ymm9, ymm9, ymm9\nvxorps ymm10, ymm10, ymm10\nvxorps ymm11, ymm11, ymm11\n"
    };
    (relu) => {
        "vxorps ymm14, ymm14, ymm14\n\
         vmaxps ymm0, ymm0, ymm14\nvmaxps ymm1, ymm1, ymm14\nvmaxps ymm2, ymm2, ymm14\n\
         vmaxps ymm3, ymm3, ymm14\nvmaxps ymm4, ymm4, ymm14\nvmaxps ymm5, ymm5, ymm14\n\
         vmaxps ymm6, ymm6, ymm14\nvmaxps ymm7, ymm7, ymm14\nvmaxps ymm8, ymm8, ymm14\n\
         vmaxps ymm9, ymm9, ymm14\nvmaxps ymm10, ymm10, ymm14\nvmaxps ymm11, ymm11, ymm14\n"
    };
    (load $r:literal) => {
        concat!(
            "vmovaps ymm0,  [", $r, " + 0]\nvmovaps ymm1,  [", $r, " + 32]\n\
             vmovaps ymm2,  [", $r, " + 64]\nvmovaps ymm3,  [", $r, " + 96]\n\
             vmovaps ymm4,  [", $r, " + 128]\nvmovaps ymm5,  [", $r, " + 160]\n\
             vmovaps ymm6,  [", $r, " + 192]\nvmovaps ymm7,  [", $r, " + 224]\n\
             vmovaps ymm8,  [", $r, " + 256]\nvmovaps ymm9,  [", $r, " + 288]\n\
             vmovaps ymm10, [", $r, " + 320]\nvmovaps ymm11, [", $r, " + 352]\n"
        )
    };
    (store $r:literal) => {
        concat!(
            "vmovaps [", $r, " + 0],   ymm0\nvmovaps [", $r, " + 32],  ymm1\n\
             vmovaps [", $r, " + 64],  ymm2\nvmovaps [", $r, " + 96],  ymm3\n\
             vmovaps [", $r, " + 128], ymm4\nvmovaps [", $r, " + 160], ymm5\n\
             vmovaps [", $r, " + 192], ymm6\nvmovaps [", $r, " + 224], ymm7\n\
             vmovaps [", $r, " + 256], ymm8\nvmovaps [", $r, " + 288], ymm9\n\
             vmovaps [", $r, " + 320], ymm10\nvmovaps [", $r, " + 352], ymm11\n"
        )
    };
}

#[cfg(target_arch = "x86_64")]
macro_rules! asm_kstep_6x16 {
    ($a:literal, $b0:literal, $b1:literal) => {
        concat!(
            "vmovaps ymm12, [{b} + ", $b0, "]\n\
             vmovaps ymm13, [{b} + ", $b1, "]\n\
             vbroadcastss ymm14, dword ptr [{a0}", $a, "]\n\
             vbroadcastss ymm15, dword ptr [{a0} + {lda}", $a, "]\n\
             vfmadd231ps ymm0, ymm14, ymm12\nvfmadd231ps ymm1, ymm14, ymm13\n\
             vbroadcastss ymm14, dword ptr [{a0} + {lda2}", $a, "]\n\
             vfmadd231ps ymm2, ymm15, ymm12\nvfmadd231ps ymm3, ymm15, ymm13\n\
             vbroadcastss ymm15, dword ptr [{a3}", $a, "]\n\
             vfmadd231ps ymm4, ymm14, ymm12\nvfmadd231ps ymm5, ymm14, ymm13\n\
             vbroadcastss ymm14, dword ptr [{a3} + {lda}", $a, "]\n\
             vfmadd231ps ymm6, ymm15, ymm12\nvfmadd231ps ymm7, ymm15, ymm13\n\
             vbroadcastss ymm15, dword ptr [{a3} + {lda2}", $a, "]\n\
             vfmadd231ps ymm8, ymm14, ymm12\nvfmadd231ps ymm9, ymm14, ymm13\n\
             vfmadd231ps ymm10, ymm15, ymm12\nvfmadd231ps ymm11, ymm15, ymm13\n"
        )
    };
}

#[cfg(target_arch = "x86_64")]
macro_rules! asm_kstep_4x24 {
    ($a:literal, $b0:literal, $b1:literal, $b2:literal) => {
        concat!(
            "vmovaps ymm12, [{b} + ", $b0, "]\n\
             vmovaps ymm13, [{b} + ", $b1, "]\n\
             vmovaps ymm14, [{b} + ", $b2, "]\n\
             vbroadcastss ymm15, dword ptr [{a0}", $a, "]\n\
             vfmadd231ps ymm0, ymm15, ymm12\nvfmadd231ps ymm1, ymm15, ymm13\nvfmadd231ps ymm2, ymm15, ymm14\n\
             vbroadcastss ymm15, dword ptr [{a0} + {lda}", $a, "]\n\
             vfmadd231ps ymm3, ymm15, ymm12\nvfmadd231ps ymm4, ymm15, ymm13\nvfmadd231ps ymm5, ymm15, ymm14\n\
             vbroadcastss ymm15, dword ptr [{a0} + {lda2}", $a, "]\n\
             vfmadd231ps ymm6, ymm15, ymm12\nvfmadd231ps ymm7, ymm15, ymm13\nvfmadd231ps ymm8, ymm15, ymm14\n\
             vbroadcastss ymm15, dword ptr [{a3}", $a, "]\n\
             vfmadd231ps ymm9, ymm15, ymm12\nvfmadd231ps ymm10, ymm15, ymm13\nvfmadd231ps ymm11, ymm15, ymm14\n"
        )
    };
}

/// 4x K-unrolled `6x16` FMA body (labels 4, 5, 7). Expects `lda2 = 2*lda`, `a3 = a0 + 3*lda`.
#[cfg(target_arch = "x86_64")]
macro_rules! asm_kloop_6x16 {
    ($done:literal) => {
        concat!(
            "cmp {k}, 4\njb 5f\n4:\nprefetcht0 [{b} + 512]\n",
            asm_kstep_6x16!("", "0", "32"),
            asm_kstep_6x16!(" + 4", "64", "96"),
            asm_kstep_6x16!(" + 8", "128", "160"),
            asm_kstep_6x16!(" + 12", "192", "224"),
            "add {a0}, 16\nadd {a3}, 16\nadd {b}, 256\nsub {k}, 4\ncmp {k}, 4\njae 4b\n5:\n\
             test {k}, {k}\njz ", $done, "\n7:\n",
            asm_kstep_6x16!("", "0", "32"),
            "add {a0}, 4\nadd {a3}, 4\nadd {b}, 64\ndec {k}\njnz 7b\n"
        )
    };
}

/// 4x K-unrolled `4x24` FMA body (labels 4, 5, 7). Expects `lda2 = 2*lda`, `a3 = a0 + 3*lda`.
#[cfg(target_arch = "x86_64")]
macro_rules! asm_kloop_4x24 {
    ($done:literal) => {
        concat!(
            "cmp {k}, 4\njb 5f\n4:\nprefetcht0 [{b} + 768]\n",
            asm_kstep_4x24!("", "0", "32", "64"),
            asm_kstep_4x24!(" + 4", "96", "128", "160"),
            asm_kstep_4x24!(" + 8", "192", "224", "256"),
            asm_kstep_4x24!(" + 12", "288", "320", "352"),
            "add {a0}, 16\nadd {a3}, 16\nadd {b}, 384\nsub {k}, 4\ncmp {k}, 4\njae 4b\n5:\n\
             test {k}, {k}\njz ", $done, "\n7:\n",
            asm_kstep_4x24!("", "0", "32", "64"),
            "add {a0}, 4\nadd {a3}, 4\nadd {b}, 96\ndec {k}\njnz 7b\n"
        )
    };
}

#[cfg(target_arch = "x86_64")]
macro_rules! asm_epi_bias_6x16 {
    () => { asm_epi_bias_6x16!("{bias}") };
    ($reg:literal) => {
        concat!(
            "vmovups ymm12, [", $reg, " + 0]\nvmovups ymm13, [", $reg, " + 32]\n\
             vaddps ymm0, ymm0, ymm12\nvaddps ymm1, ymm1, ymm13\n\
             vaddps ymm2, ymm2, ymm12\nvaddps ymm3, ymm3, ymm13\n\
             vaddps ymm4, ymm4, ymm12\nvaddps ymm5, ymm5, ymm13\n\
             vaddps ymm6, ymm6, ymm12\nvaddps ymm7, ymm7, ymm13\n\
             vaddps ymm8, ymm8, ymm12\nvaddps ymm9, ymm9, ymm13\n\
             vaddps ymm10, ymm10, ymm12\nvaddps ymm11, ymm11, ymm13\n"
        )
    };
}

#[cfg(target_arch = "x86_64")]
macro_rules! asm_epi_bias_4x24 {
    () => {
        "vmovups ymm12, [{bias} + 0]\nvmovups ymm13, [{bias} + 32]\nvmovups ymm14, [{bias} + 64]\n\
         vaddps ymm0, ymm0, ymm12\nvaddps ymm1, ymm1, ymm13\nvaddps ymm2, ymm2, ymm14\n\
         vaddps ymm3, ymm3, ymm12\nvaddps ymm4, ymm4, ymm13\nvaddps ymm5, ymm5, ymm14\n\
         vaddps ymm6, ymm6, ymm12\nvaddps ymm7, ymm7, ymm13\nvaddps ymm8, ymm8, ymm14\n\
         vaddps ymm9, ymm9, ymm12\nvaddps ymm10, ymm10, ymm13\nvaddps ymm11, ymm11, ymm14\n"
    };
}

#[cfg(target_arch = "x86_64")]
macro_rules! asm_strided_6x16 {
    (add, $base:literal, $ld:literal) => {
        concat!(
            "lea {lda2}, [", $ld, " + ", $ld, "]\nlea {a3}, [", $base, " + {lda2}]\nadd {a3}, ", $ld, "\n\
             vaddps ymm0,  ymm0,  ymmword ptr [", $base, "]\nvaddps ymm1,  ymm1,  ymmword ptr [", $base, " + 32]\n\
             vaddps ymm2,  ymm2,  ymmword ptr [", $base, " + ", $ld, "]\nvaddps ymm3,  ymm3,  ymmword ptr [", $base, " + ", $ld, " + 32]\n\
             vaddps ymm4,  ymm4,  ymmword ptr [", $base, " + {lda2}]\nvaddps ymm5,  ymm5,  ymmword ptr [", $base, " + {lda2} + 32]\n\
             vaddps ymm6,  ymm6,  ymmword ptr [{a3}]\nvaddps ymm7,  ymm7,  ymmword ptr [{a3} + 32]\n\
             vaddps ymm8,  ymm8,  ymmword ptr [{a3} + ", $ld, "]\nvaddps ymm9,  ymm9,  ymmword ptr [{a3} + ", $ld, " + 32]\n\
             vaddps ymm10, ymm10, ymmword ptr [{a3} + {lda2}]\nvaddps ymm11, ymm11, ymmword ptr [{a3} + {lda2} + 32]\n"
        )
    };
    (store, $base:literal, $ld:literal) => {
        concat!(
            "lea {lda2}, [", $ld, " + ", $ld, "]\nlea {a3}, [", $base, " + {lda2}]\nadd {a3}, ", $ld, "\n\
             vmovups [", $base, "], ymm0\nvmovups [", $base, " + 32], ymm1\n\
             vmovups [", $base, " + ", $ld, "], ymm2\nvmovups [", $base, " + ", $ld, " + 32], ymm3\n\
             vmovups [", $base, " + {lda2}], ymm4\nvmovups [", $base, " + {lda2} + 32], ymm5\n\
             vmovups [{a3}], ymm6\nvmovups [{a3} + 32], ymm7\n\
             vmovups [{a3} + ", $ld, "], ymm8\nvmovups [{a3} + ", $ld, " + 32], ymm9\n\
             vmovups [{a3} + {lda2}], ymm10\nvmovups [{a3} + {lda2} + 32], ymm11\n"
        )
    };
}

#[cfg(target_arch = "x86_64")]
macro_rules! asm_strided_4x24 {
    (add, $base:literal, $ld:literal) => {
        concat!(
            "lea {lda2}, [", $ld, " + ", $ld, "]\nlea {a3}, [", $base, " + {lda2}]\nadd {a3}, ", $ld, "\n\
             vaddps ymm0,  ymm0,  ymmword ptr [", $base, "]\nvaddps ymm1,  ymm1,  ymmword ptr [", $base, " + 32]\nvaddps ymm2,  ymm2,  ymmword ptr [", $base, " + 64]\n\
             vaddps ymm3,  ymm3,  ymmword ptr [", $base, " + ", $ld, "]\nvaddps ymm4,  ymm4,  ymmword ptr [", $base, " + ", $ld, " + 32]\nvaddps ymm5,  ymm5,  ymmword ptr [", $base, " + ", $ld, " + 64]\n\
             vaddps ymm6,  ymm6,  ymmword ptr [", $base, " + {lda2}]\nvaddps ymm7,  ymm7,  ymmword ptr [", $base, " + {lda2} + 32]\nvaddps ymm8,  ymm8,  ymmword ptr [", $base, " + {lda2} + 64]\n\
             vaddps ymm9,  ymm9,  ymmword ptr [{a3}]\nvaddps ymm10, ymm10, ymmword ptr [{a3} + 32]\nvaddps ymm11, ymm11, ymmword ptr [{a3} + 64]\n"
        )
    };
    (store, $base:literal, $ld:literal) => {
        concat!(
            "lea {lda2}, [", $ld, " + ", $ld, "]\nlea {a3}, [", $base, " + {lda2}]\nadd {a3}, ", $ld, "\n\
             vmovups [", $base, "], ymm0\nvmovups [", $base, " + 32], ymm1\nvmovups [", $base, " + 64], ymm2\n\
             vmovups [", $base, " + ", $ld, "], ymm3\nvmovups [", $base, " + ", $ld, " + 32], ymm4\nvmovups [", $base, " + ", $ld, " + 64], ymm5\n\
             vmovups [", $base, " + {lda2}], ymm6\nvmovups [", $base, " + {lda2} + 32], ymm7\nvmovups [", $base, " + {lda2} + 64], ymm8\n\
             vmovups [{a3}], ymm9\nvmovups [{a3} + 32], ymm10\nvmovups [{a3} + 64], ymm11\n"
        )
    };
}

#[cfg(target_arch = "x86_64")]
macro_rules! asm_zero { () => { asm_ymm0_11!(zero) }; }
#[cfg(target_arch = "x86_64")]
macro_rules! asm_load_a3 { () => { asm_ymm0_11!(load "{a3}") }; }
#[cfg(target_arch = "x86_64")]
macro_rules! asm_epi_relu { () => { asm_ymm0_11!(relu) }; }
#[cfg(target_arch = "x86_64")]
macro_rules! asm_epi_res_6x16 { () => { asm_strided_6x16!(add, "{res}", "{ldr}") }; }
#[cfg(target_arch = "x86_64")]
macro_rules! asm_store_6x16 { () => { asm_strided_6x16!(store, "{out}", "{ldc}") }; }
#[cfg(target_arch = "x86_64")]
macro_rules! asm_epi_res_4x24 { () => { asm_strided_4x24!(add, "{res}", "{ldr}") }; }
#[cfg(target_arch = "x86_64")]
macro_rules! asm_store_4x24 { () => { asm_strided_4x24!(store, "{out}", "{ldc}") }; }

#[cfg(target_arch = "x86_64")]
macro_rules! define_base_ukernel {
    ($name:ident, $kloop:ident) => {
        #[target_feature(enable = "avx2,fma")]
        unsafe fn $name(a_ptr: *const f32, lda_bytes: usize, b_ptr: *const f32, k: usize, c_ptr: *mut f32, accumulate: usize) {
            unsafe {
                core::arch::asm!(
                    "test {acc}, {acc}\njnz 2f",
                    asm_ymm0_11!(zero),
                    "jmp 3f\n2:",
                    asm_ymm0_11!(load "{c}"),
                    "3:\nlea {lda2}, [{lda} + {lda}]\nlea {a3}, [{a0} + {lda2}]\nadd {a3}, {lda}",
                    $kloop!("6f"),
                    "6:",
                    asm_ymm0_11!(store "{c}"),
                    a0 = inout(reg) a_ptr => _, b = inout(reg) b_ptr => _, k = inout(reg) k => _,
                    lda = in(reg) lda_bytes, c = in(reg) c_ptr, acc = in(reg) accumulate,
                    lda2 = out(reg) _, a3 = out(reg) _,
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
define_base_ukernel!(ukernel_6x16_asm, asm_kloop_6x16);
#[cfg(target_arch = "x86_64")]
define_base_ukernel!(ukernel_4x24_asm, asm_kloop_4x24);

// Zero-branch specialized fused-epilogue ASM microkernels (`raw`, `bias`, `bias_relu`, `bias_res`, `res`).
#[cfg(target_arch = "x86_64")]
macro_rules! specialized_ukernel {
    ($name:ident, $kloop:ident, $store:ident, $init:ident, [$($acc:ident)?], [$($scratch:ident)?],
     [$($input:ident: $ty:ty),*], [$($epi:ident),*]) => {
        #[target_feature(enable = "avx2,fma")]
        #[allow(clippy::too_many_arguments)]
        unsafe fn $name(
            a_ptr: *const f32, lda_bytes: usize, b_ptr: *const f32, k: usize,
            $($acc: *const f32,)? $($input: $ty,)* out_ptr: *mut f32, ldc_bytes: usize,
        ) {
            unsafe {
                core::arch::asm!(
                    $init!(),
                    "lea {lda2}, [{lda} + {lda}]\nlea {a3}, [{a0} + {lda2}]\nadd {a3}, {lda}",
                    $kloop!("6f"),
                    "6:",
                    $($epi!(),)*
                    $store!(),
                    a0 = inout(reg) a_ptr => _, b = inout(reg) b_ptr => _, k = inout(reg) k => _,
                    lda = in(reg) lda_bytes, $(a3 = inout(reg) $acc => _,)?
                    $($input = in(reg) $input,)* out = in(reg) out_ptr, ldc = in(reg) ldc_bytes,
                    lda2 = out(reg) _, $($scratch = out(reg) _,)?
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
macro_rules! define_specialized_ukernels {
    ($kloop:ident, $bias_m:ident, $res_m:ident, $store_m:ident,
     $fn_raw:ident, $fn_bias:ident, $fn_brelu:ident, $fn_bres:ident, $fn_res:ident) => {
        specialized_ukernel!($fn_raw, $kloop, $store_m, asm_zero, [], [a3], [], []);
        specialized_ukernel!($fn_bias, $kloop, $store_m, asm_zero, [], [a3], [bias: *const f32], [$bias_m]);
        specialized_ukernel!($fn_brelu, $kloop, $store_m, asm_zero, [], [a3], [bias: *const f32], [$bias_m, asm_epi_relu]);
        specialized_ukernel!($fn_bres, $kloop, $store_m, asm_zero, [], [a3], [bias: *const f32, res: *const f32, ldr: usize], [$bias_m, $res_m]);
        specialized_ukernel!($fn_res, $kloop, $store_m, asm_zero, [], [a3], [res: *const f32, ldr: usize], [$res_m]);
    };
}

#[cfg(target_arch = "x86_64")]
define_specialized_ukernels!(
    asm_kloop_6x16, asm_epi_bias_6x16, asm_epi_res_6x16, asm_store_6x16,
    ukernel_6x16_raw_asm, ukernel_6x16_bias_asm, ukernel_6x16_bias_relu_asm, ukernel_6x16_bias_res_asm, ukernel_6x16_res_asm
);
#[cfg(target_arch = "x86_64")]
define_specialized_ukernels!(
    asm_kloop_4x24, asm_epi_bias_4x24, asm_epi_res_4x24, asm_store_4x24,
    ukernel_4x24_raw_asm, ukernel_4x24_bias_asm, ukernel_4x24_bias_relu_asm, ukernel_4x24_bias_res_asm, ukernel_4x24_res_asm
);
// Multi-KC final-chunk accumulators for Stage 3 PW2 (`K > 384`, `Bias` + `BiasRes`).
#[cfg(target_arch = "x86_64")]
specialized_ukernel!(ukernel_6x16_bias_acc_asm, asm_kloop_6x16, asm_store_6x16, asm_load_a3, [acc_in], [], [bias: *const f32], [asm_epi_bias_6x16]);
#[cfg(target_arch = "x86_64")]
specialized_ukernel!(ukernel_6x16_bias_res_acc_asm, asm_kloop_6x16, asm_store_6x16, asm_load_a3, [acc_in], [], [bias: *const f32, res: *const f32, ldr: usize], [asm_epi_bias_6x16, asm_epi_res_6x16]);

/// Single-call fused `6x16` GEMM + Bias + 8-chain direct-in-`x` GELU + store ASM (`bb_pw1` hot path).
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
            asm_ymm0_11!(zero),
            "lea {lda2}, [{lda} + {lda}]\nlea {a3}, [{a0} + {lda2}]\nadd {a3}, {lda}",
            asm_kloop_6x16!("6f"),
            "6:",
            asm_epi_bias_6x16!(),
            asm_ymm0_11!(store "{buf}"),
            "lea {a3}, [{buf} + 384]\nlea {lda2}, [{ldc} + {ldc}]\n\
             vbroadcastss ymm15, dword ptr [{c} + 4]\nvbroadcastss ymm14, dword ptr [{c} + 8]\n\
             mov {k}, 3\njmp 8f\n7:\n\
             vmovaps ymm0, [{buf} + 0]\nvmovaps ymm1, [{buf} + 32]\n\
             vmovaps ymm2, [{buf} + 64]\nvmovaps ymm3, [{buf} + 96]\n8:\n\
             vandps ymm0, ymm0, ymm15\nvandps ymm1, ymm1, ymm15\n\
             vandps ymm2, ymm2, ymm15\nvandps ymm3, ymm3, ymm15",
            asm_gelu_4x8!(),
            "vmovups [{out} + 0], ymm4\nvmovups [{out} + 32], ymm5\n\
             vmovups [{out} + {ldc} + 0], ymm6\nvmovups [{out} + {ldc} + 32], ymm7\n\
             add {buf}, 128\nadd {out}, {lda2}\ndec {k}\njnz 7b",
            a0 = inout(reg) a_ptr => _, b = inout(reg) b_ptr => _, k = inout(reg) k => _,
            lda = in(reg) lda_bytes, bias = in(reg) bias_ptr,
            out = inout(reg) out_ptr => _, ldc = in(reg) ldc_bytes,
            buf = inout(reg) scratch => _, c = in(reg) c_ptr,
            lda2 = out(reg) _, a3 = out(reg) _,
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
macro_rules! multi_k_ukernel {
    ($name:ident, $kloop:ident, $store:ident, [$($input:ident: $ty:ty),*], [$($epi:ident),*]) => {
        #[target_feature(enable = "avx2,fma")]
        unsafe fn $name(slices: *const MultiKSlice, nslices: usize, lda_bytes: usize, $($input: $ty,)* out_ptr: *mut f32, ldc_bytes: usize) {
            unsafe {
                core::arch::asm!(
                    asm_ymm0_11!(zero),
                    "lea {lda2}, [{lda} + {lda}]\ntest {ns}, {ns}\njz 6f\n21:\n\
                     mov {a0}, [{sl} + 0]\nmov {b}, [{sl} + 8]\nmov {k}, [{sl} + 16]\nadd {sl}, 24\n\
                     lea {a3}, [{a0} + {lda2}]\nadd {a3}, {lda}",
                    $kloop!("2f"),
                    "2:\ndec {ns}\njnz 21b\n6:",
                    $($epi!(),)*
                    $store!(),
                    sl = inout(reg) slices => _, ns = inout(reg) nslices => _,
                    lda = in(reg) lda_bytes, $($input = in(reg) $input,)*
                    out = in(reg) out_ptr, ldc = in(reg) ldc_bytes,
                    a0 = out(reg) _, b = out(reg) _, k = out(reg) _, lda2 = out(reg) _, a3 = out(reg) _,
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
macro_rules! define_multi_k_ukernels {
    ($kloop:ident, $bias_m:ident, $store_m:ident, $fn_raw:ident, $fn_bias:ident, $fn_brelu:ident) => {
        multi_k_ukernel!($fn_raw, $kloop, $store_m, [], []);
        multi_k_ukernel!($fn_bias, $kloop, $store_m, [bias: *const f32], [$bias_m]);
        multi_k_ukernel!($fn_brelu, $kloop, $store_m, [bias: *const f32], [$bias_m, asm_epi_relu]);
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

#[cfg(target_arch = "x86_64")]
macro_rules! asm_ctc_cmp_row {
    (first, $y0:literal, $y1:literal, $off:literal) => {
        concat!(
            "vmaxps ymm12, ", $y0, ", ", $y1, "\n\
             vbroadcastss ymm13, dword ptr [{b} + ", $off, "]\n\
             vcmpps ymm15, ymm12, ymm13, 14\n"
        )
    };
    (or, $y0:literal, $y1:literal, $off:literal) => {
        concat!(
            "vmaxps ymm12, ", $y0, ", ", $y1, "\n\
             vbroadcastss ymm13, dword ptr [{b} + ", $off, "]\n\
             vcmpps ymm12, ymm12, ymm13, 14\n\
             vorps ymm15, ymm15, ymm12\n"
        )
    };
}

/// Zero-logit `6x16` CTC inline ASM microkernel: computes `A[6,K] @ B[K,16] + bias[16]` in registers,
/// tests all 6 rows against `thresh[r] = max_val[r] - 24.0`, and writes `tile_out` ONLY if at least
/// one lane exceeds its threshold (~97%+ of tiles perform zero memory stores).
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
            asm_ymm0_11!(zero),
            "lea {lda2}, [{lda} + {lda}]\nlea {a3}, [{a0} + {lda2}]\nadd {a3}, {lda}",
            asm_kloop_6x16!("6f"),
            "6:\nmov {a0}, [{args} + 0]",
            asm_epi_bias_6x16!("{a0}"),
            "mov {b}, [{args} + 8]",
            asm_ctc_cmp_row!(first, "ymm0", "ymm1", "0"),
            asm_ctc_cmp_row!(or, "ymm2", "ymm3", "4"),
            asm_ctc_cmp_row!(or, "ymm4", "ymm5", "8"),
            asm_ctc_cmp_row!(or, "ymm6", "ymm7", "12"),
            asm_ctc_cmp_row!(or, "ymm8", "ymm9", "16"),
            asm_ctc_cmp_row!(or, "ymm10", "ymm11", "20"),
            "vmovmskps {hit:e}, ymm15\ntest {hit:e}, {hit:e}\njz 9f\nmov {a0}, [{args} + 16]",
            asm_ymm0_11!(store "{a0}"),
            "9:",
            a0 = inout(reg) a_ptr => _, b = inout(reg) b_ptr => _, k = inout(reg) k => _,
            lda = in(reg) lda_bytes, args = in(reg) args_ptr,
            lda2 = out(reg) _, a3 = out(reg) _, hit = out(reg) hit,
            out("ymm0") _, out("ymm1") _, out("ymm2") _, out("ymm3") _,
            out("ymm4") _, out("ymm5") _, out("ymm6") _, out("ymm7") _,
            out("ymm8") _, out("ymm9") _, out("ymm10") _, out("ymm11") _,
            out("ymm12") _, out("ymm13") _, out("ymm14") _, out("ymm15") _,
            options(nostack),
        );
    }
    hit != 0
}

/// 4x K-unrolled const-generic AVX2+FMA tail microkernel for `MR in 1..6` (`NVEC=2`, N16)
/// and `MR in 1..4` (`NVEC=3`, N24). All `MR*NVEC <= 10` accumulators stay in YMM registers.
#[cfg(target_arch = "x86_64")]
#[inline(never)]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::needless_range_loop)]
unsafe fn ukernel_mx_avx2<const MR: usize, const NVEC: usize>(
    a_ptr: *const f32,
    lda: usize,
    b_ptr: *const f32,
    k: usize,
    c_ptr: *mut f32,
    accumulate: bool,
) {
    use std::arch::x86_64::*;
    let nr = NVEC * 8;
    let mut acc = [[_mm256_setzero_ps(); NVEC]; MR];
    if accumulate {
        for r in 0..MR {
            for v in 0..NVEC {
                acc[r][v] = unsafe { _mm256_load_ps(c_ptr.add(r * nr + v * 8)) };
            }
        }
    }
    let a_rows: [*const f32; MR] = std::array::from_fn(|r| unsafe { a_ptr.add(r * lda) });
    let mut kk = 0usize;
    while kk + 4 <= k {
        for u in 0..4 {
            let bp = unsafe { b_ptr.add((kk + u) * nr) };
            let bv: [__m256; NVEC] = std::array::from_fn(|v| unsafe { _mm256_load_ps(bp.add(v * 8)) });
            for r in 0..MR {
                let av = unsafe { _mm256_broadcast_ss(&*a_rows[r].add(kk + u)) };
                for v in 0..NVEC {
                    acc[r][v] = _mm256_fmadd_ps(av, bv[v], acc[r][v]);
                }
            }
        }
        kk += 4;
    }
    while kk < k {
        let bp = unsafe { b_ptr.add(kk * nr) };
        let bv: [__m256; NVEC] = std::array::from_fn(|v| unsafe { _mm256_load_ps(bp.add(v * 8)) });
        for r in 0..MR {
            let av = unsafe { _mm256_broadcast_ss(&*a_rows[r].add(kk)) };
            for v in 0..NVEC {
                acc[r][v] = _mm256_fmadd_ps(av, bv[v], acc[r][v]);
            }
        }
        kk += 1;
    }
    for r in 0..MR {
        for v in 0..NVEC {
            unsafe { _mm256_store_ps(c_ptr.add(r * nr + v * 8), acc[r][v]) };
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn ukernel_mx_dispatch_avx2<const IS_N16: bool>(
    rm: usize,
    a_ptr: *const f32,
    lda: usize,
    b_ptr: *const f32,
    k: usize,
    c_ptr: *mut f32,
    accumulate: bool,
) {
    if IS_N16 {
        match rm {
            1 => unsafe { ukernel_mx_avx2::<1, 2>(a_ptr, lda, b_ptr, k, c_ptr, accumulate) },
            2 => unsafe { ukernel_mx_avx2::<2, 2>(a_ptr, lda, b_ptr, k, c_ptr, accumulate) },
            3 => unsafe { ukernel_mx_avx2::<3, 2>(a_ptr, lda, b_ptr, k, c_ptr, accumulate) },
            4 => unsafe { ukernel_mx_avx2::<4, 2>(a_ptr, lda, b_ptr, k, c_ptr, accumulate) },
            _ => unsafe { ukernel_mx_avx2::<5, 2>(a_ptr, lda, b_ptr, k, c_ptr, accumulate) },
        }
    } else {
        match rm {
            1 => unsafe { ukernel_mx_avx2::<1, 3>(a_ptr, lda, b_ptr, k, c_ptr, accumulate) },
            2 => unsafe { ukernel_mx_avx2::<2, 3>(a_ptr, lda, b_ptr, k, c_ptr, accumulate) },
            _ => unsafe { ukernel_mx_avx2::<3, 3>(a_ptr, lda, b_ptr, k, c_ptr, accumulate) },
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn apply_act_avx2(v: std::arch::x86_64::__m256, act: Activation) -> std::arch::x86_64::__m256 {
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

    let full_vecs = n_len / 8;
    let tail = n_len % 8;
    let mut b_vec = [_mm256_setzero_ps(); 3];
    let mut s_vec = [_mm256_set1_ps(1.0); 3];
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
            if epi.bias.is_some() {
                val = _mm256_add_ps(val, b_vec[v]);
            }
            if epi.se_scale.is_some() {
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
        let off = full_vecs * 8;
        for l in 0..tail {
            unsafe { store_scalar(*src_row.add(off + l), n0 + off + l, off + l, dst_row, res_row, epi) };
        }
    }
}

/// Multi-KC L1d-blocked path when `k > KC` (`PW2 K=768 / 1536`).
/// Kept `#[inline(never)]` so the common `k <= KC` path avoids a `4.5 KB` `AccStrip` stack probe.
#[cfg(target_arch = "x86_64")]
#[inline(never)]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn gemm_packed_tile_multikc_avx2<const IS_N16: bool>(
    a: *const f32,
    lda: usize,
    b: &PackedB,
    c: *mut f32,
    ldc: usize,
    m: usize,
    epi: Epilogue<'_>,
) {
    let mr = if IS_N16 { 6 } else { 4 };
    let nr = if IS_N16 { 16 } else { 24 };
    let kc = if IS_N16 { KC_N16 } else { KC_N24 };
    let mut strip = std::mem::MaybeUninit::<AccStrip>::uninit();
    let strip_ptr = strip.as_mut_ptr() as *mut f32;
    let (k, n) = (b.k, b.n);
    let n_panels = n.div_ceil(nr);
    let (lda_bytes, ldc_bytes) = (lda * 4, ldc * 4);
    let fast_epi = classify_epi(&epi);

    let mut m0 = 0usize;
    while m0 < m {
        let m_blk = (m - m0).min(48);
        let a_blk = unsafe { a.add(m0 * lda) };
        let c_blk = unsafe { c.add(m0 * ldc) };
        let epi_blk = epi.offset_rows(m0);

        for pb in 0..n_panels {
            let n0 = pb * nr;
            let n_len = (n - n0).min(nr);
            let panel_fast = if n_len == nr { fast_epi } else { FastEpi::General };
            let bias_ptr = epi.bias.map_or(std::ptr::null(), |bs| unsafe { bs.as_ptr().add(n0) });
            let mut kk = 0usize;
            while kk < k {
                let kl = (k - kk).min(kc);
                let is_last = kk + kl == k;
                let acc = usize::from(kk > 0);
                let bp = b.panel_ptr(pb, kk);
                let mut r = 0usize;
                while r < m_blk {
                    let rm = (m_blk - r).min(mr);
                    let ap = unsafe { a_blk.add(r * lda + kk) };
                    let slot = unsafe { strip_ptr.add(r * nr) };
                    if is_last && IS_N16 && rm == 6 && matches!(panel_fast, FastEpi::Bias | FastEpi::BiasRes) {
                        let c_r = unsafe { c_blk.add(r * ldc + n0) };
                        if panel_fast == FastEpi::Bias {
                            unsafe { ukernel_6x16_bias_acc_asm(ap, lda_bytes, bp, kl, slot, bias_ptr, c_r, ldc_bytes) };
                        } else {
                            let (rp, ldr) = epi_blk.offset_rows(r).residual.unwrap();
                            unsafe { ukernel_6x16_bias_res_acc_asm(ap, lda_bytes, bp, kl, slot, bias_ptr, rp.add(n0), ldr * 4, c_r, ldc_bytes) };
                        }
                    } else {
                        if rm == mr {
                            if IS_N16 {
                                unsafe { ukernel_6x16_asm(ap, lda_bytes, bp, kl, slot, acc) };
                            } else {
                                unsafe { ukernel_4x24_asm(ap, lda_bytes, bp, kl, slot, acc) };
                            }
                        } else {
                            unsafe { ukernel_mx_dispatch_avx2::<IS_N16>(rm, ap, lda, bp, kl, slot, acc != 0) };
                        }
                        if is_last {
                            unsafe { store_epilogue_avx2(slot, nr, rm, n0, n_len, c_blk.add(r * ldc), ldc, epi_blk.offset_rows(r)) };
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
unsafe fn gemm_packed_tile_singlekc_avx2<const IS_N16: bool>(
    a: *const f32,
    lda: usize,
    b: &PackedB,
    c: *mut f32,
    ldc: usize,
    m: usize,
    epi: Epilogue<'_>,
) {
    let mr = if IS_N16 { 6 } else { 4 };
    let nr = if IS_N16 { 16 } else { 24 };
    let mut tile = std::mem::MaybeUninit::<AccTile>::uninit();
    let tile_ptr = tile.as_mut_ptr() as *mut f32;
    let mut gscratch = std::mem::MaybeUninit::<Gelu6x16Scratch>::uninit();
    let gscratch_ptr = gscratch.as_mut_ptr() as *mut f32;
    let (k, n) = (b.k, b.n);
    let n_panels = n.div_ceil(nr);
    let (lda_bytes, ldc_bytes) = (lda * 4, ldc * 4);
    let fast_epi = classify_epi(&epi);

    let mut m0 = 0usize;
    while m0 < m {
        let m_blk = (m - m0).min(MC);
        let a_blk = unsafe { a.add(m0 * lda) };
        let c_blk = unsafe { c.add(m0 * ldc) };
        let epi_blk = epi.offset_rows(m0);

        for pb in 0..n_panels {
            let n0 = pb * nr;
            let n_len = (n - n0).min(nr);
            let bp = b.panel_ptr(pb, 0);
            let bias_ptr = epi.bias.map_or(std::ptr::null(), |bs| unsafe { bs.as_ptr().add(n0) });
            let panel_fast = if n_len == nr { fast_epi } else { FastEpi::General };
            let mut r = 0usize;

            macro_rules! tile_loop {
                ($body:expr) => {
                    while r + mr <= m_blk {
                        let a_r = unsafe { a_blk.add(r * lda) };
                        let c_r = unsafe { c_blk.add(r * ldc + n0) };
                        let _ = (a_r, c_r);
                        $body(a_r, c_r);
                        r += mr;
                    }
                };
            }

            macro_rules! call_uk {
                ($f16:ident, $f24:ident, $($arg:expr),+) => {
                    if IS_N16 { $f16($($arg),+) } else { $f24($($arg),+) }
                };
            }

            // Hoist epilogue switch OUTSIDE the `r += mr` hot loop -> zero branches per tile.
            match panel_fast {
                FastEpi::BiasGelu if IS_N16 => tile_loop!(|a_r, c_r| unsafe {
                    ukernel_6x16_bias_gelu_store_asm(a_r, lda_bytes, bp, k, bias_ptr, c_r, ldc_bytes, gscratch_ptr);
                }),
                FastEpi::BiasRes => {
                    let (rp_blk, ldr) = epi_blk.residual.unwrap();
                    tile_loop!(|a_r, c_r| unsafe {
                        let rp = rp_blk.add(r * ldr + n0);
                        call_uk!(ukernel_6x16_bias_res_asm, ukernel_4x24_bias_res_asm, a_r, lda_bytes, bp, k, bias_ptr, rp, ldr * 4, c_r, ldc_bytes);
                    });
                }
                FastEpi::BiasRelu => tile_loop!(|a_r, c_r| unsafe {
                    call_uk!(ukernel_6x16_bias_relu_asm, ukernel_4x24_bias_relu_asm, a_r, lda_bytes, bp, k, bias_ptr, c_r, ldc_bytes);
                }),
                FastEpi::Bias => tile_loop!(|a_r, c_r| unsafe {
                    call_uk!(ukernel_6x16_bias_asm, ukernel_4x24_bias_asm, a_r, lda_bytes, bp, k, bias_ptr, c_r, ldc_bytes);
                }),
                FastEpi::Raw => tile_loop!(|a_r, c_r| unsafe {
                    call_uk!(ukernel_6x16_raw_asm, ukernel_4x24_raw_asm, a_r, lda_bytes, bp, k, c_r, ldc_bytes);
                }),
                FastEpi::Res => {
                    let (rp_blk, ldr) = epi_blk.residual.unwrap();
                    tile_loop!(|a_r, c_r| unsafe {
                        let rp = rp_blk.add(r * ldr + n0);
                        call_uk!(ukernel_6x16_res_asm, ukernel_4x24_res_asm, a_r, lda_bytes, bp, k, rp, ldr * 4, c_r, ldc_bytes);
                    });
                }
                FastEpi::BiasGelu | FastEpi::General => tile_loop!(|a_r, _| unsafe {
                    call_uk!(ukernel_6x16_asm, ukernel_4x24_asm, a_r, lda_bytes, bp, k, tile_ptr, 0);
                    store_epilogue_avx2(tile_ptr, nr, mr, n0, n_len, c_blk.add(r * ldc), ldc, epi_blk.offset_rows(r));
                }),
            }
            if r < m_blk {
                let rm = m_blk - r;
                unsafe {
                    ukernel_mx_dispatch_avx2::<IS_N16>(rm, a_blk.add(r * lda), lda, bp, k, tile_ptr, false);
                    store_epilogue_avx2(tile_ptr, nr, rm, n0, n_len, c_blk.add(r * ldc), ldc, epi_blk.offset_rows(r));
                }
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
    match b.panel {
        PanelWidth::N16 if b.k > KC_N16 => unsafe { gemm_packed_tile_multikc_avx2::<true>(a, lda, b, c, ldc, m, epi) },
        PanelWidth::N24 if b.k > KC_N24 => unsafe { gemm_packed_tile_multikc_avx2::<false>(a, lda, b, c, ldc, m, epi) },
        PanelWidth::N16 => unsafe { gemm_packed_tile_singlekc_avx2::<true>(a, lda, b, c, ldc, m, epi) },
        PanelWidth::N24 => unsafe { gemm_packed_tile_singlekc_avx2::<false>(a, lda, b, c, ldc, m, epi) },
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn gemm_packed_multi_k_panel_avx2<const IS_N16: bool>(
    slices: &[(*const f32, usize, usize)],
    lda: usize,
    b: &PackedB,
    c: *mut f32,
    ldc: usize,
    m: usize,
    epi: Epilogue<'_>,
) {
    let mr = if IS_N16 { 6 } else { 4 };
    let nr = if IS_N16 { 16 } else { 24 };
    let mut tile = std::mem::MaybeUninit::<AccTile>::uninit();
    let tile_ptr = tile.as_mut_ptr() as *mut f32;
    let n = b.n;
    let (lda_bytes, ldc_bytes) = (lda * 4, ldc * 4);
    let fast_epi = classify_epi(&epi);
    let use_multi_asm = slices.len() <= 4;

    for pb in 0..n.div_ceil(nr) {
        let n0 = pb * nr;
        let n_len = (n - n0).min(nr);
        let bias_ptr = epi.bias.map_or(std::ptr::null(), |bs| unsafe { bs.as_ptr().add(n0) });
        let panel_fast = if n_len == nr { fast_epi } else { FastEpi::General };
        let mut r = 0usize;
        while r < m {
            let rm = (m - r).min(mr);
            let c_r = unsafe { c.add(r * ldc) };
            let epi_r = epi.offset_rows(r);
            if rm == mr && use_multi_asm {
                let mut msl = [MultiKSlice { a_ptr: std::ptr::null(), b_ptr: std::ptr::null(), k_len: 0 }; 4];
                let mut ns = 0usize;
                for &(a_base, k_off, k_len) in slices {
                    if k_len > 0 {
                        msl[ns] = MultiKSlice { a_ptr: unsafe { a_base.add(r * lda) }, b_ptr: b.panel_ptr(pb, k_off), k_len };
                        ns += 1;
                    }
                }
                let out_r = unsafe { c_r.add(n0) };
                macro_rules! call_mk {
                    ($f16:ident, $f24:ident, $($arg:expr),+) => {
                        if IS_N16 { $f16($($arg),+) } else { $f24($($arg),+) }
                    };
                }
                unsafe {
                    match panel_fast {
                        FastEpi::BiasRelu => call_mk!(ukernel_6x16_multi_k_bias_relu_asm, ukernel_4x24_multi_k_bias_relu_asm, msl.as_ptr(), ns, lda_bytes, bias_ptr, out_r, ldc_bytes),
                        FastEpi::Bias => call_mk!(ukernel_6x16_multi_k_bias_asm, ukernel_4x24_multi_k_bias_asm, msl.as_ptr(), ns, lda_bytes, bias_ptr, out_r, ldc_bytes),
                        FastEpi::Raw => call_mk!(ukernel_6x16_multi_k_raw_asm, ukernel_4x24_multi_k_raw_asm, msl.as_ptr(), ns, lda_bytes, out_r, ldc_bytes),
                        _ => {
                            call_mk!(ukernel_6x16_multi_k_raw_asm, ukernel_4x24_multi_k_raw_asm, msl.as_ptr(), ns, lda_bytes, tile_ptr, nr * 4);
                            store_epilogue_avx2(tile_ptr, nr, rm, n0, n_len, c_r, ldc, epi_r);
                        }
                    }
                }
            } else {
                let mut first = true;
                for &(a_base, k_off, k_len) in slices {
                    if k_len == 0 {
                        continue;
                    }
                    let a_r = unsafe { a_base.add(r * lda) };
                    let bp = b.panel_ptr(pb, k_off);
                    if rm == mr {
                        if IS_N16 { unsafe { ukernel_6x16_asm(a_r, lda_bytes, bp, k_len, tile_ptr, usize::from(!first)) }; }
                        else { unsafe { ukernel_4x24_asm(a_r, lda_bytes, bp, k_len, tile_ptr, usize::from(!first)) }; }
                    } else {
                        unsafe { ukernel_mx_dispatch_avx2::<IS_N16>(rm, a_r, lda, bp, k_len, tile_ptr, !first) };
                    }
                    first = false;
                }
                if first {
                    unsafe { std::ptr::write_bytes(tile_ptr, 0, 96) };
                }
                unsafe { store_epilogue_avx2(tile_ptr, nr, rm, n0, n_len, c_r, ldc, epi_r) };
            }
            r += rm;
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
    match b.panel {
        PanelWidth::N16 => unsafe { gemm_packed_multi_k_panel_avx2::<true>(slices, lda, b, c, ldc, m, epi) },
        PanelWidth::N24 => unsafe { gemm_packed_multi_k_panel_avx2::<false>(slices, lda, b, c, ldc, m, epi) },
    }
}

// ---------- Unified 4-lane SIMD Backend (`aarch64` NEON + `wasm32` SIMD128) ----------

#[cfg(any(target_arch = "aarch64", all(target_arch = "wasm32", target_feature = "simd128")))]
mod simd4 {
    #[cfg(target_arch = "aarch64")]
    mod arch {
        use std::arch::aarch64::*;
        pub type V4 = float32x4_t;
        #[inline(always)] pub unsafe fn splat(x: f32) -> V4 { unsafe { vdupq_n_f32(x) } }
        #[inline(always)] pub unsafe fn load(p: *const f32) -> V4 { unsafe { vld1q_f32(p) } }
        #[inline(always)] pub unsafe fn store(p: *mut f32, v: V4) { unsafe { vst1q_f32(p, v) } }
        #[inline(always)] pub unsafe fn add(a: V4, b: V4) -> V4 { unsafe { vaddq_f32(a, b) } }
        #[inline(always)] pub unsafe fn mul(a: V4, b: V4) -> V4 { unsafe { vmulq_f32(a, b) } }
        #[inline(always)] pub unsafe fn fma(acc: V4, b: V4, a: V4) -> V4 { unsafe { vfmaq_f32(acc, b, a) } }
        #[inline(always)] pub unsafe fn max_zero(v: V4, zero: V4) -> V4 { unsafe { vmaxq_f32(v, zero) } }
    }

    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    mod arch {
        use core::arch::wasm32::*;
        pub type V4 = v128;
        #[inline(always)] pub unsafe fn splat(x: f32) -> V4 { f32x4_splat(x) }
        #[inline(always)] pub unsafe fn load(p: *const f32) -> V4 { unsafe { v128_load(p as *const v128) } }
        #[inline(always)] pub unsafe fn store(p: *mut f32, v: V4) { unsafe { v128_store(p as *mut v128, v) } }
        #[inline(always)] pub unsafe fn add(a: V4, b: V4) -> V4 { f32x4_add(a, b) }
        #[inline(always)] pub unsafe fn mul(a: V4, b: V4) -> V4 { f32x4_mul(a, b) }
        #[inline(always)] pub unsafe fn fma(acc: V4, b: V4, a: V4) -> V4 { f32x4_add(acc, f32x4_mul(a, b)) }
        #[inline(always)] pub unsafe fn max_zero(v: V4, zero: V4) -> V4 { f32x4_pmax(zero, v) }
    }

    pub use arch::*;
}

#[cfg(any(target_arch = "aarch64", all(target_arch = "wasm32", target_feature = "simd128")))]
#[allow(clippy::too_many_arguments, clippy::needless_range_loop)]
unsafe fn ukernel_4x_simd4<const NVEC: usize>(
    a_ptr: *const f32,
    lda: usize,
    b_ptr: *const f32,
    b_stride: usize,
    k: usize,
    c_ptr: *mut f32,
    c_stride: usize,
    accumulate: bool,
) {
    let mut acc = [[unsafe { simd4::splat(0.0) }; NVEC]; 4];
    if accumulate {
        for r in 0..4 {
            for v in 0..NVEC {
                acc[r][v] = unsafe { simd4::load(c_ptr.add(r * c_stride + v * 4)) };
            }
        }
    }
    let a_rows: [*const f32; 4] = std::array::from_fn(|r| unsafe { a_ptr.add(r * lda) });
    for kk in 0..k {
        let bp = unsafe { b_ptr.add(kk * b_stride) };
        let bv: [simd4::V4; NVEC] = std::array::from_fn(|v| unsafe { simd4::load(bp.add(v * 4)) });
        for r in 0..4 {
            let av = unsafe { simd4::splat(*a_rows[r].add(kk)) };
            for v in 0..NVEC {
                acc[r][v] = unsafe { simd4::fma(acc[r][v], bv[v], av) };
            }
        }
    }
    for r in 0..4 {
        for v in 0..NVEC {
            unsafe { simd4::store(c_ptr.add(r * c_stride + v * 4), acc[r][v]) };
        }
    }
}

#[cfg(any(target_arch = "aarch64", all(target_arch = "wasm32", target_feature = "simd128")))]
#[allow(clippy::too_many_arguments)]
unsafe fn ukernel_mx_simd4(
    rm: usize,
    nr: usize,
    a_ptr: *const f32,
    lda: usize,
    b_ptr: *const f32,
    k: usize,
    c_ptr: *mut f32,
    accumulate: bool,
) {
    let vecs = nr / 4;
    for r in 0..rm {
        let a_row = unsafe { a_ptr.add(r * lda) };
        let c_row = unsafe { c_ptr.add(r * nr) };
        let mut acc = [unsafe { simd4::splat(0.0) }; 6];
        if accumulate {
            for (v, slot) in acc.iter_mut().enumerate().take(vecs) {
                *slot = unsafe { simd4::load(c_row.add(v * 4)) };
            }
        }
        for kk in 0..k {
            let va = unsafe { simd4::splat(*a_row.add(kk)) };
            let bp = unsafe { b_ptr.add(kk * nr) };
            for (v, slot) in acc.iter_mut().enumerate().take(vecs) {
                *slot = unsafe { simd4::fma(*slot, simd4::load(bp.add(v * 4)), va) };
            }
        }
        for (v, &val) in acc.iter().enumerate().take(vecs) {
            unsafe { simd4::store(c_row.add(v * 4), val) };
        }
    }
}

#[cfg(any(target_arch = "aarch64", all(target_arch = "wasm32", target_feature = "simd128")))]
#[allow(clippy::too_many_arguments)]
unsafe fn store_epilogue_simd4(
    tile: *const f32,
    nr: usize,
    m_len: usize,
    n0: usize,
    n_len: usize,
    out: *mut f32,
    ldc: usize,
    epi: Epilogue<'_>,
) {
    let full_vecs = if matches!(epi.act, Activation::None | Activation::Relu) { n_len / 4 } else { 0 };
    let zero = unsafe { simd4::splat(0.0) };
    let is_relu = epi.act == Activation::Relu;
    for r in 0..m_len {
        let src_row = unsafe { tile.add(r * nr) };
        let dst_row = unsafe { out.add(r * ldc + n0) };
        let res_row = epi.residual.map(|(p, ldr)| unsafe { p.add(r * ldr + n0) });
        for v in 0..full_vecs {
            let off = v * 4;
            unsafe {
                let mut val = simd4::load(src_row.add(off));
                if let Some(bias) = epi.bias {
                    val = simd4::add(val, simd4::load(bias.as_ptr().add(n0 + off)));
                }
                if let Some(se) = epi.se_scale {
                    val = simd4::mul(val, simd4::load(se.as_ptr().add(n0 + off)));
                }
                if let Some(rp) = res_row {
                    val = simd4::add(val, simd4::load(rp.add(off)));
                }
                if is_relu {
                    val = simd4::max_zero(val, zero);
                }
                if let Some(gp) = epi.gap_acc {
                    let g = simd4::load(gp.add(n0 + off));
                    simd4::store(gp.add(n0 + off), simd4::add(g, val));
                }
                simd4::store(dst_row.add(off), val);
            }
        }
        for l in full_vecs * 4..n_len {
            unsafe { store_scalar(*src_row.add(l), n0 + l, l, dst_row, res_row, epi) };
        }
    }
}

#[cfg(any(target_arch = "aarch64", all(target_arch = "wasm32", target_feature = "simd128")))]
#[inline]
unsafe fn ukernel_simd(
    (rm, nr): (usize, usize),
    a: *const f32,
    lda: usize,
    b: *const f32,
    k: usize,
    tile: *mut f32,
    accumulate: bool,
) {
    if rm < 4 {
        unsafe { ukernel_mx_simd4(rm, nr, a, lda, b, k, tile, accumulate) };
        return;
    }
    #[cfg(target_arch = "aarch64")]
    if nr == 16 {
        unsafe { ukernel_4x_simd4::<4>(a, lda, b, 16, k, tile, 16, accumulate) };
    } else {
        for col in [0, 12] {
            unsafe { ukernel_4x_simd4::<3>(a, lda, b.add(col), 24, k, tile.add(col), 24, accumulate) };
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    for col in (0..nr).step_by(8) {
        unsafe { ukernel_4x_simd4::<2>(a, lda, b.add(col), nr, k, tile.add(col), nr, accumulate) };
    }
}

#[cfg(any(target_arch = "aarch64", all(target_arch = "wasm32", target_feature = "simd128")))]
#[allow(clippy::too_many_arguments)]
unsafe fn gemm_packed_tile_simd(
    a: *const f32,
    lda: usize,
    b: &PackedB,
    c: *mut f32,
    ldc: usize,
    m: usize,
    epi: Epilogue<'_>,
) {
    let mut m0 = 0usize;
    while m0 < m {
        let m_blk = (m - m0).min(MC);
        unsafe {
            gemm_packed_multi_k_simd(&[(a.add(m0 * lda), 0, b.k)], lda, b, c.add(m0 * ldc), ldc, m_blk, epi.offset_rows(m0));
        }
        m0 += m_blk;
    }
}

#[cfg(any(target_arch = "aarch64", all(target_arch = "wasm32", target_feature = "simd128")))]
#[allow(clippy::too_many_arguments)]
unsafe fn gemm_packed_multi_k_simd(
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
    for pb in 0..b.n.div_ceil(nr) {
        let n0 = pb * nr;
        let n_len = (b.n - n0).min(nr);
        let mut r = 0usize;
        while r < m {
            let rm = (m - r).min(4);
            let mut first = true;
            for &(a_base, k_off, k_len) in slices {
                if k_len > 0 {
                    unsafe { ukernel_simd((rm, nr), a_base.add(r * lda), lda, b.panel_ptr(pb, k_off), k_len, tile_ptr, !first) };
                    first = false;
                }
            }
            if first {
                unsafe { std::ptr::write_bytes(tile_ptr, 0, 96) };
            }
            unsafe { store_epilogue_simd4(tile_ptr, nr, rm, n0, n_len, c.add(r * ldc), ldc, epi.offset_rows(r)) };
            r += rm;
        }
    }
}

// ---------- Zero-Logit Page-Wide Blocked CTC GEMM + Online Softmax ----------

const MC_CTC_MAX: usize = 96;

/// Compute greedy CTC `(class, prob)` across ALL timesteps of a page in ONE page-wide GEMM:
/// processes up to `MC_CTC = 96` rows per parallel task with zero logit buffer allocation,
/// skipping `exp()` and memory stores on `>97%` of tiles while maintaining exact online softmax.
#[allow(clippy::too_many_arguments)]
pub(crate) fn ctc_argmax_cond_softmax(
    pool: &EnginePool,
    hidden: &[f32],
    w_ctc: &PackedB,
    bias: &[f32],
    total_t: usize,
    is_line_start: &[bool],
    out_classes: &mut [u32],
    out_probs: &mut [f32],
    scratch: &mut [ThreadScratch],
    cancel: &crate::CancelToken,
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
    #[cfg(target_arch = "x86_64")]
    let use_avx2 = has_avx2_fma();
    let mc_ctc = if total_t >= nt * MC_CTC_MAX {
        MC_CTC_MAX
    } else {
        (total_t.div_ceil(nt).div_ceil(6) * 6).clamp(6, MC_CTC_MAX)
    };

    let cls_addr = out_classes.as_mut_ptr() as usize;
    let prob_addr = out_probs.as_mut_ptr() as usize;
    pool.par_for_with(scratch, total_t.div_ceil(mc_ctc), |sc, ti| {
        if cancel.is_cancelled() {
            return;
        }
        let m0 = ti * mc_ctc;
        let rm = (total_t - m0).min(mc_ctc);
        let a_ptr = hidden[m0 * w_ctc.k..].as_ptr();
        let cls_out = unsafe { std::slice::from_raw_parts_mut((cls_addr as *mut u32).add(m0), rm) };
        let prob_out = unsafe { std::slice::from_raw_parts_mut((prob_addr as *mut f32).add(m0), rm) };

        #[cfg(target_arch = "x86_64")]
        if use_avx2 {
            unsafe { ctc_tile_avx2(a_ptr, w_ctc, bias, rm, &is_line_start[m0..m0 + rm], cls_out, prob_out) };
            return;
        }
        sc.buf_a.ensure_len(c_dict);
        unsafe { ctc_tile_scalar(a_ptr, w_ctc, bias, rm, sc.buf_a.as_mut_ptr(), &is_line_start[m0..m0 + rm], cls_out, prob_out) };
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
    let (c_dict, k) = (w_ctc.n, w_ctc.k);
    for r in 0..rm {
        unsafe {
            gemm_packed_tile_scalar(a_ptr.add(r * k), k, w_ctc, row_buf, c_dict, 1, Epilogue::bias_act(Some(bias), Activation::None));
        }
        let row = unsafe { std::slice::from_raw_parts(row_buf, c_dict) };
        let (mut best_c, mut best_v) = (0usize, f32::NEG_INFINITY);
        for (i, &v) in row.iter().enumerate() {
            if v > best_v {
                (best_v, best_c) = (v, i);
            }
        }
        cls_out[r] = best_c as u32;
        prob_out[r] = if best_c != 0 && (r == 0 || is_line_start[r] || best_c as u32 != cls_out[r - 1]) {
            1.0 / sum_exp_shifted_scalar(row, best_v)
        } else {
            0.0
        };
    }
}

#[cfg(target_arch = "x86_64")]
#[cold]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn ctc_update_rows_16_avx2(
    tile_ptr: *const f32,
    r_len: usize,
    n0: usize,
    n_len: usize,
    max_vals: &mut [f32],
    thresh_vals: &mut [f32],
    argmax: &mut [u32],
    sum_exp: &mut [f32],
) {
    use std::arch::x86_64::*;
    for dr in 0..r_len {
        let src = unsafe { tile_ptr.add(dr * 16) };
        let (v0, v1) = unsafe { (_mm256_load_ps(src), _mm256_load_ps(src.add(8))) };
        let gt = _mm256_movemask_ps(_mm256_cmp_ps(_mm256_max_ps(v0, v1), _mm256_set1_ps(thresh_vals[dr]), _CMP_GT_OQ));
        if gt == 0 {
            continue;
        }
        let old_max = max_vals[dr];
        let (mut new_max, mut new_arg) = (old_max, argmax[dr]);
        for l in 0..n_len {
            let val = unsafe { *src.add(l) };
            if val > new_max {
                (new_max, new_arg) = (val, (n0 + l) as u32);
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
        let e0 = unsafe { exp_avx2::<true>(_mm256_sub_ps(v0, vm)) };
        let e1 = unsafe { exp_avx2::<true>(_mm256_sub_ps(v1, vm)) };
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
    let (c_dict, k) = (w_ctc.n, w_ctc.k);
    let lda_bytes = k * 4;
    let mut tile = std::mem::MaybeUninit::<AccTile>::uninit();
    let tile_ptr = tile.as_mut_ptr() as *mut f32;
    let mut max_vals = [f32::NEG_INFINITY; MC_CTC_MAX];
    let mut thresh_vals = [f32::NEG_INFINITY; MC_CTC_MAX];
    let mut argmax = [0u32; MC_CTC_MAX];
    let mut sum_exp = [0.0f32; MC_CTC_MAX];

    for pb in 0..c_dict.div_ceil(16) {
        let n0 = pb * 16;
        let n_len = (c_dict - n0).min(16);
        let bp = w_ctc.panel_ptr(pb, 0);
        let mut padded_bias = [f32::NEG_INFINITY; 16];
        let bias_p = if n_len == 16 {
            unsafe { bias.as_ptr().add(n0) }
        } else {
            padded_bias[..n_len].copy_from_slice(&bias[n0..n0 + n_len]);
            padded_bias.as_ptr()
        };

        let mut r = 0usize;
        while r + 6 <= rm {
            let args = CtcMicroArgs { bias: bias_p, thresh: unsafe { thresh_vals.as_ptr().add(r) }, tile_out: tile_ptr };
            if unsafe { ukernel_6x16_ctc_asm(a_ptr.add(r * k), lda_bytes, bp, k, &args) } {
                unsafe {
                    ctc_update_rows_16_avx2(
                        tile_ptr, 6, n0, n_len,
                        &mut max_vals[r..r + 6], &mut thresh_vals[r..r + 6],
                        &mut argmax[r..r + 6], &mut sum_exp[r..r + 6],
                    );
                }
            }
            r += 6;
        }
        if r < rm {
            let r_len = rm - r;
            let (b0, b1) = unsafe { (_mm256_loadu_ps(bias_p), _mm256_loadu_ps(bias_p.add(8))) };
            unsafe { ukernel_mx_dispatch_avx2::<true>(r_len, a_ptr.add(r * k), k, bp, k, tile_ptr, false) };
            let mut any_hit = false;
            for dr in 0..r_len {
                let src = unsafe { tile_ptr.add(dr * 16) };
                let v0 = _mm256_add_ps(unsafe { _mm256_load_ps(src) }, b0);
                let v1 = _mm256_add_ps(unsafe { _mm256_load_ps(src.add(8)) }, b1);
                unsafe {
                    _mm256_store_ps(src, v0);
                    _mm256_store_ps(src.add(8), v1);
                }
                if _mm256_movemask_ps(_mm256_cmp_ps(_mm256_max_ps(v0, v1), _mm256_set1_ps(thresh_vals[r + dr]), _CMP_GT_OQ)) != 0 {
                    any_hit = true;
                }
            }
            if any_hit {
                unsafe {
                    ctc_update_rows_16_avx2(
                        tile_ptr, r_len, n0, n_len,
                        &mut max_vals[r..r + r_len], &mut thresh_vals[r..r + r_len],
                        &mut argmax[r..r + r_len], &mut sum_exp[r..r + r_len],
                    );
                }
            }
        }
    }

    for r in 0..rm {
        let c = argmax[r];
        cls_out[r] = c;
        prob_out[r] = if c != 0 && (r == 0 || is_line_start[r] || c != argmax[r - 1]) {
            1.0 / sum_exp[r]
        } else {
            0.0
        };
    }
}
