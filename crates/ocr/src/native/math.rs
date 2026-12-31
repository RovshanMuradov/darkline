//! High-accuracy portable scalar + AVX2/FMA vectorized activation and exponential math.
//!
//! Every SIMD routine has a portable scalar oracle and is verified against `f64` reference
//! implementations in `checkasm.rs`.

use std::f32::consts::FRAC_1_SQRT_2;

// [5/5] rational minimax coefficients for erf(z) = z * P(z^2) / Q(z^2) on z in [0, 4.0].
// All coefficients are strictly positive -> zero catastrophic cancellation, max abs err ~3.3e-7.
const ERF_P0: f32 = std::f32::consts::FRAC_2_SQRT_PI;
const ERF_P1: f32 = 0.195_903_8;
const ERF_P2: f32 = 0.053_423_8;
const ERF_P3: f32 = 0.003_989_433;
const ERF_P4: f32 = 0.000_287_821_63;
const ERF_P5: f32 = 1.978_739_2e-6;

const ERF_Q0: f32 = 1.0;
const ERF_Q1: f32 = 0.506_946_44;
const ERF_Q2: f32 = 0.116_335_52;
const ERF_Q3: f32 = 0.015_415_826;
const ERF_Q4: f32 = 0.001_213_104;
const ERF_Q5: f32 = 3.751_001_3e-5;

// Cody-Waite exp constants + degree-5 minimax polynomial on [-ln(2)/2, ln(2)/2].
#[cfg(target_arch = "x86_64")]
const LOG2E: f32 = std::f32::consts::LOG2_E;
#[cfg(target_arch = "x86_64")]
const LN2_HI: f32 = 0.693_145_75; // exact top 16 significand bits of ln(2)
#[cfg(target_arch = "x86_64")]
const LN2_LO: f32 = 1.428_606_8e-6;
#[cfg(target_arch = "x86_64")]
const EXP_C2: f32 = 0.49999145;
#[cfg(target_arch = "x86_64")]
const EXP_C3: f32 = 0.16666491;
#[cfg(target_arch = "x86_64")]
const EXP_C4: f32 = 0.04189822;
#[cfg(target_arch = "x86_64")]
const EXP_C5: f32 = 0.00837147;

/// Scalar `erf(x)` accurate to ~3.3e-7 across all `f32`, saturating to exact `±1.0` for `|x| >= 3.92`.
#[inline]
pub(crate) fn erf_scalar(x: f32) -> f32 {
    let abs_x = x.abs();
    if abs_x >= 3.92 {
        return 1.0f32.copysign(x);
    }
    let t = abs_x * abs_x;
    let num = ((((ERF_P5 * t + ERF_P4) * t + ERF_P3) * t + ERF_P2) * t + ERF_P1) * t + ERF_P0;
    let den = ((((ERF_Q5 * t + ERF_Q4) * t + ERF_Q3) * t + ERF_Q2) * t + ERF_Q1) * t + ERF_Q0;
    let y = (abs_x * num / den).min(1.0);
    y.copysign(x)
}

#[inline]
pub(crate) fn gelu_scalar(x: f32) -> f32 {
    0.5 * x * (1.0 + erf_scalar(x * FRAC_1_SQRT_2))
}

#[inline]
pub(crate) fn sigmoid_scalar(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
pub(crate) fn silu_scalar(x: f32) -> f32 {
    x * sigmoid_scalar(x)
}

#[inline]
pub(crate) fn hardsigmoid_scalar(x: f32, alpha: f32, beta: f32) -> f32 {
    (x * alpha + beta).clamp(0.0, 1.0)
}

#[inline]
pub(crate) fn hardswish_scalar(x: f32, alpha: f32, beta: f32) -> f32 {
    x * hardsigmoid_scalar(x, alpha, beta)
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn avx2_erf_ps(x: std::arch::x86_64::__m256) -> std::arch::x86_64::__m256 {
    use std::arch::x86_64::*;
    let sign_mask = _mm256_set1_ps(-0.0);
    let sign = _mm256_and_ps(x, sign_mask);
    let abs_x = _mm256_andnot_ps(sign_mask, x);
    let sat_lim = _mm256_set1_ps(3.92);
    let sat_mask = _mm256_cmp_ps(abs_x, sat_lim, _CMP_GE_OQ);
    let ax = _mm256_min_ps(abs_x, sat_lim);
    let t = _mm256_mul_ps(ax, ax);

    let mut num = _mm256_set1_ps(ERF_P5);
    num = _mm256_fmadd_ps(num, t, _mm256_set1_ps(ERF_P4));
    num = _mm256_fmadd_ps(num, t, _mm256_set1_ps(ERF_P3));
    num = _mm256_fmadd_ps(num, t, _mm256_set1_ps(ERF_P2));
    num = _mm256_fmadd_ps(num, t, _mm256_set1_ps(ERF_P1));
    num = _mm256_fmadd_ps(num, t, _mm256_set1_ps(ERF_P0));

    let mut den = _mm256_set1_ps(ERF_Q5);
    den = _mm256_fmadd_ps(den, t, _mm256_set1_ps(ERF_Q4));
    den = _mm256_fmadd_ps(den, t, _mm256_set1_ps(ERF_Q3));
    den = _mm256_fmadd_ps(den, t, _mm256_set1_ps(ERF_Q2));
    den = _mm256_fmadd_ps(den, t, _mm256_set1_ps(ERF_Q1));
    den = _mm256_fmadd_ps(den, t, _mm256_set1_ps(ERF_Q0));

    let one = _mm256_set1_ps(1.0);
    // den >= 1.0 everywhere (all Q coeffs >= 0, Q0 = 1.0), so rcp + 1 NR step gives ~23-bit
    // precision (~2e-7) at 4x the throughput of vdivps on Zen 3.
    let r = _mm256_rcp_ps(den);
    let inv_den = _mm256_mul_ps(r, _mm256_fnmadd_ps(den, r, _mm256_set1_ps(2.0)));
    let ratio = _mm256_mul_ps(_mm256_mul_ps(ax, num), inv_den);
    let clamped = _mm256_blendv_ps(_mm256_min_ps(ratio, one), one, sat_mask);
    _mm256_or_ps(clamped, sign)
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn avx2_gelu_ps(x: std::arch::x86_64::__m256) -> std::arch::x86_64::__m256 {
    use std::arch::x86_64::*;
    let z = _mm256_mul_ps(x, _mm256_set1_ps(FRAC_1_SQRT_2));
    let e = unsafe { avx2_erf_ps(z) };
    let one_plus = _mm256_add_ps(e, _mm256_set1_ps(1.0));
    _mm256_mul_ps(_mm256_mul_ps(_mm256_set1_ps(0.5), x), one_plus)
}

/// Single-cache-line (64 B) constant table for direct-in-`x` `[5/5]` rational minimax GELU:
/// `erf(|x| / sqrt(2)) = |x| * P_x(x^2) / Q_x(x^2)` where `1/sqrt(2)` is algebraically folded
/// into `P_x` and `1/2` into `Q_x`, eliminating 4 `vmulps` + 1 `vbroadcastss` per 32 floats
/// while maintaining `< 9.4e-7` max GELU error across all `f32`!
#[cfg(target_arch = "x86_64")]
#[repr(C, align(64))]
pub(crate) struct GeluConsts {
    pub half: f32,     // +0
    pub abs_mask: u32, // +4
    pub sat_x: f32,    // +8
    pub two: f32,      // +12
    pub p5: f32,       // +16
    pub p4: f32,       // +20
    pub p3: f32,       // +24
    pub p2: f32,       // +28
    pub p1: f32,       // +32
    pub p0: f32,       // +36
    pub q5: f32,       // +40
    pub q4: f32,       // +44
    pub q3: f32,       // +48
    pub q2: f32,       // +52
    pub q1: f32,       // +56
    pub q0: f32,       // +60
}

#[cfg(target_arch = "x86_64")]
pub(crate) static GELU_CONSTS: GeluConsts = GeluConsts {
    half: 0.5,
    abs_mask: 0x7fff_ffff,
    sat_x: 6.010_407_4, // 4.25 * sqrt(2)
    two: 2.0,
    p5: 4.372_437_3e-8,
    p4: 1.272_003_9e-5,
    p3: 0.000_352_619_4,
    p2: 0.009_444_083,
    p1: 0.069_262_45,
    p0: 0.797_884_6,
    q5: 1.172_187_9e-6,
    q4: 7.581_9e-5,
    q3: 0.001_926_978_2,
    q2: 0.029_083_88,
    q1: 0.253_473_22,
    q0: 1.0,
};

#[cfg(target_arch = "x86_64")]
#[repr(C, align(32))]
struct Aligned32F32([f32; 32]);

// ymm0..3 hold |x|, ymm14/15 the saturation limit and absolute mask. The fused
// GEMM reuses a3 for the clamped magnitudes; buf holds x. Results land in ymm4..7.
#[cfg(target_arch = "x86_64")]
macro_rules! asm_gelu_4x8 {
    () => {
        "vminps ymm0, ymm0, ymm14\n\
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
             vfmadd213ps ymm7, ymm3, ymm11\n"
    };
}

#[cfg(target_arch = "x86_64")]
pub(super) use asm_gelu_4x8;

/// True 8-chain zero-spill inline-ASM 4-vector GELU (`32` aligned floats in-place):
/// folds `1/sqrt(2)` directly into `P_x(x^2)/Q_x(x^2)`, pins `abs_mask` in `ymm15`, and keeps
/// `t0..3` (`ymm0..3`), `n0..3` (`ymm4..7`), and `d0..3` (`ymm8..11`) live across all 5 Horner
/// steps (100% Zen 3 dual-FMA-pipe saturation, zero spills).
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn avx2_gelu_32_inplace_asm(buf: *mut f32) {
    let mut ax = std::mem::MaybeUninit::<Aligned32F32>::uninit();
    let ax_ptr = ax.as_mut_ptr() as *mut f32;
    let c_ptr = &GELU_CONSTS as *const GeluConsts;
    unsafe {
        core::arch::asm!(
            "vbroadcastss ymm15, dword ptr [{c} + 4]",
            "vbroadcastss ymm14, dword ptr [{c} + 8]",
            "vandps ymm0, ymm15, ymmword ptr [{buf} + 0]",
            "vandps ymm1, ymm15, ymmword ptr [{buf} + 32]",
            "vandps ymm2, ymm15, ymmword ptr [{buf} + 64]",
            "vandps ymm3, ymm15, ymmword ptr [{buf} + 96]",
            asm_gelu_4x8!(),
            "vmovaps [{buf} + 0],  ymm4",
            "vmovaps [{buf} + 32], ymm5",
            "vmovaps [{buf} + 64], ymm6",
            "vmovaps [{buf} + 96], ymm7",

            buf = in(reg) buf,
            a3 = in(reg) ax_ptr,
            c = in(reg) c_ptr,
            out("ymm0") _, out("ymm1") _, out("ymm2") _, out("ymm3") _,
            out("ymm4") _, out("ymm5") _, out("ymm6") _, out("ymm7") _,
            out("ymm8") _, out("ymm9") _, out("ymm10") _, out("ymm11") _,
            out("ymm12") _, out("ymm13") _, out("ymm14") _, out("ymm15") _,
            options(nostack),
        );
    }
}

/// Fused bias-add + 8-chain inline-ASM GELU + direct unaligned store for 2 rows × 16 cols
/// (used for `m < 6` tails; full `6x16` tiles use the single-call `ukernel_6x16_bias_gelu_store_asm`).
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn avx2_bias_gelu_2x16_store_asm(
    acc: *mut f32,
    bias: *const f32,
    dst0: *mut f32,
    dst1: *mut f32,
) {
    let mut ax = std::mem::MaybeUninit::<Aligned32F32>::uninit();
    let ax_ptr = ax.as_mut_ptr() as *mut f32;
    let c_ptr = &GELU_CONSTS as *const GeluConsts;
    unsafe {
        core::arch::asm!(
            "vmovups ymm12, [{bias} + 0]",
            "vmovups ymm13, [{bias} + 32]",
            "vaddps ymm0, ymm12, ymmword ptr [{buf} + 0]",
            "vaddps ymm1, ymm13, ymmword ptr [{buf} + 32]",
            "vaddps ymm2, ymm12, ymmword ptr [{buf} + 64]",
            "vaddps ymm3, ymm13, ymmword ptr [{buf} + 96]",
            "vmovaps [{buf} + 0],  ymm0",
            "vmovaps [{buf} + 32], ymm1",
            "vmovaps [{buf} + 64], ymm2",
            "vmovaps [{buf} + 96], ymm3",

            "vbroadcastss ymm15, dword ptr [{c} + 4]",
            "vbroadcastss ymm14, dword ptr [{c} + 8]",
            "vandps ymm0, ymm0, ymm15",
            "vandps ymm1, ymm1, ymm15",
            "vandps ymm2, ymm2, ymm15",
            "vandps ymm3, ymm3, ymm15",
            asm_gelu_4x8!(),
            "vmovups [{d0} + 0],  ymm4",
            "vmovups [{d0} + 32], ymm5",
            "vmovups [{d1} + 0],  ymm6",
            "vmovups [{d1} + 32], ymm7",

            buf = in(reg) acc,
            bias = in(reg) bias,
            d0 = in(reg) dst0,
            d1 = in(reg) dst1,
            a3 = in(reg) ax_ptr,
            c = in(reg) c_ptr,
            out("ymm0") _, out("ymm1") _, out("ymm2") _, out("ymm3") _,
            out("ymm4") _, out("ymm5") _, out("ymm6") _, out("ymm7") _,
            out("ymm8") _, out("ymm9") _, out("ymm10") _, out("ymm11") _,
            out("ymm12") _, out("ymm13") _, out("ymm14") _, out("ymm15") _,
            options(nostack),
        );
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn avx2_exp_ps(x: std::arch::x86_64::__m256) -> std::arch::x86_64::__m256 {
    unsafe { exp_avx2::<false>(x) }
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn exp_avx2<const NONPOSITIVE: bool>(x: std::arch::x86_64::__m256) -> std::arch::x86_64::__m256 {
    use std::arch::x86_64::*;
    let lo = _mm256_set1_ps(-87.33654);
    let hi = _mm256_set1_ps(88.72284);
    let zero_mask = _mm256_cmp_ps(x, lo, _CMP_GE_OQ);
    let mut xc = _mm256_max_ps(x, lo);
    if !NONPOSITIVE {
        xc = _mm256_min_ps(xc, hi);
    }

    let kf = _mm256_round_ps(_mm256_mul_ps(xc, _mm256_set1_ps(LOG2E)), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    let r = _mm256_fnmadd_ps(kf, _mm256_set1_ps(LN2_HI), xc);
    let r = _mm256_fnmadd_ps(kf, _mm256_set1_ps(LN2_LO), r);

    let mut p = _mm256_set1_ps(EXP_C5);
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(EXP_C4));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(EXP_C3));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(EXP_C2));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0));

    // At k = 128, 2^k alone is infinite even when p < 1. Scale by
    // 2^127 and double p exactly so the final multiply decides overflow.
    let mut ki = _mm256_cvtps_epi32(kf);
    if !NONPOSITIVE {
        let top = _mm256_cmp_ps(kf, _mm256_set1_ps(128.0), _CMP_EQ_OQ);
        ki = _mm256_add_epi32(ki, _mm256_castps_si256(top));
        p = _mm256_add_ps(p, _mm256_and_ps(p, top));
    }
    let pow2k = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(ki, _mm256_set1_epi32(127)), 23));
    _mm256_and_ps(_mm256_mul_ps(p, pow2k), zero_mask)
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn avx2_sigmoid_ps(x: std::arch::x86_64::__m256) -> std::arch::x86_64::__m256 {
    use std::arch::x86_64::*;
    let neg_x = _mm256_xor_ps(x, _mm256_set1_ps(-0.0));
    let e = unsafe { avx2_exp_ps(neg_x) };
    let one = _mm256_set1_ps(1.0);
    _mm256_div_ps(one, _mm256_add_ps(one, e))
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn avx2_silu_ps(x: std::arch::x86_64::__m256) -> std::arch::x86_64::__m256 {
    use std::arch::x86_64::*;
    _mm256_mul_ps(x, unsafe { avx2_sigmoid_ps(x) })
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn avx2_hardsigmoid_ps(x: std::arch::x86_64::__m256, alpha: f32, beta: f32) -> std::arch::x86_64::__m256 {
    use std::arch::x86_64::*;
    let y = _mm256_fmadd_ps(x, _mm256_set1_ps(alpha), _mm256_set1_ps(beta));
    _mm256_min_ps(_mm256_max_ps(y, _mm256_setzero_ps()), _mm256_set1_ps(1.0))
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn avx2_hardswish_ps(x: std::arch::x86_64::__m256, alpha: f32, beta: f32) -> std::arch::x86_64::__m256 {
    use std::arch::x86_64::*;
    _mm256_mul_ps(x, unsafe { avx2_hardsigmoid_ps(x, alpha, beta) })
}

/// Compute `sum_i exp(x[i] - max_val)` with AVX2+FMA fast path and scalar oracle fallback.
#[inline]
pub(crate) fn sum_exp_shifted(x: &[f32], max_val: f32) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            return unsafe { sum_exp_shifted_avx2(x, max_val) };
        }
    }
    sum_exp_shifted_scalar(x, max_val)
}

pub(crate) fn sum_exp_shifted_scalar(x: &[f32], max_val: f32) -> f32 {
    let mut sum = 0.0f32;
    for &v in x {
        sum += (v - max_val).exp();
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn sum_exp_shifted_avx2(x: &[f32], max_val: f32) -> f32 {
    use std::arch::x86_64::*;
    let vmax = _mm256_set1_ps(max_val);
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut i = 0usize;
    let n = x.len();
    let ptr = x.as_ptr();
    while i + 16 <= n {
        let v0 = _mm256_sub_ps(unsafe { _mm256_loadu_ps(ptr.add(i)) }, vmax);
        let v1 = _mm256_sub_ps(unsafe { _mm256_loadu_ps(ptr.add(i + 8)) }, vmax);
        acc0 = _mm256_add_ps(acc0, unsafe { exp_avx2::<true>(v0) });
        acc1 = _mm256_add_ps(acc1, unsafe { exp_avx2::<true>(v1) });
        i += 16;
    }
    if i + 8 <= n {
        let v0 = _mm256_sub_ps(unsafe { _mm256_loadu_ps(ptr.add(i)) }, vmax);
        acc0 = _mm256_add_ps(acc0, unsafe { exp_avx2::<true>(v0) });
        i += 8;
    }
    let acc = _mm256_add_ps(acc0, acc1);
    let mut sum = unsafe { hsum256_ps(acc) };
    for &v in &x[i..] {
        sum += (v - max_val).exp();
    }
    sum
}

/// In-place softmax over a contiguous slice (AVX2+FMA fast path + scalar fallback).
pub(crate) fn softmax_inplace(x: &mut [f32]) {
    if x.is_empty() {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            unsafe { softmax_inplace_avx2(x) };
            return;
        }
    }
    softmax_inplace_scalar(x);
}

pub(crate) fn softmax_inplace_scalar(x: &mut [f32]) {
    let mut m = f32::NEG_INFINITY;
    for &v in x.iter() {
        if v > m {
            m = v;
        }
    }
    let mut sum = 0.0f32;
    for v in x.iter_mut() {
        let e = (*v - m).exp();
        *v = e;
        sum += e;
    }
    let inv = 1.0 / sum;
    for v in x.iter_mut() {
        *v *= inv;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn softmax_inplace_avx2(x: &mut [f32]) {
    use std::arch::x86_64::*;
    let n = x.len();
    let ptr = x.as_mut_ptr();
    let mut vmax = _mm256_set1_ps(f32::NEG_INFINITY);
    let mut i = 0;
    while i + 8 <= n {
        vmax = _mm256_max_ps(vmax, unsafe { _mm256_loadu_ps(ptr.add(i)) });
        i += 8;
    }
    let mut m = unsafe { hmax256_ps(vmax) };
    while i < n {
        let v = unsafe { *ptr.add(i) };
        if v > m {
            m = v;
        }
        i += 1;
    }

    let vm = _mm256_set1_ps(m);
    let mut vsum = _mm256_setzero_ps();
    i = 0;
    while i + 8 <= n {
        let e = unsafe { exp_avx2::<true>(_mm256_sub_ps(_mm256_loadu_ps(ptr.add(i)), vm)) };
        unsafe { _mm256_storeu_ps(ptr.add(i), e) };
        vsum = _mm256_add_ps(vsum, e);
        i += 8;
    }
    let mut sum = unsafe { hsum256_ps(vsum) };
    while i < n {
        let e = (unsafe { *ptr.add(i) } - m).exp();
        unsafe { *ptr.add(i) = e };
        sum += e;
        i += 1;
    }

    let inv = 1.0 / sum;
    let vinv = _mm256_set1_ps(inv);
    i = 0;
    while i + 8 <= n {
        let v = _mm256_mul_ps(unsafe { _mm256_loadu_ps(ptr.add(i)) }, vinv);
        unsafe { _mm256_storeu_ps(ptr.add(i), v) };
        i += 8;
    }
    while i < n {
        unsafe { *ptr.add(i) *= inv };
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn hsum256_ps(v: std::arch::x86_64::__m256) -> f32 {
    use std::arch::x86_64::*;
    let hi = _mm256_extractf128_ps(v, 1);
    let lo = _mm256_castps256_ps128(v);
    let s4 = _mm_add_ps(lo, hi);
    let shuf = _mm_movehdup_ps(s4);
    let s2 = _mm_add_ps(s4, shuf);
    let shuf2 = _mm_movehl_ps(s2, s2);
    _mm_cvtss_f32(_mm_add_ss(s2, shuf2))
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn hmax256_ps(v: std::arch::x86_64::__m256) -> f32 {
    use std::arch::x86_64::*;
    let hi = _mm256_extractf128_ps(v, 1);
    let lo = _mm256_castps256_ps128(v);
    let m4 = _mm_max_ps(lo, hi);
    let shuf = _mm_movehdup_ps(m4);
    let m2 = _mm_max_ps(m4, shuf);
    let shuf2 = _mm_movehl_ps(m2, m2);
    _mm_cvtss_f32(_mm_max_ss(m2, shuf2))
}
