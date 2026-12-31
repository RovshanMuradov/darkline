//! High-accuracy portable scalar + AVX2/FMA vectorized activation and exponential math.
//!
//! Every SIMD routine has a portable scalar oracle and is verified against `f64` reference
//! implementations in `checkasm.rs`.

use std::f32::consts::FRAC_1_SQRT_2;

// [5/5] rational minimax coefficients for erf(z) = z * P(z^2) / Q(z^2) on z in [0, 4.0].
// All coefficients are strictly positive -> zero catastrophic cancellation, max abs err ~3.3e-7.
const ERF_P: [f32; 6] = [
    1.978_739_2e-6,
    0.000_287_821_63,
    0.003_989_433,
    0.053_423_8,
    0.195_903_8,
    std::f32::consts::FRAC_2_SQRT_PI,
];
const ERF_Q: [f32; 6] = [
    3.751_001_3e-5,
    0.001_213_104,
    0.015_415_826,
    0.116_335_52,
    0.506_946_44,
    1.0,
];

// Cody-Waite exp constants + degree-5 minimax polynomial on [-ln(2)/2, ln(2)/2].
#[cfg(target_arch = "x86_64")]
const LOG2E: f32 = std::f32::consts::LOG2_E;
#[cfg(target_arch = "x86_64")]
const LN2_HI: f32 = 0.693_145_75; // exact top 16 significand bits of ln(2)
#[cfg(target_arch = "x86_64")]
const LN2_LO: f32 = 1.428_606_8e-6;
#[cfg(target_arch = "x86_64")]
const EXP_C: [f32; 6] = [0.00837147, 0.04189822, 0.16666491, 0.49999145, 1.0, 1.0];

/// Scalar `erf(x)` accurate to ~3.3e-7 across all `f32`, saturating to exact `±1.0` for `|x| >= 3.92`.
#[inline]
pub(crate) fn erf_scalar(x: f32) -> f32 {
    let abs_x = x.abs();
    if abs_x >= 3.92 {
        return 1.0f32.copysign(x);
    }
    let t = abs_x * abs_x;
    let num = ERF_P.iter().copied().reduce(|a, c| a * t + c).unwrap();
    let den = ERF_Q.iter().copied().reduce(|a, c| a * t + c).unwrap();
    (abs_x * num / den).min(1.0).copysign(x)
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

    let mut num = _mm256_set1_ps(ERF_P[0]);
    let mut den = _mm256_set1_ps(ERF_Q[0]);
    for i in 1..6 {
        num = _mm256_fmadd_ps(num, t, _mm256_set1_ps(ERF_P[i]));
        den = _mm256_fmadd_ps(den, t, _mm256_set1_ps(ERF_Q[i]));
    }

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
    let e = unsafe { avx2_erf_ps(_mm256_mul_ps(x, _mm256_set1_ps(FRAC_1_SQRT_2))) };
    _mm256_mul_ps(_mm256_mul_ps(_mm256_set1_ps(0.5), x), _mm256_add_ps(e, _mm256_set1_ps(1.0)))
}

/// Single-cache-line (64 B) constant table for direct-in-`x` `[5/5]` rational minimax GELU:
/// `erf(|x| / sqrt(2)) = |x| * P_x(x^2) / Q_x(x^2)` where `1/sqrt(2)` is algebraically folded
/// into `P_x` and `1/2` into `Q_x`, eliminating 4 `vmulps` + 1 `vbroadcastss` per 32 floats
/// while maintaining `< 9.4e-7` max GELU error across all `f32`.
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
macro_rules! asm_gelu_horner_step {
    ($poff:literal, $qoff:literal) => {
        concat!(
            "vbroadcastss ymm12, dword ptr [{c} + ", $poff, "]\n\
             vbroadcastss ymm13, dword ptr [{c} + ", $qoff, "]\n\
             vfmadd213ps ymm4,  ymm0, ymm12\n\
             vfmadd213ps ymm5,  ymm1, ymm12\n\
             vfmadd213ps ymm6,  ymm2, ymm12\n\
             vfmadd213ps ymm7,  ymm3, ymm12\n\
             vfmadd213ps ymm8,  ymm0, ymm13\n\
             vfmadd213ps ymm9,  ymm1, ymm13\n\
             vfmadd213ps ymm10, ymm2, ymm13\n\
             vfmadd213ps ymm11, ymm3, ymm13\n"
        )
    };
}

// ymm0..3 hold |x|, ymm14/15 the saturation limit and absolute mask. The fused
// GEMM reuses a3 for the clamped magnitudes; buf holds x. Results land in ymm4..7.
#[cfg(target_arch = "x86_64")]
macro_rules! asm_gelu_4x8 {
    () => {
        concat!(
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
             vbroadcastss ymm8,  dword ptr [{c} + 40]\n\
             vmovaps ymm5, ymm4\n\
             vmovaps ymm6, ymm4\n\
             vmovaps ymm7, ymm4\n\
             vmovaps ymm9, ymm8\n\
             vmovaps ymm10, ymm8\n\
             vmovaps ymm11, ymm8\n",
            asm_gelu_horner_step!("20", "44"),
            asm_gelu_horner_step!("24", "48"),
            asm_gelu_horner_step!("28", "52"),
            asm_gelu_horner_step!("32", "56"),
            asm_gelu_horner_step!("36", "60"),
            // ymm13 now holds q0 = 1.0, reused below for clamping erf to <= 1.0.
            "vbroadcastss ymm12, dword ptr [{c} + 12]\n\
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
        )
    };
}

#[cfg(target_arch = "x86_64")]
pub(super) use asm_gelu_4x8;
#[cfg(target_arch = "x86_64")]
pub(super) use asm_gelu_horner_step;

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

    let mut p = _mm256_set1_ps(EXP_C[0]);
    for &c in &EXP_C[1..] {
        p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(c));
    }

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
    let one = _mm256_set1_ps(1.0);
    _mm256_div_ps(one, _mm256_add_ps(one, unsafe { avx2_exp_ps(_mm256_xor_ps(x, _mm256_set1_ps(-0.0))) }))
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

pub(crate) fn sum_exp_shifted_scalar(x: &[f32], max_val: f32) -> f32 {
    x.iter().map(|&v| (v - max_val).exp()).sum()
}

/// In-place softmax over a contiguous slice (AVX2+FMA fast path + scalar fallback).
pub(crate) fn softmax_inplace(x: &mut [f32]) {
    if x.is_empty() {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
        unsafe { softmax_inplace_avx2(x) };
        return;
    }
    softmax_inplace_scalar(x);
}

pub(crate) fn softmax_inplace_scalar(x: &mut [f32]) {
    let m = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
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
    let m = x[i..].iter().copied().fold(unsafe { hmax256_ps(vmax) }, f32::max);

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
    for v in &mut x[i..] {
        let e = (*v - m).exp();
        *v = e;
        sum += e;
    }

    let inv = 1.0 / sum;
    let vinv = _mm256_set1_ps(inv);
    i = 0;
    while i + 8 <= n {
        let v = _mm256_mul_ps(unsafe { _mm256_loadu_ps(ptr.add(i)) }, vinv);
        unsafe { _mm256_storeu_ps(ptr.add(i), v) };
        i += 8;
    }
    for v in &mut x[i..] {
        *v *= inv;
    }
}

#[cfg(target_arch = "x86_64")]
macro_rules! define_hreduce256 {
    ($name:ident, $op_ps:ident, $op_ss:ident) => {
        #[inline]
        #[target_feature(enable = "avx2")]
        pub(crate) unsafe fn $name(v: std::arch::x86_64::__m256) -> f32 {
            use std::arch::x86_64::*;
            let r4 = $op_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
            let r2 = $op_ps(r4, _mm_movehdup_ps(r4));
            _mm_cvtss_f32($op_ss(r2, _mm_movehl_ps(r2, r2)))
        }
    };
}

#[cfg(target_arch = "x86_64")]
define_hreduce256!(hsum256_ps, _mm_add_ps, _mm_add_ss);
#[cfg(target_arch = "x86_64")]
define_hreduce256!(hmax256_ps, _mm_max_ps, _mm_max_ss);
