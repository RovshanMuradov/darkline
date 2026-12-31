//! Permanent `checkasm`-style verification suite for all native SIMD and inline ASM kernels.
//!
//! Every kernel is verified against its portable scalar oracle across adversarial dimensions,
//! edge tiles, unaligned pointers, and explicit pre/post output buffer canary guards proving
//! zero out-of-bounds writes.

use crate::image::{downsample2x2_row_scalar, rgba_to_gray_row_scalar, GrayImage, ImageRef, ResizePlan};
use crate::native::blocks::{DenseConv, StemV6};
use crate::native::conv::{
    avgpool_3x2_nhwc, avgpool_3x2_nhwc_scalar, compute_dw_gap_exact, compute_fused_lat_dw_gap_exact,
    conv_dense_nhwc_scalar, conv_dense_row, dw3x3_ffn_fused_par, dw3x3_ffn_fused_single,
    dw3x3_row_range, dw3x3_row_range_scalar, dw_conv_nhwc, dw_conv_nhwc_scalar, dw_then_pw_se_fused,
    ffn_fused_par, fused_lat_up2_pan_head, lateral_se_plus_up2_fused, layernorm_rows,
    layernorm_rows_scalar, maxpool2x2_same_upper_row, maxpool2x2_same_upper_row_scalar,
    svtr_mha_head_from_qkv, svtr_mha_head_scalar, DualConvTranspose, DwWeights,
};
use crate::native::gemm::{
    apply_act_scalar, ctc_argmax_cond_softmax, gemm_packed_multi_k, gemm_packed_multi_k_scalar,
    gemm_packed_tile, gemm_packed_tile_scalar, has_avx2_fma, Activation, Epilogue, PackedB,
    PanelWidth,
};
use crate::native::math::{
    erf_scalar, gelu_scalar, sigmoid_scalar, softmax_inplace, softmax_inplace_scalar,
    sum_exp_shifted, sum_exp_shifted_scalar,
};
use crate::native::pool::{AlignedBuf, EnginePool, ThreadScratch};
use crate::native::rec::{crop_line_nhwc, crop_line_nhwc_scalar};
use crate::paddle::{convex_hull, quad_mean_score, quad_mean_score_scalar, Strip};
use crate::types::{Point, Quad};

// ---------- Deterministic PRNG & Canary Buffer ----------

unsafe fn add_nearest_2x_row_scalar(f_row: *mut f32, fw: usize, c_row: *const f32, cw: usize, c: usize) {
    for fx in 0..fw {
        let cx = (fx / 2).min(cw - 1);
        let fp = unsafe { f_row.add(fx * c) };
        let cp = unsafe { c_row.add(cx * c) };
        for ch in 0..c {
            unsafe { *fp.add(ch) += *cp.add(ch) };
        }
    }
}

struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Rng(seed ^ 0x9e37_79b9_7f4a_7c15)
    }
    fn next_u32(&mut self) -> u32 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        (x >> 32) as u32
    }
    fn f32(&mut self, lo: f32, hi: f32) -> f32 {
        let u = (self.next_u32() as f64) / (u32::MAX as f64);
        (lo as f64 + u * (hi as f64 - lo as f64)) as f32
    }
    fn vec_f32(&mut self, n: usize, lo: f32, hi: f32) -> Vec<f32> {
        (0..n).map(|_| self.f32(lo, hi)).collect()
    }
}

const GUARD: usize = 64;
const CANARY_F32_BITS: u32 = 0x7FC0_DEAD; // distinct quiet NaN sentinel
const CANARY_U8: u8 = 0xA5;
const CANARY_U32: u32 = 0xDEAD_BEEF;

struct CanaryF32 {
    buf: Vec<f32>,
    offset: usize,
    len: usize,
}

impl CanaryF32 {
    /// Allocate guarded buffer with optional `unalign` float shift (0..7) to test unaligned stores.
    fn new(len: usize, unalign: usize) -> Self {
        let canary = f32::from_bits(CANARY_F32_BITS);
        let offset = GUARD + unalign;
        let mut buf = vec![canary; offset + len + GUARD];
        // Initialize payload to sentinel too so untouched stride gaps are caught!
        for v in &mut buf[offset..offset + len] {
            *v = canary;
        }
        CanaryF32 { buf, offset, len }
    }

    fn new_filled(data: &[f32], unalign: usize) -> Self {
        let mut c = Self::new(data.len(), unalign);
        c.payload_mut().copy_from_slice(data);
        c
    }

    fn payload(&self) -> &[f32] {
        &self.buf[self.offset..self.offset + self.len]
    }

    fn payload_mut(&mut self) -> &mut [f32] {
        &mut self.buf[self.offset..self.offset + self.len]
    }

    fn check_canaries(&self, ctx: &str) {
        for (i, &v) in self.buf[..self.offset].iter().enumerate() {
            assert_eq!(v.to_bits(), CANARY_F32_BITS, "{ctx}: pre-canary clobbered at {i}");
        }
        for (i, &v) in self.buf[self.offset + self.len..].iter().enumerate() {
            assert_eq!(v.to_bits(), CANARY_F32_BITS, "{ctx}: post-canary clobbered at {i}");
        }
    }
}

fn assert_close(actual: &[f32], expected: &[f32], atol: f32, rtol: f32, ctx: &str) {
    assert_eq!(actual.len(), expected.len(), "{ctx}: len mismatch");
    for (i, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
        let diff = (a - e).abs();
        let tol = atol + rtol * e.abs();
        assert!(
            diff <= tol && a.is_finite(),
            "{ctx}: mismatch at idx {i}: actual={a} expected={e} diff={diff} tol={tol}"
        );
    }
}

// ---------- 1. GEMM 6x16 & 4x24 Inline ASM + Epilogue + Stride Gaps + Canaries ----------

#[test]
fn checkasm_gemm_asm_6x16_and_4x24_adversarial() {
    let mut rng = Rng::new(101);
    let ms = [1usize, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13];
    let ns = [1usize, 3, 7, 15, 16, 17, 23, 24, 25, 31, 33, 48, 96, 120];
    let ks = [1usize, 2, 3, 4, 5, 7, 9, 13, 24, 37, 120, 384, 773];

    for panel in [PanelWidth::N16, PanelWidth::N24] {
        for &k in &ks {
            for &n in &ns {
                let w = rng.vec_f32(k * n, -0.5, 0.5);
                let packed = PackedB::from_matmul_kn(&w, k, n, panel);
                let bias = rng.vec_f32(n, -0.3, 0.3);
                let se = rng.vec_f32(n, 0.5, 1.5);

                for &m in &ms {
                    // Only run huge K=401 on a representative subset of M so test stays < 150ms.
                    if k >= 384 && !(m == 1 || m == 4 || m == 5 || m == 6 || m == 7 || m == 13) {
                        continue;
                    }
                    let lda = k + (m % 3); // test non-packed A stride
                    let ldc = n + (k % 5); // test output stride gap (must remain canary!)
                    let unalign_a = (m + n) % 4;
                    let unalign_c = (m + k) % 4;

                    let a_buf = CanaryF32::new_filled(&rng.vec_f32(m * lda, -1.0, 1.0), unalign_a);
                    let res_buf = CanaryF32::new_filled(&rng.vec_f32(m * ldc, -0.5, 0.5), (n + 1) % 4);

                    let act = match (m + n + k) % 6 {
                        0 => Activation::None,
                        1 => Activation::Relu,
                        2 => Activation::Gelu,
                        3 => Activation::Silu,
                        4 => Activation::Sigmoid,
                        _ => Activation::HardSwish { alpha: 1.0 / 6.0, beta: 0.5 },
                    };
                    let use_bias = (m + k) % 2 == 0;
                    let use_se = (n + k) % 3 == 0;
                    let use_res = (m + n) % 2 == 1;
                    let use_gap = (m + n + k) % 4 == 0;

                    let mut out_actual = CanaryF32::new(m * ldc, unalign_c);
                    let mut out_ref = CanaryF32::new(m * ldc, 0);
                    let mut gap_actual = CanaryF32::new_filled(&vec![0.0; n], 1);
                    let mut gap_ref = vec![0.0f32; n];

                    let epi_actual = Epilogue {
                        bias: use_bias.then_some(bias.as_slice()),
                        se_scale: use_se.then_some(se.as_slice()),
                        residual: use_res.then_some((res_buf.payload().as_ptr(), ldc)),
                        act,
                        gap_acc: use_gap.then_some(gap_actual.payload_mut().as_mut_ptr()),
                    };
                    let epi_ref = Epilogue {
                        bias: use_bias.then_some(bias.as_slice()),
                        se_scale: use_se.then_some(se.as_slice()),
                        residual: use_res.then_some((res_buf.payload().as_ptr(), ldc)),
                        act,
                        gap_acc: use_gap.then_some(gap_ref.as_mut_ptr()),
                    };

                    unsafe {
                        gemm_packed_tile(
                            a_buf.payload().as_ptr(),
                            lda,
                            &packed,
                            out_actual.payload_mut().as_mut_ptr(),
                            ldc,
                            m,
                            epi_actual,
                        );
                        gemm_packed_tile_scalar(
                            a_buf.payload().as_ptr(),
                            lda,
                            &packed,
                            out_ref.payload_mut().as_mut_ptr(),
                            ldc,
                            m,
                            epi_ref,
                        );
                    }

                    let ctx = format!("gemm panel={panel:?} m={m} n={n} k={k} act={act:?}");
                    out_actual.check_canaries(&ctx);
                    gap_actual.check_canaries(&format!("{ctx} gap"));

                    for r in 0..m {
                        let a_row = &out_actual.payload()[r * ldc..r * ldc + n];
                        let e_row = &out_ref.payload()[r * ldc..r * ldc + n];
                        assert_close(a_row, e_row, 2e-5, 2e-5, &format!("{ctx} row={r}"));
                        // Verify stride gap `n..ldc` was NEVER written!
                        for g in n..ldc {
                            assert_eq!(
                                out_actual.payload()[r * ldc + g].to_bits(),
                                CANARY_F32_BITS,
                                "{ctx}: stride gap clobbered at row={r} col={g}"
                            );
                        }
                    }
                    if use_gap {
                        assert_close(gap_actual.payload(), &gap_ref, 5e-5, 5e-5, &format!("{ctx} gap"));
                    }
                }
            }
        }
    }

    // Extended fused ASM epilogue & PackedB::scale_cols_into coverage:
    // (a) Full-panel zero-spill fused ASM paths (n = 16, 24, 32, 48, 96; bias=Some/None;
    //     res=Some/None; in-place res==out; act=None/Relu/Gelu; multi-KC K=385, 768, 773; m=1..13, 49).
    // (b) PackedB::scale_cols_into vs scalar column scaling.
    for panel in [PanelWidth::N16, PanelWidth::N24] {
        let nr = panel.nr();
        for &n in &[nr, nr * 2, nr * 3, 19, 37] {
            for &k in &[13usize, 128, 385, 768, 773] {
                let w = rng.vec_f32(k * n, -0.4, 0.4);
                let packed = PackedB::from_matmul_kn(&w, k, n, panel);
                let scale = rng.vec_f32(n, 0.5, 1.8);
                let mut scaled_packed = PackedB::empty();
                packed.scale_cols_into(&scale, &mut scaled_packed);

                // Verify scale_cols_into via GEMM vs Epilogue::se_scale
                let m_sc = 7usize;
                let a_sc = rng.vec_f32(m_sc * k, -1.0, 1.0);
                let mut out_sc = CanaryF32::new(m_sc * n, 1);
                let mut out_sc_ref = vec![0.0f32; m_sc * n];
                unsafe {
                    gemm_packed_tile(a_sc.as_ptr(), k, &scaled_packed, out_sc.payload_mut().as_mut_ptr(), n, m_sc, Epilogue::bias_act(None, Activation::None));
                    gemm_packed_tile_scalar(
                        a_sc.as_ptr(),
                        k,
                        &packed,
                        out_sc_ref.as_mut_ptr(),
                        n,
                        m_sc,
                        Epilogue { bias: None, se_scale: Some(&scale), residual: None, act: Activation::None, gap_acc: None },
                    );
                }
                out_sc.check_canaries(&format!("scale_cols {panel:?} n={n} k={k}"));
                assert_close(out_sc.payload(), &out_sc_ref, 5e-5, 5e-5, &format!("scale_cols {panel:?} n={n} k={k}"));

                if n % nr != 0 || (k >= 385 && n > nr * 2) {
                    continue;
                }
                let bias = rng.vec_f32(n, -0.3, 0.3);
                for &m in &[1usize, 2, 3, 4, 5, 6, 7, 10, 12, 14, 49] {
                    if k >= 768 && !(m == 2 || m == 4 || m == 6 || m == 7 || m == 49) {
                        continue;
                    }
                    let ldc = n + 3;
                    let a_buf = CanaryF32::new_filled(&rng.vec_f32(m * k, -0.8, 0.8), 1);
                    let res_init = rng.vec_f32(m * ldc, -0.5, 0.5);

                    for &(use_bias, use_res, in_place, act) in &[
                        (true, false, false, Activation::None),
                        (false, false, false, Activation::None),
                        (true, false, false, Activation::Relu),
                        (true, false, false, Activation::Gelu),
                        (true, true, false, Activation::None),
                        (false, true, false, Activation::None),
                        (true, true, true, Activation::None),
                        (true, true, false, Activation::Relu),
                    ] {
                        let mut out_a = if in_place {
                            CanaryF32::new_filled(&res_init, 2)
                        } else {
                            CanaryF32::new(m * ldc, 2)
                        };
                        let mut out_ref = vec![0.0f32; m * ldc];
                        let res_ptr = if in_place {
                            out_a.payload().as_ptr()
                        } else {
                            res_init.as_ptr()
                        };
                        let epi_a = Epilogue {
                            bias: use_bias.then_some(bias.as_slice()),
                            se_scale: None,
                            residual: use_res.then_some((res_ptr, ldc)),
                            act,
                            gap_acc: None,
                        };
                        let epi_ref = Epilogue {
                            bias: use_bias.then_some(bias.as_slice()),
                            se_scale: None,
                            residual: use_res.then_some((res_init.as_ptr(), ldc)),
                            act,
                            gap_acc: None,
                        };
                        unsafe {
                            gemm_packed_tile(a_buf.payload().as_ptr(), k, &packed, out_a.payload_mut().as_mut_ptr(), ldc, m, epi_a);
                            gemm_packed_tile_scalar(a_buf.payload().as_ptr(), k, &packed, out_ref.as_mut_ptr(), ldc, m, epi_ref);
                        }
                        let ctx = format!("fused_asm {panel:?} m={m} n={n} k={k} b={use_bias} r={use_res} ip={in_place} act={act:?}");
                        out_a.check_canaries(&ctx);
                        for row in 0..m {
                            assert_close(&out_a.payload()[row * ldc..row * ldc + n], &out_ref[row * ldc..row * ldc + n], 5e-5, 5e-5, &ctx);
                            if !in_place {
                                for g in n..ldc {
                                    assert_eq!(out_a.payload()[row * ldc + g].to_bits(), CANARY_F32_BITS, "{ctx}: gap clobbered");
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn checkasm_gemm_multi_k_canaries() {
    let mut rng = Rng::new(202);
    for panel in [PanelWidth::N16, PanelWidth::N24] {
        // Test both full-panel fused-ASM multi-k (16, 24, 48) and odd partial panel (37)
        for &n in &[panel.nr(), 48usize, 37usize] {
            for &nslices in &[1usize, 2, 3] {
                for &m in &[1usize, 4, 6, 11] {
                    let k_each = 15usize;
                    let k_total = k_each * nslices;
                    let w = rng.vec_f32(k_total * n, -0.4, 0.4);
                    let packed = PackedB::from_matmul_kn(&w, k_total, n, panel);
                    let bias = rng.vec_f32(n, -0.2, 0.2);

                    let a_slices: Vec<Vec<f32>> = (0..nslices).map(|_| rng.vec_f32(m * (k_each + 3), -1.0, 1.0)).collect();
                    let slice_ptrs: Vec<(*const f32, usize, usize)> = a_slices
                        .iter()
                        .enumerate()
                        .map(|(i, v)| (v.as_ptr(), i * k_each, k_each))
                        .collect();

                    let ldc = n + 3;
                    for act in [Activation::None, Activation::Relu] {
                        let mut out_actual = CanaryF32::new(m * ldc, 3);
                        let mut out_ref = CanaryF32::new(m * ldc, 0);
                        let epi = Epilogue::bias_act(Some(&bias), act);
                        unsafe {
                            gemm_packed_multi_k(&slice_ptrs, k_each + 3, &packed, out_actual.payload_mut().as_mut_ptr(), ldc, m, epi);
                            gemm_packed_multi_k_scalar(&slice_ptrs, k_each + 3, &packed, out_ref.payload_mut().as_mut_ptr(), ldc, m, epi);
                        }
                        let ctx = format!("multi_k {panel:?} n={n} ns={nslices} m={m} act={act:?}");
                        out_actual.check_canaries(&ctx);
                        for r in 0..m {
                            assert_close(&out_actual.payload()[r * ldc..r * ldc + n], &out_ref.payload()[r * ldc..r * ldc + n], 2e-5, 2e-5, &ctx);
                            for g in n..ldc {
                                assert_eq!(out_actual.payload()[r * ldc + g].to_bits(), CANARY_F32_BITS, "{ctx}: gap");
                            }
                        }
                    }
                }
            }
        }
    }
}

// ---------- 2. Math Kernels (erf, gelu, exp, sigmoid, silu, hardswish, softmax) ----------

#[test]
fn checkasm_math_accuracy_and_simd_parity() {
    // High-precision reference erf via numerical integration / Abramowitz-Stegun 7.1.26 in f64 (< 1.5e-7)
    // plus exact identities: erf(0)=0, erf(-x)=-erf(x), erf(1)=0.8427007929497149, erf(4)=0.9999999845827421.
    let erf_f64 = |x: f64| -> f64 {
        let sign = x.signum();
        let ax = x.abs();
        let t = 1.0 / (1.0 + 0.3275911 * ax);
        let poly = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
        sign * (1.0 - poly * (-ax * ax).exp())
    };

    let mut xs = Vec::new();
    for i in -1000..=1000 {
        xs.push(i as f32 * 0.01);
    }
    xs.extend_from_slice(&[-100.0, -88.0, -87.3, -20.0, -4.0, -0.0, 0.0, 1e-7, 4.0, 20.0, 80.0]);

    for &x in &xs {
        let e = erf_scalar(x);
        let e_ref = erf_f64(x as f64) as f32;
        assert!((e - e_ref).abs() < 6e-7, "erf({x}): got {e}, ref {e_ref}");

        let g = gelu_scalar(x);
        let g_ref = (0.5 * x as f64 * (1.0 + erf_f64(x as f64 / std::f64::consts::SQRT_2))) as f32;
        let g_tol = 2e-6 + 1e-6 * g_ref.abs();
        assert!((g - g_ref).abs() < g_tol, "gelu({x}): got {g}, ref {g_ref}");
    }

    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
        use crate::native::math::*;
        use std::arch::x86_64::*;
        unsafe {
            let mut i = 0;
            while i + 8 <= xs.len() {
                let v = _mm256_loadu_ps(xs.as_ptr().add(i));
                let mut out = [0.0f32; 8];

                _mm256_storeu_ps(out.as_mut_ptr(), avx2_erf_ps(v));
                for j in 0..8 {
                    assert!((out[j] - erf_scalar(xs[i + j])).abs() < 5e-7);
                }

                _mm256_storeu_ps(out.as_mut_ptr(), avx2_gelu_ps(v));
                for j in 0..8 {
                    let r = gelu_scalar(xs[i + j]);
                    assert!((out[j] - r).abs() < 2e-6 + 1e-6 * r.abs());
                }

                _mm256_storeu_ps(out.as_mut_ptr(), avx2_exp_ps(v));
                for j in 0..8 {
                    let x = xs[i + j];
                    if x < 85.0 {
                        let r = x.exp();
                        assert!((out[j] - r).abs() <= 1e-6 + 2e-6 * r, "exp({x}): got {} ref {r}", out[j]);
                    }
                }

                _mm256_storeu_ps(out.as_mut_ptr(), avx2_sigmoid_ps(v));
                for j in 0..8 {
                    let r = sigmoid_scalar(xs[i + j]);
                    assert!((out[j] - r).abs() < 1e-6, "sigmoid({}): got {} ref {r}", xs[i + j], out[j]);
                }

                _mm256_storeu_ps(out.as_mut_ptr(), avx2_silu_ps(v));
                for j in 0..8 {
                    let r = silu_scalar(xs[i + j]);
                    assert!((out[j] - r).abs() < 2e-6 + 2e-6 * r.abs());
                }

                _mm256_storeu_ps(out.as_mut_ptr(), avx2_hardsigmoid_ps(v, 1.0 / 6.0, 0.5));
                for j in 0..8 {
                    assert!((out[j] - hardsigmoid_scalar(xs[i + j], 1.0 / 6.0, 0.5)).abs() < 1e-6);
                }

                _mm256_storeu_ps(out.as_mut_ptr(), avx2_hardswish_ps(v, 1.0 / 6.0, 0.5));
                for j in 0..8 {
                    let r = hardswish_scalar(xs[i + j], 1.0 / 6.0, 0.5);
                    assert!((out[j] - r).abs() < 2e-6 + 1e-6 * r.abs());
                }
                i += 8;
            }

            // Direct-in-`x` inline ASM `avx2_gelu_32_inplace_asm` and `avx2_bias_gelu_2x16_store_asm`
            // across full `xs` including extreme saturation (`-100.0`, `+80.0`, `±6.01`).
            #[repr(C, align(32))]
            struct Buf32([f32; 32]);
            let mut bias16 = [0.0f32; 16];
            for (k, slot) in bias16.iter_mut().enumerate() {
                *slot = (k as f32 - 7.5) * 0.13;
            }
            let mut j0 = 0usize;
            while j0 + 32 <= xs.len() {
                let mut b = Buf32([0.0; 32]);
                b.0.copy_from_slice(&xs[j0..j0 + 32]);
                avx2_gelu_32_inplace_asm(b.0.as_mut_ptr());
                for k in 0..32 {
                    let r = gelu_scalar(xs[j0 + k]);
                    assert!((b.0[k] - r).abs() < 2e-6 + 2e-6 * r.abs(), "gelu_32_asm({}) got {} ref {r}", xs[j0 + k], b.0[k]);
                }

                let mut src = Buf32([0.0; 32]);
                src.0.copy_from_slice(&xs[j0..j0 + 32]);
                let mut d0 = CanaryF32::new(16, 1);
                let mut d1 = CanaryF32::new(16, 3);
                avx2_bias_gelu_2x16_store_asm(src.0.as_mut_ptr(), bias16.as_ptr(), d0.payload_mut().as_mut_ptr(), d1.payload_mut().as_mut_ptr());
                d0.check_canaries("bias_gelu_2x16 d0");
                d1.check_canaries("bias_gelu_2x16 d1");
                for k in 0..16 {
                    let r0 = gelu_scalar(xs[j0 + k] + bias16[k]);
                    let r1 = gelu_scalar(xs[j0 + 16 + k] + bias16[k]);
                    assert!((d0.payload()[k] - r0).abs() < 2e-6 + 2e-6 * r0.abs());
                    assert!((d1.payload()[k] - r1).abs() < 2e-6 + 2e-6 * r1.abs());
                }
                j0 += 32;
            }
        }
    }

    // sum_exp_shifted & softmax_inplace across prime sizes + canaries
    let mut rng = Rng::new(303);
    for len in [1usize, 3, 7, 8, 9, 15, 16, 17, 31, 127, 257] {
        let data = rng.vec_f32(len, -12.0, 12.0);
        let max_v = data.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let se = sum_exp_shifted(&data, max_v);
        let se_ref = sum_exp_shifted_scalar(&data, max_v);
        assert!((se - se_ref).abs() <= 1e-5 + 2e-6 * se_ref, "sum_exp len={len}: {se} vs {se_ref}");

        let mut sm_a = CanaryF32::new_filled(&data, len % 4);
        let mut sm_ref = data.clone();
        softmax_inplace(sm_a.payload_mut());
        softmax_inplace_scalar(&mut sm_ref);
        sm_a.check_canaries(&format!("softmax len={len}"));
        assert_close(sm_a.payload(), &sm_ref, 2e-6, 2e-6, &format!("softmax len={len}"));
    }
}

// ---------- 3. Direct NHWC Dense Conv & Depthwise Conv ----------

#[test]
fn checkasm_direct_dense_conv_and_canaries() {
    let mut rng = Rng::new(404);
    let cases = [
        // (in_h, in_w, ic, oc, kh, kw, sh, sw, pt, pl, out_stride_extra)
        (8, 8, 3, 24, 3, 3, 2, 2, 1, 1, 0),
        (7, 9, 3, 16, 3, 3, 2, 2, 1, 1, 0),
        (9, 11, 24, 12, 2, 2, 1, 1, 0, 0, 0),  // SAME_UPPER 2x2
        (9, 11, 12, 24, 2, 2, 1, 1, 0, 0, 24), // SAME_UPPER 2x2 into Concat second half!
        (10, 13, 48, 24, 3, 3, 2, 2, 1, 1, 0),
        (7, 7, 96, 24, 3, 3, 1, 1, 1, 1, 0),
        (1, 1, 16, 17, 3, 3, 1, 1, 1, 1, 0),   // edge 1x1!
    ];
    for &(in_h, in_w, ic, oc, kh, kw, sh, sw, pt, pl, extra_s) in &cases {
        let out_h = if kh == 2 && pt == 0 { in_h } else { (in_h + 2 * pt - kh) / sh + 1 };
        let out_w = if kw == 2 && pl == 0 { in_w } else { (in_w + 2 * pl - kw) / sw + 1 };
        let out_stride = oc + extra_s;
        let inp = rng.vec_f32(in_h * in_w * ic, -1.0, 1.0);
        let w = rng.vec_f32(oc * ic * kh * kw, -0.4, 0.4);
        let bias = rng.vec_f32(oc, -0.2, 0.2);
        let packed = PackedB::from_conv_oihw(&w, oc, ic, kh, kw, PanelWidth::auto(oc));

        let mut out_a = CanaryF32::new(out_h * out_w * out_stride, 1);
        let mut out_ref = vec![0.0f32; out_h * out_w * out_stride];
        let epi = Epilogue::bias_act(Some(&bias), Activation::Relu);
        for oy in 0..out_h {
            unsafe {
                conv_dense_row(
                    inp.as_ptr(),
                    in_h,
                    0,
                    in_w,
                    ic,
                    &packed,
                    kh,
                    kw,
                    sh,
                    sw,
                    pt,
                    pl,
                    oy,
                    out_w,
                    out_a.payload_mut().as_mut_ptr().add(oy * out_w * out_stride),
                    out_stride,
                    epi,
                );
            }
        }
        conv_dense_nhwc_scalar(&inp, in_h, in_w, ic, &w, Some(&bias), oc, kh, kw, sh, sw, pt, pl, out_h, out_w, &mut out_ref, out_stride, Activation::Relu);

        let ctx = format!("dense_conv {in_h}x{in_w} {ic}->{oc} k={kh}x{kw} s={sh}x{sw}");
        out_a.check_canaries(&ctx);
        for p in 0..out_h * out_w {
            let base = p * out_stride;
            assert_close(&out_a.payload()[base..base + oc], &out_ref[base..base + oc], 3e-5, 3e-5, &ctx);
            for g in oc..out_stride {
                assert_eq!(out_a.payload()[base + g].to_bits(), CANARY_F32_BITS, "{ctx}: gap clobbered");
            }
        }
    }
}

#[test]
fn checkasm_depthwise_conv_all_kernels_and_gap() {
    let mut rng = Rng::new(505);
    let pool = EnginePool::new(2);
    let mut scratch = vec![ThreadScratch::default(), ThreadScratch::default()];
    type DwCase = (usize, usize, usize, usize, usize, usize, usize, usize, usize, Activation);
    let cases: [DwCase; 9] = [
        // (h, w, c, kh, kw, sh, sw, pt, pl, act)
        (9, 13, 48, 3, 3, 1, 1, 1, 1, Activation::None),
        (10, 14, 32, 3, 3, 2, 2, 1, 1, Activation::None),
        (12, 17, 96, 3, 3, 2, 1, 1, 1, Activation::None),
        (11, 15, 64, 5, 5, 1, 1, 2, 2, Activation::None),
        (13, 19, 96, 7, 7, 1, 1, 3, 3, Activation::None),
        (1, 23, 120, 1, 7, 1, 1, 0, 3, Activation::Silu),
        (1, 21, 160, 1, 5, 1, 1, 0, 2, Activation::HardSwish { alpha: 1.0 / 6.0, beta: 0.5 }),
        (5, 7, 19, 3, 3, 1, 1, 1, 1, Activation::Relu), // prime odd C!
        (3, 3, 7, 7, 7, 1, 1, 3, 3, Activation::None),  // kernel > image!
    ];

    for &(h, w, c, kh, kw, sh, sw, pt, pl, act) in &cases {
        let out_h = h.div_ceil(sh);
        let out_w = w.div_ceil(sw);
        let inp = rng.vec_f32(h * w * c, -1.0, 1.0);
        let w_raw = rng.vec_f32(c * kh * kw, -0.5, 0.5);
        let bias = rng.vec_f32(c, -0.2, 0.2);
        let dw = DwWeights::from_oihw(&w_raw, Some(&bias), c, kh, kw);

        let mut out_a = CanaryF32::new(out_h * out_w * c, 3);
        let mut out_ref = vec![0.0f32; out_h * out_w * c];
        let mut gap_a = CanaryF32::new_filled(&vec![0.0; c], 1);
        let mut gap_ref = vec![0.0f32; c];

        dw_conv_nhwc(&pool, &inp, h, w, &dw, sh, sw, pt, pl, out_h, out_w, out_a.payload_mut(), act, Some(gap_a.payload_mut()), &mut scratch);
        dw_conv_nhwc_scalar(&inp, h, w, &dw, sh, sw, pt, pl, out_h, out_w, &mut out_ref, act, Some(&mut gap_ref));

        let ctx = format!("dw {h}x{w}x{c} k={kh}x{kw} s={sh}x{sw}");
        out_a.check_canaries(&ctx);
        gap_a.check_canaries(&format!("{ctx} gap"));
        assert_close(out_a.payload(), &out_ref, 3e-5, 3e-5, &ctx);
        assert_close(gap_a.payload(), &gap_ref, 5e-5, 5e-5, &format!("{ctx} gap"));
    }
}

// ---------- 4. Pool, Resize, Dual-ConvTranspose, LayerNorm, SVTR MHA, Fused FFN, CTC ----------

#[test]
fn checkasm_pool_resize_dual_ct_ln_mha_ffn_ctc() {
    let mut rng = Rng::new(606);
    let pool = EnginePool::new(2);
    let mut scratch = vec![ThreadScratch::default(), ThreadScratch::default()];

    // MaxPool 2x2 s1 SAME_UPPER (into strided Concat buffer)
    for &(w, c, stride) in &[(1usize, 16usize, 32usize), (13, 24, 48), (19, 19, 38)] {
        let r0 = rng.vec_f32(w * c, -2.0, 2.0);
        let r1 = rng.vec_f32(w * c, -2.0, 2.0);
        for has_r1 in [true, false] {
            let mut out_a = CanaryF32::new(w * stride, 1);
            let mut out_ref = vec![0.0f32; w * stride];
            unsafe {
                maxpool2x2_same_upper_row(r0.as_ptr(), has_r1.then_some(r1.as_ptr()), w, c, out_a.payload_mut().as_mut_ptr(), stride);
                maxpool2x2_same_upper_row_scalar(r0.as_ptr(), has_r1.then_some(r1.as_ptr()), w, c, out_ref.as_mut_ptr(), stride);
            }
            out_a.check_canaries("maxpool");
            for x in 0..w {
                assert_close(&out_a.payload()[x * stride..x * stride + c], &out_ref[x * stride..x * stride + c], 0.0, 0.0, "maxpool");
                for g in c..stride {
                    assert_eq!(out_a.payload()[x * stride + g].to_bits(), CANARY_F32_BITS);
                }
            }
        }
    }

    // AveragePool 3x2
    for &(w, c) in &[(14usize, 160usize), (17, 384), (7, 19)] {
        let inp = rng.vec_f32(3 * w * c, -2.0, 2.0);
        let mut out_a = CanaryF32::new((w / 2) * c, 2);
        let mut out_ref = vec![0.0f32; (w / 2) * c];
        avgpool_3x2_nhwc(&inp, w, c, out_a.payload_mut());
        avgpool_3x2_nhwc_scalar(&inp, w, c, &mut out_ref);
        out_a.check_canaries("avgpool3x2");
        assert_close(out_a.payload(), &out_ref, 1e-6, 1e-6, "avgpool3x2");
    }

    // Dual-ConvTranspose 2x2 s2 vs naive two-step scalar ConvTranspose
    for &c_head in &[16usize, 24usize] {
        let (h4, w4) = (5, 7);
        let inp = rng.vec_f32(h4 * w4 * c_head, -1.0, 1.0);
        let w1 = rng.vec_f32(c_head * c_head * 4, -0.3, 0.3);
        let b1 = rng.vec_f32(c_head, -0.2, 0.2);
        let w2 = rng.vec_f32(c_head * 4, -0.3, 0.3);
        let b2 = 0.201487f32;
        let dct = DualConvTranspose::new(&w1, &b1, &w2, b2, c_head);

        let (h, w) = (h4 * 4, w4 * 4);
        let mut prob_a = CanaryF32::new(h * w, 3);
        let mut mid = vec![0.0f32; w4 * 4 * c_head];
        let mut out4 = vec![0.0f32; w4 * 16];
        for oy in 0..h4 {
            unsafe {
                dct.run_row(inp.as_ptr().add(oy * w4 * c_head), w4, oy, w, prob_a.payload_mut().as_mut_ptr(), mid.as_mut_ptr(), out4.as_mut_ptr());
            }
        }
        prob_a.check_canaries("dual_ct");

        // Naive 2-step NCHW ConvTranspose reference
        let (h2, w2s) = (h4 * 2, w4 * 2);
        let mut t1 = vec![0.0f32; h2 * w2s * c_head];
        for y in 0..h4 {
            for x in 0..w4 {
                for a in 0..2 {
                    for b in 0..2 {
                        for oc in 0..c_head {
                            let mut s = b1[oc];
                            for ic in 0..c_head {
                                s += inp[(y * w4 + x) * c_head + ic] * w1[((ic * c_head + oc) * 2 + a) * 2 + b];
                            }
                            t1[((2 * y + a) * w2s + (2 * x + b)) * c_head + oc] = s.max(0.0);
                        }
                    }
                }
            }
        }
        let mut prob_ref = vec![0.0f32; h * w];
        for y2 in 0..h2 {
            for x2 in 0..w2s {
                for c in 0..2 {
                    for d in 0..2 {
                        let mut s = b2;
                        for ic in 0..c_head {
                            s += t1[(y2 * w2s + x2) * c_head + ic] * w2[(ic * 2 + c) * 2 + d];
                        }
                        prob_ref[(2 * y2 + c) * w + (2 * x2 + d)] = sigmoid_scalar(s);
                    }
                }
            }
        }
        assert_close(prob_a.payload(), &prob_ref, 2e-5, 2e-5, "dual_ct");
    }

    // LayerNorm
    for &d in &[13usize, 120usize] {
        let rows = 11;
        let inp = rng.vec_f32(rows * d, -2.0, 2.0);
        let gamma = rng.vec_f32(d, 0.5, 1.5);
        let beta = rng.vec_f32(d, -0.5, 0.5);
        let mut out_a = CanaryF32::new(rows * d, 2);
        let mut out_ref = vec![0.0f32; rows * d];
        layernorm_rows(&inp, rows, d, &gamma, &beta, 1e-5, out_a.payload_mut());
        layernorm_rows_scalar(&inp, rows, d, &gamma, &beta, 1e-5, &mut out_ref);
        out_a.check_canaries("layernorm");
        assert_close(out_a.payload(), &out_ref, 2e-5, 2e-5, "layernorm");
    }

    // SVTR MHA (both head_dim=15 fast path and head_dim=11 general path)
    let use_avx2 = has_avx2_fma();
    for &(heads, hd) in &[(8usize, 15usize), (3usize, 11usize)] {
        let (b, t) = (2, 13);
        let c = heads * hd;
        let scale = 1.0 / (hd as f32).sqrt();
        let qkv = rng.vec_f32(b * t * 3 * c, -0.6, 0.6);
        let mut out_a = CanaryF32::new(b * t * c, 1);
        let d_pad = hd.div_ceil(8) * 8;
        scratch[0].buf_c.ensure_len(3 * t * d_pad + 4 * t);
        for bi in 0..b {
            for h in 0..heads {
                unsafe {
                    svtr_mha_head_from_qkv(
                        qkv.as_ptr().add(bi * t * 3 * c),
                        t,
                        c,
                        h,
                        hd,
                        d_pad,
                        scale,
                        scratch[0].buf_c.as_mut_ptr(),
                        out_a.payload_mut().as_mut_ptr().add(bi * t * c),
                        use_avx2,
                    );
                }
            }
        }
        out_a.check_canaries("svtr_mha");

        let mut out_ref = vec![0.0f32; b * t * c];
        let mut qh = vec![0.0f32; t * d_pad];
        let mut kh = vec![0.0f32; t * d_pad];
        let mut vh = vec![0.0f32; t * d_pad];
        let mut sc = vec![0.0f32; t];
        for bi in 0..b {
            for h in 0..heads {
                for ti in 0..t {
                    for i in 0..hd {
                        qh[ti * d_pad + i] = qkv[(bi * t + ti) * 3 * c + h * hd + i] * scale;
                        kh[ti * d_pad + i] = qkv[(bi * t + ti) * 3 * c + c + h * hd + i];
                        vh[ti * d_pad + i] = qkv[(bi * t + ti) * 3 * c + 2 * c + h * hd + i];
                    }
                }
                unsafe {
                    svtr_mha_head_scalar(qh.as_ptr(), kh.as_ptr(), vh.as_ptr(), t, hd, d_pad, &mut sc, out_ref.as_mut_ptr().add(bi * t * c), c, h);
                }
            }
        }
        assert_close(out_a.payload(), &out_ref, 2e-5, 2e-5, "svtr_mha");
    }

    // Tile-pipelined Fused FFN (with SE scale + residual + GAP)
    {
        let (m, cin, cexp) = (137, 48, 96);
        let inp = rng.vec_f32(m * cin, -1.0, 1.0);
        let se = rng.vec_f32(cin, 0.2, 1.0);
        let w1 = rng.vec_f32(cin * cexp, -0.3, 0.3);
        let b1 = rng.vec_f32(cexp, -0.2, 0.2);
        let w2 = rng.vec_f32(cexp * cin, -0.3, 0.3);
        let b2 = rng.vec_f32(cin, -0.2, 0.2);
        let pw1 = PackedB::from_matmul_kn(&w1, cin, cexp, PanelWidth::N16);
        let pw2 = PackedB::from_matmul_kn(&w2, cexp, cin, PanelWidth::N16);

        let mut out_a = CanaryF32::new(m * cin, 2);
        let mut gap_a = CanaryF32::new_filled(&vec![0.0; cin], 1);
        ffn_fused_par(&pool, &inp, m, cin, Some(&se), &pw1, &b1, Activation::Gelu, &pw2, &b2, true, out_a.payload_mut(), Some(gap_a.payload_mut()), &mut scratch);
        out_a.check_canaries("ffn_fused");
        gap_a.check_canaries("ffn_fused gap");

        // Unfused scalar oracle
        let mut out_ref = vec![0.0f32; m * cin];
        let mut gap_ref = vec![0.0f32; cin];
        for r in 0..m {
            let x_mid: Vec<f32> = (0..cin).map(|c| inp[r * cin + c] * se[c]).collect();
            let mut h = vec![0.0f32; cexp];
            for o in 0..cexp {
                let mut s = b1[o];
                for i in 0..cin { s += x_mid[i] * w1[i * cexp + o]; }
                h[o] = apply_act_scalar(s, Activation::Gelu);
            }
            for o in 0..cin {
                let mut s = b2[o] + x_mid[o];
                for i in 0..cexp { s += h[i] * w2[i * cin + o]; }
                out_ref[r * cin + o] = s;
                gap_ref[o] += s;
            }
        }
        for g in &mut gap_ref { *g /= m as f32; }
        assert_close(out_a.payload(), &out_ref, 4e-5, 4e-5, "ffn_fused");
        assert_close(gap_a.payload(), &gap_ref, 4e-5, 4e-5, "ffn_fused gap");
    }

    // Page-wide zero-logit MC=96 CTC + online softmax vs naive MatMul + Softmax + argmax
    // Covers: tiny 1-row, partial tiles, multi-MC_CTC=96 (103 rows!), extreme -50 logits (-24 skip!), and ties.
    for &(total_t, k, c_dict) in &[(1usize, 13usize, 17usize), (19, 80, 257), (37, 120, 67), (103, 120, 145)] {
        let hidden = rng.vec_f32(total_t * k, -1.0, 1.0);
        let w_raw = rng.vec_f32(k * c_dict, -0.5, 0.5);
        let mut bias = rng.vec_f32(c_dict, -0.5, 0.5);
        // Inject sharp peaks and deep valleys (-45.0) to stress the `-24.0` skip threshold!
        if c_dict > 50 {
            for b in &mut bias[16..48] {
                *b -= 45.0;
            }
            bias[5] += 18.0;
            bias[c_dict - 3] += 18.0;
        }
        let w_ctc = PackedB::from_matmul_kn(&w_raw, k, c_dict, PanelWidth::N16);
        let mut is_start = vec![false; total_t];
        is_start[0] = true;
        if total_t > 10 { is_start[10] = true; }
        if total_t > 96 { is_start[96] = true; }

        let mut cls_buf = vec![CANARY_U32; GUARD + total_t + GUARD];
        let mut prob_a = CanaryF32::new(total_t, 1);
        ctc_argmax_cond_softmax(&pool, &hidden, &w_ctc, &bias, total_t, &is_start, &mut cls_buf[GUARD..GUARD + total_t], prob_a.payload_mut(), &mut scratch);

        prob_a.check_canaries("ctc probs");
        assert!(cls_buf[..GUARD].iter().all(|&v| v == CANARY_U32), "ctc cls pre-canary");
        assert!(cls_buf[GUARD + total_t..].iter().all(|&v| v == CANARY_U32), "ctc cls post-canary");

        let cls = &cls_buf[GUARD..GUARD + total_t];
        let probs = prob_a.payload();
        let mut prev = 0u32;
        for t in 0..total_t {
            if is_start[t] { prev = 0; }
            let mut logits = vec![0.0f32; c_dict];
            for o in 0..c_dict {
                let mut s = bias[o];
                for i in 0..k { s += hidden[t * k + i] * w_raw[i * c_dict + o]; }
                logits[o] = s;
            }
            softmax_inplace_scalar(&mut logits);
            let (ref_c, ref_p) = logits.iter().enumerate().fold((0usize, f32::MIN), |a, (i, &p)| if p > a.1 { (i, p) } else { a });
            assert_eq!(cls[t] as usize, ref_c, "ctc class mismatch at t={t}");
            if ref_c != 0 && ref_c as u32 != prev {
                assert!((probs[t] - ref_p).abs() < 2e-5, "ctc prob mismatch at t={t}: got {} ref {ref_p}", probs[t]);
            }
            prev = ref_c as u32;
        }
    }
}

// ---------- 5. Bit-exact Image & DB Postprocess Kernels ----------

#[test]
fn checkasm_image_kernels_bit_exact_and_canaries() {
    let mut rng = Rng::new(707);
    for w in [1usize, 2, 7, 8, 9, 15, 16, 17, 31, 32, 37] {
        // RGBA -> Gray (mix opaque and semi-transparent rows)
        let mut rgba = vec![0u8; w * 4];
        for i in 0..w {
            rgba[i * 4] = (rng.next_u32() & 0xff) as u8;
            rgba[i * 4 + 1] = (rng.next_u32() & 0xff) as u8;
            rgba[i * 4 + 2] = (rng.next_u32() & 0xff) as u8;
            rgba[i * 4 + 3] = if i % 11 == 0 { (rng.next_u32() & 0xff) as u8 } else { 255 };
        }
        let mut dst_ref = vec![0u8; w];
        rgba_to_gray_row_scalar(&rgba, &mut dst_ref);

        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("avx2") {
            let mut dst_guard = vec![CANARY_U8; GUARD + w + GUARD];
            unsafe { crate::image::rgba_to_gray_row_avx2(&rgba, &mut dst_guard[GUARD..GUARD + w]) };
            assert!(dst_guard[..GUARD].iter().all(|&b| b == CANARY_U8), "to_gray pre-canary");
            assert!(dst_guard[GUARD + w..].iter().all(|&b| b == CANARY_U8), "to_gray post-canary");
            assert_eq!(&dst_guard[GUARD..GUARD + w], &dst_ref[..], "to_gray bit-exact mismatch w={w}");
        }

        // 2x2 downsample
        let r0: Vec<u8> = (0..2 * w).map(|_| (rng.next_u32() & 0xff) as u8).collect();
        let r1: Vec<u8> = (0..2 * w).map(|_| (rng.next_u32() & 0xff) as u8).collect();
        let mut ds_ref = vec![0u8; w];
        downsample2x2_row_scalar(&r0, &r1, &mut ds_ref);

        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("avx2") {
            let mut ds_guard = vec![CANARY_U8; GUARD + w + GUARD];
            unsafe { crate::image::downsample2x2_row_avx2(&r0, &r1, &mut ds_guard[GUARD..GUARD + w]) };
            assert!(ds_guard[..GUARD].iter().all(|&b| b == CANARY_U8), "ds2x2 pre-canary");
            assert!(ds_guard[GUARD + w..].iter().all(|&b| b == CANARY_U8), "ds2x2 post-canary");
            assert_eq!(&ds_guard[GUARD..GUARD + w], &ds_ref[..], "ds2x2 bit-exact mismatch w={w}");
        }

        // DB postprocess threshold_mask_u8 + next_active_u8 (bit-exact vs scalar + NaN safety + canaries)
        let mut probs = rng.vec_f32(w * 2, 0.0, 1.0);
        if !probs.is_empty() {
            probs[0] = f32::NAN;
        }
        let mut mask_guard = vec![CANARY_U8; GUARD + probs.len() + GUARD];
        let mut mask_ref = vec![0u8; probs.len()];
        crate::paddle::threshold_mask_u8(&probs, 0.3, &mut mask_guard[GUARD..GUARD + probs.len()]);
        crate::paddle::threshold_mask_u8_scalar(&probs, 0.3, &mut mask_ref);
        assert!(mask_guard[..GUARD].iter().all(|&b| b == CANARY_U8), "thresh_mask pre-canary");
        assert!(mask_guard[GUARD + probs.len()..].iter().all(|&b| b == CANARY_U8), "thresh_mask post-canary");
        assert_eq!(&mask_guard[GUARD..GUARD + probs.len()], &mask_ref[..], "thresh_mask mismatch");
        for start in 0..=probs.len() {
            assert_eq!(
                crate::paddle::next_active_u8(&mask_ref, start),
                crate::paddle::next_active_u8_scalar(&mask_ref, start),
                "next_active mismatch start={start}"
            );
        }
    }

    // Exhaustive bit-exact proof of reciprocal division used in `resize_rgb` for all n in 1..=32.
    for n in 1usize..=32 {
        let r = (1u64 << 32).div_ceil(n as u64);
        for a in 0..=(255 * n) {
            assert_eq!(((a as u64 * r) >> 32) as u8, (a / n) as u8, "recip div mismatch a={a} n={n}");
        }
    }
}

// ---------- 6. Fused L2 FPN Kernels (compute_dw_gap_exact, dw_then_pw_se_fused, lateral_se_plus_up2_fused) ----------

#[test]
fn checkasm_fused_fpn_kernels_and_canaries() {
    let mut rng = Rng::new(808);
    let pool = EnginePool::new(2);
    let mut scratch = vec![ThreadScratch::default(), ThreadScratch::default()];

    // 1. Exact border-adjusted GAP(DW(inp)) vs scalar full DW + GAP across prime/edge shapes & kernel sizes.
    let gap_cases = [
        (13usize, 17usize, 96usize, 7usize, 3usize, true),
        (11, 15, 64, 5, 2, true),
        (9, 11, 19, 3, 1, false),
        (3, 4, 24, 7, 3, true),   // kernel > image!
        (1, 7, 17, 5, 2, true),   // 1-row degenerate!
    ];
    for &(h, w, c, k, pad, has_bias) in &gap_cases {
        let inp = rng.vec_f32(h * w * c, -1.0, 1.0);
        let w_raw = rng.vec_f32(c * k * k, -0.4, 0.4);
        let bias = rng.vec_f32(c, -0.2, 0.2);
        let dw = DwWeights::from_oihw(&w_raw, has_bias.then_some(bias.as_slice()), c, k, k);

        let mut gap_a = CanaryF32::new(c, 1);
        compute_dw_gap_exact(&pool, &inp, h, w, &dw, pad, gap_a.payload_mut(), &mut scratch);
        gap_a.check_canaries(&format!("dw_gap {h}x{w}x{c} k={k}"));

        let mut dw_ref = vec![0.0f32; h * w * c];
        let mut gap_ref = vec![0.0f32; c];
        dw_conv_nhwc_scalar(&inp, h, w, &dw, 1, 1, pad, pad, h, w, &mut dw_ref, Activation::None, Some(&mut gap_ref));
        assert_close(gap_a.payload(), &gap_ref, 3e-5, 3e-5, &format!("dw_gap {h}x{w}x{c} k={k}"));
    }

    // 2. Fused DW + PW * SE vs unfused scalar DW -> PW * SE across N16 and N24 panels.
    for &(h, w, fpn_c, c_head, k, pad) in &[(13usize, 19usize, 96usize, 24usize, 7usize, 3usize), (11, 15, 64, 16, 5, 2), (7, 9, 19, 17, 3, 1)] {
        let inp = rng.vec_f32(h * w * fpn_c, -1.0, 1.0);
        let dw_w = rng.vec_f32(fpn_c * k * k, -0.4, 0.4);
        let dw_b = rng.vec_f32(fpn_c, -0.2, 0.2);
        let dw = DwWeights::from_oihw(&dw_w, Some(&dw_b), fpn_c, k, k);
        let pw_raw = rng.vec_f32(c_head * fpn_c, -0.3, 0.3);
        let pw = PackedB::from_conv_oihw(&pw_raw, c_head, fpn_c, 1, 1, PanelWidth::auto(c_head));
        let se = rng.vec_f32(c_head, 1.0, 2.0);

        let mut out_a = CanaryF32::new(h * w * c_head, 3);
        dw_then_pw_se_fused(&pool, &inp, h, w, &dw, pad, &pw, Some(&se), out_a.payload_mut(), &mut scratch);
        out_a.check_canaries(&format!("dw_pw_se {h}x{w} {fpn_c}->{c_head} k={k}"));

        let mut dw_ref = vec![0.0f32; h * w * fpn_c];
        dw_conv_nhwc_scalar(&inp, h, w, &dw, 1, 1, pad, pad, h, w, &mut dw_ref, Activation::None, None);
        let mut out_ref = vec![0.0f32; h * w * c_head];
        let epi = Epilogue { bias: None, se_scale: Some(&se), residual: None, act: Activation::None, gap_acc: None };
        unsafe {
            gemm_packed_tile_scalar(dw_ref.as_ptr(), fpn_c, &pw, out_ref.as_mut_ptr(), c_head, h * w, epi);
        }
        assert_close(out_a.payload(), &out_ref, 4e-5, 4e-5, &format!("dw_pw_se {h}x{w} {fpn_c}->{c_head} k={k}"));

        // Also verify pre-scaled PackedB (`se_scale = None` -> zero-spill fused ASM!)
        let mut scaled_pw = PackedB::empty();
        pw.scale_cols_into(&se, &mut scaled_pw);
        let mut out_prescaled = CanaryF32::new(h * w * c_head, 1);
        dw_then_pw_se_fused(&pool, &inp, h, w, &dw, pad, &scaled_pw, None, out_prescaled.payload_mut(), &mut scratch);
        out_prescaled.check_canaries(&format!("dw_pw_prescaled {h}x{w} {fpn_c}->{c_head} k={k}"));
        assert_close(out_prescaled.payload(), &out_ref, 4e-5, 4e-5, &format!("dw_pw_prescaled {h}x{w} {fpn_c}->{c_head} k={k}"));
    }

    // 3. Fused lateral * SE + nearest-2x upsample add vs scalar unfused reference.
    for &(ch, cw, fh, fw, in_c, fpn_c) in &[(5usize, 7usize, 10usize, 14usize, 48usize, 96usize), (6, 5, 11, 10, 32, 64), (3, 4, 7, 9, 19, 17)] {
        let inp = rng.vec_f32(fh * fw * in_c, -1.0, 1.0);
        let coarse = rng.vec_f32(ch * cw * fpn_c, -1.0, 1.0);
        let w_raw = rng.vec_f32(fpn_c * in_c, -0.3, 0.3);
        let w_packed = PackedB::from_conv_oihw(&w_raw, fpn_c, in_c, 1, 1, PanelWidth::auto(fpn_c));
        let se = rng.vec_f32(fpn_c, 1.0, 2.0);

        let mut out_a = CanaryF32::new(fh * fw * fpn_c, 2);
        lateral_se_plus_up2_fused(&pool, &inp, fh, fw, &w_packed, Some(&se), &coarse, ch, cw, out_a.payload_mut(), &mut scratch);
        out_a.check_canaries(&format!("lat_up2 {fh}x{fw} {in_c}->{fpn_c}"));

        let mut out_ref = vec![0.0f32; fh * fw * fpn_c];
        let epi = Epilogue { bias: None, se_scale: Some(&se), residual: None, act: Activation::None, gap_acc: None };
        unsafe {
            gemm_packed_tile_scalar(inp.as_ptr(), in_c, &w_packed, out_ref.as_mut_ptr(), fpn_c, fh * fw, epi);
            for fy in 0..fh {
                let cy = (fy / 2).min(ch - 1);
                add_nearest_2x_row_scalar(out_ref.as_mut_ptr().add(fy * fw * fpn_c), fw, coarse.as_ptr().add(cy * cw * fpn_c), cw, fpn_c);
            }
        }
        assert_close(out_a.payload(), &out_ref, 3e-5, 3e-5, &format!("lat_up2 {fh}x{fw} {in_c}->{fpn_c}"));

        let mut scaled_lat = PackedB::empty();
        w_packed.scale_cols_into(&se, &mut scaled_lat);
        let mut out_ps = CanaryF32::new(fh * fw * fpn_c, 1);
        lateral_se_plus_up2_fused(&pool, &inp, fh, fw, &scaled_lat, None, &coarse, ch, cw, out_ps.payload_mut(), &mut scratch);
        out_ps.check_canaries(&format!("lat_up2_ps {fh}x{fw} {in_c}->{fpn_c}"));
        assert_close(out_ps.payload(), &out_ref, 3e-5, 3e-5, &format!("lat_up2_ps {fh}x{fw} {in_c}->{fpn_c}"));
    }

    // 4. Zero-out2 fused Level-2 FPN: `compute_fused_lat_dw_gap_exact` + `fused_lat_up2_pan_head`
    //    vs materialized scalar `lat * se + up2(out3) -> DW -> PW * se_pan`, including multi-X-tile `w0 > 128`
    //    and tiny `3x4` (`kernel > image`).
    for &(h0, w0, in_c, fpn_c, c_head, k, pad) in &[
        (14usize, 140usize, 48usize, 96usize, 24usize, 7usize, 3usize), // multi-X-tile (>128)!
        (13, 19, 32, 64, 16, 5, 2),
        (3, 4, 19, 17, 17, 7, 3), // kernel > image + prime channels!
    ] {
        let (h1, w1) = (h0.div_ceil(2), w0.div_ceil(2));
        let p2 = rng.vec_f32(h0 * w0 * in_c, -1.0, 1.0);
        let out3 = rng.vec_f32(h1 * w1 * fpn_c, -1.0, 1.0);
        let lat_w_raw = rng.vec_f32(fpn_c * in_c, -0.3, 0.3);
        let lat_w = PackedB::from_conv_oihw(&lat_w_raw, fpn_c, in_c, 1, 1, PanelWidth::auto(fpn_c));
        let se_lat = rng.vec_f32(fpn_c, 1.0, 2.0);
        let mut scaled_lat = PackedB::empty();
        lat_w.scale_cols_into(&se_lat, &mut scaled_lat);

        let dw_w = rng.vec_f32(fpn_c * k * k, -0.3, 0.3);
        let dw_b = rng.vec_f32(fpn_c, -0.2, 0.2);
        let dw = DwWeights::from_oihw(&dw_w, Some(&dw_b), fpn_c, k, k);
        let pw_raw = rng.vec_f32(c_head * fpn_c, -0.3, 0.3);
        let pw = PackedB::from_conv_oihw(&pw_raw, c_head, fpn_c, 1, 1, PanelWidth::auto(c_head));
        let se_pan = rng.vec_f32(c_head, 1.0, 2.0);
        let mut scaled_pw = PackedB::empty();
        pw.scale_cols_into(&se_pan, &mut scaled_pw);

        // Reference: materialize out2 -> DW (+ GAP) -> PW * se_pan
        let mut out2_ref = vec![0.0f32; h0 * w0 * fpn_c];
        unsafe {
            gemm_packed_tile_scalar(
                p2.as_ptr(),
                in_c,
                &lat_w,
                out2_ref.as_mut_ptr(),
                fpn_c,
                h0 * w0,
                Epilogue { bias: None, se_scale: Some(&se_lat), residual: None, act: Activation::None, gap_acc: None },
            );
            for fy in 0..h0 {
                let cy = (fy / 2).min(h1 - 1);
                add_nearest_2x_row_scalar(out2_ref.as_mut_ptr().add(fy * w0 * fpn_c), w0, out3.as_ptr().add(cy * w1 * fpn_c), w1, fpn_c);
            }
        }
        let mut dw_ref = vec![0.0f32; h0 * w0 * fpn_c];
        let mut gap_ref = vec![0.0f32; fpn_c];
        dw_conv_nhwc_scalar(&out2_ref, h0, w0, &dw, 1, 1, pad, pad, h0, w0, &mut dw_ref, Activation::None, Some(&mut gap_ref));
        let mut pan_ref = vec![0.0f32; h0 * w0 * c_head];
        unsafe {
            gemm_packed_tile_scalar(
                dw_ref.as_ptr(),
                fpn_c,
                &pw,
                pan_ref.as_mut_ptr(),
                c_head,
                h0 * w0,
                Epilogue { bias: None, se_scale: Some(&se_pan), residual: None, act: Activation::None, gap_acc: None },
            );
        }

        let mut gap_a = CanaryF32::new(fpn_c, 1);
        compute_fused_lat_dw_gap_exact(&pool, &p2, h0, w0, &scaled_lat, &out3, h1, w1, &dw, pad, gap_a.payload_mut(), &mut scratch);
        let ctx = format!("fused_l2 {h0}x{w0} {in_c}->{fpn_c}->{c_head} k={k}");
        gap_a.check_canaries(&format!("{ctx} gap"));
        assert_close(gap_a.payload(), &gap_ref, 5e-5, 5e-5, &format!("{ctx} gap"));

        let mut pan_a = CanaryF32::new(h0 * w0 * c_head, 2);
        fused_lat_up2_pan_head(&pool, &p2, h0, w0, &scaled_lat, &out3, h1, w1, &dw, pad, &scaled_pw, pan_a.payload_mut(), &mut scratch);
        pan_a.check_canaries(&format!("{ctx} pan"));
        assert_close(pan_a.payload(), &pan_ref, 6e-5, 6e-5, &format!("{ctx} pan"));
    }
}

// ---------- 7. StemV6 X-Tile, AVX2 Crop, Scanline DB Postprocess, simd_img ----------

#[test]
fn checkasm_stem_xtile_crop_postprocess_and_simd_img() {
    let mut rng = Rng::new(909);

    // 1. StemV6::run_xtile_from_f32 (tiled at W4_TILE=64 and prime W4_TILE=13) vs run_strip_from_f32
    let make_conv = |rng: &mut Rng, ic: usize, oc: usize, kh: usize, kw: usize| -> DenseConv {
        let w = rng.vec_f32(oc * ic * kh * kw, -0.25, 0.25);
        let b = rng.vec_f32(oc, -0.1, 0.1);
        DenseConv {
            w: PackedB::from_conv_oihw(&w, oc, ic, kh, kw, PanelWidth::auto(oc)),
            bias: Some(AlignedBuf::from_slice(&b)),
            oc,
        }
    };
    let stem = StemV6 {
        conv0: make_conv(&mut rng, 3, 24, 3, 3),
        conv1: make_conv(&mut rng, 24, 12, 2, 2),
        conv2: make_conv(&mut rng, 12, 24, 2, 2),
        conv3: make_conv(&mut rng, 48, 24, 3, 3),
        conv4: make_conv(&mut rng, 24, 48, 1, 1),
    };
    let mut ts = ThreadScratch::default();
    for &(w, tile_w4) in &[(64usize, 64usize), (96, 13), (136, 17), (320, 64), (512, 64)] {
        let h = 48usize;
        let (h4, w4, c1) = (h / 4, w / 4, 48usize);
        let inp = rng.vec_f32(h * w * 3, -1.0, 1.0);
        let mut out_ref = vec![0.0f32; h4 * w4 * c1];
        unsafe {
            stem.run_strip_from_f32(inp.as_ptr(), h, w, 0, h4, out_ref.as_mut_ptr(), &mut ts);
        }
        let mut out_a = CanaryF32::new(h4 * w4 * c1, 1);
        let mut x4 = 0usize;
        while x4 < w4 {
            let x4_end = (x4 + tile_w4).min(w4);
            unsafe {
                stem.run_xtile_from_f32(inp.as_ptr(), h, w, x4, x4_end, out_a.payload_mut().as_mut_ptr(), &mut ts);
            }
            x4 = x4_end;
        }
        let ctx = format!("stem_xtile w={w} tile={tile_w4}");
        out_a.check_canaries(&ctx);
        assert_close(out_a.payload(), &out_ref, 3e-5, 3e-5, &ctx);
    }

    // 2. AVX2 2-rib crop_line_nhwc vs crop_line_nhwc_scalar (k=1..=4, slanted, semi-transparent, bw > wi)
    {
        let (iw, ih) = (320u32, 260u32);
        let mut rgba = vec![255u8; (iw * ih * 4) as usize];
        for px in rgba.as_chunks_mut::<4>().0 {
            px[0] = (rng.next_u32() & 0xff) as u8;
            px[1] = (rng.next_u32() & 0xff) as u8;
            px[2] = (rng.next_u32() & 0xff) as u8;
            px[3] = 255;
        }
        // Plant one semi-transparent pixel to exercise alpha fallback inside AVX2 path!
        rgba[(100 * iw as usize + 120) * 4 + 3] = 128;
        let img = ImageRef::new(&rgba, iw, ih, iw as usize * 4).unwrap();

        for &(thick, wi, bw) in &[
            (28.0f32, 71usize, 80usize),   // k = 1
            (64.0, 93, 96),                // k = 2
            (118.0, 57, 64),               // k = 3
            (180.0, 39, 64),               // k = 4
        ] {
            // Slanted interior 2-rib strip covering (120, 100) for semi-transparent coverage
            let tl = Point::new(12.3, 18.7);
            let tr = Point::new(288.4, 29.2);
            let bl = Point::new(9.8, 18.7 + thick);
            let br = Point::new(285.9, 29.2 + thick);
            let strip = Strip::from_quad(Quad([tl, tr, br, bl]));

            let total = 48 * bw * 3;
            let mut got = CanaryF32::new(total, 1);
            let mut expected = vec![0.0f32; total];
            crop_line_nhwc(img, &strip, wi, bw, got.payload_mut());
            crop_line_nhwc_scalar(img, &strip, wi, bw, &mut expected);
            let ctx = format!("crop_line thick={thick} wi={wi} bw={bw}");
            got.check_canaries(&ctx);
            assert_close(got.payload(), &expected, 2e-6, 2e-6, &ctx);
        }
    }

    // 3. Analytical scanline `quad_mean_score` vs `quad_mean_score_scalar` + `sum_f32_slice`
    {
        let (w, h) = (137usize, 113usize);
        let prob = rng.vec_f32(w * h, 0.0, 1.0);
        for case in 0..200 {
            let cx = rng.f32(-5.0, w as f32 + 5.0);
            let cy = rng.f32(-5.0, h as f32 + 5.0);
            let len = rng.f32(2.0, 90.0);
            let th = rng.f32(2.0, 35.0);
            let ang = match case {
                0 => 0.0f32,
                1 => std::f32::consts::FRAC_PI_2,
                2 => 1e-4,
                3 => -1e-7,
                4 => std::f32::consts::FRAC_PI_4,
                _ => rng.f32(-std::f32::consts::PI, std::f32::consts::PI),
            };
            let (ca, sa) = (ang.cos(), ang.sin());
            let (px, py) = (-sa, ca);
            let pt = |a: f32, b: f32| Point::new(cx + ca * a + px * b, cy + sa * a + py * b);
            let mut corners = [
                pt(-len * 0.5, -th * 0.5),
                pt(len * 0.5, -th * 0.5),
                pt(len * 0.5, th * 0.5),
                pt(-len * 0.5, th * 0.5),
            ];
            if case % 2 == 1 {
                corners.reverse(); // test opposite winding!
            }
            let q = Quad(corners);
            let (sc_fast, n_fast) = quad_mean_score(&prob, w, h, &q);
            let (sc_ref, n_ref) = quad_mean_score_scalar(&prob, w, h, &q);
            assert_eq!(n_fast, n_ref, "quad_mean_score count mismatch case={case}");
            assert!((sc_fast - sc_ref).abs() <= 1e-5, "quad_mean_score val mismatch case={case}: {sc_fast} vs {sc_ref}");
        }

        // Row-extremes convex hull == naive all-edge-pixels convex hull (exact bit-for-bit equality!)
        for trial in 0..30 {
            let mut mask = vec![false; w * h];
            let mut pixels = Vec::new();
            let y_lo = (trial * 3) % (h - 20);
            let x_lo = (trial * 7) % (w - 30);
            for y in y_lo..y_lo + 19 {
                for x in x_lo..x_lo + 29 {
                    // Non-convex shape with internal holes
                    if ((x + y * 3 + trial) % 5 != 0) && !((x > x_lo + 6 && x < x_lo + 14) && (y > y_lo + 5 && y < y_lo + 12)) {
                        mask[y * w + x] = true;
                        pixels.push(y * w + x);
                    }
                }
            }
            let mut edge_pts = Vec::new();
            let mut row_ext = vec![(u32::MAX, 0u32); h];
            for &i in &pixels {
                let (x, y) = (i % w, i / w);
                let edge = x == 0 || y == 0 || x + 1 == w || y + 1 == h
                    || !mask[i - 1] || !mask[i + 1] || !mask[i - w] || !mask[i + w];
                if edge {
                    let (fx, fy) = (x as f32, y as f32);
                    edge_pts.extend([(fx, fy), (fx + 1.0, fy), (fx, fy + 1.0), (fx + 1.0, fy + 1.0)]);
                }
                row_ext[y].0 = row_ext[y].0.min(x as u32);
                row_ext[y].1 = row_ext[y].1.max(x as u32);
            }
            let mut ext_pts = Vec::new();
            for (y, &(lo, hi)) in row_ext.iter().enumerate() {
                if lo <= hi {
                    let (x0, x1, fy) = (lo as f32, (hi + 1) as f32, y as f32);
                    ext_pts.extend([(x0, fy), (x1, fy), (x0, fy + 1.0), (x1, fy + 1.0)]);
                }
            }
            let hull_edge = convex_hull(&mut edge_pts);
            let hull_ext = convex_hull(&mut ext_pts);
            assert_eq!(hull_ext, hull_edge, "row-extremes hull mismatch trial={trial}");
        }
    }

    // 4. All `crate::simd_img` kernels bit-exact with pre/post canary guards
    {
        use crate::simd_img::*;
        for &hw in &[1usize, 3, 7, 8, 9, 15, 16, 17, 31, 32, 33, 67, 131] {
            let half: Vec<u8> = (0..hw).map(|_| (rng.next_u32() & 0xff) as u8).collect();
            if hw >= 16 {
                assert_eq!(sum_u8_16(&half[..16]), sum_u8_16_scalar(&half[..16]));
            }

            let bw = hw.div_ceil(16).max(2);
            let bg0 = rng.vec_f32(bw, 0.0, 255.0);
            let bg1 = rng.vec_f32(bw, 0.0, 255.0);
            let mut x0s = vec![0u32; hw];
            let mut x1s = vec![0u32; hw];
            let mut txs = vec![0.0f32; hw];
            for x in 0..hw {
                let fx = ((x as f32 + 0.5) / 16.0 - 0.5).clamp(0.0, (bw - 1) as f32);
                let x0 = fx as usize;
                x0s[x] = x0 as u32;
                x1s[x] = (x0 + 1).min(bw - 1) as u32;
                txs[x] = fx - x0 as f32;
            }
            let ty = 0.3125f32;
            let mut ref_diff = vec![0.0f32; hw];
            marks_diff_row_scalar(&half, &bg0, &bg1, &x0s, &x1s, &txs, ty, &mut ref_diff);
            let mut got_diff = CanaryF32::new(hw, 1);
            marks_diff_row(&half, &bg0, &bg1, &x0s, &x1s, &txs, ty, got_diff.payload_mut());
            got_diff.check_canaries(&format!("marks_diff hw={hw}"));
            for (i, &r) in ref_diff.iter().enumerate() {
                assert_eq!(got_diff.payload()[i].to_bits(), r.to_bits(), "marks_diff bit-exact hw={hw} i={i}");
            }

            let mut ref_mask = vec![0u8; hw];
            abs_gt_mask_f32_scalar(&ref_diff, 12.5, &mut ref_mask);
            let mut got_mask = vec![CANARY_U8; GUARD + hw + GUARD];
            abs_gt_mask_f32(&ref_diff, 12.5, &mut got_mask[GUARD..GUARD + hw]);
            assert!(got_mask[..GUARD].iter().all(|&b| b == CANARY_U8));
            assert!(got_mask[GUARD + hw..].iter().all(|&b| b == CANARY_U8));
            assert_eq!(&got_mask[GUARD..GUARD + hw], &ref_mask[..]);

            for st in 0..=hw {
                assert_eq!(find_next_nonzero_u8(&ref_mask, st), find_next_nonzero_u8_scalar(&ref_mask, st));
            }

            for &dark in &[false, true] {
                for &thr in &[0u8, 1, 127, 128, 254, 255] {
                    assert_eq!(count_ink_row(&half, thr, dark), count_ink_row_scalar(&half, thr, dark));
                    let mut ref_or = vec![0u8; hw];
                    or_ink_row_scalar(&half, thr, dark, &mut ref_or);
                    let mut got_or = vec![CANARY_U8; GUARD + hw + GUARD];
                    got_or[GUARD..GUARD + hw].fill(0);
                    or_ink_row(&half, thr, dark, &mut got_or[GUARD..GUARD + hw]);
                    assert!(got_or[..GUARD].iter().all(|&b| b == CANARY_U8));
                    assert!(got_or[GUARD + hw..].iter().all(|&b| b == CANARY_U8));
                    assert_eq!(&got_or[GUARD..GUARD + hw], &ref_or[..]);
                }
            }

            let s_got = sum_f32_slice(&ref_diff);
            let s_ref = sum_f32_slice_scalar(&ref_diff);
            assert!((s_got - s_ref).abs() <= 1e-3 + 1e-5 * s_ref.abs(), "sum_f32_slice hw={hw}: {s_got} vs {s_ref}");
        }

        // sample_gray_row_interior bit-exactness with canaries
        let (gw, gh) = (128usize, 96usize);
        let gray: Vec<u8> = (0..gw * gh).map(|_| (rng.next_u32() & 0xff) as u8).collect();
        for &cw in &[1usize, 7, 8, 15, 31, 67] {
            let top_x: Vec<f32> = (0..cw).map(|i| 4.5 + i as f32 * 1.4).collect();
            let top_y: Vec<f32> = (0..cw).map(|i| 3.25 + (i % 7) as f32 * 0.3).collect();
            let dx: Vec<f32> = (0..cw).map(|i| (i % 5) as f32 * 0.1 - 0.2).collect();
            let dy: Vec<f32> = (0..cw).map(|_| 18.75).collect();
            let t = 0.37f32;
            let mut ref_row = vec![0u8; cw];
            sample_gray_row_interior_scalar(&gray, gw, &top_x, &top_y, &dx, &dy, t, &mut ref_row);
            let mut got_row = vec![CANARY_U8; GUARD + cw + GUARD];
            sample_gray_row_interior(&gray, gw, &top_x, &top_y, &dx, &dy, t, &mut got_row[GUARD..GUARD + cw]);
            assert!(got_row[..GUARD].iter().all(|&b| b == CANARY_U8));
            assert!(got_row[GUARD + cw..].iter().all(|&b| b == CANARY_U8));
            assert_eq!(&got_row[GUARD..GUARD + cw], &ref_row[..], "sample_gray_row_interior cw={cw}");
        }
    }
}

// ---------- 8. Zero-Spill DW3x3->FFN, DualCT AVX2, Rolling StemV6, Direct Resize, Blank ----------

#[test]
fn checkasm_stem_ffn_dual_ct_canaries() {
    let mut rng = Rng::new(3030);
    let pool = EnginePool::new(4);
    let mut scratch = vec![
        ThreadScratch::default(),
        ThreadScratch::default(),
        ThreadScratch::default(),
        ThreadScratch::default(),
    ];

    // 1. `dw3x3_row_range` (zero-spill `dw3x3_interior_s1_plain_avx2` + stride-2 + sub-ranges) vs scalar oracle
    for &(h, w, c, sh, sw, act) in &[
        (9usize, 37usize, 48usize, 1usize, 1usize, Activation::None),
        (10, 34, 96, 2, 2, Activation::None),
        (8, 29, 19, 1, 1, Activation::Relu), // prime odd C
        (6, 25, 64, 2, 1, Activation::None),
    ] {
        let out_h = h.div_ceil(sh);
        let out_w = w.div_ceil(sw);
        let inp = rng.vec_f32(h * w * c, -1.0, 1.0);
        let dw_w = rng.vec_f32(c * 9, -0.4, 0.4);
        let dw_b = rng.vec_f32(c, -0.2, 0.2);
        let dw = DwWeights::from_oihw(&dw_w, Some(&dw_b), c, 3, 3);
        for oy in [0, out_h / 2, out_h - 1] {
            for &(x0, x1) in &[(0usize, out_w), (0, (out_w / 2).max(1)), (1.min(out_w - 1), out_w)] {
                let len = (x1 - x0) * c;
                let mut got = CanaryF32::new(len, 1);
                let mut expected = vec![0.0f32; len];
                unsafe {
                    dw3x3_row_range(inp.as_ptr(), h, w, &dw, sh, sw, oy, x0, x1, got.payload_mut().as_mut_ptr(), act, None);
                    dw3x3_row_range_scalar(inp.as_ptr(), h, w, &dw, sh, sw, oy, x0, x1, expected.as_mut_ptr(), act, None);
                }
                let ctx = format!("dw3x3_range {h}x{w}x{c} s={sh}x{sw} oy={oy} x={x0}..{x1}");
                got.check_canaries(&ctx);
                assert_close(got.payload(), &expected, 3e-5, 3e-5, &ctx);
            }
        }
    }

    // 2. Fused single-pass `dw3x3_ffn_fused_par` & `dw3x3_ffn_fused_single` across all `mc_eff` regimes (96/72/48),
    //    wide vs narrow `out_w`, stride 1x1 / 2x2 / 2x1, residual on/off, GAP on/off.
    type FusedCase = (usize, usize, usize, usize, usize, usize, usize, bool, bool);
    let fused_cases: [FusedCase; 5] = [
        // (in_h, in_w, c_in, c_exp, c_out, sh, sw, has_res, want_gap)
        (5, 110, 48, 96, 48, 1, 1, true, true),    // wide out_w >= 96, mc_eff=96
        (10, 14, 96, 384, 192, 2, 2, false, false), // narrow out_w < 72, mc_eff=72, DownBlock
        (4, 62, 192, 512, 192, 1, 1, true, true),   // wide out_w >= 48, mc_eff=48
        (6, 30, 192, 384, 192, 2, 1, true, false),  // rec stride (2,1)
        (7, 11, 19, 32, 19, 1, 1, true, true),      // prime odd c_in
    ];
    for &(in_h, in_w, c_in, c_exp, c_out, sh, sw, has_res, want_gap) in &fused_cases {
        let out_h = in_h.div_ceil(sh);
        let out_w = in_w.div_ceil(sw);
        let inp = rng.vec_f32(in_h * in_w * c_in, -0.8, 0.8);
        let dw_w = rng.vec_f32(c_in * 9, -0.3, 0.3);
        let dw_b = rng.vec_f32(c_in, -0.2, 0.2);
        let dw = DwWeights::from_oihw(&dw_w, Some(&dw_b), c_in, 3, 3);
        let w1 = rng.vec_f32(c_in * c_exp, -0.25, 0.25);
        let b1 = rng.vec_f32(c_exp, -0.15, 0.15);
        let w2 = rng.vec_f32(c_exp * c_out, -0.25, 0.25);
        let b2 = rng.vec_f32(c_out, -0.15, 0.15);
        let pw1 = PackedB::from_matmul_kn(&w1, c_in, c_exp, PanelWidth::auto(c_exp));
        let pw2 = PackedB::from_matmul_kn(&w2, c_exp, c_out, PanelWidth::auto_kn(c_exp, c_out));

        // Unfused scalar oracle: DW -> PW1+GELU -> PW2+ResAdd (+GAP)
        let m = out_h * out_w;
        let mut dw_ref = vec![0.0f32; m * c_in];
        dw_conv_nhwc_scalar(&inp, in_h, in_w, &dw, sh, sw, 1, 1, out_h, out_w, &mut dw_ref, Activation::None, None);
        let mut hid_ref = vec![0.0f32; m * c_exp];
        let mut out_ref = vec![0.0f32; m * c_out];
        let mut gap_ref = vec![0.0f32; c_out];
        unsafe {
            gemm_packed_tile_scalar(dw_ref.as_ptr(), c_in, &pw1, hid_ref.as_mut_ptr(), c_exp, m, Epilogue::bias_act(Some(&b1), Activation::Gelu));
            gemm_packed_tile_scalar(
                hid_ref.as_ptr(),
                c_exp,
                &pw2,
                out_ref.as_mut_ptr(),
                c_out,
                m,
                Epilogue {
                    bias: Some(&b2),
                    se_scale: None,
                    residual: has_res.then_some((dw_ref.as_ptr(), c_in)),
                    act: Activation::None,
                    gap_acc: want_gap.then_some(gap_ref.as_mut_ptr()),
                },
            );
        }
        for g in &mut gap_ref {
            *g /= m as f32;
        }

        let mut out_par = CanaryF32::new(m * c_out, 2);
        let mut gap_par = CanaryF32::new_filled(&vec![0.0; c_out], 1);
        dw3x3_ffn_fused_par(
            &pool,
            &inp,
            in_h,
            in_w,
            &dw,
            sh,
            sw,
            &pw1,
            &b1,
            Activation::Gelu,
            &pw2,
            &b2,
            has_res,
            out_par.payload_mut(),
            want_gap.then_some(gap_par.payload_mut()),
            &mut scratch,
        );
        let ctx = format!("dw3x3_ffn_par {in_h}x{in_w} {c_in}->{c_exp}->{c_out} s={sh}x{sw}");
        out_par.check_canaries(&ctx);
        assert_close(out_par.payload(), &out_ref, 5e-5, 5e-5, &ctx);
        if want_gap {
            gap_par.check_canaries(&format!("{ctx} gap"));
            assert_close(gap_par.payload(), &gap_ref, 5e-5, 5e-5, &format!("{ctx} gap"));
        }

        let mut out_s = CanaryF32::new(m * c_out, 3);
        dw3x3_ffn_fused_single(
            &inp,
            in_h,
            in_w,
            &dw,
            sh,
            sw,
            &pw1,
            &b1,
            Activation::Gelu,
            &pw2,
            &b2,
            has_res,
            out_s.payload_mut(),
            &mut scratch[0],
        );
        out_s.check_canaries(&format!("dw3x3_ffn_single {in_h}x{in_w}"));
        assert_close(out_s.payload(), &out_ref, 5e-5, 5e-5, &format!("dw3x3_ffn_single {in_h}x{in_w}"));
    }

    // 3. Fused AVX2 `DualConvTranspose::run_row` vs `DualConvTranspose::run_row_scalar` across even, odd, and multi-chunk (>32) w4 and c_head=16,24,17
    for &c_head in &[16usize, 24usize, 17usize] {
        for &w4 in &[1usize, 2, 3, 7, 16, 33, 67] {
            let h4 = 3usize;
            let inp = rng.vec_f32(h4 * w4 * c_head, -1.0, 1.0);
            let w1 = rng.vec_f32(c_head * c_head * 4, -0.3, 0.3);
            let b1 = rng.vec_f32(c_head, -0.2, 0.2);
            let w2 = rng.vec_f32(c_head * 4, -0.4, 0.4);
            let b2 = -0.135f32;
            let dct = DualConvTranspose::new(&w1, &b1, &w2, b2, c_head);

            let (h, w) = (h4 * 4, w4 * 4);
            let mut prob_got = CanaryF32::new(h * w, 1);
            let mut prob_ref = vec![0.0f32; h * w];
            let mut mid = vec![0.0f32; w4 * 4 * c_head];
            let mut out4 = vec![0.0f32; w4 * 16];
            for oy in 0..h4 {
                unsafe {
                    dct.run_row(inp.as_ptr().add(oy * w4 * c_head), w4, oy, w, prob_got.payload_mut().as_mut_ptr(), mid.as_mut_ptr(), out4.as_mut_ptr());
                    dct.run_row_scalar(inp.as_ptr().add(oy * w4 * c_head), w4, oy, w, prob_ref.as_mut_ptr(), mid.as_mut_ptr(), out4.as_mut_ptr());
                }
            }
            let ctx = format!("dual_ct_avx2 c_head={c_head} w4={w4}");
            prob_got.check_canaries(&ctx);
            assert_close(prob_got.payload(), &prob_ref, 2e-5, 2e-5, &ctx);
        }
    }

    // 4. Rolling-ring `StemV6::run_strip_from_image` (zero `rgb` buffer, both ResizePlan::Down & ResizePlan::Up,
    //    opaque & semi-transparent pixels) vs `resize_rgb` + LUT + `StemV6::run_strip_from_f32`!
    {
        let make_conv = |rng: &mut Rng, ic: usize, oc: usize, kh: usize, kw: usize| -> DenseConv {
            let w = rng.vec_f32(oc * ic * kh * kw, -0.25, 0.25);
            let b = rng.vec_f32(oc, -0.1, 0.1);
            DenseConv {
                w: PackedB::from_conv_oihw(&w, oc, ic, kh, kw, PanelWidth::auto_kn(ic * kh * kw, oc)),
                bias: Some(AlignedBuf::from_slice(&b)),
                oc,
            }
        };
        let stem = StemV6 {
            conv0: make_conv(&mut rng, 3, 24, 3, 3),
            conv1: make_conv(&mut rng, 24, 12, 2, 2),
            conv2: make_conv(&mut rng, 12, 24, 2, 2),
            conv3: make_conv(&mut rng, 48, 24, 3, 3),
            conv4: make_conv(&mut rng, 24, 48, 1, 1),
        };
        const MEAN: [f32; 3] = [0.485, 0.456, 0.406];
        const STD: [f32; 3] = [0.229, 0.224, 0.225];
        let mut lut = [[0.0f32; 256]; 3];
        for c in 0..3 {
            for (v, slot) in lut[c].iter_mut().enumerate() {
                *slot = (v as f32 / 255.0 - MEAN[c]) / STD[c];
            }
        }
        // Test Down (150x110 -> 96x64) and Up (40x30 -> 64x64) with both opaque and alpha pixels!
        for &(src_w, src_h, dst_w, dst_h, has_alpha) in &[
            (150u32, 110u32, 96usize, 64usize, false),
            (150, 110, 96, 64, true),
            (40, 30, 64, 64, false),
            (40, 30, 64, 64, true),
        ] {
            let mut rgba = vec![255u8; (src_w * src_h * 4) as usize];
            for (i, px) in rgba.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                px[0] = (rng.next_u32() & 0xff) as u8;
                px[1] = (rng.next_u32() & 0xff) as u8;
                px[2] = (rng.next_u32() & 0xff) as u8;
                px[3] = if has_alpha && i % 17 == 0 { (rng.next_u32() & 0xff) as u8 } else { 255 };
            }
            let img = ImageRef::new(&rgba, src_w, src_h, src_w as usize * 4).unwrap();
            let rgb = img.resize_rgb(dst_w as u32, dst_h as u32);
            let mut f32_in = vec![0.0f32; dst_h * dst_w * 3];
            for (i, p) in rgb.iter().enumerate() {
                f32_in[i * 3] = lut[0][p[2] as usize];
                f32_in[i * 3 + 1] = lut[1][p[1] as usize];
                f32_in[i * 3 + 2] = lut[2][p[0] as usize];
            }
            let (h4, w4, c1) = (dst_h / 4, dst_w / 4, 48usize);
            let mut out_ref = vec![0.0f32; h4 * w4 * c1];
            unsafe {
                stem.run_strip_from_f32(f32_in.as_ptr(), dst_h, dst_w, 0, h4, out_ref.as_mut_ptr(), &mut scratch[0]);
            }
            let mut out_got = CanaryF32::new(h4 * w4 * c1, 2);
            let plan = ResizePlan::new(src_w, src_h, dst_w, dst_h);
            // Split into 2 strips to test cross-strip Y-halo boundary!
            let mid_y = h4 / 2;
            unsafe {
                stem.run_strip_from_image(img, &plan, &lut, dst_h, dst_w, 0, mid_y, out_got.payload_mut().as_mut_ptr(), &mut scratch[0]);
                stem.run_strip_from_image(img, &plan, &lut, dst_h, dst_w, mid_y, h4, out_got.payload_mut().as_mut_ptr(), &mut scratch[1]);
            }
            let ctx = format!("stem_img {src_w}x{src_h}->{dst_w}x{dst_h} alpha={has_alpha}");
            out_got.check_canaries(&ctx);
            assert_close(out_got.payload(), &out_ref, 3e-5, 3e-5, &ctx);
        }
    }

    // 5. New `simd_img` direct-resize kernels bit-exactness with pre/post canaries
    {
        use crate::simd_img::*;
        let mut lut = [[0.0f32; 256]; 3];
        for (c, row) in lut.iter_mut().enumerate() {
            for (v, slot) in row.iter_mut().enumerate() {
                *slot = v as f32 * 0.01 - c as f32;
            }
        }
        for &w in &[1usize, 2, 7, 8, 9, 15, 16, 17, 31, 32, 37] {
            let mut row0 = vec![255u8; w * 4];
            let mut row1 = vec![255u8; w * 4];
            for i in 0..w {
                for b in 0..3 {
                    row0[i * 4 + b] = (rng.next_u32() & 0xff) as u8;
                    row1[i * 4 + b] = (rng.next_u32() & 0xff) as u8;
                }
            }
            assert_eq!(rgba_row_is_opaque(&row0, w), rgba_row_is_opaque_scalar(&row0, w));
            let mut row_alpha = row0.clone();
            row_alpha[(w - 1) * 4 + 3] = 200;
            assert_eq!(rgba_row_is_opaque(&row_alpha, w), rgba_row_is_opaque_scalar(&row_alpha, w));

            let rows: [&[u8]; 2] = [&row0, &row1];
            let mut sum_ref = vec![[0u32; 4]; w];
            let mut sum_got = vec![[0xDEAD_BEEFu32; 4]; GUARD + w + GUARD];
            accumulate_rgba_rows_rgb_scalar(&rows, w, &mut sum_ref);
            accumulate_rgba_rows_rgb(&rows, w, &mut sum_got[GUARD..GUARD + w]);
            assert!(sum_got[..GUARD].iter().all(|&x| x == [0xDEAD_BEEF; 4]));
            assert!(sum_got[GUARD + w..].iter().all(|&x| x == [0xDEAD_BEEF; 4]));
            assert_eq!(&sum_got[GUARD..GUARD + w], &sum_ref[..], "accumulate_rgba w={w}");

            let mut x0s = vec![0u32; w];
            let mut x1s = vec![0u32; w];
            let mut txs = vec![0.0f32; w];
            for x in 0..w {
                let fx = (x as f32 * 0.73).min((w - 1) as f32);
                let x0 = fx.floor() as u32;
                x0s[x] = x0;
                x1s[x] = (x0 + 1).min((w - 1) as u32);
                txs[x] = fx - x0 as f32;
            }
            let mut ref_bgr = vec![0.0f32; w * 3];
            let mut got_bgr = CanaryF32::new(w * 3, 1);
            bilinear_opaque_bgr_nhwc_row_scalar(&row0, &row1, &x0s, &x1s, &txs, 0.37, &lut, &mut ref_bgr);
            row1.insert(0, 0);
            bilinear_opaque_bgr_nhwc_row(&row0, &row1[1..], &x0s, &x1s, &txs, 0.37, &lut, got_bgr.payload_mut());
            got_bgr.check_canaries(&format!("bilinear_bgr w={w}"));
            for (i, &rv) in ref_bgr.iter().enumerate() {
                assert_eq!(got_bgr.payload()[i].to_bits(), rv.to_bits(), "bilinear_bgr bit-exact w={w} i={i}");
            }
        }
    }

    // 6. Early-exit `GrayImage::is_blank` exact equivalence vs `!marks().could_be_text()`
    {
        let (w, h) = (400u32, 520u32);
        let px_per_mm = 300.0 / 25.4;
        let is_blank_oracle = |g: &GrayImage| g.marks(px_per_mm).is_none_or(|m| !m.could_be_text());
        // (a) pure white blank
        let blank = GrayImage { data: vec![248u8; (w * h) as usize], width: w, height: h };
        assert_eq!(blank.is_blank(px_per_mm), is_blank_oracle(&blank));
        assert!(blank.is_blank(px_per_mm));

        // (b) margin-only dark streak (must still be blank!)
        let mut margin = blank.data.clone();
        for y in 20..200 {
            for x in 0..10 {
                margin[y * w as usize + x] = 20;
            }
        }
        let g_margin = GrayImage { data: margin, width: w, height: h };
        assert_eq!(g_margin.is_blank(px_per_mm), is_blank_oracle(&g_margin));

        // (c) synthetic interior text glyphs (must NOT be blank!)
        let mut text = blank.data.clone();
        for glyph in 0..8 {
            let gx = 90 + glyph * 24;
            for y in 180..210 {
                for x in gx..gx + 10 {
                    text[y * w as usize + x] = 30;
                }
            }
        }
        let g_text = GrayImage { data: text, width: w, height: h };
        assert_eq!(g_text.is_blank(px_per_mm), is_blank_oracle(&g_text));
        assert!(!g_text.is_blank(px_per_mm));
    }

    // 7. Dekker `EnginePool` rapid consecutive dispatches (zero dropped tasks, zero deadlocks)
    {
        use std::sync::atomic::{AtomicUsize, Ordering};
        for iter in 0..32usize {
            let n = 17 + (iter % 23);
            let sum = AtomicUsize::new(0);
            pool.par_for(n, |_tid, i| {
                sum.fetch_add(i + 1, Ordering::Relaxed);
            });
            assert_eq!(sum.load(Ordering::Relaxed), n * (n + 1) / 2);
        }
    }
}
