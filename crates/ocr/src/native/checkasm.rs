//! Permanent `checkasm`-style verification suite for all native SIMD and inline ASM kernels.
//!
//! Every kernel is verified against its portable scalar oracle across adversarial dimensions,
//! edge tiles, unaligned pointers, and explicit pre/post output buffer canary guards proving
//! zero out-of-bounds writes.

use crate::image::{downsample2x2_row_scalar, rgba_to_gray_row_scalar, GrayImage, ImageRef, ResizePlan};
use crate::native::blocks::{DenseConv, StemInput, StemV6};
use crate::native::conv::{
    compute_dw_gap_exact, compute_fused_lat_dw_gap_exact,
    conv_dense_nhwc_scalar, conv_dense_row, dw3x3_ffn_fused, dw3x3_row_range, dw_conv_nhwc,
    dw_conv_nhwc_scalar, dw_conv_row_xrange_scalar, dw_then_pw_se_fused, ffn_fused,
    fused_lat_up2_pan_head, lateral_se_plus_up2_fused, layernorm_rows, layernorm_rows_scalar,
    maxpool2x2_same_upper_row_ext, maxpool2x2_same_upper_row_scalar_ext, svtr_mha_head_from_qkv,
    DualConvTranspose, DwWeights, FfnSpec,
};
use crate::native::gemm::{
    ctc_argmax_cond_softmax, gemm_packed_multi_k, gemm_packed_multi_k_scalar, gemm_packed_tile,
    gemm_packed_tile_scalar, has_avx2_fma, Activation, Epilogue, PackedB, PanelWidth,
};
use crate::native::math::{
    erf_scalar, gelu_scalar, sigmoid_scalar, softmax_inplace, softmax_inplace_scalar,
};
use crate::native::pool::{AlignedBuf, EnginePool, ThreadScratch};
use crate::native::rec::{crop_line_nhwc, crop_line_nhwc_scalar};
use crate::paddle::{convex_hull, quad_mean_score, quad_mean_score_scalar, region_from_pixels_fast, Strip};
use crate::types::{Point, Quad};

// ---------- Deterministic PRNG & Generic Canary Buffer ----------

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
    fn vec_u8(&mut self, n: usize) -> Vec<u8> {
        (0..n).map(|_| (self.next_u32() & 0xff) as u8).collect()
    }
    fn random_rgba(&mut self, pixels: usize, alpha_stride: usize) -> Vec<u8> {
        let mut rgba = vec![255u8; pixels * 4];
        for (i, px) in rgba.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            px[0] = (self.next_u32() & 0xff) as u8;
            px[1] = (self.next_u32() & 0xff) as u8;
            px[2] = (self.next_u32() & 0xff) as u8;
            px[3] = if alpha_stride > 0 && i % alpha_stride == 0 { (self.next_u32() & 0xff) as u8 } else { 255 };
        }
        rgba
    }
}

const GUARD: usize = 64;
const CANARY_F32_BITS: u32 = 0x7FC0_DEAD; // distinct quiet NaN sentinel

trait CanaryVal: Copy {
    const SENTINEL: Self;
    fn is_sentinel(self) -> bool;
}

impl CanaryVal for f32 {
    const SENTINEL: Self = f32::from_bits(CANARY_F32_BITS);
    fn is_sentinel(self) -> bool { self.to_bits() == CANARY_F32_BITS }
}
impl CanaryVal for u8 {
    const SENTINEL: Self = 0xA5;
    fn is_sentinel(self) -> bool { self == Self::SENTINEL }
}
impl CanaryVal for u32 {
    const SENTINEL: Self = 0xDEAD_BEEF;
    fn is_sentinel(self) -> bool { self == Self::SENTINEL }
}
impl CanaryVal for [u32; 4] {
    const SENTINEL: Self = [0xDEAD_BEEF; 4];
    fn is_sentinel(self) -> bool { self == Self::SENTINEL }
}

struct CanaryBuf<T: CanaryVal> {
    buf: Vec<T>,
    offset: usize,
    len: usize,
}

impl<T: CanaryVal> CanaryBuf<T> {
    fn new(len: usize, unalign: usize) -> Self {
        let offset = GUARD + unalign;
        CanaryBuf { buf: vec![T::SENTINEL; offset + len + GUARD], offset, len }
    }
    fn new_filled(data: &[T], unalign: usize) -> Self {
        let mut c = Self::new(data.len(), unalign);
        c.payload_mut().copy_from_slice(data);
        c
    }
    fn new_val(len: usize, unalign: usize, val: T) -> Self {
        let mut c = Self::new(len, unalign);
        c.payload_mut().fill(val);
        c
    }
    fn payload(&self) -> &[T] { &self.buf[self.offset..self.offset + self.len] }
    fn payload_mut(&mut self) -> &mut [T] { &mut self.buf[self.offset..self.offset + self.len] }
    fn check_canaries(&self, ctx: &str) {
        for (i, &v) in self.buf[..self.offset].iter().enumerate() {
            assert!(v.is_sentinel(), "{ctx}: pre-canary clobbered at {i}");
        }
        for (i, &v) in self.buf[self.offset + self.len..].iter().enumerate() {
            assert!(v.is_sentinel(), "{ctx}: post-canary clobbered at {i}");
        }
    }
}

fn assert_close(actual: &[f32], expected: &[f32], atol: f32, rtol: f32, ctx: &str) {
    assert_eq!(actual.len(), expected.len(), "{ctx}: len mismatch");
    for (i, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
        let diff = (a - e).abs();
        let tol = atol + rtol * e.abs();
        assert!(diff <= tol && a.is_finite(), "{ctx}: idx {i}: actual={a} expected={e} diff={diff} tol={tol}");
    }
}

unsafe fn add_nearest_2x_row_scalar(f_row: *mut f32, fw: usize, c_row: *const f32, cw: usize, c: usize) {
    for fx in 0..fw {
        let (fp, cp) = unsafe { (f_row.add(fx * c), c_row.add((fx / 2).min(cw - 1) * c)) };
        for ch in 0..c {
            unsafe { *fp.add(ch) += *cp.add(ch) };
        }
    }
}

fn ffn_scalar_oracle(
    inp: &[f32],
    m: usize,
    c_in: usize,
    se: Option<&[f32]>,
    ffn: FfnSpec<'_>,
    want_gap: bool,
) -> (Vec<f32>, Vec<f32>) {
    let (c_exp, c_out) = (ffn.pw1.n, ffn.pw2.n);
    let x_mid: Vec<f32> = if let Some(s) = se {
        (0..m).flat_map(|r| (0..c_in).map(move |c| inp[r * c_in + c] * s[c])).collect()
    } else {
        inp.to_vec()
    };
    let mut hid = vec![0.0f32; m * c_exp];
    let mut out = vec![0.0f32; m * c_out];
    let mut gap = vec![0.0f32; c_out];
    unsafe {
        gemm_packed_tile_scalar(x_mid.as_ptr(), c_in, ffn.pw1, hid.as_mut_ptr(), c_exp, m, Epilogue::bias_act(Some(ffn.b1), ffn.act1));
        gemm_packed_tile_scalar(
            hid.as_ptr(), c_exp, ffn.pw2, out.as_mut_ptr(), c_out, m,
            Epilogue {
                bias: Some(ffn.b2), se_scale: None,
                residual: ffn.has_res.then_some((x_mid.as_ptr(), c_in)),
                act: Activation::None,
                gap_acc: want_gap.then_some(gap.as_mut_ptr()),
            },
        );
    }
    if want_gap {
        for g in &mut gap { *g /= m as f32; }
    }
    (out, gap)
}

// ---------- 1. GEMM 6x16 & 4x24 Inline ASM + Epilogue + Multi-K + Stride Gaps + Canaries ----------

#[allow(clippy::too_many_arguments)]
fn check_gemm_case(
    a_ptr: *const f32,
    lda: usize,
    packed: &PackedB,
    m: usize,
    ldc: usize,
    unalign_c: usize,
    bias: Option<&[f32]>,
    se: Option<&[f32]>,
    res: Option<&[f32]>,
    in_place: bool,
    act: Activation,
    use_gap: bool,
    tol: f32,
    ctx: &str,
) {
    let n = packed.n;
    let mut out_a = if in_place { CanaryBuf::new_filled(res.unwrap(), unalign_c) } else { CanaryBuf::new(m * ldc, unalign_c) };
    let mut out_ref = vec![0.0f32; m * ldc];
    let mut gap_a = CanaryBuf::new_val(n, 1, 0.0f32);
    let mut gap_ref = vec![0.0f32; n];
    let dst = out_a.payload_mut().as_mut_ptr();
    let res_ptr_a = res.map(|r| (if in_place { dst.cast_const() } else { r.as_ptr() }, ldc));
    let res_ptr_ref = res.map(|r| (r.as_ptr(), ldc));
    unsafe {
        gemm_packed_tile(a_ptr, lda, packed, dst, ldc, m, Epilogue { bias, se_scale: se, residual: res_ptr_a, act, gap_acc: use_gap.then_some(gap_a.payload_mut().as_mut_ptr()) });
        gemm_packed_tile_scalar(a_ptr, lda, packed, out_ref.as_mut_ptr(), ldc, m, Epilogue { bias, se_scale: se, residual: res_ptr_ref, act, gap_acc: use_gap.then_some(gap_ref.as_mut_ptr()) });
    }
    out_a.check_canaries(ctx);
    gap_a.check_canaries(ctx);
    for r in 0..m {
        assert_close(&out_a.payload()[r * ldc..r * ldc + n], &out_ref[r * ldc..r * ldc + n], tol, tol, ctx);
        if !in_place {
            for g in n..ldc {
                assert!(out_a.payload()[r * ldc + g].is_sentinel(), "{ctx}: stride gap clobbered at row={r} col={g}");
            }
        }
    }
    if use_gap {
        assert_close(gap_a.payload(), &gap_ref, 5e-5, 5e-5, ctx);
    }
}

#[test]
fn checkasm_gemm_asm_6x16_and_4x24_adversarial() {
    let mut rng = Rng::new(101);
    let ms = [1usize, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13];
    let ns = [1usize, 3, 7, 15, 16, 17, 23, 24, 25, 31, 33, 48, 96, 120];
    let ks = [1usize, 2, 3, 4, 5, 7, 9, 13, 24, 37, 120, 384, 773];

    for panel in [PanelWidth::N16, PanelWidth::N24] {
        let nr = panel.nr();
        for &k in &ks {
            for &n in &ns {
                let w = rng.vec_f32(k * n, -0.5, 0.5);
                let packed = PackedB::from_matmul_kn(&w, k, n, panel);
                let bias = rng.vec_f32(n, -0.3, 0.3);
                let se = rng.vec_f32(n, 0.5, 1.5);

                for &m in &ms {
                    if k >= 384 && !matches!(m, 1 | 4 | 5 | 6 | 7 | 13) { continue; }
                    let (lda, ldc) = (k + (m % 3), n + (k % 5));
                    let a_buf = CanaryBuf::new_filled(&rng.vec_f32(m * lda, -1.0, 1.0), (m + n) % 4);
                    let res_buf = CanaryBuf::new_filled(&rng.vec_f32(m * ldc, -0.5, 0.5), (n + 1) % 4);
                    let act = match (m + n + k) % 6 {
                        0 => Activation::None, 1 => Activation::Relu, 2 => Activation::Gelu,
                        3 => Activation::Silu, 4 => Activation::Sigmoid, _ => Activation::HardSwish { alpha: 1.0 / 6.0, beta: 0.5 },
                    };
                    let ctx = format!("gemm {panel:?} m={m} n={n} k={k} act={act:?}");
                    check_gemm_case(
                        a_buf.payload().as_ptr(), lda, &packed, m, ldc, (m + k) % 4,
                        ((m + k) % 2 == 0).then_some(bias.as_slice()),
                        ((n + k) % 3 == 0).then_some(se.as_slice()),
                        ((m + n) % 2 == 1).then_some(res_buf.payload()),
                        false, act, (m + n + k) % 4 == 0, 2e-5, &ctx,
                    );
                }
            }
        }

        // Extended fused ASM epilogue matrix (bias/res/in-place/act, multi-KC K=385,768,773, m=49) + scale_cols_into
        for &n in &[nr, nr * 2, nr * 3, 19, 37] {
            for &k in &[13usize, 128, 385, 768, 773] {
                let w = rng.vec_f32(k * n, -0.4, 0.4);
                let packed = PackedB::from_matmul_kn(&w, k, n, panel);
                let scale = rng.vec_f32(n, 0.5, 1.8);
                let mut scaled = PackedB::empty();
                packed.scale_cols_into(&scale, &mut scaled);
                let a_sc = rng.vec_f32(7 * k, -1.0, 1.0);
                let mut out_sc = CanaryBuf::new(7 * n, 1);
                let mut out_ref = vec![0.0f32; 7 * n];
                unsafe {
                    gemm_packed_tile(a_sc.as_ptr(), k, &scaled, out_sc.payload_mut().as_mut_ptr(), n, 7, Epilogue::bias_act(None, Activation::None));
                    gemm_packed_tile_scalar(a_sc.as_ptr(), k, &packed, out_ref.as_mut_ptr(), n, 7, Epilogue { bias: None, se_scale: Some(&scale), residual: None, act: Activation::None, gap_acc: None });
                }
                out_sc.check_canaries("scale_cols");
                assert_close(out_sc.payload(), &out_ref, 5e-5, 5e-5, "scale_cols");

                if n % nr != 0 || (k >= 385 && n > nr * 2) { continue; }
                let bias = rng.vec_f32(n, -0.3, 0.3);
                for &m in &[1usize, 2, 3, 4, 5, 6, 7, 10, 12, 14, 49] {
                    if k >= 768 && !matches!(m, 2 | 4 | 6 | 7 | 49) { continue; }
                    let ldc = n + 3;
                    let a_buf = CanaryBuf::new_filled(&rng.vec_f32(m * k, -0.8, 0.8), 1);
                    let res_init = rng.vec_f32(m * ldc, -0.5, 0.5);
                    for &(b, r, ip, act) in &[
                        (true, false, false, Activation::None), (false, false, false, Activation::None),
                        (true, false, false, Activation::Relu), (true, false, false, Activation::Gelu),
                        (true, true, false, Activation::None), (false, true, false, Activation::None),
                        (true, true, true, Activation::None), (true, true, false, Activation::Relu),
                    ] {
                        let ctx = format!("fused_asm {panel:?} m={m} n={n} k={k} b={b} r={r} ip={ip} act={act:?}");
                        check_gemm_case(
                            a_buf.payload().as_ptr(), k, &packed, m, ldc, 2,
                            b.then_some(bias.as_slice()), None, r.then_some(res_init.as_slice()),
                            ip, act, false, 5e-5, &ctx,
                        );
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
        for &n in &[panel.nr(), 48usize, 37usize] {
            for &nslices in &[1usize, 2, 3] {
                for &m in &[1usize, 4, 6, 11] {
                    let k_each = 15usize;
                    let packed = PackedB::from_matmul_kn(&rng.vec_f32(k_each * nslices * n, -0.4, 0.4), k_each * nslices, n, panel);
                    let bias = rng.vec_f32(n, -0.2, 0.2);
                    let a_slices: Vec<Vec<f32>> = (0..nslices).map(|_| rng.vec_f32(m * (k_each + 3), -1.0, 1.0)).collect();
                    let ptrs: Vec<_> = a_slices.iter().enumerate().map(|(i, v)| (v.as_ptr(), i * k_each, k_each)).collect();
                    let ldc = n + 3;
                    for act in [Activation::None, Activation::Relu] {
                        let (mut out_a, mut out_ref) = (CanaryBuf::new(m * ldc, 3), vec![0.0f32; m * ldc]);
                        let epi = Epilogue::bias_act(Some(&bias), act);
                        unsafe {
                            gemm_packed_multi_k(&ptrs, k_each + 3, &packed, out_a.payload_mut().as_mut_ptr(), ldc, m, epi);
                            gemm_packed_multi_k_scalar(&ptrs, k_each + 3, &packed, out_ref.as_mut_ptr(), ldc, m, epi);
                        }
                        let ctx = format!("multi_k {panel:?} n={n} ns={nslices} m={m} act={act:?}");
                        out_a.check_canaries(&ctx);
                        for r in 0..m {
                            assert_close(&out_a.payload()[r * ldc..r * ldc + n], &out_ref[r * ldc..r * ldc + n], 2e-5, 2e-5, &ctx);
                            assert!(out_a.payload()[r * ldc + n..(r + 1) * ldc].iter().all(|v| v.is_sentinel()), "{ctx}: gap");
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
    let erf_f64 = |x: f64| -> f64 {
        let t = 1.0 / (1.0 + 0.3275911 * x.abs());
        let poly = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
        x.signum() * (1.0 - poly * (-x * x).exp())
    };
    let mut xs: Vec<f32> = (-1000..=1000).map(|i| i as f32 * 0.01).collect();
    xs.extend_from_slice(&[-100.0, -88.0, -87.3, -20.0, -4.0, -0.0, 0.0, 1e-7, 4.0, 20.0, 80.0, 88.5, 88.72283, 88.72284, 89.0]);

    for &x in &xs {
        assert!((erf_scalar(x) - erf_f64(x as f64) as f32).abs() < 6e-7, "erf({x})");
        let g_ref = (0.5 * x as f64 * (1.0 + erf_f64(x as f64 / std::f64::consts::SQRT_2))) as f32;
        assert!((gelu_scalar(x) - g_ref).abs() < 2e-6 + 1e-6 * g_ref.abs(), "gelu({x})");
    }

    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        use crate::native::math::*;
        use std::arch::x86_64::*;
        unsafe {
            let check_vec8 = |v: __m256, chunk: &[f32], f_ref: fn(f32) -> f32, atol: f32, rtol: f32, name: &str| {
                let mut out = [0.0f32; 8];
                _mm256_storeu_ps(out.as_mut_ptr(), v);
                for j in 0..8 {
                    let r = f_ref(chunk[j]);
                    if r.is_infinite() { assert_eq!(out[j], r, "{name}"); }
                    else { assert!((out[j] - r).abs() <= atol + rtol * r.abs(), "{name}({}) got {} ref {r}", chunk[j], out[j]); }
                }
            };
            for chunk in xs.as_chunks::<8>().0 {
                let v = _mm256_loadu_ps(chunk.as_ptr());
                check_vec8(avx2_erf_ps(v), chunk, erf_scalar, 5e-7, 0.0, "erf");
                check_vec8(avx2_gelu_ps(v), chunk, gelu_scalar, 2e-6, 1e-6, "gelu");
                check_vec8(avx2_exp_ps(v), chunk, f32::exp, 1e-6, 2e-6, "exp");
                check_vec8(avx2_sigmoid_ps(v), chunk, sigmoid_scalar, 1e-6, 0.0, "sigmoid");
                check_vec8(avx2_silu_ps(v), chunk, silu_scalar, 2e-6, 2e-6, "silu");
                check_vec8(avx2_hardsigmoid_ps(v, 1.0 / 6.0, 0.5), chunk, |x| hardsigmoid_scalar(x, 1.0 / 6.0, 0.5), 1e-6, 0.0, "hsig");
                check_vec8(avx2_hardswish_ps(v, 1.0 / 6.0, 0.5), chunk, |x| hardswish_scalar(x, 1.0 / 6.0, 0.5), 2e-6, 1e-6, "hswish");
            }
        }
    }

    let mut rng = Rng::new(303);
    for len in [1usize, 3, 7, 8, 9, 15, 16, 17, 31, 127, 257] {
        let data = rng.vec_f32(len, -12.0, 12.0);
        let mut sm_a = CanaryBuf::new_filled(&data, len % 4);
        let mut sm_ref = data;
        softmax_inplace(sm_a.payload_mut());
        softmax_inplace_scalar(&mut sm_ref);
        sm_a.check_canaries(&format!("softmax len={len}"));
        assert_close(sm_a.payload(), &sm_ref, 2e-6, 2e-6, &format!("softmax len={len}"));
    }
}

// ---------- 3. Direct NHWC Dense Conv & Depthwise Conv (Full + Row-Range) ----------

#[test]
fn checkasm_direct_dense_and_depthwise_conv() {
    let mut rng = Rng::new(404);
    let pool = EnginePool::new(2);
    let mut scratch = vec![ThreadScratch::default(), ThreadScratch::default()];

    // Dense Conv (including SAME_UPPER 2x2 into strided Concat buffer & 1x1 edge)
    for &(in_h, in_w, ic, oc, kh, kw, sh, sw, pt, pl, extra_s) in &[
        (8usize, 8usize, 3usize, 24usize, 3usize, 3usize, 2usize, 2usize, 1usize, 1usize, 0usize),
        (7, 9, 3, 16, 3, 3, 2, 2, 1, 1, 0),
        (9, 11, 24, 12, 2, 2, 1, 1, 0, 0, 0),
        (9, 11, 12, 24, 2, 2, 1, 1, 0, 0, 24),
        (10, 13, 48, 24, 3, 3, 2, 2, 1, 1, 0),
        (7, 7, 96, 24, 3, 3, 1, 1, 1, 1, 0),
        (1, 1, 16, 17, 3, 3, 1, 1, 1, 1, 0),
    ] {
        let out_h = if kh == 2 && pt == 0 { in_h } else { (in_h + 2 * pt - kh) / sh + 1 };
        let out_w = if kw == 2 && pl == 0 { in_w } else { (in_w + 2 * pl - kw) / sw + 1 };
        let out_stride = oc + extra_s;
        let (inp, w, bias) = (rng.vec_f32(in_h * in_w * ic, -1.0, 1.0), rng.vec_f32(oc * ic * kh * kw, -0.4, 0.4), rng.vec_f32(oc, -0.2, 0.2));
        let packed = PackedB::from_conv_oihw(&w, oc, ic, kh, kw, PanelWidth::auto(oc));
        let (mut out_a, mut out_ref) = (CanaryBuf::<f32>::new(out_h * out_w * out_stride, 1), vec![0.0f32; out_h * out_w * out_stride]);
        let epi = Epilogue::bias_act(Some(&bias), Activation::Relu);
        for oy in 0..out_h {
            unsafe { conv_dense_row(inp.as_ptr(), in_h, 0, in_w, ic, &packed, kh, kw, sh, sw, pt, pl, oy, out_w, out_a.payload_mut().as_mut_ptr().add(oy * out_w * out_stride), out_stride, epi) };
        }
        conv_dense_nhwc_scalar(&inp, in_h, in_w, ic, &w, Some(&bias), oc, kh, kw, sh, sw, pt, pl, out_h, out_w, &mut out_ref, out_stride, Activation::Relu);
        let ctx = format!("dense_conv {in_h}x{in_w} {ic}->{oc} k={kh}x{kw}");
        out_a.check_canaries(&ctx);
        for p in 0..out_h * out_w {
            let base = p * out_stride;
            assert_close(&out_a.payload()[base..base + oc], &out_ref[base..base + oc], 3e-5, 3e-5, &ctx);
            assert!(out_a.payload()[base + oc..base + out_stride].iter().all(|v| v.is_sentinel()), "{ctx}: gap");
        }
    }

    // Depthwise Conv (all kernels 3x3/5x5/7x7/1x7/1x5, strides, prime C, kernel > image, parallel & single + GAP)
    for &(h, w, c, kh, kw, sh, sw, pt, pl, act) in &[
        (9usize, 13usize, 48usize, 3usize, 3usize, 1usize, 1usize, 1usize, 1usize, Activation::None),
        (10, 14, 32, 3, 3, 2, 2, 1, 1, Activation::None),
        (12, 17, 96, 3, 3, 2, 1, 1, 1, Activation::None),
        (11, 15, 64, 5, 5, 1, 1, 2, 2, Activation::None),
        (13, 19, 96, 7, 7, 1, 1, 3, 3, Activation::None),
        (1, 23, 120, 1, 7, 1, 1, 0, 3, Activation::Silu),
        (1, 21, 160, 1, 5, 1, 1, 0, 2, Activation::HardSwish { alpha: 1.0 / 6.0, beta: 0.5 }),
        (5, 7, 19, 3, 3, 1, 1, 1, 1, Activation::Relu),
        (3, 3, 7, 7, 7, 1, 1, 3, 3, Activation::None),
    ] {
        let (out_h, out_w) = (h.div_ceil(sh), w.div_ceil(sw));
        let inp = rng.vec_f32(h * w * c, -1.0, 1.0);
        let dw = DwWeights::from_oihw(&rng.vec_f32(c * kh * kw, -0.5, 0.5), Some(&rng.vec_f32(c, -0.2, 0.2)), c, kh, kw);
        let (mut out_ref, mut gap_ref) = (vec![0.0f32; out_h * out_w * c], vec![0.0f32; c]);
        dw_conv_nhwc_scalar(&inp, h, w, &dw, sh, sw, pt, pl, out_h, out_w, &mut out_ref, act, Some(&mut gap_ref));
        for p in [Some(&pool), None] {
            let (mut out_a, mut gap_a) = (CanaryBuf::new(out_h * out_w * c, 3), CanaryBuf::new_val(c, 1, 0.0f32));
            dw_conv_nhwc(p, &inp, h, w, &dw, sh, sw, pt, pl, out_h, out_w, out_a.payload_mut(), act, Some(gap_a.payload_mut()), &mut scratch);
            let ctx = format!("dw {h}x{w}x{c} k={kh}x{kw} par={}", p.is_some());
            out_a.check_canaries(&ctx);
            gap_a.check_canaries(&ctx);
            assert_close(out_a.payload(), &out_ref, 3e-5, 3e-5, &ctx);
            assert_close(gap_a.payload(), &gap_ref, 5e-5, 5e-5, &ctx);
        }
    }

    // `dw3x3_row_range` (zero-spill `dw3x3_interior_s1_plain_avx2`, stride-2, sub-ranges)
    for &(h, w, c, sh, sw, act) in &[
        (9usize, 37usize, 48usize, 1usize, 1usize, Activation::None),
        (10, 34, 96, 2, 2, Activation::None),
        (8, 29, 19, 1, 1, Activation::Relu),
        (6, 25, 64, 2, 1, Activation::None),
    ] {
        let (out_h, out_w) = (h.div_ceil(sh), w.div_ceil(sw));
        let inp = rng.vec_f32(h * w * c, -1.0, 1.0);
        let dw = DwWeights::from_oihw(&rng.vec_f32(c * 9, -0.4, 0.4), Some(&rng.vec_f32(c, -0.2, 0.2)), c, 3, 3);
        for oy in [0, out_h / 2, out_h - 1] {
            for &(x0, x1) in &[(0usize, out_w), (0, (out_w / 2).max(1)), (1.min(out_w - 1), out_w)] {
                let len = (x1 - x0) * c;
                let (mut got, mut expected) = (CanaryBuf::new(len, 1), vec![0.0f32; len]);
                unsafe {
                    dw3x3_row_range(inp.as_ptr(), h, w, &dw, sh, sw, oy, x0, x1, got.payload_mut().as_mut_ptr(), act, None);
                    dw_conv_row_xrange_scalar(inp.as_ptr(), h, w, &dw, sh, sw, 1, 1, oy, x0, x1, expected.as_mut_ptr(), act, None);
                }
                let ctx = format!("dw3x3_range {h}x{w}x{c} s={sh}x{sw} oy={oy} x={x0}..{x1}");
                got.check_canaries(&ctx);
                assert_close(got.payload(), &expected, 3e-5, 3e-5, &ctx);
            }
        }
    }
}

// ---------- 4. Pool, Dual-ConvTranspose, LayerNorm, SVTR MHA, Fused FFN/DW-FFN, CTC ----------

#[test]
fn checkasm_pool_dual_ct_ln_mha_ffn_ctc() {
    let mut rng = Rng::new(606);
    let pool = EnginePool::new(4);
    let mut scratch: Vec<ThreadScratch> = (0..4).map(|_| ThreadScratch::default()).collect();

    // MaxPool 2x2 s1 SAME_UPPER (into strided Concat buffer, with/without right edge & row1)
    for &(w, c, stride) in &[(1usize, 16usize, 32usize), (13, 24, 48), (19, 19, 38)] {
        let (r0, r1) = (rng.vec_f32((w + 1) * c, -2.0, 2.0), rng.vec_f32((w + 1) * c, -2.0, 2.0));
        for has_r1 in [true, false] {
            for has_right in [false, true] {
                let (mut out_a, mut out_ref) = (CanaryBuf::new(w * stride, 1), vec![0.0f32; w * stride]);
                unsafe {
                    maxpool2x2_same_upper_row_ext(r0.as_ptr(), has_r1.then_some(r1.as_ptr()), w, c, out_a.payload_mut().as_mut_ptr(), stride, has_right);
                    maxpool2x2_same_upper_row_scalar_ext(r0.as_ptr(), has_r1.then_some(r1.as_ptr()), w, c, out_ref.as_mut_ptr(), stride, has_right);
                }
                out_a.check_canaries("maxpool");
                for x in 0..w {
                    assert_close(&out_a.payload()[x * stride..x * stride + c], &out_ref[x * stride..x * stride + c], 0.0, 0.0, "maxpool");
                    assert!(out_a.payload()[x * stride + c..(x + 1) * stride].iter().all(|v| v.is_sentinel()));
                }
            }
        }
    }

    // Dual-ConvTranspose 2x2 s2: `run_row` vs `run_row_scalar` across c_head={16,24,17} & multi-chunk w4,
    // plus naive 2-step NCHW ConvTranspose verification on c_head={16,24}.
    for &c_head in &[16usize, 24usize, 17usize] {
        for &w4 in &[1usize, 2, 3, 7, 16, 33, 67] {
            let h4 = 3usize;
            let (inp, w1, b1, w2, b2) = (
                rng.vec_f32(h4 * w4 * c_head, -1.0, 1.0), rng.vec_f32(c_head * c_head * 4, -0.3, 0.3),
                rng.vec_f32(c_head, -0.2, 0.2), rng.vec_f32(c_head * 4, -0.4, 0.4), 0.201487f32,
            );
            let dct = DualConvTranspose::new(&w1, &b1, &w2, b2, c_head);
            let (h, w) = (h4 * 4, w4 * 4);
            let (mut prob_a, mut prob_sc) = (CanaryBuf::new(h * w, 3), vec![0.0f32; h * w]);
            let (mut mid, mut out4) = (vec![0.0f32; w4 * 4 * c_head], vec![0.0f32; w4 * 16]);
            for oy in 0..h4 {
                unsafe {
                    dct.run_row(inp.as_ptr().add(oy * w4 * c_head), w4, oy, w, prob_a.payload_mut().as_mut_ptr(), mid.as_mut_ptr(), out4.as_mut_ptr());
                    dct.run_row_scalar(inp.as_ptr().add(oy * w4 * c_head), w4, oy, w, prob_sc.as_mut_ptr(), mid.as_mut_ptr(), out4.as_mut_ptr());
                }
            }
            let ctx = format!("dual_ct c_head={c_head} w4={w4}");
            prob_a.check_canaries(&ctx);
            assert_close(prob_a.payload(), &prob_sc, 2e-5, 2e-5, &ctx);

            if w4 == 7 && c_head != 17 {
                let (h2, w2s) = (h4 * 2, w4 * 2);
                let mut t1 = vec![0.0f32; h2 * w2s * c_head];
                for y in 0..h4 { for x in 0..w4 { for a in 0..2 { for b in 0..2 { for oc in 0..c_head {
                    let s = (0..c_head).fold(b1[oc], |acc, ic| acc + inp[(y * w4 + x) * c_head + ic] * w1[((ic * c_head + oc) * 2 + a) * 2 + b]);
                    t1[((2 * y + a) * w2s + (2 * x + b)) * c_head + oc] = s.max(0.0);
                }}}}}
                let mut prob_ref = vec![0.0f32; h * w];
                for y2 in 0..h2 { for x2 in 0..w2s { for c in 0..2 { for d in 0..2 {
                    let s = (0..c_head).fold(b2, |acc, ic| acc + t1[(y2 * w2s + x2) * c_head + ic] * w2[(ic * 2 + c) * 2 + d]);
                    prob_ref[(2 * y2 + c) * w + (2 * x2 + d)] = sigmoid_scalar(s);
                }}}}
                assert_close(&prob_sc, &prob_ref, 2e-5, 2e-5, "dual_ct_nchw");
            }
        }
    }

    // LayerNorm
    for &d in &[13usize, 120usize] {
        let (rows, inp, gamma, beta) = (11, rng.vec_f32(11 * d, -2.0, 2.0), rng.vec_f32(d, 0.5, 1.5), rng.vec_f32(d, -0.5, 0.5));
        let (mut out_a, mut out_ref) = (CanaryBuf::new(rows * d, 2), vec![0.0f32; rows * d]);
        layernorm_rows(&inp, rows, d, &gamma, &beta, 1e-5, out_a.payload_mut());
        layernorm_rows_scalar(&inp, rows, d, &gamma, &beta, 1e-5, &mut out_ref);
        out_a.check_canaries("layernorm");
        assert_close(out_a.payload(), &out_ref, 2e-5, 2e-5, "layernorm");
    }

    // SVTR MHA (`head_dim=15` AVX2 fast path + `head_dim=11` scalar path)
    let use_avx2 = has_avx2_fma();
    for &(heads, hd) in &[(8usize, 15usize), (3usize, 11usize)] {
        let (b, t, c) = (2, 13, heads * hd);
        let (scale, d_pad, qkv) = (1.0 / (hd as f32).sqrt(), hd.div_ceil(8) * 8, rng.vec_f32(b * t * 3 * c, -0.6, 0.6));
        let (mut out_a, mut out_ref) = (CanaryBuf::<f32>::new(b * t * c, 1), vec![0.0f32; b * t * c]);
        scratch[0].buf_c.ensure_len(3 * t * d_pad + 4 * t);
        for bi in 0..b {
            for h in 0..heads {
                unsafe {
                    svtr_mha_head_from_qkv(qkv.as_ptr().add(bi * t * 3 * c), t, c, h, hd, d_pad, scale, scratch[0].buf_c.as_mut_ptr(), out_a.payload_mut().as_mut_ptr().add(bi * t * c), use_avx2);
                    svtr_mha_head_from_qkv(qkv.as_ptr().add(bi * t * 3 * c), t, c, h, hd, d_pad, scale, scratch[0].buf_c.as_mut_ptr(), out_ref.as_mut_ptr().add(bi * t * c), false);
                }
            }
        }
        out_a.check_canaries("svtr_mha");
        assert_close(out_a.payload(), &out_ref, 2e-5, 2e-5, "svtr_mha");
    }

    // Tile-pipelined Fused FFN (with SE scale + residual + GAP, parallel & single)
    {
        let (m, cin, cexp) = (137, 48, 96);
        let (inp, se) = (rng.vec_f32(m * cin, -1.0, 1.0), rng.vec_f32(cin, 0.2, 1.0));
        let pw1 = PackedB::from_matmul_kn(&rng.vec_f32(cin * cexp, -0.3, 0.3), cin, cexp, PanelWidth::N16);
        let pw2 = PackedB::from_matmul_kn(&rng.vec_f32(cexp * cin, -0.3, 0.3), cexp, cin, PanelWidth::N16);
        let (b1, b2) = (rng.vec_f32(cexp, -0.2, 0.2), rng.vec_f32(cin, -0.2, 0.2));
        let spec = FfnSpec { pw1: &pw1, b1: &b1, act1: Activation::Gelu, pw2: &pw2, b2: &b2, has_res: true };
        let (out_ref, gap_ref) = ffn_scalar_oracle(&inp, m, cin, Some(&se), spec, true);
        for p in [Some(&pool), None] {
            let (mut out_a, mut gap_a) = (CanaryBuf::new(m * cin, 2), CanaryBuf::new_val(cin, 1, 0.0f32));
            ffn_fused(p, &inp, m, cin, Some(&se), spec, out_a.payload_mut(), Some(gap_a.payload_mut()), &mut scratch);
            out_a.check_canaries("ffn_fused");
            gap_a.check_canaries("ffn_fused gap");
            assert_close(out_a.payload(), &out_ref, 4e-5, 4e-5, "ffn_fused");
            assert_close(gap_a.payload(), &gap_ref, 4e-5, 4e-5, "ffn_fused gap");
        }
    }

    // Fused single-pass `dw3x3_ffn_fused` (par & single across all `mc_eff` regimes 96/72/48, strides, prime C)
    for &(in_h, in_w, c_in, c_exp, c_out, sh, sw, has_res, want_gap) in &[
        (5usize, 110usize, 48usize, 96usize, 48usize, 1usize, 1usize, true, true),
        (10, 14, 96, 384, 192, 2, 2, false, false),
        (4, 62, 192, 512, 192, 1, 1, true, true),
        (6, 30, 192, 384, 192, 2, 1, true, false),
        (7, 11, 19, 32, 19, 1, 1, true, true),
    ] {
        let (out_h, out_w) = (in_h.div_ceil(sh), in_w.div_ceil(sw));
        let m = out_h * out_w;
        let inp = rng.vec_f32(in_h * in_w * c_in, -0.8, 0.8);
        let dw = DwWeights::from_oihw(&rng.vec_f32(c_in * 9, -0.3, 0.3), Some(&rng.vec_f32(c_in, -0.2, 0.2)), c_in, 3, 3);
        let pw1 = PackedB::from_matmul_kn(&rng.vec_f32(c_in * c_exp, -0.25, 0.25), c_in, c_exp, PanelWidth::auto(c_exp));
        let pw2 = PackedB::from_matmul_kn(&rng.vec_f32(c_exp * c_out, -0.25, 0.25), c_exp, c_out, PanelWidth::auto_kn(c_exp, c_out));
        let (b1, b2) = (rng.vec_f32(c_exp, -0.15, 0.15), rng.vec_f32(c_out, -0.15, 0.15));
        let spec = FfnSpec { pw1: &pw1, b1: &b1, act1: Activation::Gelu, pw2: &pw2, b2: &b2, has_res };

        let mut dw_ref = vec![0.0f32; m * c_in];
        dw_conv_nhwc_scalar(&inp, in_h, in_w, &dw, sh, sw, 1, 1, out_h, out_w, &mut dw_ref, Activation::None, None);
        let (out_ref, gap_ref) = ffn_scalar_oracle(&dw_ref, m, c_in, None, spec, want_gap);

        for p in [Some(&pool), None] {
            let (mut out_a, mut gap_a) = (CanaryBuf::new(m * c_out, 2), CanaryBuf::new_val(c_out, 1, 0.0f32));
            dw3x3_ffn_fused(p, &inp, in_h, in_w, &dw, sh, sw, spec, out_a.payload_mut(), want_gap.then_some(gap_a.payload_mut()), &mut scratch);
            let ctx = format!("dw3x3_ffn {in_h}x{in_w} {c_in}->{c_exp}->{c_out} par={}", p.is_some());
            out_a.check_canaries(&ctx);
            assert_close(out_a.payload(), &out_ref, 5e-5, 5e-5, &ctx);
            if want_gap {
                gap_a.check_canaries(&ctx);
                assert_close(gap_a.payload(), &gap_ref, 5e-5, 5e-5, &ctx);
            }
        }
    }

    // Page-wide zero-logit MC=96 CTC + online softmax (deep valleys, tied winners across panels, 2 full tiles + tail)
    for &(total_t, k, c_dict) in &[(1usize, 13usize, 17usize), (19, 80, 257), (37, 120, 67), (193, 120, 145)] {
        let (hidden, mut w_raw, mut bias) = (rng.vec_f32(total_t * k, -1.0, 1.0), rng.vec_f32(k * c_dict, -0.5, 0.5), rng.vec_f32(c_dict, -0.5, 0.5));
        if c_dict > 50 {
            for b in &mut bias[16..48] { *b -= 45.0; }
            bias[5] += 18.0;
            bias[c_dict - 3] += 18.0;
        }
        if total_t == 193 {
            bias[c_dict - 3] = bias[5];
            for row in w_raw.chunks_exact_mut(c_dict) { row[c_dict - 3] = row[5]; }
        }
        let w_ctc = PackedB::from_matmul_kn(&w_raw, k, c_dict, PanelWidth::N16);
        let mut is_start = vec![false; total_t];
        is_start[0] = true;
        if total_t > 10 { is_start[10] = true; }
        if total_t > 96 { is_start[96] = true; }

        let (mut cls_a, mut prob_a) = (CanaryBuf::<u32>::new(total_t, 0), CanaryBuf::new(total_t, 1));
        ctc_argmax_cond_softmax(&pool, &hidden, &w_ctc, &bias, total_t, &is_start, cls_a.payload_mut(), prob_a.payload_mut(), &mut scratch, &crate::CancelToken::new());
        cls_a.check_canaries("ctc cls");
        prob_a.check_canaries("ctc probs");

        let (mut prev, mut logits) = (0u32, vec![0.0f32; c_dict]);
        for t in 0..total_t {
            if is_start[t] { prev = 0; }
            for o in 0..c_dict {
                logits[o] = (0..k).fold(bias[o], |s, i| s + hidden[t * k + i] * w_raw[i * c_dict + o]);
            }
            softmax_inplace_scalar(&mut logits);
            let (ref_c, ref_p) = logits.iter().enumerate().fold((0usize, f32::MIN), |a, (i, &p)| if p > a.1 { (i, p) } else { a });
            assert_eq!(cls_a.payload()[t] as usize, ref_c, "ctc class t={t}");
            if ref_c != 0 && ref_c as u32 != prev {
                assert!((prob_a.payload()[t] - ref_p).abs() < 2e-5, "ctc prob t={t}");
            }
            prev = ref_c as u32;
        }
    }
}

// ---------- 5. Fused L2 FPN Kernels (DW GAP, DW->PW*SE, Lat*SE+up2, Zero-out2 Level-2 FPN) ----------

#[test]
fn checkasm_fused_fpn_kernels_and_canaries() {
    let mut rng = Rng::new(808);
    let pool = EnginePool::new(2);
    let mut scratch = vec![ThreadScratch::default(), ThreadScratch::default()];

    // 1. Exact border-adjusted GAP(DW(inp)) vs scalar DW + GAP
    for &(h, w, c, k, pad, has_bias) in &[
        (13usize, 17usize, 96usize, 7usize, 3usize, true),
        (11, 15, 64, 5, 2, true),
        (9, 11, 19, 3, 1, false),
        (3, 4, 24, 7, 3, true),
        (1, 7, 17, 5, 2, true),
    ] {
        let inp = rng.vec_f32(h * w * c, -1.0, 1.0);
        let bias = rng.vec_f32(c, -0.2, 0.2);
        let dw = DwWeights::from_oihw(&rng.vec_f32(c * k * k, -0.4, 0.4), has_bias.then_some(bias.as_slice()), c, k, k);
        let mut gap_a = CanaryBuf::new(c, 1);
        compute_dw_gap_exact(&pool, &inp, h, w, &dw, pad, gap_a.payload_mut(), &mut scratch);
        let (mut dw_ref, mut gap_ref) = (vec![0.0f32; h * w * c], vec![0.0f32; c]);
        dw_conv_nhwc_scalar(&inp, h, w, &dw, 1, 1, pad, pad, h, w, &mut dw_ref, Activation::None, Some(&mut gap_ref));
        gap_a.check_canaries("dw_gap");
        assert_close(gap_a.payload(), &gap_ref, 3e-5, 3e-5, "dw_gap");
    }

    // 2. Fused DW + PW * SE (both runtime SE and pre-scaled PackedB)
    for &(h, w, fpn_c, c_head, k, pad) in &[(13usize, 19usize, 96usize, 24usize, 7usize, 3usize), (11, 15, 64, 16, 5, 2), (7, 9, 19, 17, 3, 1)] {
        let inp = rng.vec_f32(h * w * fpn_c, -1.0, 1.0);
        let dw = DwWeights::from_oihw(&rng.vec_f32(fpn_c * k * k, -0.4, 0.4), Some(&rng.vec_f32(fpn_c, -0.2, 0.2)), fpn_c, k, k);
        let pw = PackedB::from_conv_oihw(&rng.vec_f32(c_head * fpn_c, -0.3, 0.3), c_head, fpn_c, 1, 1, PanelWidth::auto(c_head));
        let se = rng.vec_f32(c_head, 1.0, 2.0);
        let mut scaled_pw = PackedB::empty();
        pw.scale_cols_into(&se, &mut scaled_pw);

        let (mut dw_ref, mut out_ref) = (vec![0.0f32; h * w * fpn_c], vec![0.0f32; h * w * c_head]);
        dw_conv_nhwc_scalar(&inp, h, w, &dw, 1, 1, pad, pad, h, w, &mut dw_ref, Activation::None, None);
        unsafe { gemm_packed_tile_scalar(dw_ref.as_ptr(), fpn_c, &pw, out_ref.as_mut_ptr(), c_head, h * w, Epilogue { bias: None, se_scale: Some(&se), residual: None, act: Activation::None, gap_acc: None }) };

        for prescaled in [false, true] {
            let mut out_a = CanaryBuf::new(h * w * c_head, if prescaled { 1 } else { 3 });
            dw_then_pw_se_fused(&pool, &inp, h, w, &dw, pad, if prescaled { &scaled_pw } else { &pw }, (!prescaled).then_some(se.as_slice()), out_a.payload_mut(), &mut scratch);
            out_a.check_canaries("dw_pw_se");
            assert_close(out_a.payload(), &out_ref, 4e-5, 4e-5, "dw_pw_se");
        }
    }

    // 3. Fused lateral * SE + nearest-2x upsample add (runtime SE and pre-scaled)
    for &(ch, cw, fh, fw, in_c, fpn_c) in &[(5usize, 7usize, 10usize, 14usize, 48usize, 96usize), (6, 5, 11, 10, 32, 64), (3, 4, 7, 9, 19, 17)] {
        let (inp, coarse, se) = (rng.vec_f32(fh * fw * in_c, -1.0, 1.0), rng.vec_f32(ch * cw * fpn_c, -1.0, 1.0), rng.vec_f32(fpn_c, 1.0, 2.0));
        let w_packed = PackedB::from_conv_oihw(&rng.vec_f32(fpn_c * in_c, -0.3, 0.3), fpn_c, in_c, 1, 1, PanelWidth::auto(fpn_c));
        let mut scaled = PackedB::empty();
        w_packed.scale_cols_into(&se, &mut scaled);

        let mut out_ref = vec![0.0f32; fh * fw * fpn_c];
        unsafe {
            gemm_packed_tile_scalar(inp.as_ptr(), in_c, &w_packed, out_ref.as_mut_ptr(), fpn_c, fh * fw, Epilogue { bias: None, se_scale: Some(&se), residual: None, act: Activation::None, gap_acc: None });
            for fy in 0..fh {
                add_nearest_2x_row_scalar(out_ref.as_mut_ptr().add(fy * fw * fpn_c), fw, coarse.as_ptr().add((fy / 2).min(ch - 1) * cw * fpn_c), cw, fpn_c);
            }
        }
        for prescaled in [false, true] {
            let mut out_a = CanaryBuf::new(fh * fw * fpn_c, if prescaled { 1 } else { 2 });
            lateral_se_plus_up2_fused(&pool, &inp, fh, fw, if prescaled { &scaled } else { &w_packed }, (!prescaled).then_some(se.as_slice()), &coarse, ch, cw, out_a.payload_mut(), &mut scratch);
            out_a.check_canaries("lat_up2");
            assert_close(out_a.payload(), &out_ref, 3e-5, 3e-5, "lat_up2");
        }
    }

    // 4. Zero-out2 fused Level-2 FPN (multi-X-tile `w0=140`, 5x5, tiny `3x4` kernel > image)
    for &(h0, w0, in_c, fpn_c, c_head, k, pad) in &[
        (14usize, 140usize, 48usize, 96usize, 24usize, 7usize, 3usize),
        (13, 19, 32, 64, 16, 5, 2),
        (3, 4, 19, 17, 17, 7, 3),
    ] {
        let (h1, w1) = (h0.div_ceil(2), w0.div_ceil(2));
        let (p2, out3) = (rng.vec_f32(h0 * w0 * in_c, -1.0, 1.0), rng.vec_f32(h1 * w1 * fpn_c, -1.0, 1.0));
        let lat_w = PackedB::from_conv_oihw(&rng.vec_f32(fpn_c * in_c, -0.3, 0.3), fpn_c, in_c, 1, 1, PanelWidth::auto(fpn_c));
        let se_lat = rng.vec_f32(fpn_c, 1.0, 2.0);
        let mut scaled_lat = PackedB::empty();
        lat_w.scale_cols_into(&se_lat, &mut scaled_lat);
        let dw = DwWeights::from_oihw(&rng.vec_f32(fpn_c * k * k, -0.3, 0.3), Some(&rng.vec_f32(fpn_c, -0.2, 0.2)), fpn_c, k, k);
        let pw = PackedB::from_conv_oihw(&rng.vec_f32(c_head * fpn_c, -0.3, 0.3), c_head, fpn_c, 1, 1, PanelWidth::auto(c_head));
        let se_pan = rng.vec_f32(c_head, 1.0, 2.0);
        let mut scaled_pw = PackedB::empty();
        pw.scale_cols_into(&se_pan, &mut scaled_pw);

        let mut out2_ref = vec![0.0f32; h0 * w0 * fpn_c];
        unsafe {
            gemm_packed_tile_scalar(p2.as_ptr(), in_c, &lat_w, out2_ref.as_mut_ptr(), fpn_c, h0 * w0, Epilogue { bias: None, se_scale: Some(&se_lat), residual: None, act: Activation::None, gap_acc: None });
            for fy in 0..h0 {
                add_nearest_2x_row_scalar(out2_ref.as_mut_ptr().add(fy * w0 * fpn_c), w0, out3.as_ptr().add((fy / 2).min(h1 - 1) * w1 * fpn_c), w1, fpn_c);
            }
        }
        let (mut dw_ref, mut gap_ref, mut pan_ref) = (vec![0.0f32; h0 * w0 * fpn_c], vec![0.0f32; fpn_c], vec![0.0f32; h0 * w0 * c_head]);
        dw_conv_nhwc_scalar(&out2_ref, h0, w0, &dw, 1, 1, pad, pad, h0, w0, &mut dw_ref, Activation::None, Some(&mut gap_ref));
        unsafe { gemm_packed_tile_scalar(dw_ref.as_ptr(), fpn_c, &pw, pan_ref.as_mut_ptr(), c_head, h0 * w0, Epilogue { bias: None, se_scale: Some(&se_pan), residual: None, act: Activation::None, gap_acc: None }) };

        let (mut gap_a, mut pan_a) = (CanaryBuf::new(fpn_c, 1), CanaryBuf::new(h0 * w0 * c_head, 2));
        compute_fused_lat_dw_gap_exact(&pool, &p2, h0, w0, &scaled_lat, &out3, h1, w1, &dw, pad, gap_a.payload_mut(), &mut scratch);
        fused_lat_up2_pan_head(&pool, &p2, h0, w0, &scaled_lat, &out3, h1, w1, &dw, pad, &scaled_pw, pan_a.payload_mut(), &mut scratch);
        gap_a.check_canaries("fused_l2 gap");
        pan_a.check_canaries("fused_l2 pan");
        assert_close(gap_a.payload(), &gap_ref, 5e-5, 5e-5, "fused_l2 gap");
        assert_close(pan_a.payload(), &pan_ref, 6e-5, 6e-5, "fused_l2 pan");
    }
}

// ---------- 6. Unified Rolling-Ring StemV6 (F32 X-Tiles & Image Strips) vs Scalar Oracle ----------

#[test]
fn checkasm_stem_v6_rolling_ring_and_canaries() {
    let mut rng = Rng::new(909);
    let mut make_layer = |ic: usize, oc: usize, kh: usize, kw: usize| -> (Vec<f32>, Vec<f32>, DenseConv) {
        let (w, b) = (rng.vec_f32(oc * ic * kh * kw, -0.25, 0.25), rng.vec_f32(oc, -0.1, 0.1));
        let dc = DenseConv { w: PackedB::from_conv_oihw(&w, oc, ic, kh, kw, PanelWidth::auto_kn(ic * kh * kw, oc)), bias: Some(AlignedBuf::from_slice(&b)) };
        (w, b, dc)
    };
    let (kw0, b0, c0) = make_layer(3, 24, 3, 3);
    let (kw1, b1, c1) = make_layer(24, 12, 2, 2);
    let (kw2, b2, c2) = make_layer(12, 24, 2, 2);
    let (kw3, b3, c3) = make_layer(48, 24, 3, 3);
    let (kw4, b4, c4) = make_layer(24, 48, 1, 1);
    let stem = StemV6 { conv0: c0, conv1: c1, conv2: c2, conv3: c3, conv4: c4 };

    let stem_oracle = |inp: &[f32], h: usize, w: usize| -> Vec<f32> {
        let (h2, w2, h4, w4) = (h / 2, w / 2, h / 4, w / 4);
        let (mut t0, mut t1, mut cat, mut t3, mut out) = (
            vec![0.0f32; h2 * w2 * 24], vec![0.0f32; h2 * w2 * 12],
            vec![0.0f32; h2 * w2 * 48], vec![0.0f32; h4 * w4 * 24], vec![0.0f32; h4 * w4 * 48],
        );
        conv_dense_nhwc_scalar(inp, h, w, 3, &kw0, Some(&b0), 24, 3, 3, 2, 2, 1, 1, h2, w2, &mut t0, 24, Activation::Relu);
        conv_dense_nhwc_scalar(&t0, h2, w2, 24, &kw1, Some(&b1), 12, 2, 2, 1, 1, 0, 0, h2, w2, &mut t1, 12, Activation::Relu);
        for oy in 0..h2 {
            let r0 = unsafe { t0.as_ptr().add(oy * w2 * 24) };
            let r1 = (oy + 1 < h2).then(|| unsafe { t0.as_ptr().add((oy + 1) * w2 * 24) });
            unsafe { maxpool2x2_same_upper_row_scalar_ext(r0, r1, w2, 24, cat.as_mut_ptr().add(oy * w2 * 48), 48, false) };
        }
        conv_dense_nhwc_scalar(&t1, h2, w2, 12, &kw2, Some(&b2), 24, 2, 2, 1, 1, 0, 0, h2, w2, &mut cat[24..], 48, Activation::Relu);
        conv_dense_nhwc_scalar(&cat, h2, w2, 48, &kw3, Some(&b3), 24, 3, 3, 2, 2, 1, 1, h4, w4, &mut t3, 24, Activation::Relu);
        conv_dense_nhwc_scalar(&t3, h4, w4, 24, &kw4, Some(&b4), 48, 1, 1, 1, 1, 0, 0, h4, w4, &mut out, 48, Activation::Relu);
        out
    };

    let mut scratch = [ThreadScratch::default(), ThreadScratch::default()];

    // (a) X-tiled `StemInput::F32` (rec path: full width + TILE=64 + prime TILE=13, 17)
    for &(w, tile_w4) in &[(64usize, 64usize), (96, 13), (136, 17), (320, 64), (512, 64)] {
        let (h, h4, w4) = (48usize, 12usize, w / 4);
        let inp = rng.vec_f32(h * w * 3, -1.0, 1.0);
        let out_ref = stem_oracle(&inp, h, w);
        let mut out_a = CanaryBuf::new(h4 * w4 * 48, 1);
        let mut x4 = 0usize;
        while x4 < w4 {
            let x4_end = (x4 + tile_w4).min(w4);
            unsafe { stem.run_tile(StemInput::F32(inp.as_ptr()), h, w, 0..h4, x4..x4_end, out_a.payload_mut().as_mut_ptr(), &mut scratch[0]) };
            x4 = x4_end;
        }
        out_a.check_canaries(&format!("stem_f32 w={w} tile={tile_w4}"));
        assert_close(out_a.payload(), &out_ref, 3e-5, 3e-5, &format!("stem_f32 w={w} tile={tile_w4}"));
    }

    // (b) Rolling-ring `StemInput::Image` (det path: Down & Up, opaque & alpha, 2-strip Y-halo split)
    const MEAN: [f32; 3] = [0.485, 0.456, 0.406];
    const STD: [f32; 3] = [0.229, 0.224, 0.225];
    let mut lut = [[0.0f32; 256]; 3];
    for (c, row) in lut.iter_mut().enumerate() {
        for (v, slot) in row.iter_mut().enumerate() {
            *slot = (v as f32 / 255.0 - MEAN[c]) / STD[c];
        }
    }
    for &(src_w, src_h, dst_w, dst_h, has_alpha) in &[
        (150u32, 110u32, 96usize, 64usize, false),
        (150, 110, 96, 64, true),
        (40, 30, 64, 64, false),
        (40, 30, 64, 64, true),
    ] {
        let rgba = rng.random_rgba((src_w * src_h) as usize, if has_alpha { 17 } else { 0 });
        let img = ImageRef::new(&rgba, src_w, src_h, src_w as usize * 4).unwrap();
        let f32_in: Vec<f32> = img.resize_rgb(dst_w as u32, dst_h as u32).iter()
            .flat_map(|p| [lut[0][p[2] as usize], lut[1][p[1] as usize], lut[2][p[0] as usize]]).collect();
        let (h4, w4) = (dst_h / 4, dst_w / 4);
        let out_ref = stem_oracle(&f32_in, dst_h, dst_w);
        let mut out_a = CanaryBuf::new(h4 * w4 * 48, 2);
        let plan = ResizePlan::new(src_w, src_h, dst_w, dst_h);
        let mid_y = h4 / 2;
        unsafe {
            stem.run_tile(StemInput::Image { img, plan: &plan, lut: &lut }, dst_h, dst_w, 0..mid_y, 0..w4, out_a.payload_mut().as_mut_ptr(), &mut scratch[0]);
            stem.run_tile(StemInput::Image { img, plan: &plan, lut: &lut }, dst_h, dst_w, mid_y..h4, 0..w4, out_a.payload_mut().as_mut_ptr(), &mut scratch[1]);
        }
        let ctx = format!("stem_img {src_w}x{src_h}->{dst_w}x{dst_h} alpha={has_alpha}");
        out_a.check_canaries(&ctx);
        assert_close(out_a.payload(), &out_ref, 3e-5, 3e-5, &ctx);
    }
}

// ---------- 7. Bit-exact Image, simd_img, Crop, DB Postprocess, Blank & Dekker Pool ----------

#[test]
fn checkasm_image_simd_crop_postprocess_and_pool() {
    use crate::simd_img::*;
    let mut rng = Rng::new(707);

    // 1. `rgba_to_gray`, `downsample2x2`, `gt_mask_f32` (both modes + NaN safety), `find_next_nonzero_u8`,
    //    `marks_diff_row`, `count_ink_row`, `or_ink_row`, `rgba_row_is_opaque`, `accumulate_rgba_rows_rgb`.
    for &w in &[1usize, 2, 3, 7, 8, 9, 15, 16, 17, 31, 32, 33, 37, 67, 131] {
        let rgba = rng.random_rgba(w, 11);
        let mut gray_ref = vec![0u8; w];
        rgba_to_gray_row_scalar(&rgba, &mut gray_ref);
        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("avx2") {
            let mut got = CanaryBuf::<u8>::new(w, 0);
            unsafe { crate::image::rgba_to_gray_row_avx2(&rgba, got.payload_mut()) };
            got.check_canaries("to_gray");
            assert_eq!(got.payload(), &gray_ref[..], "to_gray w={w}");
        }

        let (r0, r1) = (rng.vec_u8(2 * w), rng.vec_u8(2 * w));
        let mut ds_ref = vec![0u8; w];
        downsample2x2_row_scalar(&r0, &r1, &mut ds_ref);
        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("avx2") {
            let mut got = CanaryBuf::<u8>::new(w, 0);
            unsafe { crate::image::downsample2x2_row_avx2(&r0, &r1, got.payload_mut()) };
            got.check_canaries("ds2x2");
            assert_eq!(got.payload(), &ds_ref[..], "ds2x2 w={w}");
        }

        let half = rng.vec_u8(w);
        let bw = w.div_ceil(16).max(2);
        let (bg0, bg1) = (rng.vec_f32(bw, 0.0, 255.0), rng.vec_f32(bw, 0.0, 255.0));
        let axis = BilerpAxis::new(w, bw, 1.0 / 16.0);
        let (mut ref_diff, mut got_diff) = (vec![0.0f32; w], CanaryBuf::new(w, 1));
        marks_diff_row_scalar(&half, &bg0, &bg1, &axis.x0s, &axis.x1s, &axis.txs, 0.3125, &mut ref_diff);
        marks_diff_row(&half, &bg0, &bg1, &axis, 0.3125, got_diff.payload_mut());
        got_diff.check_canaries("marks_diff");
        for (a, e) in got_diff.payload().iter().zip(&ref_diff) { assert_eq!(a.to_bits(), e.to_bits()); }

        // Both threshold modes (ABS+ONE for marks, plain+0xFF for DB) + NaN safety + nonzero scan
        let mut probs = ref_diff.clone();
        probs[0] = f32::NAN;
        for abs_one in [true, false] {
            let (mut ref_m, mut got_m) = (vec![0u8; w], CanaryBuf::<u8>::new(w, 0));
            if abs_one {
                gt_mask_f32_scalar::<true, true>(&probs, 12.5, &mut ref_m);
                gt_mask_f32::<true, true>(&probs, 12.5, got_m.payload_mut());
            } else {
                gt_mask_f32_scalar::<false, false>(&probs, 12.5, &mut ref_m);
                gt_mask_f32::<false, false>(&probs, 12.5, got_m.payload_mut());
            }
            got_m.check_canaries("gt_mask");
            assert_eq!(got_m.payload(), &ref_m[..]);
            for st in 0..=w { assert_eq!(find_next_nonzero_u8(&ref_m, st), find_next_nonzero_u8_scalar(&ref_m, st)); }
        }

        for dark in [false, true] {
            for thr in [0u8, 1, 127, 128, 254, 255] {
                assert_eq!(count_ink_row(&half, thr, dark), count_ink_row_scalar(&half, thr, dark));
                let (mut ref_or, mut got_or) = (vec![0u8; w], CanaryBuf::<u8>::new_val(w, 0, 0));
                or_ink_row_scalar(&half, thr, dark, &mut ref_or);
                or_ink_row(&half, thr, dark, got_or.payload_mut());
                got_or.check_canaries("or_ink");
                assert_eq!(got_or.payload(), &ref_or[..]);
            }
        }

        let (row0, row1) = (rng.random_rgba(w, 0), rng.random_rgba(w, 0));
        assert_eq!(rgba_row_is_opaque(&row0, w), rgba_row_is_opaque_scalar(&row0, w));
        let mut row_a = row0.clone();
        row_a[(w - 1) * 4 + 3] = 200;
        assert_eq!(rgba_row_is_opaque(&row_a, w), rgba_row_is_opaque_scalar(&row_a, w));

        let rows: [&[u8]; 2] = [&row0, &row1];
        let (mut sum_ref, mut sum_got) = (vec![[0u32; 4]; w], CanaryBuf::<[u32; 4]>::new(w, 0));
        accumulate_rgba_rows_rgb_scalar(&rows, w, &mut sum_ref);
        accumulate_rgba_rows_rgb(&rows, w, sum_got.payload_mut());
        sum_got.check_canaries("accumulate_rgba");
        assert_eq!(sum_got.payload(), &sum_ref[..]);
    }

    // 2. Exhaustive bit-exact proof of reciprocal division used in `resize_rgb` for all n in 1..=32.
    for n in 1usize..=32 {
        let r = (1u64 << 32).div_ceil(n as u64);
        for a in 0..=(255 * n) { assert_eq!(((a as u64 * r) >> 32) as u8, (a / n) as u8); }
    }

    // 3. `sample_gray_row_interior` bit-exactness
    let (gw, gh) = (128usize, 96usize);
    let gray = rng.vec_u8(gw * gh);
    for &cw in &[1usize, 7, 8, 15, 31, 67] {
        let top_x: Vec<f32> = (0..cw).map(|i| 4.5 + i as f32 * 1.4).collect();
        let top_y: Vec<f32> = (0..cw).map(|i| 3.25 + (i % 7) as f32 * 0.3).collect();
        let dx: Vec<f32> = (0..cw).map(|i| (i % 5) as f32 * 0.1 - 0.2).collect();
        let dy = vec![18.75f32; cw];
        let (mut ref_r, mut got_r) = (vec![0u8; cw], CanaryBuf::<u8>::new(cw, 0));
        sample_gray_row_interior_scalar(&gray, gw, &top_x, &top_y, &dx, &dy, 0.37, &mut ref_r);
        sample_gray_row_interior(&gray, gw, &top_x, &top_y, &dx, &dy, 0.37, got_r.payload_mut());
        got_r.check_canaries("sample_gray");
        assert_eq!(got_r.payload(), &ref_r[..]);
    }

    // 4. Bit-exact AVX2 2-rib `crop_line_nhwc` (`k=1..=4`, slanted, semi-transparent, `bw > wi`)
    {
        let (iw, ih) = (320u32, 260u32);
        let mut rgba = rng.random_rgba((iw * ih) as usize, 0);
        rgba[(100 * iw as usize + 120) * 4 + 3] = 128; // exercise alpha fallback inside AVX2 path
        let img = ImageRef::new(&rgba, iw, ih, iw as usize * 4).unwrap();
        for &(thick, wi, bw) in &[(28.0f32, 71usize, 80usize), (64.0, 93, 96), (118.0, 57, 64), (180.0, 39, 64)] {
            let strip = Strip::from_quad(Quad([
                Point::new(12.3, 18.7), Point::new(288.4, 29.2),
                Point::new(285.9, 29.2 + thick), Point::new(9.8, 18.7 + thick),
            ]));
            let (mut got, mut expected) = (CanaryBuf::new(48 * bw * 3, 1), vec![0.0f32; 48 * bw * 3]);
            crop_line_nhwc(img, &strip, wi, bw, got.payload_mut());
            crop_line_nhwc_scalar(img, &strip, wi, bw, &mut expected);
            got.check_canaries("crop_line");
            for (a, e) in got.payload().iter().zip(&expected) {
                assert_eq!(a.to_bits(), e.to_bits(), "crop_line bit-exact mismatch thick={thick}");
            }
        }
    }

    // 5. Analytical scanline `quad_mean_score` + row-extremes convex hull
    {
        let (w, h) = (137usize, 113usize);
        let prob = rng.vec_f32(w * h, 0.0, 1.0);
        for case in 0..200 {
            let (cx, cy, len, th) = (rng.f32(-5.0, w as f32 + 5.0), rng.f32(-5.0, h as f32 + 5.0), rng.f32(2.0, 90.0), rng.f32(2.0, 35.0));
            let ang = match case {
                0 => 0.0f32, 1 => std::f32::consts::FRAC_PI_2, 2 => 1e-4, 3 => -1e-7,
                4 => std::f32::consts::FRAC_PI_4, _ => rng.f32(-std::f32::consts::PI, std::f32::consts::PI),
            };
            let (ca, sa) = (ang.cos(), ang.sin());
            let pt = |a: f32, b: f32| Point::new(cx + ca * a - sa * b, cy + sa * a + ca * b);
            let mut corners = [pt(-len * 0.5, -th * 0.5), pt(len * 0.5, -th * 0.5), pt(len * 0.5, th * 0.5), pt(-len * 0.5, th * 0.5)];
            if case % 2 == 1 { corners.reverse(); }
            assert_eq!(quad_mean_score(&prob, w, h, &Quad(corners)), quad_mean_score_scalar(&prob, w, h, &Quad(corners)));
        }

        let (mut row_ext, mut ext_pts) = (vec![(u32::MAX, 0u32); h], Vec::new());
        for trial in 0..30 {
            let (mut mask, mut pixels) = (vec![false; w * h], Vec::new());
            let (y_lo, x_lo) = ((trial * 3) % (h - 20), (trial * 7) % (w - 30));
            for y in y_lo..y_lo + 19 {
                for x in x_lo..x_lo + 29 {
                    if (x + y * 3 + trial) % 5 != 0 && !(x > x_lo + 6 && x < x_lo + 14 && y > y_lo + 5 && y < y_lo + 12) {
                        mask[y * w + x] = true;
                        pixels.push(y * w + x);
                    }
                }
            }
            let mut edge_pts = Vec::new();
            for &i in &pixels {
                let (x, y) = (i % w, i / w);
                if x == 0 || y == 0 || x + 1 == w || y + 1 == h || !mask[i - 1] || !mask[i + 1] || !mask[i - w] || !mask[i + w] {
                    let (fx, fy) = (x as f32, y as f32);
                    edge_pts.extend([(fx, fy), (fx + 1.0, fy), (fx, fy + 1.0), (fx + 1.0, fy + 1.0)]);
                }
            }
            region_from_pixels_fast(pixels, w, &mut row_ext, &mut ext_pts).unwrap();
            assert!(row_ext.iter().all(|&r| r == (u32::MAX, 0)));
            assert_eq!(convex_hull(&mut ext_pts), convex_hull(&mut edge_pts));
        }
    }

    // 6. Early-exit `GrayImage::is_blank` equivalence + Dekker `EnginePool` rapid dispatch
    {
        let (w, h, ppm) = (400u32, 520u32, 300.0 / 25.4);
        let oracle = |g: &GrayImage| g.marks(ppm).is_none_or(|m| !m.could_be_text());
        let blank = GrayImage { data: vec![248u8; (w * h) as usize], width: w, height: h };
        assert!(blank.is_blank(ppm) && blank.is_blank(ppm) == oracle(&blank));

        let mut margin = blank.data.clone();
        for y in 20..200 { for x in 0..10 { margin[y * w as usize + x] = 20; } }
        let g_margin = GrayImage { data: margin, width: w, height: h };
        assert_eq!(g_margin.is_blank(ppm), oracle(&g_margin));

        let mut text = blank.data.clone();
        for g in 0..8 { for y in 180..210 { for x in 90 + g * 24..100 + g * 24 { text[y * w as usize + x] = 30; } } }
        let g_text = GrayImage { data: text, width: w, height: h };
        assert!(!g_text.is_blank(ppm) && g_text.is_blank(ppm) == oracle(&g_text));

        use std::sync::atomic::{AtomicUsize, Ordering};
        let pool = EnginePool::new(4);
        for iter in 0..32usize {
            let (n, sum) = (17 + (iter % 23), AtomicUsize::new(0));
            pool.par_for(n, |_tid, i| { sum.fetch_add(i + 1, Ordering::Relaxed); });
            assert_eq!(sum.load(Ordering::Relaxed), n * (n + 1) / 2);
        }
    }
}
