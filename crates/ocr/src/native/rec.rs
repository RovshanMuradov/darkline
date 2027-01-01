//! Native NHWC inference engine for `PP-OCRv6_small_rec` and `PP-OCRv6_tiny_rec`.
//! Bit-exact 2-rib line cropping, LPT parallel execution on `EnginePool`, and page-wide blocked CTC GEMM.
#![allow(clippy::too_many_arguments)]

use std::ops::Range;

use crate::native::blocks::{
    match_backbone_block, match_conv, match_gelu, match_hardswish, match_silu, match_stem_v6,
    pack_dense_conv, BackboneBlock, Cursor, DenseConv, RawConv, StemInput, StemV6,
};
use crate::native::conv::{avgpool_3x2_nhwc, conv_dense_row, dw_conv_nhwc, layernorm_rows, svtr_mha_head_from_qkv, DwWeights};
use crate::native::gemm::{ctc_argmax_cond_softmax, gemm_packed, has_avx2_fma, Activation, Output, PackedB, PanelWidth};
use crate::native::onnx::parse_onnx;
use crate::native::pool::{par_or_single, par_or_single_with, AlignedBuf, EnginePool, LineBufs, RecArena, ThreadScratch};
use crate::paddle::Strip;
use crate::{CancelToken, ImageRef, OcrError};

struct Linear(PackedB, AlignedBuf);
impl Linear {
    #[inline(never)] fn from_pw_conv(rc: RawConv<'_>, ic: usize) -> Option<Self> { rc.is_pw(ic).then(|| Linear(rc.pack_w(PanelWidth::auto_kn(rc.ic, rc.oc)), rc.bias_or_zero())) }
    fn run(&self, pool: Option<&EnginePool>, inp: &[f32], out: &mut [f32], rows: usize, act: Activation) { gemm_packed(pool, inp, &self.0, out, rows, Output::Write(Some(self.1.as_slice()), act)); }
    fn add(&self, pool: Option<&EnginePool>, inp: &[f32], out: &mut [f32], rows: usize) { gemm_packed(pool, inp, &self.0, out, rows, Output::Add(self.1.as_slice())); }
}

struct LayerNorm(AlignedBuf, AlignedBuf, f32);
impl LayerNorm { fn run(&self, inp: &[f32], rows: usize, d: usize, out: &mut [f32]) { layernorm_rows(inp, rows, d, self.0.as_slice(), self.1.as_slice(), self.2, out); } }

struct SvtrBlock { ln1: LayerNorm, qkv: Linear, num_heads: usize, scale: f32, proj: Linear, ln2: LayerNorm, ffn1: Linear, ffn2: Linear }
enum RecStem { V6(Box<StemV6>), Tiny { conv0: DenseConv, conv1: DenseConv } }
enum RecNeck {
    SmallSvtr { shortcut: Linear, proj_in: Linear, local_dw: DwWeights, svtr: Box<[SvtrBlock; 2]>, final_ln: LayerNorm },
    TinyNeck { dw: DwWeights, dw_hs: Activation, pw: Linear, pw_hs: Activation, lin0: Linear },
}

pub(crate) struct NativeRecModel { stem: RecStem, blocks: Vec<BackboneBlock>, neck: RecNeck, ctc: Linear }
pub(crate) struct RecognizedPage { pub classes: Vec<u32>, pub probs: Vec<f32>, pub offsets: Vec<usize> }
impl NativeRecModel { pub fn num_classes(&self) -> usize { self.ctc.0.n } }

// ---------- Graph Matchers ----------

#[inline(never)]
fn match_linear<'a>(c: &Cursor<'a>, inp: &str, exp_k: usize, exp_n: Option<usize>, panel: Option<PanelWidth>) -> Option<(Linear, &'a str)> {
    let mm = c.next_op("MatMul").filter(|n| n.inputs[0] == inp)?;
    let (&[k, n], ws) = c.init_f32(mm.inputs[1])? else { return None };
    if k != exp_k || k > 1024 || n > 65_536 || exp_n.is_some_and(|e| n != e) { return None; }
    let (out, bs) = c.binary_init_f32("Add", mm.output, n)?;
    Some((Linear(PackedB::from_matmul_kn(ws, k, n, panel.unwrap_or_else(|| PanelWidth::auto_kn(k, n))), AlignedBuf::from_slice(bs)), out))
}

#[inline(never)]
fn match_layernorm<'a>(c: &Cursor<'a>, inp: &str, d: usize) -> Option<(LayerNorm, &'a str)> {
    let sub = c.binary("Sub", inp, c.unary_attr_ints("ReduceMean", inp, "axes", &[-1])?)?;
    let (pow, exp) = c.binary_scalar("Pow", sub)?;
    if (exp - 2.0).abs() > 1e-5 { return None; }
    let (add_eps, eps) = c.binary_scalar("Add", c.unary_attr_ints("ReduceMean", pow, "axes", &[-1])?)?;
    let (mul, gamma) = c.binary_init_f32("Mul", c.binary("Div", sub, c.unary("Sqrt", add_eps)?)?, d)?;
    let (out, beta) = c.binary_init_f32("Add", mul, d)?;
    Some((LayerNorm(AlignedBuf::from_slice(gamma), AlignedBuf::from_slice(beta), eps), out))
}

#[inline(never)]
fn match_slice<'a>(c: &Cursor<'a>, inp: &str, start: i64, end: i64) -> Option<&'a str> {
    let s = c.next_op("Slice")?;
    (s.inputs.len() >= 4 && s.inputs[0] == inp && c.init_i64(s.inputs[1])? == [start] && c.init_i64(s.inputs[2])? == [end]
        && c.init_i64(s.inputs[3])? == [0] && (s.inputs.len() < 5 || c.init_i64(s.inputs[4])? == [1])).then_some(s.output)
}
fn match_sq_slice<'a>(c: &Cursor<'a>, inp: &str, idx: i64) -> Option<&'a str> { c.unary_attr_ints("Squeeze", match_slice(c, inp, idx, idx + 1)?, "axes", &[0]) }

#[inline(never)]
fn match_svtr_block<'a>(c: &Cursor<'a>, x: &str, dim: usize) -> Option<(SvtrBlock, &'a str)> {
    let (ln1, ln1_out) = match_layernorm(c, x, dim)?;
    let (qkv, qkv_out) = match_linear(c, ln1_out, dim, Some(3 * dim), None)?;
    let rsh = c.next_op("Reshape").filter(|n| n.inputs[0] == qkv_out)?;
    let &[0, -1, 3, nh, hd] = c.init_i64(rsh.inputs[1])? else { return None };
    let (num_heads, head_dim) = (usize::try_from(nh).ok()?, usize::try_from(hd).ok()?);
    if num_heads.checked_mul(head_dim)? != dim { return None; }
    let qkv_t = c.transpose(rsh.output, &[2, 0, 3, 1, 4])?;
    let q = match_sq_slice(c, qkv_t, 0)?;
    let (q_mul, scale) = c.binary_scalar("Mul", q)?;
    let (q_rsh, k, v) = (c.binary("Reshape", q_mul, c.unary("Shape", q)?)?, match_sq_slice(c, qkv_t, 1)?, match_sq_slice(c, qkv_t, 2)?);
    let qk = c.binary("MatMul", q_rsh, c.transpose(k, &[0, 1, 3, 2])?)?;
    let av = c.binary("MatMul", c.unary_attr_i("Softmax", qk, "axis", 3)?, v)?;
    let (rsh_out, shape_name) = c.binary_other("Reshape", c.transpose(av, &[0, 2, 1, 3])?, false)?;
    if c.init_i64(shape_name)? != [0, -1, dim as i64] { return None; }
    let (proj, proj_out) = match_linear(c, rsh_out, dim, Some(dim), None)?;
    let res1 = c.comm("Add", x, proj_out)?;
    let (ln2, ln2_out) = match_layernorm(c, res1, dim)?;
    let (ffn1, ffn1_out) = match_linear(c, ln2_out, dim, None, None)?;
    let (ffn2, ffn2_out) = match_linear(c, match_silu(c, ffn1_out)?, ffn1.0.n, Some(dim), None)?;
    Some((SvtrBlock { ln1, qkv, num_heads, scale, proj, ln2, ffn1, ffn2 }, c.comm("Add", res1, ffn2_out)?))
}

#[inline(never)]
fn match_backbone<'a>(c: &Cursor<'a>, mut cur: &'a str, mut cur_c: usize) -> Option<(Vec<BackboneBlock>, &'a str, usize)> {
    let mut blocks = Vec::new();
    while c.peek().is_some_and(|n| n.op_type == "Conv") {
        let (blk, out, out_c) = match_backbone_block(c, cur, cur_c)?;
        if blk.sw != 1 { return None; }
        blocks.push(blk);
        (cur, cur_c) = (out, out_c);
    }
    if blocks.iter().filter(|b| b.sh == 2).count() != 2 { return None; }
    let ap = c.unary_node("AveragePool", cur)?;
    if ap.attr_ints("kernel_shape") != Some(&[3, 2]) || ap.attr_ints("strides") != Some(&[3, 2]) || ap.attr_ints("pads").unwrap_or(&[0; 4]) != [0; 4] { return None; }
    Some((blocks, ap.output, cur_c))
}

#[inline(never)]
fn match_pw_silu<'a>(c: &Cursor<'a>, inp: &str, ic: usize, exp_oc: Option<usize>) -> Option<(Linear, &'a str, usize)> {
    let rc = match_conv(c, inp, false)?;
    if exp_oc.is_some_and(|o| rc.oc != o) { return None; }
    let (oc, out) = (rc.oc, match_silu(c, rc.out_name)?);
    Some((Linear::from_pw_conv(rc, ic)?, out, oc))
}

#[inline(never)]
fn match_small_neck<'a>(c: &Cursor<'a>, pool_out: &str, cur_c: usize) -> Option<(RecNeck, &'a str, usize)> {
    let (shortcut, sc_silu, svtr_dim) = match_pw_silu(c, pool_out, cur_c, None)?;
    let (proj_in, pin_silu, _) = match_pw_silu(c, pool_out, cur_c, Some(svtr_dim))?;
    let dw_raw = match_conv(c, pin_silu, false)?;
    if !dw_raw.is_dw_k(1, 7, svtr_dim) { return None; }
    let (dw_silu, local_dw) = (match_silu(c, dw_raw.out_name)?, dw_raw.into_dw());
    let local_add = c.comm("Add", pin_silu, dw_silu)?;

    let (seq_len, sl2) = (match_sq_slice(c, c.unary("Shape", local_add)?, 3)?, match_slice(c, c.unary("Shape", local_add)?, 0, 2)?);
    let cat_s = c.next_op("Concat")?;
    if cat_s.inputs.len() != 2 || cat_s.inputs[0] != sl2 || cat_s.attr_i("axis")? != 0 || c.init_i64(cat_s.inputs[1])? != [-1] { return None; }
    let tr = c.transpose(c.binary("Reshape", local_add, cat_s.output)?, &[0, 2, 1])?;
    let (svtr0, s0_out) = match_svtr_block(c, tr, svtr_dim)?;
    let (svtr1, s1_out) = match_svtr_block(c, s0_out, svtr_dim)?;
    let (final_ln, fln_out) = match_layernorm(c, s1_out, svtr_dim)?;

    let usq = c.unary_attr_ints("Unsqueeze", seq_len, "axes", &[0])?;
    let cat_r = c.next_op("Concat")?;
    if cat_r.inputs.len() != 4 || cat_r.attr_i("axis")? != 0 || cat_r.inputs[2] != usq
        || c.init_i64(cat_r.inputs[0])? != [0] || c.init_i64(cat_r.inputs[1])? != [1] || c.init_i64(cat_r.inputs[3])? != [svtr_dim as i64]
    { return None; }
    let tr_b = c.transpose(c.binary("Reshape", fln_out, cat_r.output)?, &[0, 3, 1, 2])?;
    let tr_ctc = c.transpose(c.unary_attr_ints("Squeeze", c.comm("Add", tr_b, sc_silu)?, "axes", &[2])?, &[0, 2, 1])?;
    Some((RecNeck::SmallSvtr { shortcut, proj_in, local_dw, svtr: Box::new([svtr0, svtr1]), final_ln }, tr_ctc, svtr_dim))
}

#[inline(never)]
fn match_tiny_neck<'a>(c: &Cursor<'a>, pool_out: &str, cur_c: usize) -> Option<(RecNeck, &'a str, usize)> {
    let tr1 = c.transpose(c.transpose(c.unary_attr_ints("Squeeze", pool_out, "axes", &[2])?, &[0, 2, 1])?, &[0, 2, 1])?;
    let dw_raw = match_conv(c, c.unary_attr_ints("Unsqueeze", tr1, "axes", &[2])?, true)?;
    if !dw_raw.is_dw_k(1, 5, cur_c) { return None; }
    let ((hs1, a1, b1), dw) = (match_hardswish(c, dw_raw.out_name)?, dw_raw.into_dw());
    let pw_raw = match_conv(c, c.unary_attr_ints("Unsqueeze", hs1, "axes", &[2])?, true)?;
    if pw_raw.oc != cur_c { return None; }
    let ((hs2, a2, b2), pw) = (match_hardswish(c, pw_raw.out_name)?, Linear::from_pw_conv(pw_raw, cur_c)?);
    let (lin0, l0_out) = match_linear(c, c.transpose(hs2, &[0, 2, 1])?, cur_c, None, None)?;
    let k_ctc = lin0.0.n;
    Some((RecNeck::TinyNeck { dw, dw_hs: Activation::HardSwish { alpha: a1, beta: b1 }, pw, pw_hs: Activation::HardSwish { alpha: a2, beta: b2 }, lin0 }, l0_out, k_ctc))
}

#[inline(never)]
fn match_tiny_stem<'a>(c: &Cursor<'a>, inp: &str) -> Option<(RecStem, &'a str, usize)> {
    let rc0 = match_conv(c, inp, false)?;
    if !rc0.is_dense(3, 2, 3) { return None; }
    let rc1 = match_conv(c, match_gelu(c, rc0.out_name)?, false)?;
    if !rc1.is_dense(3, 2, rc0.oc) { return None; }
    let (out, ch) = (rc1.out_name, rc1.oc);
    Some((RecStem::Tiny { conv0: pack_dense_conv(rc0)?, conv1: pack_dense_conv(rc1)? }, out, ch))
}

/// Strictly match and compile `PP-OCRv6_small_rec` or `PP-OCRv6_tiny_rec`; `None` falls back to `rten`.
#[inline(never)]
pub(crate) fn try_load_rec(onnx_bytes: &[u8]) -> Option<NativeRecModel> {
    let graph = parse_onnx(onnx_bytes)?;
    let c = Cursor::new(&graph);
    let (stem, stem_out, stem_c, is_small) = if let Some((s, out)) = c.try_match(|c| match_stem_v6(c, graph.input)) {
        let ch = s.conv4.w.n; (RecStem::V6(Box::new(s)), out, ch, true)
    } else {
        let (s, out, ch) = match_tiny_stem(&c, graph.input)?; (s, out, ch, false)
    };
    let (blocks, pool_out, cur_c) = match_backbone(&c, stem_out, stem_c)?;
    let (neck, neck_out, ctc_k) = if is_small { match_small_neck(&c, pool_out, cur_c)? } else { match_tiny_neck(&c, pool_out, cur_c)? };
    let (ctc, logits) = match_linear(&c, neck_out, ctc_k, None, Some(PanelWidth::N16))?;
    (c.unary_attr_i("Softmax", logits, "axis", 2)? == graph.output && c.is_eof()).then_some(NativeRecModel { stem, blocks, neck, ctc })
}

// ---------- Bit-exact NHWC Line Cropping (AVX2 2-rib fast path + exact scalar oracle) ----------

const REC_H: usize = 48;

/// Crop one line strip into NHWC `[48, bw, 3]` normalized to `[-1, 1]` BGR (`p0 + t*(p1 - p0)`, zero drift).
#[inline(never)]
pub(crate) fn crop_line_nhwc(img: ImageRef<'_>, strip: &Strip, wi: usize, bw: usize, dst: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2")
        && let Some(ribs) = strip.two_ribs()
        && img.width() >= 2 && img.height() >= 2 && img.width().max(img.height()) <= 1 << 20
    {
        let (max_x, max_y) = (img.width() as f32 - 1.51, img.height() as f32 - 1.51);
        if [ribs.0, ribs.1, ribs.2, ribs.3].iter().all(|p| p.x >= 0.51 && p.x <= max_x && p.y >= 0.51 && p.y <= max_y) {
            let k = ((strip.thickness() / REC_H as f32).ceil() as usize).clamp(1, 4);
            dst[..REC_H * bw * 3].fill(0.0);
            unsafe { crop_line_2rib_interior_avx2(img, strip, ribs, wi, bw, k, dst) };
            return;
        }
    }
    crop_line_nhwc_scalar(img, strip, wi, bw, dst);
}

#[inline(never)]
fn crop_line_scalar_row(img: ImageRef<'_>, strip: &Strip, wi: usize, k: usize, v: usize, u_range: Range<usize>, dst_row: &mut [f32]) {
    let (wi_f, h_f, k_f, n_f) = (wi as f32, REC_H as f32, k as f32, (k * k) as f32);
    for u in u_range {
        let mut acc = [0.0f32; 3];
        for sy in 0..k {
            let t = (v as f32 + (sy as f32 + 0.5) / k_f) / h_f;
            for sx in 0..k {
                let p = strip.at((u as f32 + (sx as f32 + 0.5) / k_f) / wi_f, t);
                let px = img.sample(p.x, p.y);
                for c in 0..3 { acc[c] += px[c]; }
            }
        }
        for (dst_c, acc_c) in dst_row[u * 3..u * 3 + 3].iter_mut().zip([acc[2], acc[1], acc[0]]) { *dst_c = (acc_c / n_f / 255.0 - 0.5) / 0.5; }
    }
}

/// Portable scalar oracle for `crop_line_nhwc` (exact IEEE division matching `paddle::read_chunk`).
#[inline(never)]
pub(crate) fn crop_line_nhwc_scalar(img: ImageRef<'_>, strip: &Strip, wi: usize, bw: usize, dst: &mut [f32]) {
    dst[..REC_H * bw * 3].fill(0.0);
    let k = ((strip.thickness() / REC_H as f32).ceil() as usize).clamp(1, 4);
    for v in 0..REC_H { crop_line_scalar_row(img, strip, wi, k, v, 0..wi, &mut dst[v * bw * 3..(v + 1) * bw * 3]); }
}

/// Bit-exact non-FMA AVX2 2-rib interior line crop (`k in 1..=4`, exact IEEE divs for `to_bits()` parity).
#[cfg(target_arch = "x86_64")]
#[inline(never)] #[target_feature(enable = "avx2")]
unsafe fn crop_line_2rib_interior_avx2(img: ImageRef<'_>, strip: &Strip, ribs: (crate::Point, crate::Point, crate::Point, crate::Point), wi: usize, bw: usize, k: usize, dst: &mut [f32]) {
    use std::arch::x86_64::*;
    let ((tl, bl, tr, br), data, stride) = (ribs, img.data().as_ptr(), img.stride());
    let (wi_f, h_f, k_f, n_f) = (wi as f32, REC_H as f32, k as f32, (k * k) as f32);
    let (v_tlx, v_tly, v_blx, v_bly) = (_mm256_set1_ps(tl.x), _mm256_set1_ps(tl.y), _mm256_set1_ps(bl.x), _mm256_set1_ps(bl.y));
    let (v_dtx, v_dty, v_dbx, v_dby) = (_mm256_set1_ps(tr.x - tl.x), _mm256_set1_ps(tr.y - tl.y), _mm256_set1_ps(br.x - bl.x), _mm256_set1_ps(br.y - bl.y));
    let (v_wi, v_half, v_one, v_255, v_two, v_n, lanes07) = (_mm256_set1_ps(wi_f), _mm256_set1_ps(0.5), _mm256_set1_ps(1.0), _mm256_set1_ps(255.0), _mm256_set1_ps(2.0), _mm256_set1_ps(n_f), _mm256_setr_ps(0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0));
    let lerp = |a, d, t| _mm256_add_ps(a, _mm256_mul_ps(d, t));
    let sample8 = |px: __m256, py: __m256| -> Option<[__m256; 3]> {
        let (fx, fy) = (_mm256_sub_ps(px, v_half), _mm256_sub_ps(py, v_half));
        let (x0_v, y0_v) = (_mm256_cvttps_epi32(fx), _mm256_cvttps_epi32(fy));
        let (tx, ty) = (_mm256_sub_ps(fx, _mm256_cvtepi32_ps(x0_v)), _mm256_sub_ps(fy, _mm256_cvtepi32_ps(y0_v)));
        let (mut x0s, mut y0s, mut p, mut all_opaque) = ([0i32; 8], [0i32; 8], [[0i32; 8]; 4], u64::MAX);
        unsafe { _mm256_storeu_si256(x0s.as_mut_ptr().cast(), x0_v); _mm256_storeu_si256(y0s.as_mut_ptr().cast(), y0_v); }
        for i in 0..8 {
            let o0 = y0s[i] as usize * stride + x0s[i] as usize * 4;
            let (p0, p1) = unsafe { (std::ptr::read_unaligned(data.add(o0) as *const u64), std::ptr::read_unaligned(data.add(o0 + stride) as *const u64)) };
            all_opaque &= p0 & p1;
            (p[0][i], p[1][i], p[2][i], p[3][i]) = (p0 as u32 as i32, (p0 >> 32) as u32 as i32, p1 as u32 as i32, (p1 >> 32) as u32 as i32);
        }
        if (all_opaque & 0xFF00_0000_FF00_0000) != 0xFF00_0000_FF00_0000 { return None; }
        unsafe {
            let ld = |q: &[i32; 8]| _mm256_loadu_si256(q.as_ptr().cast());
            let (vr, vg, vb) = crate::simd_img::bilerp_rgba8_avx2(ld(&p[0]), ld(&p[1]), ld(&p[2]), ld(&p[3]), tx, _mm256_sub_ps(v_one, tx), ty, _mm256_sub_ps(v_one, ty));
            Some([vr, vg, vb])
        }
    };
    for v in 0..REC_H {
        let (row, mut u) = (&mut dst[v * bw * 3..(v + 1) * bw * 3], 0usize);
        while u + 8 <= wi {
            let (u_vec, mut acc, mut ok) = (_mm256_add_ps(_mm256_set1_ps(u as f32), lanes07), [_mm256_setzero_ps(); 3], true);
            'sub: for sy in 0..k {
                let v_t = _mm256_set1_ps((v as f32 + (sy as f32 + 0.5) / k_f) / h_f);
                for sx in 0..k {
                    let s = _mm256_div_ps(_mm256_add_ps(u_vec, _mm256_set1_ps((sx as f32 + 0.5) / k_f)), v_wi);
                    let (tx, ty, bx, by) = (lerp(v_tlx, v_dtx, s), lerp(v_tly, v_dty, s), lerp(v_blx, v_dbx, s), lerp(v_bly, v_dby, s));
                    let (px, py) = (lerp(tx, _mm256_sub_ps(bx, tx), v_t), lerp(ty, _mm256_sub_ps(by, ty), v_t));
                    if let Some(rgb) = sample8(px, py) { for c in 0..3 { acc[c] = _mm256_add_ps(acc[c], rgb[c]); } } else { ok = false; break 'sub; }
                }
            }
            if ok {
                let mut ch = [[0.0f32; 8]; 3];
                for (dst_c, a) in ch.iter_mut().zip([acc[2], acc[1], acc[0]]) {
                    let avg = if k == 1 { a } else { _mm256_div_ps(a, v_n) };
                    unsafe { _mm256_storeu_ps(dst_c.as_mut_ptr(), _mm256_mul_ps(_mm256_sub_ps(_mm256_div_ps(avg, v_255), v_half), v_two)) };
                }
                for i in 0..8 { row[(u + i) * 3..(u + i) * 3 + 3].copy_from_slice(&[ch[0][i], ch[1][i], ch[2][i]]); }
            } else { crop_line_scalar_row(img, strip, wi, k, v, u..u + 8, row); }
            u += 8;
        }
        if u < wi { crop_line_scalar_row(img, strip, wi, k, v, u..wi, row); }
    }
}

// ---------- Execution ----------

impl NativeRecModel {
    /// Run recognition for all lines on a page (LPT-ordered via ascending `order`, inter-line or
    /// intra-line parallel, followed by one page-wide blocked CTC GEMM + conditional AVX2 softmax).
    #[inline(never)]
    pub fn recognize_page(&self, pool: &EnginePool, img: ImageRef<'_>, boxes: &[(Strip, f32)], widths: &[usize], line_bws: &[usize], order: &[usize], arena: &mut RecArena, cancel: &CancelToken) -> Result<RecognizedPage, OcrError> {
        let (n_lines, nt, k) = (boxes.len(), pool.num_threads(), self.ctc.0.k);
        assert_eq!(order.len(), n_lines);
        arena.ensure_scratch(nt);
        let too_large = || OcrError::InvalidImage("recognition page too large".into());
        let (mut offsets, mut total_t) = (Vec::with_capacity(n_lines + 1), 0usize);
        for &bw in line_bws { offsets.push(total_t); total_t = total_t.checked_add(bw / 8).ok_or_else(too_large)?; }
        offsets.push(total_t);
        let hidden_len = total_t.checked_mul(k).filter(|&n| n <= isize::MAX as usize / size_of::<f32>()).ok_or_else(too_large)?;
        let mut is_line_start = vec![false; total_t];
        for &off in &offsets[..n_lines] { is_line_start[off] = true; }
        arena.hidden_page.ensure_len(hidden_len);

        // `order` is ascending by width (and therefore `line_bws`); reversing schedules longest lines first.
        if n_lines < nt {
            for &li in order.iter().rev() {
                cancel.check()?;
                let out = &mut arena.hidden_page.as_mut_slice()[offsets[li] * k..offsets[li + 1] * k];
                self.run_line(Some(pool), img, &boxes[li].0, widths[li], line_bws[li], out, &mut arena.line_bufs[0], &mut arena.scratch);
            }
        } else {
            let (hidden_addr, lines, scratch) = (arena.hidden_page.as_mut_ptr() as usize, arena.line_bufs.as_mut_ptr() as usize, arena.scratch.as_mut_ptr() as usize);
            pool.par_for(n_lines, |tid, task_idx| {
                if cancel.is_cancelled() { return; }
                let li = order[n_lines - 1 - task_idx];
                unsafe {
                    let out = std::slice::from_raw_parts_mut((hidden_addr as *mut f32).add(offsets[li] * k), (offsets[li + 1] - offsets[li]) * k);
                    self.run_line(None, img, &boxes[li].0, widths[li], line_bws[li], out, &mut *(lines as *mut LineBufs).add(tid), std::slice::from_mut(&mut *(scratch as *mut ThreadScratch).add(tid)));
                }
            });
        }
        cancel.check()?;
        let (mut classes, mut probs) = (vec![0u32; total_t], vec![0.0f32; total_t]);
        ctc_argmax_cond_softmax(pool, arena.hidden_page.as_slice(), &self.ctc.0, self.ctc.1.as_slice(), total_t, &is_line_start, &mut classes, &mut probs, &mut arena.scratch, cancel);
        cancel.check()?;
        Ok(RecognizedPage { classes, probs, offsets })
    }

    #[inline(never)]
    fn run_line(&self, pool: Option<&EnginePool>, img: ImageRef<'_>, strip: &Strip, wi: usize, bw: usize, out_hidden: &mut [f32], lb: &mut LineBufs, scratch: &mut [ThreadScratch]) {
        let (mut h, mut w) = (REC_H / 4, bw / 4);
        match &self.stem {
            RecStem::V6(stem) => {
                lb.b.ensure_len(REC_H * bw * 3);
                crop_line_nhwc(img, strip, wi, bw, lb.b.as_mut_slice());
                lb.a.ensure_len(h * w * stem.conv4.w.n);
                let (src, dst) = (lb.b.as_ptr() as usize, lb.a.as_mut_ptr() as usize);
                par_or_single_with(pool, scratch, w.div_ceil(64), |sc, tile| {
                    let x = tile * 64;
                    unsafe { stem.run_tile(StemInput::F32(src as *const f32), REC_H, bw, 0..h, x..(x + 64).min(w), dst as *mut f32, sc) };
                });
            }
            RecStem::Tiny { conv0, conv1 } => {
                // Crop into `lb.a` (same capacity as `conv1` output) so `lb.c` stays tiny for `TinyNeck`.
                lb.a.ensure_len(REC_H * bw * 3);
                crop_line_nhwc(img, strip, wi, bw, lb.a.as_mut_slice());
                tiny_conv(pool, &lb.a, &mut lb.b, REC_H, bw, conv0, Activation::Gelu);
                tiny_conv(pool, &lb.b, &mut lb.a, REC_H / 2, bw / 2, conv1, Activation::None);
            }
        }
        for blk in &self.blocks { (h, w) = blk.run_pingpong(pool, &mut lb.a, &mut lb.b, h, w, scratch); }
        debug_assert_eq!(h, 3);
        let (channels, tlen) = (self.blocks.last().unwrap().pw2_w.n, w / 2);
        lb.b.ensure_len(tlen * channels);
        avgpool_3x2_nhwc(lb.a.as_slice(), w, channels, lb.b.as_mut_slice());
        // Below 64 steps the barriers cost more than parallelizing attention saves.
        let neck_pool = pool.filter(|_| tlen >= 64);
        match &self.neck {
            RecNeck::SmallSvtr { shortcut, proj_in, local_dw, svtr, final_ln } => {
                let dim = shortcut.0.n;
                lb.a.ensure_len(tlen * dim); lb.c.ensure_len(tlen * dim);
                shortcut.run(neck_pool, lb.b.as_slice(), lb.a.as_mut_slice(), tlen, Activation::Silu);
                proj_in.run(neck_pool, lb.b.as_slice(), lb.c.as_mut_slice(), tlen, Activation::Silu);
                lb.b.ensure_len(tlen * dim);
                dw_conv_nhwc(None, lb.c.as_slice(), 1, tlen, local_dw, 1, 1, 0, 3, 1, tlen, lb.b.as_mut_slice(), Activation::Silu, None, scratch);
                add_inplace(lb.b.as_mut_slice(), lb.c.as_slice(), tlen * dim);
                let mut qkv = std::mem::take(&mut scratch[0].buf_d);
                for blk in svtr.iter() {
                    blk.ln1.run(lb.b.as_slice(), tlen, dim, lb.c.as_mut_slice());
                    qkv.ensure_len(tlen * 3 * dim);
                    blk.qkv.run(neck_pool, lb.c.as_slice(), qkv.as_mut_slice(), tlen, Activation::None);
                    blk.attention(neck_pool, qkv.as_slice(), tlen, lb.c.as_mut_slice(), scratch);
                    blk.proj.add(neck_pool, lb.c.as_slice(), lb.b.as_mut_slice(), tlen);
                    blk.ln2.run(lb.b.as_slice(), tlen, dim, lb.c.as_mut_slice());
                    qkv.ensure_len(tlen * blk.ffn1.0.n);
                    blk.ffn1.run(neck_pool, lb.c.as_slice(), qkv.as_mut_slice(), tlen, Activation::Silu);
                    blk.ffn2.add(neck_pool, qkv.as_slice(), lb.b.as_mut_slice(), tlen);
                }
                scratch[0].buf_d = qkv;
                final_ln.run(lb.b.as_slice(), tlen, dim, out_hidden);
                add_inplace(out_hidden, lb.a.as_slice(), tlen * dim);
            }
            RecNeck::TinyNeck { dw, dw_hs, pw, pw_hs, lin0 } => {
                lb.a.ensure_len(tlen * dw.c); lb.c.ensure_len(tlen * dw.c);
                dw_conv_nhwc(None, lb.b.as_slice(), 1, tlen, dw, 1, 1, 0, 2, 1, tlen, lb.a.as_mut_slice(), *dw_hs, None, scratch);
                pw.run(None, lb.a.as_slice(), lb.c.as_mut_slice(), tlen, *pw_hs);
                lin0.run(None, lb.c.as_slice(), out_hidden, tlen, Activation::None);
            }
        }
    }
}

#[inline(never)]
fn tiny_conv(pool: Option<&EnginePool>, input: &AlignedBuf, out: &mut AlignedBuf, h: usize, w: usize, conv: &DenseConv, act: Activation) {
    let (ic, oc, row) = (conv.w.k / 9, conv.w.n, w / 2 * conv.w.n);
    out.ensure_len(h / 2 * row);
    let (dst, epi) = (out.as_mut_ptr() as usize, conv.epi(act));
    par_or_single(pool, h / 2, |_, y| unsafe { conv_dense_row(input.as_ptr(), h, 0, w, ic, &conv.w, 3, 3, 2, 2, 1, 1, y, w / 2, (dst as *mut f32).add(y * row), oc, epi); });
}

#[inline(never)]
fn add_inplace(dst: &mut [f32], src: &[f32], len: usize) { for (d, &s) in dst[..len].iter_mut().zip(&src[..len]) { *d += s; } }

impl SvtrBlock {
    #[inline(never)]
    fn attention(&self, pool: Option<&EnginePool>, qkv: &[f32], tlen: usize, out: &mut [f32], scratch: &mut [ThreadScratch]) {
        let (c, head_dim) = (self.proj.0.n, self.proj.0.n / self.num_heads);
        let (d_pad, dst, use_avx2) = (head_dim.div_ceil(8) * 8, out.as_mut_ptr() as usize, has_avx2_fma());
        let need = 3 * tlen * d_pad + 4 * tlen;
        par_or_single_with(pool, scratch, self.num_heads, |sc, head| {
            sc.buf_c.ensure_len(need);
            unsafe { svtr_mha_head_from_qkv(qkv.as_ptr(), tlen, c, head, head_dim, d_pad, self.scale, sc.buf_c.as_mut_ptr(), dst as *mut f32, use_avx2) };
        });
    }
}
