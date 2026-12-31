//! Native NHWC inference engine for `PP-OCRv6_small_rec` and `PP-OCRv6_tiny_rec`.
//!
//! Executes:
//! - Exact baseline `bw` per line (100% preserving `ReduceMean` SE statistics!)
//! - Specialized fast 2-rib line cropping with exact `p0 + t*(p1 - p0)` coordinates
//! - LPT inter-line parallel backbone + neck/SVTR on `EnginePool` (zero barrier storms, L2-resident!)
//! - Decoupled page-wide blocked CTC GEMM (`[Total_T, K] @ [K, C_dict]`) with fused argmax +
//!   conditional AVX2 `exp` ONLY on emitted non-blank non-duplicate characters!

use std::ops::Range;

use crate::native::blocks::{
    match_backbone_block, match_conv, match_gelu, match_hardswish, match_silu, match_stem_v6,
    pack_dense_conv, BackboneBlock, Cursor, DenseConv, StemInput, StemV6,
};
use crate::native::conv::{
    avgpool_3x2_nhwc, conv_dense_row, dw_conv_nhwc, layernorm_rows, svtr_mha_head_from_qkv,
    DwWeights,
};
use crate::native::gemm::{
    ctc_argmax_cond_softmax, gemm_packed, has_avx2_fma, Activation, Epilogue, Output, PackedB,
    PanelWidth,
};
use crate::native::onnx::parse_onnx;
use crate::native::pool::{
    par_or_single, AlignedBuf, EnginePool, LineBufs, RecArena, ThreadScratch,
};
use crate::paddle::Strip;
use crate::{CancelToken, ImageRef, OcrError, Point};

struct LinearLayer {
    w: PackedB,
    b: AlignedBuf,
}

struct LayerNormWeights {
    gamma: AlignedBuf,
    beta: AlignedBuf,
    eps: f32,
}

struct SvtrBlock {
    ln1: LayerNormWeights,
    qkv: LinearLayer, // 120 -> 360
    num_heads: usize,
    head_dim: usize,
    scale: f32,
    proj: LinearLayer, // 120 -> 120
    ln2: LayerNormWeights,
    ffn1: LinearLayer, // 120 -> 240 (+ SiLU)
    ffn2: LinearLayer, // 240 -> 120
}

enum RecStem {
    V6(Box<StemV6>),
    Tiny { conv0: DenseConv, conv1: DenseConv },
}

enum RecNeck {
    SmallSvtr {
        shortcut: DenseConv, // 384 -> 120 1x1 + SiLU
        proj_in: DenseConv,  // 384 -> 120 1x1 + SiLU
        local_dw: DwWeights, // 120 DW 1x7 + SiLU (pad_left=3)
        svtr: Box<[SvtrBlock; 2]>,
        final_ln: LayerNormWeights,
    },
    TinyNeck {
        dw: DwWeights, // 160 DW 1x5 (pad_left=2)
        dw_hs: Activation,
        pw: DenseConv, // 160 -> 160 1x1
        pw_hs: Activation,
        lin0: LinearLayer, // 160 -> 80
    },
}

pub(crate) struct NativeRecModel {
    stem: RecStem,
    blocks: Vec<BackboneBlock>,
    neck: RecNeck,
    ctc: LinearLayer,
}

pub(crate) struct RecognizedPage {
    pub classes: Vec<u32>,
    pub probs: Vec<f32>,
    pub offsets: Vec<usize>,
}

impl NativeRecModel {
    pub fn num_classes(&self) -> usize {
        self.ctc.w.n
    }
}

/// Strictly match and compile `PP-OCRv6_small_rec` or `PP-OCRv6_tiny_rec`.
/// Returns `None` for v5 / Arabic / unrecognized models so caller falls back to `rten::Model`.
pub(crate) fn try_load_rec(onnx_bytes: &[u8]) -> Option<NativeRecModel> {
    let graph = parse_onnx(onnx_bytes)?;
    if graph.opset < 11 || graph.inputs.len() != 1 || graph.outputs.len() != 1 {
        return None;
    }
    try_match_small_rec(&graph).or_else(|| try_match_tiny_rec(&graph))
}

fn match_matmul_add(c: &mut Cursor<'_>, expected_in: &str, panel_override: Option<PanelWidth>) -> Option<(LinearLayer, String)> {
    let mm = c.next_op("MatMul")?;
    if mm.inputs.len() != 2 || mm.inputs[0] != expected_in || mm.outputs.len() != 1 {
        return None;
    }
    let (wd, ws) = c.init_f32(&mm.inputs[1])?;
    if wd.len() != 2 || wd[0] > 1024 || wd[1] > 65_536 {
        return None;
    }
    let (k, n) = (wd[0], wd[1]);
    let (out, bs) = c.binary_init_f32("Add", &mm.outputs[0], n)?;
    let panel = panel_override.unwrap_or_else(|| PanelWidth::auto_kn(k, n));
    Some((LinearLayer { w: PackedB::from_matmul_kn(ws, k, n, panel), b: AlignedBuf::from_slice(bs) }, out))
}

fn match_layernorm(c: &mut Cursor<'_>, expected_in: &str, d: usize) -> Option<(LayerNormWeights, String)> {
    let rm1 = c.unary_attr_ints("ReduceMean", expected_in, "axes", &[-1])?;
    let sub = c.binary("Sub", expected_in, &rm1)?;
    let (pow, exp) = c.binary_scalar("Pow", &sub)?;
    if (exp - 2.0).abs() > 1e-5 {
        return None;
    }
    let rm2 = c.unary_attr_ints("ReduceMean", &pow, "axes", &[-1])?;
    let (add_eps, eps) = c.binary_scalar("Add", &rm2)?;
    let sqrt = c.unary("Sqrt", &add_eps)?;
    let div = c.binary("Div", &sub, &sqrt)?;
    let (mul, gamma) = c.binary_init_f32("Mul", &div, d)?;
    let (out, beta) = c.binary_init_f32("Add", &mul, d)?;
    Some((LayerNormWeights { gamma: AlignedBuf::from_slice(gamma), beta: AlignedBuf::from_slice(beta), eps }, out))
}

fn match_slice(c: &mut Cursor<'_>, input: &str, start: i64, end: i64) -> Option<String> {
    let slice = c.next_op("Slice")?;
    (slice.inputs.len() >= 4
        && slice.inputs[0] == input
        && c.init_i64(&slice.inputs[1])? == [start]
        && c.init_i64(&slice.inputs[2])? == [end]
        && c.init_i64(&slice.inputs[3])? == [0]
        && (slice.inputs.len() < 5 || c.init_i64(&slice.inputs[4])? == [1]))
    .then(|| slice.outputs[0].clone())
}

fn match_squeezed_slice(c: &mut Cursor<'_>, input: &str, index: i64) -> Option<String> {
    let slice = match_slice(c, input, index, index + 1)?;
    c.unary_attr_ints("Squeeze", &slice, "axes", &[0])
}

fn match_svtr_block(c: &mut Cursor<'_>, x_name: &str, dim: usize) -> Option<(SvtrBlock, String)> {
    let (ln1, ln1_out) = match_layernorm(c, x_name, dim)?;
    let (qkv, qkv_out) = match_matmul_add(c, &ln1_out, None)?;
    if qkv.w.k != dim || qkv.w.n != 3 * dim {
        return None;
    }

    // Reshape([0, -1, 3, H, d]) -> Transpose([2, 0, 3, 1, 4])
    let rsh = c.next_op("Reshape")?;
    if rsh.inputs.len() != 2 || rsh.inputs[0] != qkv_out {
        return None;
    }
    let shape = c.init_i64(&rsh.inputs[1])?;
    if shape.len() != 5 || shape[0] != 0 || shape[1] != -1 || shape[2] != 3 {
        return None;
    }
    let (num_heads, head_dim) = (usize::try_from(shape[3]).ok()?, usize::try_from(shape[4]).ok()?);
    if num_heads.checked_mul(head_dim)? != dim {
        return None;
    }
    let qkv_t = c.unary_attr_ints("Transpose", &rsh.outputs[0], "perm", &[2, 0, 3, 1, 4])?;

    // Q slice(0..1) -> Squeeze(0) -> Mul(scale) -> Shape -> Reshape; K(1..2); V(2..3)
    let q = match_squeezed_slice(c, &qkv_t, 0)?;
    let (q_mul, scale) = c.binary_scalar("Mul", &q)?;
    let q_sh = c.unary("Shape", &q)?;
    let q_rsh = c.binary("Reshape", &q_mul, &q_sh)?;
    let k = match_squeezed_slice(c, &qkv_t, 1)?;
    let v = match_squeezed_slice(c, &qkv_t, 2)?;

    let kt = c.unary_attr_ints("Transpose", &k, "perm", &[0, 1, 3, 2])?;
    let qk = c.binary("MatMul", &q_rsh, &kt)?;
    let sm = c.unary_attr_i("Softmax", &qk, "axis", 3)?;
    let av = c.binary("MatMul", &sm, &v)?;
    let tr_out = c.unary_attr_ints("Transpose", &av, "perm", &[0, 2, 1, 3])?;
    let rsh_out = c.binary_init_i64("Reshape", &tr_out, &[0, -1, dim as i64])?;

    let (proj, proj_out) = match_matmul_add(c, &rsh_out, None)?;
    if proj.w.k != dim || proj.w.n != dim {
        return None;
    }
    let res1 = c.comm("Add", x_name, &proj_out)?;

    let (ln2, ln2_out) = match_layernorm(c, &res1, dim)?;
    let (ffn1, ffn1_out) = match_matmul_add(c, &ln2_out, None)?;
    let silu_out = match_silu(c, &ffn1_out)?;
    let (ffn2, ffn2_out) = match_matmul_add(c, &silu_out, None)?;
    if ffn1.w.k != dim || ffn2.w.k != ffn1.w.n || ffn2.w.n != dim {
        return None;
    }
    let res2 = c.comm("Add", &res1, &ffn2_out)?;

    Some((SvtrBlock { ln1, qkv, num_heads, head_dim, scale, proj, ln2, ffn1, ffn2 }, res2))
}

fn match_backbone(c: &mut Cursor<'_>, mut cur_name: String, mut cur_c: usize) -> Option<(Vec<BackboneBlock>, String, usize)> {
    let mut blocks = Vec::new();
    while c.peek().is_some_and(|n| n.op_type == "Conv") {
        let (blk, out_name, out_c) = match_backbone_block(c, &cur_name, cur_c)?;
        if blk.sw != 1 {
            return None;
        }
        blocks.push(blk);
        cur_name = out_name;
        cur_c = out_c;
    }
    // Both recognizers feed exactly three rows into the final height reduction.
    if blocks.iter().filter(|b| b.sh == 2).count() != 2 {
        return None;
    }
    let ap = c.next_op("AveragePool")?;
    if ap.inputs[0] != cur_name
        || ap.attr_ints("kernel_shape") != Some(&[3, 2])
        || ap.attr_ints("strides") != Some(&[3, 2])
        || ap.attr_ints("pads").unwrap_or(&[0; 4]) != [0; 4]
    {
        return None;
    }
    Some((blocks, ap.outputs[0].clone(), cur_c))
}

fn match_ctc(c: &mut Cursor<'_>, input: &str, channels: usize, output: &str) -> Option<LinearLayer> {
    let (ctc, logits) = match_matmul_add(c, input, Some(PanelWidth::N16))?;
    let sm = c.unary_attr_i("Softmax", &logits, "axis", 2)?;
    (ctc.w.k == channels && sm == output && c.is_eof()).then_some(ctc)
}

fn try_match_small_rec(graph: &crate::native::onnx::Graph) -> Option<NativeRecModel> {
    let mut c = Cursor::new(graph);
    let (stem, stem_out) = match_stem_v6(&mut c, &graph.inputs[0])?;
    let (blocks, pool_out, cur_c) = match_backbone(&mut c, stem_out, stem.conv4.w.n)?;

    // Shortcut branch: Conv 1x1 + BN + SiLU
    let sc_raw = match_conv(&mut c, &pool_out, false)?;
    if sc_raw.is_dw || sc_raw.kh != 1 || sc_raw.kw != 1 || sc_raw.ic != cur_c {
        return None;
    }
    let svtr_dim = sc_raw.oc;
    let sc_silu = match_silu(&mut c, &sc_raw.out_name)?;
    let shortcut = pack_dense_conv(sc_raw)?;

    // Main branch: Conv 1x1 + BN + SiLU -> DW 1x7 + BN + SiLU -> Add
    let pin_raw = match_conv(&mut c, &pool_out, false)?;
    if pin_raw.is_dw || pin_raw.kh != 1 || pin_raw.kw != 1 || pin_raw.ic != cur_c || pin_raw.oc != svtr_dim {
        return None;
    }
    let pin_silu = match_silu(&mut c, &pin_raw.out_name)?;
    let proj_in = pack_dense_conv(pin_raw)?;

    let dw_raw = match_conv(&mut c, &pin_silu, false)?;
    if !dw_raw.is_dw || dw_raw.kh != 1 || dw_raw.kw != 7 || dw_raw.ic != svtr_dim {
        return None;
    }
    let dw_silu = match_silu(&mut c, &dw_raw.out_name)?;
    let local_dw = DwWeights::from_oihw(&dw_raw.w, dw_raw.bias.as_deref(), svtr_dim, 1, 7);
    let local_add = c.comm("Add", &pin_silu, &dw_silu)?;

    // Shape/Slice/Squeeze/Shape/Slice/Concat/Reshape/Transpose([0,2,1]) -> [B, T, svtr_dim]
    let sh1 = c.unary("Shape", &local_add)?;
    let seq_len = match_squeezed_slice(&mut c, &sh1, 3)?;
    let sh2 = c.unary("Shape", &local_add)?;
    let sl2 = match_slice(&mut c, &sh2, 0, 2)?;
    let cat_s = c.next_op("Concat")?;
    if cat_s.inputs.len() != 2 || cat_s.inputs[0] != sl2 || cat_s.attr_i("axis")? != 0 || c.init_i64(&cat_s.inputs[1])? != [-1] {
        return None;
    }
    let rsh = c.binary("Reshape", &local_add, &cat_s.outputs[0])?;
    let tr = c.unary_attr_ints("Transpose", &rsh, "perm", &[0, 2, 1])?;

    let (svtr0, s0_out) = match_svtr_block(&mut c, &tr, svtr_dim)?;
    let (svtr1, s1_out) = match_svtr_block(&mut c, &s0_out, svtr_dim)?;
    let (final_ln, fln_out) = match_layernorm(&mut c, &s1_out, svtr_dim)?;

    // Unsqueeze -> Concat -> Reshape -> Transpose([0,3,1,2]) -> Add(shortcut) -> Squeeze(2) -> Transpose([0,2,1])
    let usq = c.unary_attr_ints("Unsqueeze", &seq_len, "axes", &[0])?;
    let cat_r = c.next_op("Concat")?;
    if cat_r.inputs.len() != 4 || cat_r.attr_i("axis")? != 0
        || c.init_i64(&cat_r.inputs[0])? != [0] || c.init_i64(&cat_r.inputs[1])? != [1]
        || cat_r.inputs[2] != usq || c.init_i64(&cat_r.inputs[3])? != [svtr_dim as i64]
    {
        return None;
    }
    let rsh_b = c.binary("Reshape", &fln_out, &cat_r.outputs[0])?;
    let tr_b = c.unary_attr_ints("Transpose", &rsh_b, "perm", &[0, 3, 1, 2])?;
    let add_sc = c.comm("Add", &tr_b, &sc_silu)?;
    let sq_h = c.unary_attr_ints("Squeeze", &add_sc, "axes", &[2])?;
    let tr_ctc = c.unary_attr_ints("Transpose", &sq_h, "perm", &[0, 2, 1])?;

    let ctc = match_ctc(&mut c, &tr_ctc, svtr_dim, &graph.outputs[0])?;
    Some(NativeRecModel {
        stem: RecStem::V6(Box::new(stem)),
        blocks,
        neck: RecNeck::SmallSvtr { shortcut, proj_in, local_dw, svtr: Box::new([svtr0, svtr1]), final_ln },
        ctc,
    })
}

fn try_match_tiny_rec(graph: &crate::native::onnx::Graph) -> Option<NativeRecModel> {
    let mut c = Cursor::new(graph);

    // Stem: Conv0(3->24, 3x3 s2 p1) + BN + GELU -> Conv1(24->48, 3x3 s2 p1) + BN
    let rc0 = match_conv(&mut c, &graph.inputs[0], false)?;
    if rc0.is_dw || rc0.kh != 3 || rc0.kw != 3 || rc0.sh != 2 || rc0.sw != 2 || rc0.ic != 3 {
        return None;
    }
    let g0 = match_gelu(&mut c, &rc0.out_name)?;
    let rc1 = match_conv(&mut c, &g0, false)?;
    if rc1.is_dw || rc1.kh != 3 || rc1.kw != 3 || rc1.sh != 2 || rc1.sw != 2 || rc1.ic != rc0.oc {
        return None;
    }
    let (blocks, pool_out, cur_c) = match_backbone(&mut c, rc1.out_name.clone(), rc1.oc)?;
    let (conv0, conv1) = (pack_dense_conv(rc0)?, pack_dense_conv(rc1)?);

    let sq0 = c.unary_attr_ints("Squeeze", &pool_out, "axes", &[2])?;
    let tr0 = c.unary_attr_ints("Transpose", &sq0, "perm", &[0, 2, 1])?;
    let tr1 = c.unary_attr_ints("Transpose", &tr0, "perm", &[0, 2, 1])?;
    let usq0 = c.unary_attr_ints("Unsqueeze", &tr1, "axes", &[2])?;

    // DW 1x5 + Squeeze(2) + BN1d + HardSwish
    let dw_raw = match_conv(&mut c, &usq0, true)?;
    if !dw_raw.is_dw || dw_raw.kh != 1 || dw_raw.kw != 5 || dw_raw.ic != cur_c {
        return None;
    }
    let (hs1_out, alpha1, beta1) = match_hardswish(&mut c, &dw_raw.out_name)?;
    let dw = DwWeights::from_oihw(&dw_raw.w, dw_raw.bias.as_deref(), cur_c, 1, 5);

    // Unsqueeze(2) -> PW 1x1 + Squeeze(2) + BN1d + HardSwish
    let usq1 = c.unary_attr_ints("Unsqueeze", &hs1_out, "axes", &[2])?;
    let pw_raw = match_conv(&mut c, &usq1, true)?;
    if pw_raw.is_dw || pw_raw.kh != 1 || pw_raw.kw != 1 || pw_raw.ic != cur_c || pw_raw.oc != cur_c {
        return None;
    }
    let (hs2_out, alpha2, beta2) = match_hardswish(&mut c, &pw_raw.out_name)?;
    let pw = pack_dense_conv(pw_raw)?;

    // Transpose([0,2,1]) -> Linear0(160->80) -> Linear1(80->6906) -> Softmax(axis=2)
    let tr2 = c.unary_attr_ints("Transpose", &hs2_out, "perm", &[0, 2, 1])?;
    let (lin0, l0_out) = match_matmul_add(&mut c, &tr2, None)?;
    if lin0.w.k != cur_c {
        return None;
    }
    let ctc = match_ctc(&mut c, &l0_out, lin0.w.n, &graph.outputs[0])?;
    Some(NativeRecModel {
        stem: RecStem::Tiny { conv0, conv1 },
        blocks,
        neck: RecNeck::TinyNeck {
            dw,
            dw_hs: Activation::HardSwish { alpha: alpha1, beta: beta1 },
            pw,
            pw_hs: Activation::HardSwish { alpha: alpha2, beta: beta2 },
            lin0,
        },
        ctc,
    })
}

// ---------- Bit-exact NHWC Line Cropping (AVX2 2-rib fast path + exact scalar oracle) ----------

const REC_H: usize = 48;

/// Crop one line strip directly into NHWC `[48, bw, 3]` normalized to `[-1, 1]` BGR,
/// preserving exact sampling coordinates (`p0 + t*(p1 - p0)`, zero float drift!).
pub(crate) fn crop_line_nhwc(img: ImageRef<'_>, strip: &Strip, wi: usize, bw: usize, dst: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2")
        && let Some((tl, bl, tr, br)) = strip.two_ribs()
        && img.width() >= 2
        && img.height() >= 2
        && img.width().max(img.height()) <= 1 << 20
    {
        let (max_x, max_y) = (img.width() as f32 - 1.51, img.height() as f32 - 1.51);
        if [tl, bl, tr, br].iter().all(|p| p.x >= 0.51 && p.x <= max_x && p.y >= 0.51 && p.y <= max_y) {
            let k = ((strip.thickness() / REC_H as f32).ceil() as usize).clamp(1, 4);
            dst[..REC_H * bw * 3].fill(0.0);
            unsafe { crop_line_2rib_interior_avx2(img, (tl, bl, tr, br), wi, bw, k, dst) };
            return;
        }
    }
    crop_line_nhwc_scalar(img, strip, wi, bw, dst);
}

#[allow(clippy::too_many_arguments)]
fn crop_line_scalar_row_range(
    img: ImageRef<'_>,
    strip: Option<&Strip>,
    two_ribs: Option<(Point, Point, Point, Point)>,
    wi: usize,
    bw: usize,
    k: usize,
    v: usize,
    u_range: Range<usize>,
    dst: &mut [f32],
) {
    let (wi_f, h_f, k_f, n_f) = (wi as f32, REC_H as f32, k as f32, (k * k) as f32);
    let row_off = v * bw * 3;
    for u in u_range {
        let mut acc = [0.0f32; 3];
        for sy in 0..k {
            let t = (v as f32 + (sy as f32 + 0.5) / k_f) / h_f;
            for sx in 0..k {
                let s = (u as f32 + (sx as f32 + 0.5) / k_f) / wi_f;
                let p = if let Some((tl, bl, tr, br)) = two_ribs {
                    let (top_x, top_y) = (tl.x + (tr.x - tl.x) * s, tl.y + (tr.y - tl.y) * s);
                    let (bot_x, bot_y) = (bl.x + (br.x - bl.x) * s, bl.y + (br.y - bl.y) * s);
                    Point::new(top_x + (bot_x - top_x) * t, top_y + (bot_y - top_y) * t)
                } else {
                    strip.unwrap().at(s, t)
                };
                let px = img.sample(p.x, p.y);
                acc[0] += px[0];
                acc[1] += px[1];
                acc[2] += px[2];
            }
        }
        let d = row_off + u * 3;
        dst[d] = (acc[2] / n_f / 255.0 - 0.5) / 0.5;
        dst[d + 1] = (acc[1] / n_f / 255.0 - 0.5) / 0.5;
        dst[d + 2] = (acc[0] / n_f / 255.0 - 0.5) / 0.5;
    }
}

/// Portable scalar oracle for `crop_line_nhwc` (exact `p0 + t*(p1 - p0)` coordinates and
/// exact IEEE division matching `paddle::read_chunk`).
pub(crate) fn crop_line_nhwc_scalar(img: ImageRef<'_>, strip: &Strip, wi: usize, bw: usize, dst: &mut [f32]) {
    dst[..REC_H * bw * 3].fill(0.0);
    let k = ((strip.thickness() / REC_H as f32).ceil() as usize).clamp(1, 4);
    let two_ribs = strip.two_ribs();
    for v in 0..REC_H {
        crop_line_scalar_row_range(img, Some(strip), two_ribs, wi, bw, k, v, 0..wi, dst);
    }
}

/// Bit-exact non-FMA AVX2 2-rib interior line crop (`k in 1..=4`).
/// Keeps `#[target_feature(enable = "avx2")]` (no FMA) and exact IEEE divisions so every pixel
/// matches `crop_line_nhwc_scalar` and `paddle::read_chunk` bit-for-bit.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn crop_line_2rib_interior_avx2(
    img: ImageRef<'_>,
    ribs: (Point, Point, Point, Point),
    wi: usize,
    bw: usize,
    k: usize,
    dst: &mut [f32],
) {
    use std::arch::x86_64::*;

    let (tl, bl, tr, br) = ribs;
    let (data, stride) = (img.data().as_ptr(), img.stride());
    let (wi_f, h_f, k_f, n_f) = (wi as f32, REC_H as f32, k as f32, (k * k) as f32);

    let (v_tlx, v_tly) = (_mm256_set1_ps(tl.x), _mm256_set1_ps(tl.y));
    let (v_blx, v_bly) = (_mm256_set1_ps(bl.x), _mm256_set1_ps(bl.y));
    let (v_dtx, v_dty) = (_mm256_set1_ps(tr.x - tl.x), _mm256_set1_ps(tr.y - tl.y));
    let (v_dbx, v_dby) = (_mm256_set1_ps(br.x - bl.x), _mm256_set1_ps(br.y - bl.y));
    let (v_wi, v_half, v_one) = (_mm256_set1_ps(wi_f), _mm256_set1_ps(0.5), _mm256_set1_ps(1.0));
    let (v_255, v_two, v_n) = (_mm256_set1_ps(255.0), _mm256_set1_ps(2.0), _mm256_set1_ps(n_f));
    let lanes07 = _mm256_setr_ps(0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0);

    let sample8 = |px: __m256, py: __m256| -> Option<(__m256, __m256, __m256)> {
        let (fx, fy) = (_mm256_sub_ps(px, v_half), _mm256_sub_ps(py, v_half));
        let (x0_v, y0_v) = (_mm256_cvttps_epi32(fx), _mm256_cvttps_epi32(fy));
        let (tx, ty) = (_mm256_sub_ps(fx, _mm256_cvtepi32_ps(x0_v)), _mm256_sub_ps(fy, _mm256_cvtepi32_ps(y0_v)));
        let (omt_x, omt_y) = (_mm256_sub_ps(v_one, tx), _mm256_sub_ps(v_one, ty));

        let (mut x0s, mut y0s) = ([0i32; 8], [0i32; 8]);
        unsafe {
            _mm256_storeu_si256(x0s.as_mut_ptr() as *mut __m256i, x0_v);
            _mm256_storeu_si256(y0s.as_mut_ptr() as *mut __m256i, y0_v);
        }
        let (mut p00, mut p10, mut p01, mut p11) = ([0i32; 8], [0i32; 8], [0i32; 8], [0i32; 8]);
        let mut all_opaque = u64::MAX;
        for i in 0..8 {
            let o0 = y0s[i] as usize * stride + x0s[i] as usize * 4;
            let pair0 = unsafe { std::ptr::read_unaligned(data.add(o0) as *const u64) };
            let pair1 = unsafe { std::ptr::read_unaligned(data.add(o0 + stride) as *const u64) };
            all_opaque &= pair0 & pair1;
            p00[i] = pair0 as u32 as i32;
            p10[i] = (pair0 >> 32) as u32 as i32;
            p01[i] = pair1 as u32 as i32;
            p11[i] = (pair1 >> 32) as u32 as i32;
        }
        if (all_opaque & 0xFF00_0000_FF00_0000) != 0xFF00_0000_FF00_0000 {
            return None;
        }
        unsafe {
            Some(crate::simd_img::bilerp_rgba8_avx2(
                _mm256_loadu_si256(p00.as_ptr() as *const __m256i),
                _mm256_loadu_si256(p10.as_ptr() as *const __m256i),
                _mm256_loadu_si256(p01.as_ptr() as *const __m256i),
                _mm256_loadu_si256(p11.as_ptr() as *const __m256i),
                tx, omt_x, ty, omt_y,
            ))
        }
    };

    let dst_ptr = dst.as_mut_ptr();
    for v in 0..REC_H {
        let row_off = v * bw * 3;
        let mut u = 0usize;
        while u + 8 <= wi {
            let u_vec = _mm256_add_ps(_mm256_set1_ps(u as f32), lanes07);
            let (mut acc_r, mut acc_g, mut acc_b) = (_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps());
            let mut ok = true;
            'sub: for sy in 0..k {
                let v_t = _mm256_set1_ps((v as f32 + (sy as f32 + 0.5) / k_f) / h_f);
                for sx in 0..k {
                    let s = _mm256_div_ps(_mm256_add_ps(u_vec, _mm256_set1_ps((sx as f32 + 0.5) / k_f)), v_wi);
                    let top_x = _mm256_add_ps(v_tlx, _mm256_mul_ps(v_dtx, s));
                    let top_y = _mm256_add_ps(v_tly, _mm256_mul_ps(v_dty, s));
                    let bot_x = _mm256_add_ps(v_blx, _mm256_mul_ps(v_dbx, s));
                    let bot_y = _mm256_add_ps(v_bly, _mm256_mul_ps(v_dby, s));
                    let px = _mm256_add_ps(top_x, _mm256_mul_ps(_mm256_sub_ps(bot_x, top_x), v_t));
                    let py = _mm256_add_ps(top_y, _mm256_mul_ps(_mm256_sub_ps(bot_y, top_y), v_t));
                    if let Some((vr, vg, vb)) = sample8(px, py) {
                        acc_r = _mm256_add_ps(acc_r, vr);
                        acc_g = _mm256_add_ps(acc_g, vg);
                        acc_b = _mm256_add_ps(acc_b, vb);
                    } else {
                        ok = false;
                        break 'sub;
                    }
                }
            }
            if ok {
                let norm = |acc: __m256| {
                    let avg = if k == 1 { acc } else { _mm256_div_ps(acc, v_n) };
                    _mm256_mul_ps(_mm256_sub_ps(_mm256_div_ps(avg, v_255), v_half), v_two)
                };
                let (mut ab, mut ag, mut ar) = ([0.0f32; 8], [0.0f32; 8], [0.0f32; 8]);
                unsafe {
                    _mm256_storeu_ps(ab.as_mut_ptr(), norm(acc_b));
                    _mm256_storeu_ps(ag.as_mut_ptr(), norm(acc_g));
                    _mm256_storeu_ps(ar.as_mut_ptr(), norm(acc_r));
                    let d_base = dst_ptr.add(row_off + u * 3);
                    for i in 0..8 {
                        *d_base.add(i * 3) = ab[i];
                        *d_base.add(i * 3 + 1) = ag[i];
                        *d_base.add(i * 3 + 2) = ar[i];
                    }
                }
            } else {
                crop_line_scalar_row_range(img, None, Some(ribs), wi, bw, k, v, u..u + 8, dst);
            }
            u += 8;
        }
        if u < wi {
            crop_line_scalar_row_range(img, None, Some(ribs), wi, bw, k, v, u..wi, dst);
        }
    }
}

impl NativeRecModel {
    /// Run recognition for ALL lines on a page:
    /// 1. Each line `i` is assigned its exact baseline `line_bw[i]` (from `batch_by_width`)
    /// 2. Lines run in parallel across `EnginePool` (longest-first LPT scheduling) into `hidden_page[Total_T, K_ctc]`
    /// 3. ONE page-wide blocked CTC GEMM + conditional AVX2 softmax computes `(classes, probs)` for every timestep!
    ///
    /// The last offset is the end of the last line, so each adjacent pair bounds one line.
    #[allow(clippy::too_many_arguments)]
    pub fn recognize_page(
        &self,
        pool: &EnginePool,
        img: ImageRef<'_>,
        boxes: &[(Strip, f32)],
        widths: &[usize],
        line_bws: &[usize],
        arena: &mut RecArena,
        cancel: &CancelToken,
    ) -> Result<RecognizedPage, OcrError> {
        let (n_lines, nt) = (boxes.len(), pool.num_threads());
        arena.ensure_scratch(nt);

        let mut offsets = Vec::with_capacity(n_lines + 1);
        let mut total_t = 0usize;
        let too_large = || OcrError::InvalidImage("recognition page too large".into());
        for &bw in line_bws {
            offsets.push(total_t);
            total_t = total_t.checked_add(bw / 8).ok_or_else(too_large)?;
        }
        offsets.push(total_t);
        let k = self.ctc.w.k;
        let hidden_len = total_t
            .checked_mul(k)
            .filter(|&n| n <= isize::MAX as usize / size_of::<f32>())
            .ok_or_else(too_large)?;
        let mut is_line_start = vec![false; total_t];
        for &off in &offsets[..n_lines] {
            is_line_start[off] = true;
        }
        arena.hidden_page.ensure_len(hidden_len);

        // LPT order: longest lines first to minimize tail latency across cores.
        let mut lpt: Vec<usize> = (0..n_lines).collect();
        lpt.sort_by(|&a, &b| line_bws[b].cmp(&line_bws[a]));

        if n_lines < nt {
            for &li in &lpt {
                cancel.check()?;
                let out_slice = &mut arena.hidden_page.as_mut_slice()[offsets[li] * k..offsets[li + 1] * k];
                self.run_line(Some(pool), img, &boxes[li].0, widths[li], line_bws[li], out_slice, &mut arena.line_bufs[0], &mut arena.scratch);
            }
        } else {
            let (hidden_addr, lines, scratch) = (
                arena.hidden_page.as_mut_ptr() as usize,
                arena.line_bufs.as_mut_ptr() as usize,
                arena.scratch.as_mut_ptr() as usize,
            );
            pool.par_for(n_lines, |tid, task_idx| {
                if cancel.is_cancelled() {
                    return;
                }
                let li = lpt[task_idx];
                let tlen = offsets[li + 1] - offsets[li];
                // Each line owns its hidden rows, and each worker has exclusive scratch until the join.
                let out_slice = unsafe { std::slice::from_raw_parts_mut((hidden_addr as *mut f32).add(offsets[li] * k), tlen * k) };
                let lb = unsafe { &mut *(lines as *mut LineBufs).add(tid) };
                let sc = unsafe { &mut *(scratch as *mut ThreadScratch).add(tid) };
                self.run_line(None, img, &boxes[li].0, widths[li], line_bws[li], out_slice, lb, std::slice::from_mut(sc));
            });
        }

        cancel.check()?;
        let mut out_classes = vec![0u32; total_t];
        let mut out_probs = vec![0.0f32; total_t];
        ctc_argmax_cond_softmax(
            pool, arena.hidden_page.as_slice(), &self.ctc.w, self.ctc.b.as_slice(),
            total_t, &is_line_start, &mut out_classes, &mut out_probs, &mut arena.scratch, cancel,
        );
        cancel.check()?;
        Ok(RecognizedPage { classes: out_classes, probs: out_probs, offsets })
    }

    #[allow(clippy::too_many_arguments)]
    fn run_line(
        &self,
        pool: Option<&EnginePool>,
        img: ImageRef<'_>,
        strip: &Strip,
        wi: usize,
        bw: usize,
        out_hidden: &mut [f32],
        lb: &mut LineBufs,
        scratch: &mut [ThreadScratch],
    ) {
        let (mut h, mut w) = (REC_H / 4, bw / 4);
        match &self.stem {
            RecStem::V6(stem) => {
                lb.b.ensure_len(REC_H * bw * 3);
                crop_line_nhwc(img, strip, wi, bw, lb.b.as_mut_slice());
                lb.a.ensure_len(h * w * stem.conv4.w.n);
                let (dst, slots) = (lb.a.as_mut_ptr() as usize, scratch.as_mut_ptr() as usize);
                const TILE: usize = 64;
                par_or_single(pool, w.div_ceil(TILE), |tid, tile| {
                    let x = tile * TILE;
                    unsafe {
                        let sc = &mut *(slots as *mut ThreadScratch).add(tid);
                        stem.run_tile(StemInput::F32(lb.b.as_ptr()), REC_H, bw, 0..h, x..(x + TILE).min(w), dst as *mut f32, sc);
                    }
                });
            }
            RecStem::Tiny { conv0, conv1 } => {
                lb.c.ensure_len(REC_H * bw * 3);
                crop_line_nhwc(img, strip, wi, bw, lb.c.as_mut_slice());
                tiny_conv(pool, &lb.c, &mut lb.b, REC_H, bw, conv0, Activation::Gelu);
                tiny_conv(pool, &lb.b, &mut lb.a, REC_H / 2, bw / 2, conv1, Activation::None);
            }
        }
        for blk in &self.blocks {
            (h, w) = blk.run_pingpong(pool, &mut lb.a, &mut lb.b, h, w, scratch);
        }
        debug_assert_eq!(h, 3);
        let channels = self.blocks.last().unwrap().pw2_w.n;
        let tlen = w / 2;
        lb.b.ensure_len(tlen * channels);
        avgpool_3x2_nhwc(lb.a.as_slice(), w, channels, lb.b.as_mut_slice());

        // Below 64 steps the barriers cost more than parallelizing attention saves.
        self.run_neck(pool.filter(|_| tlen >= 64), tlen, out_hidden, lb, scratch);
    }

    fn run_neck(
        &self,
        pool: Option<&EnginePool>,
        tlen: usize,
        out_hidden: &mut [f32],
        lb: &mut LineBufs,
        scratch: &mut [ThreadScratch],
    ) {
        match &self.neck {
            RecNeck::SmallSvtr { shortcut, proj_in, local_dw, svtr, final_ln } => {
                let dim = shortcut.w.n;
                lb.a.ensure_len(tlen * dim);
                lb.c.ensure_len(tlen * dim);
                gemm_packed(pool, lb.b.as_slice(), &shortcut.w, lb.a.as_mut_slice(), tlen, Output::Write(shortcut.bias.as_ref().map(|b| b.as_slice()), Activation::Silu));
                gemm_packed(pool, lb.b.as_slice(), &proj_in.w, lb.c.as_mut_slice(), tlen, Output::Write(proj_in.bias.as_ref().map(|b| b.as_slice()), Activation::Silu));
                lb.b.ensure_len(tlen * dim);
                dw_conv_nhwc(None, lb.c.as_slice(), 1, tlen, local_dw, 1, 1, 0, 3, 1, tlen, lb.b.as_mut_slice(), Activation::Silu, None, &mut []);
                add_inplace(lb.b.as_mut_slice(), lb.c.as_slice(), tlen * dim);

                let mut qkv_buf = std::mem::take(&mut scratch[0].buf_d);
                for blk in svtr.iter() {
                    layernorm_rows(lb.b.as_slice(), tlen, dim, blk.ln1.gamma.as_slice(), blk.ln1.beta.as_slice(), blk.ln1.eps, lb.c.as_mut_slice());
                    qkv_buf.ensure_len(tlen * 3 * dim);
                    gemm_packed(pool, lb.c.as_slice(), &blk.qkv.w, qkv_buf.as_mut_slice(), tlen, Output::Write(Some(blk.qkv.b.as_slice()), Activation::None));
                    blk.attention(pool, qkv_buf.as_slice(), tlen, lb.c.as_mut_slice(), scratch);
                    gemm_packed(pool, lb.c.as_slice(), &blk.proj.w, lb.b.as_mut_slice(), tlen, Output::Add(blk.proj.b.as_slice()));
                    layernorm_rows(lb.b.as_slice(), tlen, dim, blk.ln2.gamma.as_slice(), blk.ln2.beta.as_slice(), blk.ln2.eps, lb.c.as_mut_slice());
                    qkv_buf.ensure_len(tlen * blk.ffn1.w.n);
                    gemm_packed(pool, lb.c.as_slice(), &blk.ffn1.w, qkv_buf.as_mut_slice(), tlen, Output::Write(Some(blk.ffn1.b.as_slice()), Activation::Silu));
                    gemm_packed(pool, qkv_buf.as_slice(), &blk.ffn2.w, lb.b.as_mut_slice(), tlen, Output::Add(blk.ffn2.b.as_slice()));
                }
                scratch[0].buf_d = qkv_buf;

                layernorm_rows(lb.b.as_slice(), tlen, dim, final_ln.gamma.as_slice(), final_ln.beta.as_slice(), final_ln.eps, out_hidden);
                add_inplace(out_hidden, lb.a.as_slice(), tlen * dim);
            }
            RecNeck::TinyNeck { dw, dw_hs, pw, pw_hs, lin0 } => {
                let c_n = dw.c;
                lb.a.ensure_len(tlen * c_n);
                lb.c.ensure_len(tlen * c_n);
                dw_conv_nhwc(None, lb.b.as_slice(), 1, tlen, dw, 1, 1, 0, 2, 1, tlen, lb.a.as_mut_slice(), *dw_hs, None, &mut []);
                gemm_packed(None, lb.a.as_slice(), &pw.w, lb.c.as_mut_slice(), tlen, Output::Write(pw.bias.as_ref().map(|b| b.as_slice()), *pw_hs));
                gemm_packed(None, lb.c.as_slice(), &lin0.w, out_hidden, tlen, Output::Write(Some(lin0.b.as_slice()), Activation::None));
            }
        }
    }
}

fn tiny_conv(pool: Option<&EnginePool>, input: &AlignedBuf, out: &mut AlignedBuf, h: usize, w: usize, conv: &DenseConv, act: Activation) {
    let (ic, oc) = (conv.w.k / 9, conv.w.n);
    let row = w / 2 * oc;
    out.ensure_len(h / 2 * row);
    let dst = out.as_mut_ptr() as usize;
    let epi = Epilogue::bias_act(conv.bias.as_ref().map(|b| b.as_slice()), act);
    par_or_single(pool, h / 2, |_, y| unsafe {
        conv_dense_row(input.as_ptr(), h, 0, w, ic, &conv.w, 3, 3, 2, 2, 1, 1, y, w / 2, (dst as *mut f32).add(y * row), oc, epi);
    });
}

fn add_inplace(dst: &mut [f32], src: &[f32], len: usize) {
    for (d, &s) in dst[..len].iter_mut().zip(&src[..len]) {
        *d += s;
    }
}

impl SvtrBlock {
    fn attention(&self, pool: Option<&EnginePool>, qkv: &[f32], tlen: usize, out: &mut [f32], scratch: &mut [ThreadScratch]) {
        let c = self.num_heads * self.head_dim;
        let d_pad = self.head_dim.div_ceil(8) * 8;
        let need = 3 * tlen * d_pad + 4 * tlen;
        for s in &mut scratch[..pool.map_or(1, EnginePool::num_threads)] {
            s.buf_c.ensure_len(need);
        }
        let (slots, dst, use_avx2) = (scratch.as_mut_ptr() as usize, out.as_mut_ptr() as usize, has_avx2_fma());
        par_or_single(pool, self.num_heads, |tid, head| unsafe {
            let buf = &mut (*(slots as *mut ThreadScratch).add(tid)).buf_c;
            svtr_mha_head_from_qkv(qkv.as_ptr(), tlen, c, head, self.head_dim, d_pad, self.scale, buf.as_mut_ptr(), dst as *mut f32, use_avx2);
        });
    }
}
