//! Native NHWC inference engine for `PP-OCRv6_small_rec` and `PP-OCRv6_tiny_rec`.
//!
//! Executes:
//! - Exact baseline `bw` per line (100% preserving `ReduceMean` SE statistics!)
//! - Specialized fast 2-rib line cropping with exact `p0 + t*(p1 - p0)` coordinates
//! - LPT inter-line parallel backbone + neck/SVTR on `EnginePool` (zero barrier storms, L2-resident!)
//! - Decoupled page-wide blocked CTC GEMM (`[Total_T, K] @ [K, C_dict]`) with fused argmax +
//!   conditional AVX2 `exp` ONLY on emitted non-blank non-duplicate characters!

use crate::native::blocks::{
    match_add_pair, match_backbone_block, match_conv, match_gelu, match_hardswish, match_silu,
    match_stem_v6, pack_dense_conv, BackboneBlock, Cursor, DenseConv, StemV6,
};
use crate::native::conv::{
    avgpool_3x2_nhwc, conv_dense_row, dw_conv_nhwc, dw_conv_nhwc_single, layernorm_rows,
    svtr_mha_head_from_qkv, DwWeights,
};
use crate::native::gemm::{
    ctc_argmax_cond_softmax, gemm_packed_par, gemm_packed_tile, has_avx2_fma, Activation, Epilogue,
    PackedB, PanelWidth,
};
use crate::native::onnx::parse_onnx;
use crate::native::pool::{AlignedBuf, EnginePool, LineBufs, RecArena, ThreadScratch};
use crate::paddle::Strip;
use crate::ImageRef;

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
        dw_hs_alpha: f32,
        dw_hs_beta: f32,
        pw: DenseConv, // 160 -> 160 1x1
        pw_hs_alpha: f32,
        pw_hs_beta: f32,
        lin0: LinearLayer, // 160 -> 80
    },
}

pub(crate) struct NativeRecModel {
    stem: RecStem,
    blocks: Vec<BackboneBlock>,
    neck: RecNeck,
    ctc_w: PackedB, // [C_dict/16, K_ctc, 16]
    ctc_b: AlignedBuf,
    k_ctc: usize,
    c_dict: usize,
}

impl NativeRecModel {
    pub fn num_classes(&self) -> usize {
        self.c_dict
    }
}

/// Strictly match and compile `PP-OCRv6_small_rec` or `PP-OCRv6_tiny_rec`.
/// Returns `None` for v5 / Arabic / unrecognized models so caller falls back to `rten::Model`.
pub(crate) fn try_load_rec(onnx_bytes: &[u8]) -> Option<NativeRecModel> {
    let graph = parse_onnx(onnx_bytes)?;
    if graph.opset < 11 || graph.inputs.len() != 1 || graph.outputs.len() != 1 {
        return None;
    }

    // Try Small Rec first, then Tiny Rec.
    if let Some(m) = try_match_small_rec(&graph) {
        return Some(m);
    }
    try_match_tiny_rec(&graph)
}

fn match_matmul_add(c: &mut Cursor<'_>, expected_in: &str, panel_override: Option<PanelWidth>) -> Option<(LinearLayer, String)> {
    let mm = c.next_op("MatMul")?;
    if mm.inputs.len() != 2 || mm.inputs[0] != expected_in {
        return None;
    }
    let (wd, ws) = c.init_f32(&mm.inputs[1])?;
    if wd.len() != 2 {
        return None;
    }
    let (k, n) = (wd[0], wd[1]);
    let add = c.next_op("Add")?;
    if add.inputs.len() != 2 || add.inputs[0] != mm.outputs[0] {
        return None;
    }
    let (_, bs) = c.init_f32(&add.inputs[1])?;
    if bs.len() != n {
        return None;
    }
    let panel = panel_override.unwrap_or_else(|| PanelWidth::auto_kn(k, n));
    let w = PackedB::from_matmul_kn(ws, k, n, panel);
    let b = AlignedBuf::from_slice(bs);
    Some((LinearLayer { w, b }, add.outputs[0].clone()))
}

fn match_layernorm(c: &mut Cursor<'_>, expected_in: &str, d: usize) -> Option<(LayerNormWeights, String)> {
    let rm1 = c.next_op("ReduceMean")?;
    if rm1.inputs.len() != 1 || rm1.inputs[0] != expected_in || rm1.attr_ints("axes") != Some(&[-1]) {
        return None;
    }
    let sub = c.next_op("Sub")?;
    if sub.inputs.len() != 2 || sub.inputs[0] != expected_in || sub.inputs[1] != rm1.outputs[0] {
        return None;
    }
    let pow = c.next_op("Pow")?;
    if pow.inputs.len() != 2 || pow.inputs[0] != sub.outputs[0] || (c.init_scalar_f32(&pow.inputs[1])? - 2.0).abs() > 1e-5 {
        return None;
    }
    let rm2 = c.next_op("ReduceMean")?;
    if rm2.inputs.len() != 1 || rm2.inputs[0] != pow.outputs[0] || rm2.attr_ints("axes") != Some(&[-1]) {
        return None;
    }
    let add_eps = c.next_op("Add")?;
    if add_eps.inputs.len() != 2 || add_eps.inputs[0] != rm2.outputs[0] {
        return None;
    }
    let eps = c.init_scalar_f32(&add_eps.inputs[1])?;
    let sqrt = c.next_op("Sqrt")?;
    if sqrt.inputs.len() != 1 || sqrt.inputs[0] != add_eps.outputs[0] {
        return None;
    }
    let div = c.next_op("Div")?;
    if div.inputs.len() != 2 || div.inputs[0] != sub.outputs[0] || div.inputs[1] != sqrt.outputs[0] {
        return None;
    }
    let mul = c.next_op("Mul")?;
    if mul.inputs.len() != 2 || mul.inputs[0] != div.outputs[0] {
        return None;
    }
    let (_, gamma) = c.init_f32(&mul.inputs[1])?;
    if gamma.len() != d {
        return None;
    }
    let add_b = c.next_op("Add")?;
    if add_b.inputs.len() != 2 || add_b.inputs[0] != mul.outputs[0] {
        return None;
    }
    let (_, beta) = c.init_f32(&add_b.inputs[1])?;
    if beta.len() != d {
        return None;
    }
    Some((
        LayerNormWeights { gamma: AlignedBuf::from_slice(gamma), beta: AlignedBuf::from_slice(beta), eps },
        add_b.outputs[0].clone(),
    ))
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
    let num_heads = usize::try_from(shape[3]).ok()?;
    let head_dim = usize::try_from(shape[4]).ok()?;
    if num_heads * head_dim != dim {
        return None;
    }
    let tr1 = c.next_op("Transpose")?;
    if tr1.inputs[0] != rsh.outputs[0] || tr1.attr_ints("perm") != Some(&[2, 0, 3, 1, 4]) {
        return None;
    }
    let qkv_t = tr1.outputs[0].clone();

    // Q slice(0..1) -> Squeeze(0) -> Mul(scale) -> Shape -> Reshape
    let sq0 = c.next_op("Slice")?;
    if sq0.inputs[0] != qkv_t {
        return None;
    }
    let q_sq = c.next_op("Squeeze")?;
    if q_sq.inputs[0] != sq0.outputs[0] {
        return None;
    }
    let q_mul = c.next_op("Mul")?;
    if q_mul.inputs[0] != q_sq.outputs[0] {
        return None;
    }
    let scale = c.init_scalar_f32(&q_mul.inputs[1])?;
    let q_sh = c.next_op("Shape")?;
    if q_sh.inputs[0] != q_sq.outputs[0] {
        return None;
    }
    let q_rsh = c.next_op("Reshape")?;
    if q_rsh.inputs[0] != q_mul.outputs[0] || q_rsh.inputs[1] != q_sh.outputs[0] {
        return None;
    }

    // K slice(1..2) -> Squeeze(0), V slice(2..3) -> Squeeze(0)
    let sk = c.next_op("Slice")?;
    if sk.inputs[0] != qkv_t {
        return None;
    }
    let k_sq = c.next_op("Squeeze")?;
    if k_sq.inputs[0] != sk.outputs[0] {
        return None;
    }
    let sv = c.next_op("Slice")?;
    if sv.inputs[0] != qkv_t {
        return None;
    }
    let v_sq = c.next_op("Squeeze")?;
    if v_sq.inputs[0] != sv.outputs[0] {
        return None;
    }

    // Transpose K([0, 1, 3, 2]) -> MatMul(Q, K^T) -> Softmax(axis=3) -> MatMul(attn, V)
    let kt = c.next_op("Transpose")?;
    if kt.inputs[0] != k_sq.outputs[0] || kt.attr_ints("perm") != Some(&[0, 1, 3, 2]) {
        return None;
    }
    let qk = c.next_op("MatMul")?;
    if qk.inputs[0] != q_rsh.outputs[0] || qk.inputs[1] != kt.outputs[0] {
        return None;
    }
    let sm = c.next_op("Softmax")?;
    if sm.inputs[0] != qk.outputs[0] || sm.attr_i("axis") != Some(3) {
        return None;
    }
    let av = c.next_op("MatMul")?;
    if av.inputs[0] != sm.outputs[0] || av.inputs[1] != v_sq.outputs[0] {
        return None;
    }
    let tr_out = c.next_op("Transpose")?;
    if tr_out.inputs[0] != av.outputs[0] || tr_out.attr_ints("perm") != Some(&[0, 2, 1, 3]) {
        return None;
    }
    let rsh_out = c.next_op("Reshape")?;
    if rsh_out.inputs[0] != tr_out.outputs[0] {
        return None;
    }

    let (proj, proj_out) = match_matmul_add(c, &rsh_out.outputs[0], None)?;
    if proj.w.k != dim || proj.w.n != dim {
        return None;
    }
    let res1 = match_add_pair(c, x_name, &proj_out)?;

    // FFN: LN2 -> MatMul+Add -> SiLU -> MatMul+Add -> ResAdd
    let (ln2, ln2_out) = match_layernorm(c, &res1, dim)?;
    let (ffn1, ffn1_out) = match_matmul_add(c, &ln2_out, None)?;
    let silu_out = match_silu(c, &ffn1_out)?;
    let (ffn2, ffn2_out) = match_matmul_add(c, &silu_out, None)?;
    if ffn2.w.n != dim {
        return None;
    }
    let res2 = match_add_pair(c, &res1, &ffn2_out)?;

    Some((SvtrBlock { ln1, qkv, num_heads, head_dim, scale, proj, ln2, ffn1, ffn2 }, res2))
}

fn try_match_small_rec(graph: &crate::native::onnx::Graph) -> Option<NativeRecModel> {
    let mut c = Cursor::new(graph);
    let (stem, mut cur_name) = match_stem_v6(&mut c, &graph.inputs[0])?;
    let mut cur_c = stem.conv4.oc;

    // Backbone blocks until AveragePool
    let mut blocks = Vec::new();
    while c.peek().is_some_and(|n| n.op_type == "Conv") {
        let (blk, out_name, out_c) = match_backbone_block(&mut c, &cur_name, cur_c)?;
        if !((blk.sh == 1 && blk.sw == 1) || (blk.sh == 2 && blk.sw == 1)) {
            return None;
        }
        blocks.push(blk);
        cur_name = out_name;
        cur_c = out_c;
    }
    if blocks.is_empty() {
        return None;
    }

    // AveragePool(3x2, stride=(3,2))
    let ap = c.next_op("AveragePool")?;
    if ap.inputs[0] != cur_name
        || ap.attr_ints("kernel_shape") != Some(&[3, 2])
        || ap.attr_ints("strides") != Some(&[3, 2])
    {
        return None;
    }
    let pool_out = ap.outputs[0].clone();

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
    if !dw_raw.is_dw || dw_raw.kh != 1 || dw_raw.kw != 7 || dw_raw.pad_top != 0 || dw_raw.pad_left != 3 || dw_raw.ic != svtr_dim {
        return None;
    }
    let dw_silu = match_silu(&mut c, &dw_raw.out_name)?;
    let local_dw = DwWeights::from_oihw(&dw_raw.w, dw_raw.bias.as_deref(), svtr_dim, 1, 7);
    let local_add = match_add_pair(&mut c, &pin_silu, &dw_silu)?;

    // Shape/Slice/Squeeze/Shape/Slice/Concat/Reshape/Transpose([0,2,1]) -> [B, T, svtr_dim]
    let sh1 = c.next_op("Shape")?;
    if sh1.inputs[0] != local_add { return None; }
    let sl1 = c.next_op("Slice")?;
    if sl1.inputs[0] != sh1.outputs[0] { return None; }
    let sq1 = c.next_op("Squeeze")?;
    if sq1.inputs[0] != sl1.outputs[0] { return None; }
    let sh2 = c.next_op("Shape")?;
    if sh2.inputs[0] != local_add { return None; }
    let sl2 = c.next_op("Slice")?;
    if sl2.inputs[0] != sh2.outputs[0] { return None; }
    let cat_s = c.next_op("Concat")?;
    if cat_s.inputs[0] != sl2.outputs[0] { return None; }
    let rsh = c.next_op("Reshape")?;
    if rsh.inputs[0] != local_add || rsh.inputs[1] != cat_s.outputs[0] { return None; }
    let tr = c.next_op("Transpose")?;
    if tr.inputs[0] != rsh.outputs[0] || tr.attr_ints("perm") != Some(&[0, 2, 1]) { return None; }

    let (svtr0, s0_out) = match_svtr_block(&mut c, &tr.outputs[0], svtr_dim)?;
    let (svtr1, s1_out) = match_svtr_block(&mut c, &s0_out, svtr_dim)?;
    let (final_ln, fln_out) = match_layernorm(&mut c, &s1_out, svtr_dim)?;

    // Unsqueeze -> Concat -> Reshape -> Transpose([0,3,1,2]) -> Add(shortcut) -> Squeeze(2) -> Transpose([0,2,1])
    let usq = c.next_op("Unsqueeze")?;
    if usq.inputs[0] != sq1.outputs[0] { return None; }
    let cat_r = c.next_op("Concat")?;
    let rsh_b = c.next_op("Reshape")?;
    if rsh_b.inputs[0] != fln_out || rsh_b.inputs[1] != cat_r.outputs[0] { return None; }
    let tr_b = c.next_op("Transpose")?;
    if tr_b.inputs[0] != rsh_b.outputs[0] || tr_b.attr_ints("perm") != Some(&[0, 3, 1, 2]) { return None; }
    let add_sc = match_add_pair(&mut c, &tr_b.outputs[0], &sc_silu)?;
    let sq_h = c.next_op("Squeeze")?;
    if sq_h.inputs[0] != add_sc || sq_h.attr_ints("axes") != Some(&[2]) { return None; }
    let tr_ctc = c.next_op("Transpose")?;
    if tr_ctc.inputs[0] != sq_h.outputs[0] || tr_ctc.attr_ints("perm") != Some(&[0, 2, 1]) { return None; }

    // Final CTC Linear + Softmax (always N16 panel for blocked CTC engine!)
    let (ctc, ctc_out) = match_matmul_add(&mut c, &tr_ctc.outputs[0], Some(PanelWidth::N16))?;
    let sm = c.next_op("Softmax")?;
    if sm.inputs[0] != ctc_out || sm.attr_i("axis") != Some(2) || sm.outputs[0] != graph.outputs[0] {
        return None;
    }
    if !c.is_eof() {
        return None;
    }

    let k_ctc = ctc.w.k;
    let c_dict = ctc.w.n;
    Some(NativeRecModel {
        stem: RecStem::V6(Box::new(stem)),
        blocks,
        neck: RecNeck::SmallSvtr { shortcut, proj_in, local_dw, svtr: Box::new([svtr0, svtr1]), final_ln },
        ctc_w: ctc.w,
        ctc_b: ctc.b,
        k_ctc,
        c_dict,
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
    let mut cur_name = rc1.out_name.clone();
    let mut cur_c = rc1.oc;
    let conv0 = pack_dense_conv(rc0)?;
    let conv1 = pack_dense_conv(rc1)?;

    let mut blocks = Vec::new();
    while c.peek().is_some_and(|n| n.op_type == "Conv") {
        let (blk, out_name, out_c) = match_backbone_block(&mut c, &cur_name, cur_c)?;
        if !((blk.sh == 1 && blk.sw == 1) || (blk.sh == 2 && blk.sw == 1)) {
            return None;
        }
        blocks.push(blk);
        cur_name = out_name;
        cur_c = out_c;
    }
    if blocks.is_empty() {
        return None;
    }

    // AveragePool(3x2, s=(3,2)) -> Squeeze(2) -> Transpose([0,2,1]) -> Transpose([0,2,1]) -> Unsqueeze(2)
    let ap = c.next_op("AveragePool")?;
    if ap.inputs[0] != cur_name || ap.attr_ints("kernel_shape") != Some(&[3, 2]) || ap.attr_ints("strides") != Some(&[3, 2]) {
        return None;
    }
    let sq0 = c.next_op("Squeeze")?;
    if sq0.inputs[0] != ap.outputs[0] || sq0.attr_ints("axes") != Some(&[2]) { return None; }
    let tr0 = c.next_op("Transpose")?;
    if tr0.inputs[0] != sq0.outputs[0] || tr0.attr_ints("perm") != Some(&[0, 2, 1]) { return None; }
    let tr1 = c.next_op("Transpose")?;
    if tr1.inputs[0] != tr0.outputs[0] || tr1.attr_ints("perm") != Some(&[0, 2, 1]) { return None; }
    let usq0 = c.next_op("Unsqueeze")?;
    if usq0.inputs[0] != tr1.outputs[0] || usq0.attr_ints("axes") != Some(&[2]) { return None; }

    // DW 1x5 + Squeeze(2) + BN1d + HardSwish
    let dw_raw = match_conv(&mut c, &usq0.outputs[0], true)?;
    if !dw_raw.is_dw || dw_raw.kh != 1 || dw_raw.kw != 5 || dw_raw.pad_top != 0 || dw_raw.pad_left != 2 || dw_raw.ic != cur_c {
        return None;
    }
    let (hs1_out, dw_hs_alpha, dw_hs_beta) = match_hardswish(&mut c, &dw_raw.out_name)?;
    let dw = DwWeights::from_oihw(&dw_raw.w, dw_raw.bias.as_deref(), cur_c, 1, 5);

    // Unsqueeze(2) -> PW 1x1 + Squeeze(2) + BN1d + HardSwish
    let usq1 = c.next_op("Unsqueeze")?;
    if usq1.inputs[0] != hs1_out || usq1.attr_ints("axes") != Some(&[2]) { return None; }
    let pw_raw = match_conv(&mut c, &usq1.outputs[0], true)?;
    if pw_raw.is_dw || pw_raw.kh != 1 || pw_raw.kw != 1 || pw_raw.ic != cur_c || pw_raw.oc != cur_c {
        return None;
    }
    let (hs2_out, pw_hs_alpha, pw_hs_beta) = match_hardswish(&mut c, &pw_raw.out_name)?;
    let pw = pack_dense_conv(pw_raw)?;

    // Transpose([0,2,1]) -> Linear0(160->80) -> Linear1(80->6906) -> Softmax(axis=2)
    let tr2 = c.next_op("Transpose")?;
    if tr2.inputs[0] != hs2_out || tr2.attr_ints("perm") != Some(&[0, 2, 1]) { return None; }
    let (lin0, l0_out) = match_matmul_add(&mut c, &tr2.outputs[0], None)?;
    if lin0.w.k != cur_c { return None; }
    let (ctc, ctc_out) = match_matmul_add(&mut c, &l0_out, Some(PanelWidth::N16))?;
    if ctc.w.k != lin0.w.n { return None; }
    let sm = c.next_op("Softmax")?;
    if sm.inputs[0] != ctc_out || sm.attr_i("axis") != Some(2) || sm.outputs[0] != graph.outputs[0] {
        return None;
    }
    if !c.is_eof() {
        return None;
    }

    let k_ctc = ctc.w.k;
    let c_dict = ctc.w.n;
    Some(NativeRecModel {
        stem: RecStem::Tiny { conv0, conv1 },
        blocks,
        neck: RecNeck::TinyNeck { dw, dw_hs_alpha, dw_hs_beta, pw, pw_hs_alpha, pw_hs_beta, lin0 },
        ctc_w: ctc.w,
        ctc_b: ctc.b,
        k_ctc,
        c_dict,
    })
}

// ---------- Bit-exact NHWC Line Cropping (AVX2 2-rib fast path + exact scalar oracle) ----------

const REC_H: usize = 48;

/// Crop one line strip directly into NHWC `[48, bw, 3]` normalized to `[-1, 1]` BGR,
/// preserving exact sampling coordinates (`p0 + t*(p1 - p0)`, zero float drift!).
pub(crate) fn crop_line_nhwc(img: ImageRef<'_>, strip: &Strip, wi: usize, bw: usize, dst: &mut [f32]) {
    let total = REC_H * bw * 3;
    dst[..total].fill(0.0);

    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2")
        && let Some((tl, bl, tr, br)) = strip.two_ribs()
        && img.width() >= 2
        && img.height() >= 2
    {
        let max_x = img.width() as f32 - 1.51;
        let max_y = img.height() as f32 - 1.51;
        let interior = [tl, bl, tr, br]
            .iter()
            .all(|p| p.x >= 0.51 && p.x <= max_x && p.y >= 0.51 && p.y <= max_y);
        if interior {
            let k = ((strip.thickness() / REC_H as f32).ceil() as usize).clamp(1, 4);
            unsafe {
                crop_line_2rib_interior_avx2(img, tl, bl, tr, br, wi, bw, k, dst);
            }
            return;
        }
    }
    crop_line_nhwc_scalar(img, strip, wi, bw, dst);
}

/// Portable scalar oracle for `crop_line_nhwc` (exact `p0 + t*(p1 - p0)` coordinates).
pub(crate) fn crop_line_nhwc_scalar(img: ImageRef<'_>, strip: &Strip, wi: usize, bw: usize, dst: &mut [f32]) {
    let total = REC_H * bw * 3;
    dst[..total].fill(0.0);

    let k = ((strip.thickness() / REC_H as f32).ceil() as usize).clamp(1, 4);
    let inv_n_255_half = 2.0f32 / ((k * k) as f32 * 255.0);
    let inv_wi = 1.0f32 / wi as f32;
    let inv_h = 1.0f32 / REC_H as f32;
    let inv_k = 1.0f32 / k as f32;

    if let Some((tl, bl, tr, br)) = strip.two_ribs() {
        if k == 1 {
            for v in 0..REC_H {
                let t = (v as f32 + 0.5) * inv_h;
                let row_off = v * bw * 3;
                for u in 0..wi {
                    let s = (u as f32 + 0.5) * inv_wi;
                    let top_x = tl.x + (tr.x - tl.x) * s;
                    let top_y = tl.y + (tr.y - tl.y) * s;
                    let bot_x = bl.x + (br.x - bl.x) * s;
                    let bot_y = bl.y + (br.y - bl.y) * s;
                    let px = img.sample(top_x + (bot_x - top_x) * t, top_y + (bot_y - top_y) * t);
                    let d = row_off + u * 3;
                    dst[d] = (px[2] / 255.0 - 0.5) / 0.5;
                    dst[d + 1] = (px[1] / 255.0 - 0.5) / 0.5;
                    dst[d + 2] = (px[0] / 255.0 - 0.5) / 0.5;
                }
            }
        } else {
            for v in 0..REC_H {
                let row_off = v * bw * 3;
                for u in 0..wi {
                    let mut acc0 = 0.0f32;
                    let mut acc1 = 0.0f32;
                    let mut acc2 = 0.0f32;
                    for sy in 0..k {
                        let t = (v as f32 + (sy as f32 + 0.5) * inv_k) * inv_h;
                        for sx in 0..k {
                            let s = (u as f32 + (sx as f32 + 0.5) * inv_k) * inv_wi;
                            let top_x = tl.x + (tr.x - tl.x) * s;
                            let top_y = tl.y + (tr.y - tl.y) * s;
                            let bot_x = bl.x + (br.x - bl.x) * s;
                            let bot_y = bl.y + (br.y - bl.y) * s;
                            let px = img.sample(top_x + (bot_x - top_x) * t, top_y + (bot_y - top_y) * t);
                            acc0 += px[0];
                            acc1 += px[1];
                            acc2 += px[2];
                        }
                    }
                    let d = row_off + u * 3;
                    dst[d] = acc2 * inv_n_255_half - 1.0;
                    dst[d + 1] = acc1 * inv_n_255_half - 1.0;
                    dst[d + 2] = acc0 * inv_n_255_half - 1.0;
                }
            }
        }
    } else {
        for v in 0..REC_H {
            let row_off = v * bw * 3;
            for u in 0..wi {
                let mut acc = [0.0f32; 3];
                for sy in 0..k {
                    let t = (v as f32 + (sy as f32 + 0.5) * inv_k) * inv_h;
                    for sx in 0..k {
                        let s = (u as f32 + (sx as f32 + 0.5) * inv_k) * inv_wi;
                        let p = strip.at(s, t);
                        let px = img.sample(p.x, p.y);
                        acc[0] += px[0];
                        acc[1] += px[1];
                        acc[2] += px[2];
                    }
                }
                let d = row_off + u * 3;
                dst[d] = acc[2] * inv_n_255_half - 1.0;
                dst[d + 1] = acc[1] * inv_n_255_half - 1.0;
                dst[d + 2] = acc[0] * inv_n_255_half - 1.0;
            }
        }
    }
}

/// Bit-exact non-FMA AVX2 2-rib interior line crop (`k == 1` and `k in 2..=4`).
/// Keeps `#[target_feature(enable = "avx2")]` (no FMA) so `tl + (tr - tl)*s` and bilinear
/// `a*(1-t) + b*t` match scalar `ImageRef::sample` bit-for-bit!
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn crop_line_2rib_interior_avx2(
    img: ImageRef<'_>,
    tl: crate::Point,
    bl: crate::Point,
    tr: crate::Point,
    br: crate::Point,
    wi: usize,
    bw: usize,
    k: usize,
    dst: &mut [f32],
) {
    use std::arch::x86_64::*;

    let data = img.data().as_ptr();
    let stride = img.stride();
    let inv_wi = 1.0f32 / wi as f32;
    let inv_h = 1.0f32 / REC_H as f32;
    let inv_k = 1.0f32 / k as f32;
    let inv_n_255_half = 2.0f32 / ((k * k) as f32 * 255.0);

    let v_tlx = _mm256_set1_ps(tl.x);
    let v_tly = _mm256_set1_ps(tl.y);
    let v_blx = _mm256_set1_ps(bl.x);
    let v_bly = _mm256_set1_ps(bl.y);
    let v_dtx = _mm256_set1_ps(tr.x - tl.x);
    let v_dty = _mm256_set1_ps(tr.y - tl.y);
    let v_dbx = _mm256_set1_ps(br.x - bl.x);
    let v_dby = _mm256_set1_ps(br.y - bl.y);
    let v_inv_wi = _mm256_set1_ps(inv_wi);
    let v_half = _mm256_set1_ps(0.5);
    let v_one = _mm256_set1_ps(1.0);
    let v_255 = _mm256_set1_ps(255.0);
    let v_two = _mm256_set1_ps(2.0);
    let v_scale_k = _mm256_set1_ps(inv_n_255_half);
    let mask_ff = _mm256_set1_epi32(0xff);
    let lanes07 = _mm256_setr_ps(0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0);

    let sample8 = |px: __m256, py: __m256| -> Option<(__m256, __m256, __m256)> {
        let fx = _mm256_sub_ps(px, v_half);
        let fy = _mm256_sub_ps(py, v_half);
        let x0_v = _mm256_cvttps_epi32(fx);
        let y0_v = _mm256_cvttps_epi32(fy);
        let tx = _mm256_sub_ps(fx, _mm256_cvtepi32_ps(x0_v));
        let ty = _mm256_sub_ps(fy, _mm256_cvtepi32_ps(y0_v));
        let omt_x = _mm256_sub_ps(v_one, tx);
        let omt_y = _mm256_sub_ps(v_one, ty);

        let mut x0s = [0i32; 8];
        let mut y0s = [0i32; 8];
        unsafe {
            _mm256_storeu_si256(x0s.as_mut_ptr() as *mut __m256i, x0_v);
            _mm256_storeu_si256(y0s.as_mut_ptr() as *mut __m256i, y0_v);
        }
        let mut p00_a = [0i32; 8];
        let mut p10_a = [0i32; 8];
        let mut p01_a = [0i32; 8];
        let mut p11_a = [0i32; 8];
        let mut all_opaque = u64::MAX;
        for i in 0..8 {
            let o0 = y0s[i] as usize * stride + x0s[i] as usize * 4;
            let pair0 = unsafe { std::ptr::read_unaligned(data.add(o0) as *const u64) };
            let pair1 = unsafe { std::ptr::read_unaligned(data.add(o0 + stride) as *const u64) };
            all_opaque &= pair0 & pair1;
            p00_a[i] = pair0 as u32 as i32;
            p10_a[i] = (pair0 >> 32) as u32 as i32;
            p01_a[i] = pair1 as u32 as i32;
            p11_a[i] = (pair1 >> 32) as u32 as i32;
        }
        if (all_opaque & 0xFF00_0000_FF00_0000) != 0xFF00_0000_FF00_0000 {
            return None;
        }
        let g00 = unsafe { _mm256_loadu_si256(p00_a.as_ptr() as *const __m256i) };
        let g10 = unsafe { _mm256_loadu_si256(p10_a.as_ptr() as *const __m256i) };
        let g01 = unsafe { _mm256_loadu_si256(p01_a.as_ptr() as *const __m256i) };
        let g11 = unsafe { _mm256_loadu_si256(p11_a.as_ptr() as *const __m256i) };

        let bilerp = |c00: __m256i, c10: __m256i, c01: __m256i, c11: __m256i| -> __m256 {
            let f00 = _mm256_cvtepi32_ps(c00);
            let f10 = _mm256_cvtepi32_ps(c10);
            let f01 = _mm256_cvtepi32_ps(c01);
            let f11 = _mm256_cvtepi32_ps(c11);
            let top = _mm256_add_ps(_mm256_mul_ps(f00, omt_x), _mm256_mul_ps(f10, tx));
            let bot = _mm256_add_ps(_mm256_mul_ps(f01, omt_x), _mm256_mul_ps(f11, tx));
            _mm256_add_ps(_mm256_mul_ps(top, omt_y), _mm256_mul_ps(bot, ty))
        };

        let r = bilerp(
            _mm256_and_si256(g00, mask_ff),
            _mm256_and_si256(g10, mask_ff),
            _mm256_and_si256(g01, mask_ff),
            _mm256_and_si256(g11, mask_ff),
        );
        let g = bilerp(
            _mm256_and_si256(_mm256_srli_epi32::<8>(g00), mask_ff),
            _mm256_and_si256(_mm256_srli_epi32::<8>(g10), mask_ff),
            _mm256_and_si256(_mm256_srli_epi32::<8>(g01), mask_ff),
            _mm256_and_si256(_mm256_srli_epi32::<8>(g11), mask_ff),
        );
        let b = bilerp(
            _mm256_and_si256(_mm256_srli_epi32::<16>(g00), mask_ff),
            _mm256_and_si256(_mm256_srli_epi32::<16>(g10), mask_ff),
            _mm256_and_si256(_mm256_srli_epi32::<16>(g01), mask_ff),
            _mm256_and_si256(_mm256_srli_epi32::<16>(g11), mask_ff),
        );
        Some((r, g, b))
    };

    let dst_ptr = dst.as_mut_ptr();
    if k == 1 {
        for v in 0..REC_H {
            let t = (v as f32 + 0.5) * inv_h;
            let v_t = _mm256_set1_ps(t);
            let row_off = v * bw * 3;
            let mut u = 0usize;
            while u + 8 <= wi {
                let u_vec = _mm256_add_ps(_mm256_set1_ps(u as f32), lanes07);
                let s = _mm256_mul_ps(_mm256_add_ps(u_vec, v_half), v_inv_wi);
                let top_x = _mm256_add_ps(v_tlx, _mm256_mul_ps(v_dtx, s));
                let top_y = _mm256_add_ps(v_tly, _mm256_mul_ps(v_dty, s));
                let bot_x = _mm256_add_ps(v_blx, _mm256_mul_ps(v_dbx, s));
                let bot_y = _mm256_add_ps(v_bly, _mm256_mul_ps(v_dby, s));
                let px = _mm256_add_ps(top_x, _mm256_mul_ps(_mm256_sub_ps(bot_x, top_x), v_t));
                let py = _mm256_add_ps(top_y, _mm256_mul_ps(_mm256_sub_ps(bot_y, top_y), v_t));
                if let Some((vr, vg, vb)) = sample8(px, py) {
                    let nb = _mm256_mul_ps(_mm256_sub_ps(_mm256_div_ps(vb, v_255), v_half), v_two);
                    let ng = _mm256_mul_ps(_mm256_sub_ps(_mm256_div_ps(vg, v_255), v_half), v_two);
                    let nr = _mm256_mul_ps(_mm256_sub_ps(_mm256_div_ps(vr, v_255), v_half), v_two);
                    let mut ab = [0.0f32; 8];
                    let mut ag = [0.0f32; 8];
                    let mut ar = [0.0f32; 8];
                    unsafe {
                        _mm256_storeu_ps(ab.as_mut_ptr(), nb);
                        _mm256_storeu_ps(ag.as_mut_ptr(), ng);
                        _mm256_storeu_ps(ar.as_mut_ptr(), nr);
                        let d_base = dst_ptr.add(row_off + u * 3);
                        for i in 0..8 {
                            *d_base.add(i * 3) = ab[i];
                            *d_base.add(i * 3 + 1) = ag[i];
                            *d_base.add(i * 3 + 2) = ar[i];
                        }
                    }
                } else {
                    for i in 0..8 {
                        let s = ((u + i) as f32 + 0.5) * inv_wi;
                        let top_x = tl.x + (tr.x - tl.x) * s;
                        let top_y = tl.y + (tr.y - tl.y) * s;
                        let bot_x = bl.x + (br.x - bl.x) * s;
                        let bot_y = bl.y + (br.y - bl.y) * s;
                        let px = img.sample(top_x + (bot_x - top_x) * t, top_y + (bot_y - top_y) * t);
                        let d = row_off + (u + i) * 3;
                        dst[d] = (px[2] / 255.0 - 0.5) / 0.5;
                        dst[d + 1] = (px[1] / 255.0 - 0.5) / 0.5;
                        dst[d + 2] = (px[0] / 255.0 - 0.5) / 0.5;
                    }
                }
                u += 8;
            }
            while u < wi {
                let s = (u as f32 + 0.5) * inv_wi;
                let top_x = tl.x + (tr.x - tl.x) * s;
                let top_y = tl.y + (tr.y - tl.y) * s;
                let bot_x = bl.x + (br.x - bl.x) * s;
                let bot_y = bl.y + (br.y - bl.y) * s;
                let px = img.sample(top_x + (bot_x - top_x) * t, top_y + (bot_y - top_y) * t);
                let d = row_off + u * 3;
                dst[d] = (px[2] / 255.0 - 0.5) / 0.5;
                dst[d + 1] = (px[1] / 255.0 - 0.5) / 0.5;
                dst[d + 2] = (px[0] / 255.0 - 0.5) / 0.5;
                u += 1;
            }
        }
    } else {
        for v in 0..REC_H {
            let row_off = v * bw * 3;
            let mut u = 0usize;
            while u + 8 <= wi {
                let u_vec = _mm256_add_ps(_mm256_set1_ps(u as f32), lanes07);
                let mut acc_r = _mm256_setzero_ps();
                let mut acc_g = _mm256_setzero_ps();
                let mut acc_b = _mm256_setzero_ps();
                let mut ok = true;
                'sub: for sy in 0..k {
                    let t = (v as f32 + (sy as f32 + 0.5) * inv_k) * inv_h;
                    let v_t = _mm256_set1_ps(t);
                    for sx in 0..k {
                        let s_off = _mm256_set1_ps((sx as f32 + 0.5) * inv_k);
                        let s = _mm256_mul_ps(_mm256_add_ps(u_vec, s_off), v_inv_wi);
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
                    let nb = _mm256_sub_ps(_mm256_mul_ps(acc_b, v_scale_k), v_one);
                    let ng = _mm256_sub_ps(_mm256_mul_ps(acc_g, v_scale_k), v_one);
                    let nr = _mm256_sub_ps(_mm256_mul_ps(acc_r, v_scale_k), v_one);
                    let mut ab = [0.0f32; 8];
                    let mut ag = [0.0f32; 8];
                    let mut ar = [0.0f32; 8];
                    unsafe {
                        _mm256_storeu_ps(ab.as_mut_ptr(), nb);
                        _mm256_storeu_ps(ag.as_mut_ptr(), ng);
                        _mm256_storeu_ps(ar.as_mut_ptr(), nr);
                        let d_base = dst_ptr.add(row_off + u * 3);
                        for i in 0..8 {
                            *d_base.add(i * 3) = ab[i];
                            *d_base.add(i * 3 + 1) = ag[i];
                            *d_base.add(i * 3 + 2) = ar[i];
                        }
                    }
                } else {
                    for i in 0..8 {
                        let mut acc0 = 0.0f32;
                        let mut acc1 = 0.0f32;
                        let mut acc2 = 0.0f32;
                        for sy in 0..k {
                            let t = (v as f32 + (sy as f32 + 0.5) * inv_k) * inv_h;
                            for sx in 0..k {
                                let s = ((u + i) as f32 + (sx as f32 + 0.5) * inv_k) * inv_wi;
                                let top_x = tl.x + (tr.x - tl.x) * s;
                                let top_y = tl.y + (tr.y - tl.y) * s;
                                let bot_x = bl.x + (br.x - bl.x) * s;
                                let bot_y = bl.y + (br.y - bl.y) * s;
                                let px = img.sample(top_x + (bot_x - top_x) * t, top_y + (bot_y - top_y) * t);
                                acc0 += px[0];
                                acc1 += px[1];
                                acc2 += px[2];
                            }
                        }
                        let d = row_off + (u + i) * 3;
                        dst[d] = acc2 * inv_n_255_half - 1.0;
                        dst[d + 1] = acc1 * inv_n_255_half - 1.0;
                        dst[d + 2] = acc0 * inv_n_255_half - 1.0;
                    }
                }
                u += 8;
            }
            while u < wi {
                let mut acc0 = 0.0f32;
                let mut acc1 = 0.0f32;
                let mut acc2 = 0.0f32;
                for sy in 0..k {
                    let t = (v as f32 + (sy as f32 + 0.5) * inv_k) * inv_h;
                    for sx in 0..k {
                        let s = (u as f32 + (sx as f32 + 0.5) * inv_k) * inv_wi;
                        let top_x = tl.x + (tr.x - tl.x) * s;
                        let top_y = tl.y + (tr.y - tl.y) * s;
                        let bot_x = bl.x + (br.x - bl.x) * s;
                        let bot_y = bl.y + (br.y - bl.y) * s;
                        let px = img.sample(top_x + (bot_x - top_x) * t, top_y + (bot_y - top_y) * t);
                        acc0 += px[0];
                        acc1 += px[1];
                        acc2 += px[2];
                    }
                }
                let d = row_off + u * 3;
                dst[d] = acc2 * inv_n_255_half - 1.0;
                dst[d + 1] = acc1 * inv_n_255_half - 1.0;
                dst[d + 2] = acc0 * inv_n_255_half - 1.0;
                u += 1;
            }
        }
    }
}

// ---------- Per-Line Single-Thread Backbone + Neck Execution ----------

impl NativeRecModel {
    /// Run recognition for ALL lines on a page:
    /// 1. Each line `i` is assigned its exact baseline `line_bw[i]` (from `batch_by_width`)
    /// 2. Lines run in parallel across `EnginePool` (longest-first LPT scheduling) into `hidden_page[Total_T, K_ctc]`
    /// 3. ONE page-wide blocked CTC GEMM + conditional AVX2 softmax computes `(classes, probs)` for every timestep!
    ///
    /// Returns `(classes, probs, line_offsets, line_tlens)` indexed by original line index `0..boxes.len()`.
    #[allow(clippy::too_many_arguments)]
    pub fn recognize_page(
        &self,
        pool: &EnginePool,
        img: ImageRef<'_>,
        boxes: &[(Strip, f32)],
        widths: &[usize],
        line_bws: &[usize],
        arena: &mut RecArena,
    ) -> (Vec<u32>, Vec<f32>, Vec<usize>, Vec<usize>) {
        let n_lines = boxes.len();
        if n_lines == 0 {
            return (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        }
        let nt = pool.num_threads();
        arena.ensure_scratch(nt);

        // Compute per-line output timestep count `T_i = bw_i / 8` and page-wide offsets.
        let mut line_offsets = vec![0usize; n_lines];
        let mut line_tlens = vec![0usize; n_lines];
        let mut total_t = 0usize;
        for i in 0..n_lines {
            let tlen = line_bws[i] / 8;
            line_offsets[i] = total_t;
            line_tlens[i] = tlen;
            total_t += tlen;
        }
        let mut is_line_start = vec![false; total_t];
        for &off in &line_offsets {
            if off < total_t {
                is_line_start[off] = true;
            }
        }

        arena.hidden_page.ensure_len(total_t * self.k_ctc);

        // LPT order: longest lines first so tail latency across 8 cores is minimized!
        let mut lpt: Vec<usize> = (0..n_lines).collect();
        lpt.sort_by(|&a, &b| line_bws[b].cmp(&line_bws[a]));

        if n_lines < nt && nt > 1 {
            // Sparse-page parallelism: keep all cores busy inside each line (`run_par_inplace`,
            // parallel stem tiles, parallel neck GEMMs & MHA) instead of leaving cores idle!
            for &li in &lpt {
                let wi = widths[li];
                let bw = line_bws[li];
                let tlen = line_tlens[li];
                let out_slice = &mut arena.hidden_page.as_mut_slice()
                    [line_offsets[li] * self.k_ctc..(line_offsets[li] + tlen) * self.k_ctc];
                self.run_one_line_backbone_neck_par(
                    pool,
                    img,
                    &boxes[li].0,
                    wi,
                    bw,
                    out_slice,
                    &mut arena.line_bufs[0],
                    &mut arena.scratch,
                );
            }
        } else {
            let hidden_addr = arena.hidden_page.as_mut_ptr() as usize;
            let lb_ptrs: Vec<usize> = arena.line_bufs.iter_mut().take(nt).map(|b| b as *mut LineBufs as usize).collect();
            let sc_ptrs: Vec<usize> = arena.scratch.iter_mut().take(nt).map(|s| s as *mut ThreadScratch as usize).collect();

            pool.par_for(n_lines, |tid, task_idx| {
                let li = lpt[task_idx];
                let wi = widths[li];
                let bw = line_bws[li];
                let tlen = line_tlens[li];
                let out_slice = unsafe {
                    std::slice::from_raw_parts_mut(
                        (hidden_addr as *mut f32).add(line_offsets[li] * self.k_ctc),
                        tlen * self.k_ctc,
                    )
                };
                let lb = unsafe { &mut *(lb_ptrs[tid] as *mut LineBufs) };
                let sc = unsafe { &mut *(sc_ptrs[tid] as *mut ThreadScratch) };
                self.run_one_line_backbone_neck(img, &boxes[li].0, wi, bw, out_slice, lb, sc);
            });
        }

        // Page-wide blocked CTC GEMM + conditional AVX2 softmax!
        let mut out_classes = vec![0u32; total_t];
        let mut out_probs = vec![0.0f32; total_t];
        ctc_argmax_cond_softmax(
            pool,
            &arena.hidden_page.as_slice()[..total_t * self.k_ctc],
            &self.ctc_w,
            self.ctc_b.as_slice(),
            total_t,
            &is_line_start,
            &mut out_classes,
            &mut out_probs,
            &mut arena.scratch,
        );

        (out_classes, out_probs, line_offsets, line_tlens)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_one_line_backbone_neck(
        &self,
        img: ImageRef<'_>,
        strip: &Strip,
        wi: usize,
        bw: usize,
        out_hidden: &mut [f32],
        lb: &mut LineBufs,
        sc: &mut ThreadScratch,
    ) {
        // 1+2. Crop line directly into NHWC `[48, bw, 3]` and run Stem -> `[12, bw/4, c_stem]` in `lb.a`
        let h4 = REC_H / 4; // 12
        let w4 = bw / 4;
        match &self.stem {
            RecStem::V6(stem) => {
                lb.b.ensure_len(REC_H * bw * 3);
                crop_line_nhwc(img, strip, wi, bw, lb.b.as_mut_slice());
                let c1 = stem.conv4.oc;
                lb.a.ensure_len(h4 * w4 * c1);
                // Zero Y-halo: run full `h4 = 12` height in X-tiles of `w4_tile = 64` (L2-resident!).
                const W4_TILE: usize = 64;
                let mut x4 = 0usize;
                while x4 < w4 {
                    let x4_end = (x4 + W4_TILE).min(w4);
                    unsafe {
                        stem.run_xtile_from_f32(lb.b.as_ptr(), REC_H, bw, x4, x4_end, lb.a.as_mut_ptr(), sc);
                    }
                    x4 = x4_end;
                }
            }
            RecStem::Tiny { conv0, conv1 } => {
                lb.c.ensure_len(REC_H * bw * 3);
                crop_line_nhwc(img, strip, wi, bw, lb.c.as_mut_slice());
                let h2 = REC_H / 2;
                let w2 = bw / 2;
                let c0 = conv0.oc;
                let c1 = conv1.oc;
                lb.b.ensure_len(h2 * w2 * c0);
                lb.a.ensure_len(h4 * w4 * c1);
                let epi0 = Epilogue::bias_act(conv0.bias.as_ref().map(|b| b.as_slice()), Activation::Gelu);
                for oy in 0..h2 {
                    unsafe {
                        conv_dense_row(
                            lb.c.as_ptr(),
                            REC_H,
                            0,
                            bw,
                            3,
                            &conv0.w,
                            3,
                            3,
                            2,
                            2,
                            1,
                            1,
                            oy,
                            w2,
                            lb.b.as_mut_ptr().add(oy * w2 * c0),
                            c0,
                            epi0,
                        );
                    }
                }
                let epi1 = Epilogue::bias_act(conv1.bias.as_ref().map(|b| b.as_slice()), Activation::None);
                for oy in 0..h4 {
                    unsafe {
                        conv_dense_row(
                            lb.b.as_ptr(),
                            h2,
                            0,
                            w2,
                            c0,
                            &conv1.w,
                            3,
                            3,
                            2,
                            2,
                            1,
                            1,
                            oy,
                            w4,
                            lb.a.as_mut_ptr().add(oy * w4 * c1),
                            c1,
                            epi1,
                        );
                    }
                }
            }
        }

        // 3. Backbone blocks ping-ponging `lb.a <-> lb.b` (fusing DW 3x3 -> FFN on non-SE blocks!)
        let mut cur_h = h4;
        let mut cur_w = w4;
        for blk in &self.blocks {
            (cur_h, cur_w) = blk.run_single_pingpong(&mut lb.a, &mut lb.b, cur_h, cur_w, sc);
        }
        let bb_c = self.blocks.last().unwrap().pw2_w.n;
        debug_assert_eq!(cur_h, 3);

        // 4. AveragePool(3x2, s=(3,2)) -> `[tlen, bb_c]` in `lb.b`
        let tlen = cur_w / 2;
        lb.b.ensure_len(tlen * bb_c);
        avgpool_3x2_nhwc(lb.a.as_slice(), cur_w, bb_c, lb.b.as_mut_slice());

        // 5. Neck -> writes `[tlen, k_ctc]` into `out_hidden` (3-buffer `lb.{a,b,c}` + `sc.buf_d`!)
        self.run_neck_single(tlen, bb_c, out_hidden, lb, sc);
    }

    #[allow(clippy::too_many_arguments)]
    fn run_one_line_backbone_neck_par(
        &self,
        pool: &EnginePool,
        img: ImageRef<'_>,
        strip: &Strip,
        wi: usize,
        bw: usize,
        out_hidden: &mut [f32],
        lb: &mut LineBufs,
        scratch: &mut [ThreadScratch],
    ) {
        let nt = pool.num_threads();
        let h4 = REC_H / 4; // 12
        let w4 = bw / 4;
        match &self.stem {
            RecStem::V6(stem) => {
                lb.b.ensure_len(REC_H * bw * 3);
                crop_line_nhwc(img, strip, wi, bw, lb.b.as_mut_slice());
                let c1 = stem.conv4.oc;
                lb.a.ensure_len(h4 * w4 * c1);
                const W4_TILE: usize = 64;
                let n_tiles = w4.div_ceil(W4_TILE);
                if n_tiles > 1 {
                    let inp_addr = lb.b.as_ptr() as usize;
                    let out_addr = lb.a.as_mut_ptr() as usize;
                    let sc_ptrs: Vec<usize> = scratch.iter_mut().take(nt).map(|s| s as *mut ThreadScratch as usize).collect();
                    pool.par_for(n_tiles, |tid, ti| {
                        let x0 = ti * W4_TILE;
                        let x1 = (x0 + W4_TILE).min(w4);
                        let sc = unsafe { &mut *(sc_ptrs[tid] as *mut ThreadScratch) };
                        unsafe {
                            stem.run_xtile_from_f32(inp_addr as *const f32, REC_H, bw, x0, x1, out_addr as *mut f32, sc);
                        }
                    });
                } else {
                    unsafe {
                        stem.run_xtile_from_f32(lb.b.as_ptr(), REC_H, bw, 0, w4, lb.a.as_mut_ptr(), &mut scratch[0]);
                    }
                }
            }
            RecStem::Tiny { conv0, conv1 } => {
                lb.c.ensure_len(REC_H * bw * 3);
                crop_line_nhwc(img, strip, wi, bw, lb.c.as_mut_slice());
                let h2 = REC_H / 2;
                let w2 = bw / 2;
                let c0 = conv0.oc;
                let c1 = conv1.oc;
                lb.b.ensure_len(h2 * w2 * c0);
                lb.a.ensure_len(h4 * w4 * c1);
                let inp_addr = lb.c.as_ptr() as usize;
                let b_addr = lb.b.as_mut_ptr() as usize;
                let a_addr = lb.a.as_mut_ptr() as usize;
                let epi0 = Epilogue::bias_act(conv0.bias.as_ref().map(|b| b.as_slice()), Activation::Gelu);
                pool.par_for(h2, |_tid, oy| {
                    unsafe {
                        conv_dense_row(
                            inp_addr as *const f32,
                            REC_H,
                            0,
                            bw,
                            3,
                            &conv0.w,
                            3,
                            3,
                            2,
                            2,
                            1,
                            1,
                            oy,
                            w2,
                            (b_addr as *mut f32).add(oy * w2 * c0),
                            c0,
                            epi0,
                        );
                    }
                });
                let epi1 = Epilogue::bias_act(conv1.bias.as_ref().map(|b| b.as_slice()), Activation::None);
                pool.par_for(h4, |_tid, oy| {
                    unsafe {
                        conv_dense_row(
                            b_addr as *const f32,
                            h2,
                            0,
                            w2,
                            c0,
                            &conv1.w,
                            3,
                            3,
                            2,
                            2,
                            1,
                            1,
                            oy,
                            w4,
                            (a_addr as *mut f32).add(oy * w4 * c1),
                            c1,
                            epi1,
                        );
                    }
                });
            }
        }

        // Backbone blocks ping-ponging across all cores!
        let mut cur_h = h4;
        let mut cur_w = w4;
        for blk in &self.blocks {
            (cur_h, cur_w) = blk.run_par_pingpong(pool, &mut lb.a, &mut lb.b, cur_h, cur_w, None, scratch);
        }
        let bb_c = self.blocks.last().unwrap().pw2_w.n;
        debug_assert_eq!(cur_h, 3);

        let tlen = cur_w / 2;
        lb.b.ensure_len(tlen * bb_c);
        avgpool_3x2_nhwc(lb.a.as_slice(), cur_w, bb_c, lb.b.as_mut_slice());

        // Parallelize neck GEMMs/MHA on wide lines (tlen >= 64), else single-thread avoids barrier overhead.
        if tlen >= 64 {
            self.run_neck_par(pool, tlen, bb_c, out_hidden, lb, scratch);
        } else {
            self.run_neck_single(tlen, bb_c, out_hidden, lb, &mut scratch[0]);
        }
    }

    fn run_neck_single(
        &self,
        tlen: usize,
        bb_c: usize,
        out_hidden: &mut [f32],
        lb: &mut LineBufs,
        sc: &mut ThreadScratch,
    ) {
        match &self.neck {
            RecNeck::SmallSvtr { shortcut, proj_in, local_dw, svtr, final_ln } => {
                let dim = shortcut.oc; // 120
                lb.a.ensure_len(tlen * dim); // shortcut
                lb.c.ensure_len(tlen * dim); // h0 / tmp1

                // shortcut = SiLU(conv_sc(pool=lb.b)) -> lb.a
                // h0       = SiLU(proj_in(pool=lb.b)) -> lb.c (lb.b `pool` is now dead!)
                unsafe {
                    gemm_packed_tile(
                        lb.b.as_ptr(),
                        bb_c,
                        &shortcut.w,
                        lb.a.as_mut_ptr(),
                        dim,
                        tlen,
                        Epilogue::bias_act(shortcut.bias.as_ref().map(|b| b.as_slice()), Activation::Silu),
                    );
                    gemm_packed_tile(
                        lb.b.as_ptr(),
                        bb_c,
                        &proj_in.w,
                        lb.c.as_mut_ptr(),
                        dim,
                        tlen,
                        Epilogue::bias_act(proj_in.bias.as_ref().map(|b| b.as_slice()), Activation::Silu),
                    );
                }
                // local_dw(h0=lb.c) + SiLU -> lb.b, then x = h0 + local_dw_out in lb.b
                lb.b.ensure_len(tlen * dim);
                dw_conv_nhwc_single(
                    lb.c.as_slice(),
                    1,
                    tlen,
                    local_dw,
                    1,
                    1,
                    0,
                    3,
                    1,
                    tlen,
                    lb.b.as_mut_slice(),
                    Activation::Silu,
                    None,
                );
                add_inplace(lb.b.as_mut_slice(), lb.c.as_slice(), tlen * dim);

                // Two SVTR Transformer blocks in-place on `lb.b` (`x`),
                // reusing `lb.c` as `tmp1` and `sc.buf_d` as `qkv` / `ffn_mid` (disjoint from `sc.buf_c` MHA scratch)!
                for blk in svtr.iter() {
                    layernorm_rows(lb.b.as_slice(), tlen, dim, blk.ln1.gamma.as_slice(), blk.ln1.beta.as_slice(), blk.ln1.eps, lb.c.as_mut_slice());
                    sc.buf_d.ensure_len(tlen * 3 * dim);
                    unsafe {
                        gemm_packed_tile(
                            lb.c.as_ptr(),
                            dim,
                            &blk.qkv.w,
                            sc.buf_d.as_mut_ptr(),
                            3 * dim,
                            tlen,
                            Epilogue::bias_act(Some(blk.qkv.b.as_slice()), Activation::None),
                        );
                    }
                    run_mha_single(sc.buf_d.as_slice(), tlen, blk.num_heads, blk.head_dim, blk.scale, lb.c.as_mut_slice(), &mut sc.buf_c);
                    unsafe {
                        gemm_packed_tile(
                            lb.c.as_ptr(),
                            dim,
                            &blk.proj.w,
                            lb.b.as_mut_ptr(),
                            dim,
                            tlen,
                            Epilogue {
                                bias: Some(blk.proj.b.as_slice()),
                                se_scale: None,
                                residual: Some((lb.b.as_ptr(), dim)),
                                act: Activation::None,
                                gap_acc: None,
                            },
                        );
                    }
                    layernorm_rows(lb.b.as_slice(), tlen, dim, blk.ln2.gamma.as_slice(), blk.ln2.beta.as_slice(), blk.ln2.eps, lb.c.as_mut_slice());
                    let ffn_dim = blk.ffn1.w.n;
                    sc.buf_d.ensure_len(tlen * ffn_dim);
                    unsafe {
                        gemm_packed_tile(
                            lb.c.as_ptr(),
                            dim,
                            &blk.ffn1.w,
                            sc.buf_d.as_mut_ptr(),
                            ffn_dim,
                            tlen,
                            Epilogue::bias_act(Some(blk.ffn1.b.as_slice()), Activation::Silu),
                        );
                        gemm_packed_tile(
                            sc.buf_d.as_ptr(),
                            ffn_dim,
                            &blk.ffn2.w,
                            lb.b.as_mut_ptr(),
                            dim,
                            tlen,
                            Epilogue {
                                bias: Some(blk.ffn2.b.as_slice()),
                                se_scale: None,
                                residual: Some((lb.b.as_ptr(), dim)),
                                act: Activation::None,
                                gap_acc: None,
                            },
                        );
                    }
                }

                layernorm_rows(lb.b.as_slice(), tlen, dim, final_ln.gamma.as_slice(), final_ln.beta.as_slice(), final_ln.eps, out_hidden);
                add_inplace(out_hidden, lb.a.as_slice(), tlen * dim);
            }
            RecNeck::TinyNeck { dw, dw_hs_alpha, dw_hs_beta, pw, pw_hs_alpha, pw_hs_beta, lin0 } => {
                let c_n = dw.c; // 160
                lb.a.ensure_len(tlen * c_n);
                lb.c.ensure_len(tlen * c_n);
                dw_conv_nhwc_single(
                    lb.b.as_slice(),
                    1,
                    tlen,
                    dw,
                    1,
                    1,
                    0,
                    2,
                    1,
                    tlen,
                    lb.a.as_mut_slice(),
                    Activation::HardSwish { alpha: *dw_hs_alpha, beta: *dw_hs_beta },
                    None,
                );
                unsafe {
                    gemm_packed_tile(
                        lb.a.as_ptr(),
                        c_n,
                        &pw.w,
                        lb.c.as_mut_ptr(),
                        c_n,
                        tlen,
                        Epilogue::bias_act(
                            pw.bias.as_ref().map(|b| b.as_slice()),
                            Activation::HardSwish { alpha: *pw_hs_alpha, beta: *pw_hs_beta },
                        ),
                    );
                    gemm_packed_tile(
                        lb.c.as_ptr(),
                        c_n,
                        &lin0.w,
                        out_hidden.as_mut_ptr(),
                        lin0.w.n,
                        tlen,
                        Epilogue::bias_act(Some(lin0.b.as_slice()), Activation::None),
                    );
                }
            }
        }
    }

    fn run_neck_par(
        &self,
        pool: &EnginePool,
        tlen: usize,
        bb_c: usize,
        out_hidden: &mut [f32],
        lb: &mut LineBufs,
        scratch: &mut [ThreadScratch],
    ) {
        match &self.neck {
            RecNeck::SmallSvtr { shortcut, proj_in, local_dw, svtr, final_ln } => {
                let dim = shortcut.oc;
                lb.a.ensure_len(tlen * dim);
                lb.c.ensure_len(tlen * dim);
                gemm_packed_par(
                    pool,
                    lb.b.as_slice(),
                    bb_c,
                    &shortcut.w,
                    lb.a.as_mut_slice(),
                    dim,
                    tlen,
                    Epilogue::bias_act(shortcut.bias.as_ref().map(|b| b.as_slice()), Activation::Silu),
                );
                gemm_packed_par(
                    pool,
                    lb.b.as_slice(),
                    bb_c,
                    &proj_in.w,
                    lb.c.as_mut_slice(),
                    dim,
                    tlen,
                    Epilogue::bias_act(proj_in.bias.as_ref().map(|b| b.as_slice()), Activation::Silu),
                );
                lb.b.ensure_len(tlen * dim);
                dw_conv_nhwc(
                    pool,
                    lb.c.as_slice(),
                    1,
                    tlen,
                    local_dw,
                    1,
                    1,
                    0,
                    3,
                    1,
                    tlen,
                    lb.b.as_mut_slice(),
                    Activation::Silu,
                    None,
                    scratch,
                );
                add_inplace(lb.b.as_mut_slice(), lb.c.as_slice(), tlen * dim);

                let mut qkv_buf = std::mem::take(&mut scratch[0].buf_d);
                for blk in svtr.iter() {
                    layernorm_rows(lb.b.as_slice(), tlen, dim, blk.ln1.gamma.as_slice(), blk.ln1.beta.as_slice(), blk.ln1.eps, lb.c.as_mut_slice());
                    qkv_buf.ensure_len(tlen * 3 * dim);
                    gemm_packed_par(
                        pool,
                        lb.c.as_slice(),
                        dim,
                        &blk.qkv.w,
                        qkv_buf.as_mut_slice(),
                        3 * dim,
                        tlen,
                        Epilogue::bias_act(Some(blk.qkv.b.as_slice()), Activation::None),
                    );
                    run_mha_par(pool, qkv_buf.as_slice(), tlen, blk.num_heads, blk.head_dim, blk.scale, lb.c.as_mut_slice(), scratch);
                    let res_ptr = lb.b.as_ptr();
                    gemm_packed_par(
                        pool,
                        lb.c.as_slice(),
                        dim,
                        &blk.proj.w,
                        lb.b.as_mut_slice(),
                        dim,
                        tlen,
                        Epilogue {
                            bias: Some(blk.proj.b.as_slice()),
                            se_scale: None,
                            residual: Some((res_ptr, dim)),
                            act: Activation::None,
                            gap_acc: None,
                        },
                    );
                    layernorm_rows(lb.b.as_slice(), tlen, dim, blk.ln2.gamma.as_slice(), blk.ln2.beta.as_slice(), blk.ln2.eps, lb.c.as_mut_slice());
                    let ffn_dim = blk.ffn1.w.n;
                    qkv_buf.ensure_len(tlen * ffn_dim);
                    gemm_packed_par(
                        pool,
                        lb.c.as_slice(),
                        dim,
                        &blk.ffn1.w,
                        qkv_buf.as_mut_slice(),
                        ffn_dim,
                        tlen,
                        Epilogue::bias_act(Some(blk.ffn1.b.as_slice()), Activation::Silu),
                    );
                    let res_ptr = lb.b.as_ptr();
                    gemm_packed_par(
                        pool,
                        qkv_buf.as_slice(),
                        ffn_dim,
                        &blk.ffn2.w,
                        lb.b.as_mut_slice(),
                        dim,
                        tlen,
                        Epilogue {
                            bias: Some(blk.ffn2.b.as_slice()),
                            se_scale: None,
                            residual: Some((res_ptr, dim)),
                            act: Activation::None,
                            gap_acc: None,
                        },
                    );
                }
                scratch[0].buf_d = qkv_buf;

                layernorm_rows(lb.b.as_slice(), tlen, dim, final_ln.gamma.as_slice(), final_ln.beta.as_slice(), final_ln.eps, out_hidden);
                add_inplace(out_hidden, lb.a.as_slice(), tlen * dim);
            }
            RecNeck::TinyNeck { .. } => {
                self.run_neck_single(tlen, bb_c, out_hidden, lb, &mut scratch[0]);
            }
        }
    }
}

fn add_inplace(dst: &mut [f32], src: &[f32], len: usize) {
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        unsafe { add_inplace_avx2(dst.as_mut_ptr(), src.as_ptr(), len) };
        return;
    }
    for i in 0..len {
        dst[i] += src[i];
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn add_inplace_avx2(dst: *mut f32, src: *const f32, len: usize) {
    use std::arch::x86_64::*;
    let mut i = 0;
    while i + 8 <= len {
        let v = _mm256_add_ps(unsafe { _mm256_loadu_ps(dst.add(i)) }, unsafe { _mm256_loadu_ps(src.add(i)) });
        unsafe { _mm256_storeu_ps(dst.add(i), v) };
        i += 8;
    }
    while i < len {
        unsafe { *dst.add(i) += *src.add(i) };
        i += 1;
    }
}

fn run_mha_single(
    qkv: &[f32],
    t_len: usize,
    num_heads: usize,
    head_dim: usize,
    scale: f32,
    out: &mut [f32],
    mha_buf: &mut AlignedBuf,
) {
    let c = num_heads * head_dim;
    let d_pad = head_dim.div_ceil(8) * 8;
    mha_buf.ensure_len(3 * t_len * d_pad + 4 * t_len);
    let buf = mha_buf.as_mut_ptr();
    let use_avx2 = has_avx2_fma();

    for h in 0..num_heads {
        unsafe {
            svtr_mha_head_from_qkv(qkv.as_ptr(), t_len, c, h, head_dim, d_pad, scale, buf, out.as_mut_ptr(), use_avx2);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn run_mha_par(
    pool: &EnginePool,
    qkv: &[f32],
    t_len: usize,
    num_heads: usize,
    head_dim: usize,
    scale: f32,
    out: &mut [f32],
    scratch: &mut [ThreadScratch],
) {
    let c = num_heads * head_dim;
    let d_pad = head_dim.div_ceil(8) * 8;
    let nt = pool.num_threads();
    let need = 3 * t_len * d_pad + 4 * t_len;
    for s in scratch.iter_mut().take(nt) {
        s.buf_c.ensure_len(need);
    }
    let qkv_addr = qkv.as_ptr() as usize;
    let out_addr = out.as_mut_ptr() as usize;
    let s_ptrs: Vec<usize> = scratch.iter_mut().take(nt).map(|s| s.buf_c.as_mut_ptr() as usize).collect();
    let use_avx2 = has_avx2_fma();

    pool.par_for(num_heads, |tid, h| unsafe {
        svtr_mha_head_from_qkv(
            qkv_addr as *const f32,
            t_len,
            c,
            h,
            head_dim,
            d_pad,
            scale,
            s_ptrs[tid] as *mut f32,
            out_addr as *mut f32,
            use_avx2,
        );
    });
}
