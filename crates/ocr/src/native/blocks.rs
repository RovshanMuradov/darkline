//! Shared PP-OCRv6 graph-matching primitives and execution blocks (StemV6, SE, ResBlock/DownBlock, BN folding).
#![allow(clippy::too_many_arguments)]

use std::cell::Cell;
use std::ops::Range;

use crate::image::ResizePlan;
use crate::native::conv::{conv_dense_row_ptrs_xrange, dw3x3_ffn_fused, dw_conv_nhwc, ffn_fused, maxpool2x2_same_upper_row_ext, DwWeights, FfnSpec};
use crate::native::gemm::{gemm_packed_tile, Activation, Epilogue, PackedB, PanelWidth};
use crate::native::math::hardsigmoid_scalar;
use crate::native::onnx::{Graph, Node};
use crate::native::pool::{AlignedBuf, EnginePool, ThreadScratch};
use crate::ImageRef;

// ---------- Shared Weight Blocks ----------

const SE_MID: usize = 128;
pub(crate) const GAP_CHANNELS: usize = 512;

pub(crate) struct DenseConv { pub w: PackedB, pub bias: Option<AlignedBuf> }
impl DenseConv { #[inline] pub fn epi(&self, act: Activation) -> Epilogue<'_> { Epilogue::bias_act(self.bias.as_ref().map(AlignedBuf::as_slice), act) } }

/// Contiguous `[fc1_w (mid*c) | fc1_b (mid) | fc2_w (c*mid) | fc2_b (c)]` buffer (1 allocation / 1 drop field).
pub(crate) struct SeBlock { data: Box<[f32]>, c: usize, mid: usize, alpha: f32, beta: f32 }

impl SeBlock {
    #[inline(never)]
    fn new(fc1_w: &[f32], fc1_b: Option<&[f32]>, fc2_w: &[f32], fc2_b: Option<&[f32]>, c: usize, mid: usize, alpha: f32, beta: f32) -> Self {
        let mut data = Vec::with_capacity(2 * mid * c + mid + c);
        data.extend_from_slice(fc1_w);
        if let Some(b) = fc1_b { data.extend_from_slice(b); } else { data.resize(data.len() + mid, 0.0); }
        data.extend_from_slice(fc2_w);
        if let Some(b) = fc2_b { data.extend_from_slice(b); } else { data.resize(data.len() + c, 0.0); }
        Self { data: data.into_boxed_slice(), c, mid, alpha, beta }
    }

    #[inline(never)]
    pub fn eval(&self, gap: &[f32], out: &mut [f32], add_one: bool) {
        let (c, mid, n1, mut mid_buf) = (self.c, self.mid, self.mid * self.c, [0.0f32; SE_MID]);
        let (fc1_w, fc1_b, fc2_w, fc2_b) = (&self.data[..n1], &self.data[n1..n1 + mid], &self.data[n1 + mid..2 * n1 + mid], &self.data[2 * n1 + mid..]);
        for (m, dst) in mid_buf[..mid].iter_mut().enumerate() {
            *dst = fc1_w[m * c..(m + 1) * c].iter().zip(gap).fold(fc1_b[m], |a, (&w, &g)| a + w * g).max(0.0);
        }
        for (o, dst) in out.iter_mut().enumerate().take(c) {
            let s = hardsigmoid_scalar(fc2_w[o * mid..(o + 1) * mid].iter().zip(&mid_buf[..mid]).fold(fc2_b[o], |a, (&w, &mv)| a + w * mv), self.alpha, self.beta);
            *dst = if add_one { 1.0 + s } else { s };
        }
    }
}

/// Evaluate `out[n] = sum_k x[k] * B[k, n]` directly from a `PackedB` (for exact FPN `W @ GAP(X)` hoisting).
#[inline(never)]
pub(crate) fn matvec_packed(x: &[f32], b: &PackedB, out: &mut [f32]) {
    let nr = b.panel.nr();
    out.fill(0.0);
    for pb in 0..b.n.div_ceil(nr) {
        let (n0, n_len, base) = (pb * nr, (b.n - pb * nr).min(nr), b.panel_ptr(pb, 0));
        for (kk, &xv) in x.iter().enumerate().take(b.k) {
            let bp = unsafe { base.add(kk * nr) };
            for l in 0..n_len { out[n0 + l] += xv * unsafe { *bp.add(l) }; }
        }
    }
}

/// Input source for `StemV6::run_tile`: on-the-fly resized BGR LUT rows (`det`) or normalized `f32` NHWC (`rec`).
pub(crate) enum StemInput<'a> { Image { img: ImageRef<'a>, plan: &'a ResizePlan, lut: &'a [[f32; 256]; 3] }, F32(*const f32) }

/// PP-OCRv6 stem: `Conv0(3x3 s2) -> MaxPool(2x2 SAME_UPPER) || (Conv1(2x2) -> Conv2(2x2)) -> Concat -> Conv3(3x3 s2) -> Conv4(1x1)`.
pub(crate) struct StemV6 { pub conv0: DenseConv, pub conv1: DenseConv, pub conv2: DenseConv, pub conv3: DenseConv, pub conv4: DenseConv }

impl StemV6 {
    /// Execute one `[y4_range, x4_range]` tile of `[H/4, W/4, c1]` using 4-row rolling L2 rings.
    /// Full-width strips batch 3 `conv3` rows into `conv4` so `3 * w4` stays divisible by 6.
    #[inline(never)]
    pub unsafe fn run_tile(&self, input: StemInput<'_>, h: usize, w: usize, y4_range: Range<usize>, x4_range: Range<usize>, out: *mut f32, scratch: &mut ThreadScratch) {
        #[derive(Clone, Copy)] struct Ring { ptr: *mut f32, row: usize }
        impl Ring {
            #[inline] unsafe fn at(self, y: usize) -> *mut f32 { unsafe { self.ptr.add((y & 3) * self.row) } }
            #[inline] unsafe fn win2(self, y: usize, lim: usize) -> [Option<*const f32>; 2] { [Some(unsafe { self.at(y) }), (y + 1 < lim).then(|| unsafe { self.at(y + 1) as *const f32 })] }
            #[inline] unsafe fn win3(self, oy: usize, lim: usize) -> [Option<*const f32>; 3] { [(oy > 0).then(|| unsafe { self.at(2 * oy - 1) as *const f32 }), Some(unsafe { self.at(2 * oy) }), (2 * oy + 1 < lim).then(|| unsafe { self.at(2 * oy + 1) as *const f32 })] }
        }
        let (y4_0, y4_1, x4_0, x4_1) = (y4_range.start, y4_range.end, x4_range.start, x4_range.end);
        if y4_0 >= y4_1 || x4_0 >= x4_1 { return; }
        let (h2, w2, w4, tw4) = (h / 2, w / 2, w / 4, x4_1 - x4_0);
        let (c0, c_mid, c1, batch_max) = (self.conv0.w.n, self.conv1.w.n, self.conv4.w.n, if x4_0 == 0 && x4_1 == w4 { 3 } else { 1 });
        // X-bounds at /2 resolution (including 2x2 SAME_UPPER right halo for MaxPool/Conv1/Conv2).
        let (x2_0, cat_x1) = ((2 * x4_0).saturating_sub(1), (2 * (x4_1 - 1) + 2).min(w2));
        let (c1_x1, c0_x1) = ((cat_x1 + 1).min(w2), (cat_x1 + 2).min(w2));
        let (c0_w, c1_w, cat_w, mp_has_right) = (c0_x1 - x2_0, c1_x1 - x2_0, cat_x1 - x2_0, cat_x1 < w2);
        let c1_ring_len = 4 * c1_w * c_mid;
        scratch.buf_a.ensure_len(c1_ring_len + batch_max * tw4 * c0);
        scratch.buf_b.ensure_len(4 * c0_w * c0);
        scratch.buf_c.ensure_len(4 * cat_w * 2 * c0);
        let (in_x0, in_x1, in_w_buf) = match input {
            StemInput::Image { .. } => { let (x0, x1) = ((2 * x2_0).saturating_sub(1), (2 * (c0_x1 - 1) + 2).min(w)); scratch.buf_d.ensure_len(4 * (x1 - x0) * 3); (x0, x1, x1 - x0) }
            StemInput::F32(_) => (0, w, w),
        };
        let (c1_r, c0_r) = (Ring { ptr: scratch.buf_a.as_mut_ptr(), row: c1_w * c_mid }, Ring { ptr: scratch.buf_b.as_mut_ptr(), row: c0_w * c0 });
        let (c3_buf, cat_r, in_r, row_sum) = (unsafe { c1_r.ptr.add(c1_ring_len) }, Ring { ptr: scratch.buf_c.as_mut_ptr(), row: cat_w * 2 * c0 }, Ring { ptr: scratch.buf_d.as_mut_ptr(), row: in_w_buf * 3 }, &mut scratch.row_sum);

        let y2_min = (2 * y4_0).saturating_sub(1);
        let (mut in_next, mut c0_next, mut c1_next, mut cat_next) = ((2 * y2_min).saturating_sub(1), y2_min, y2_min, y2_min);
        let mut produce_c0 = |y2: usize| {
            let in_rows = match input {
                StemInput::Image { img, plan, lut } => {
                    while in_next <= (2 * y2 + 1).min(h - 1) {
                        img.resize_bgr_nhwc_row_range(plan, in_next, in_x0, in_x1, lut, unsafe { std::slice::from_raw_parts_mut(in_r.at(in_next), in_w_buf * 3) }, row_sum);
                        in_next += 1;
                    }
                    unsafe { in_r.win3(y2, h) }
                }
                StemInput::F32(p) => { let r = |y: usize| unsafe { p.add(y * w * 3) }; [(y2 > 0).then(|| r(2 * y2 - 1)), Some(r(2 * y2)), (2 * y2 + 1 < h).then(|| r(2 * y2 + 1))] }
            };
            unsafe { conv_dense_row_ptrs_xrange(&in_rows, w, in_x0, 3, &self.conv0.w, 3, 2, 1, x2_0..c0_x1, c0_r.at(y2), c0, self.conv0.epi(Activation::Relu)) };
        };
        let mut produce_c1 = |y2: usize| {
            while c0_next <= (y2 + 1).min(h2 - 1) { produce_c0(c0_next); c0_next += 1; }
            unsafe { conv_dense_row_ptrs_xrange(&c0_r.win2(y2, h2), w2, x2_0, c0, &self.conv1.w, 2, 1, 0, x2_0..c1_x1, c1_r.at(y2), c_mid, self.conv1.epi(Activation::Relu)) };
        };
        let mut produce_cat = |y2: usize| {
            while c1_next <= (y2 + 1).min(h2 - 1) { produce_c1(c1_next); c1_next += 1; }
            unsafe {
                let (dst, [m0, m1]) = (cat_r.at(y2), c0_r.win2(y2, h2));
                maxpool2x2_same_upper_row_ext(m0.unwrap(), m1, cat_w, c0, dst, 2 * c0, mp_has_right);
                conv_dense_row_ptrs_xrange(&c1_r.win2(y2, h2), w2, x2_0, c_mid, &self.conv2.w, 2, 1, 0, x2_0..cat_x1, dst.add(c0), 2 * c0, self.conv2.epi(Activation::Relu));
            }
        };

        let (mut batch_start, mut batch_cnt) = (y4_0, 0usize);
        for oy4 in y4_0..y4_1 {
            while cat_next <= (2 * oy4 + 1).min(h2 - 1) { produce_cat(cat_next); cat_next += 1; }
            unsafe { conv_dense_row_ptrs_xrange(&cat_r.win3(oy4, h2), w2, x2_0, 2 * c0, &self.conv3.w, 3, 2, 1, x4_0..x4_1, c3_buf.add(batch_cnt * tw4 * c0), c0, self.conv3.epi(Activation::Relu)) };
            batch_cnt += 1;
            if batch_cnt == batch_max || oy4 + 1 == y4_1 {
                unsafe { gemm_packed_tile(c3_buf, c0, &self.conv4.w, out.add((batch_start * w4 + x4_0) * c1), c1, batch_cnt * tw4, self.conv4.epi(Activation::Relu)) };
                (batch_start, batch_cnt) = (oy4 + 1, 0);
            }
        }
    }
}

/// Backbone block: `DW(3x3, sh, sw) -> optional SE -> PW1(1x1)+GELU -> PW2(1x1) -> optional ResAdd`.
pub(crate) struct BackboneBlock {
    pub dw: DwWeights, pub sh: usize, pub sw: usize, pub se: Option<SeBlock>,
    pub pw1_w: PackedB, pub pw1_b: AlignedBuf, pub pw2_w: PackedB, pub pw2_b: AlignedBuf, pub has_res: bool,
}

impl BackboneBlock {
    #[inline] fn ffn_spec(&self) -> FfnSpec<'_> { FfnSpec { pw1: &self.pw1_w, b1: self.pw1_b.as_slice(), act1: Activation::Gelu, pw2: &self.pw2_w, b2: self.pw2_b.as_slice(), has_res: self.has_res } }

    fn dw_and_se(&self, pool: Option<&EnginePool>, se: &SeBlock, inp: &[f32], (in_h, in_w, out_h, out_w): (usize, usize, usize, usize), mid: &mut AlignedBuf, scale: &mut [f32; GAP_CHANNELS], scratch: &mut [ThreadScratch]) {
        let (c_in, mut gap) = (self.dw.c, [0.0f32; GAP_CHANNELS]);
        mid.ensure_len(out_h * out_w * c_in);
        dw_conv_nhwc(pool, inp, in_h, in_w, &self.dw, self.sh, self.sw, 1, 1, out_h, out_w, mid.as_mut_slice(), Activation::None, Some(&mut gap[..c_in]), scratch);
        se.eval(&gap[..c_in], &mut scale[..c_in], false);
    }

    /// Execute into caller-chosen `out` (zero buffer swaps; preserves `DetArena` tap capacities).
    #[inline(never)]
    pub fn run_into(&self, pool: Option<&EnginePool>, inp: &[f32], in_h: usize, in_w: usize, mid: Option<&mut AlignedBuf>, out: &mut AlignedBuf, gap_out: Option<&mut [f32]>, scratch: &mut [ThreadScratch]) -> (usize, usize) {
        let (out_h, out_w) = (in_h.div_ceil(self.sh), in_w.div_ceil(self.sw));
        out.ensure_len(out_h * out_w * self.pw2_w.n);
        if let Some(se) = &self.se {
            let (mid, mut scale) = (mid.expect("SE block requires mid buffer"), [0.0f32; GAP_CHANNELS]);
            self.dw_and_se(pool, se, inp, (in_h, in_w, out_h, out_w), mid, &mut scale, scratch);
            ffn_fused(pool, mid.as_slice(), out_h * out_w, self.dw.c, Some(&scale[..self.dw.c]), self.ffn_spec(), out.as_mut_slice(), gap_out, scratch);
        } else {
            dw3x3_ffn_fused(pool, inp, in_h, in_w, &self.dw, self.sh, self.sw, self.ffn_spec(), out.as_mut_slice(), gap_out, scratch);
        }
        (out_h, out_w)
    }

    /// Two-buffer ping-pong (`cur` holds input on entry and output on exit); keeps `alt` as SE `mid` so `lb.c` stays tiny.
    #[inline(never)]
    pub fn run_pingpong(&self, pool: Option<&EnginePool>, cur: &mut AlignedBuf, alt: &mut AlignedBuf, in_h: usize, in_w: usize, scratch: &mut [ThreadScratch]) -> (usize, usize) {
        if let Some(se) = &self.se {
            let (out_h, out_w, mut scale) = (in_h.div_ceil(self.sh), in_w.div_ceil(self.sw), [0.0f32; GAP_CHANNELS]);
            self.dw_and_se(pool, se, cur.as_slice(), (in_h, in_w, out_h, out_w), alt, &mut scale, scratch);
            cur.ensure_len(out_h * out_w * self.pw2_w.n);
            ffn_fused(pool, alt.as_slice(), out_h * out_w, self.dw.c, Some(&scale[..self.dw.c]), self.ffn_spec(), cur.as_mut_slice(), None, scratch);
            (out_h, out_w)
        } else {
            let dims = self.run_into(pool, cur.as_slice(), in_h, in_w, None, alt, None, scratch);
            std::mem::swap(cur, alt);
            dims
        }
    }
}

// ---------- Graph Matching Helpers ----------

pub(crate) struct Cursor<'a> { pub graph: &'a Graph<'a>, pos: Cell<usize> }

impl<'a> Cursor<'a> {
    pub fn new(graph: &'a Graph<'a>) -> Self { Cursor { graph, pos: Cell::new(0) } }
    pub fn peek(&self) -> Option<&'a Node<'a>> { self.graph.nodes.get(self.pos.get()) }
    pub fn is_eof(&self) -> bool { self.pos.get() == self.graph.nodes.len() }
    #[inline(never)]
    pub fn next_op(&self, op: &str) -> Option<&'a Node<'a>> {
        let p = self.pos.get();
        let n = self.graph.nodes.get(p).filter(|n| n.op_type == op)?;
        self.pos.set(p + 1);
        Some(n)
    }
    pub fn try_match<T>(&self, f: impl FnOnce(&Self) -> Option<T>) -> Option<T> { let s = self.pos.get(); f(self).or_else(|| { self.pos.set(s); None }) }
    #[inline(never)] pub fn init_f32(&self, name: &str) -> Option<(&'a [usize], &'a [f32])> { let t = self.graph.initializers.get(name)?; Some((&t.dims, t.as_f32()?)) }
    #[inline(never)] pub fn init_scalar_f32(&self, name: &str) -> Option<f32> { self.graph.initializers.get(name)?.scalar_f32() }
    #[inline(never)] pub fn init_i64(&self, name: &str) -> Option<&'a [i64]> { self.graph.initializers.get(name)?.as_i64() }
    #[inline(never)] pub fn unary_node(&self, op: &str, in0: &str) -> Option<&'a Node<'a>> { self.next_op(op).filter(|n| n.inputs.len() == 1 && n.inputs[0] == in0) }
    pub fn unary(&self, op: &str, in0: &str) -> Option<&'a str> { Some(self.unary_node(op, in0)?.output) }
    #[inline(never)] pub fn unary_attr_i(&self, op: &str, in0: &str, attr: &str, val: i64) -> Option<&'a str> { self.unary_node(op, in0).filter(|n| n.attr_i(attr) == Some(val)).map(|n| n.output) }
    #[inline(never)] pub fn unary_attr_ints(&self, op: &str, in0: &str, attr: &str, vals: &[i64]) -> Option<&'a str> { self.unary_node(op, in0).filter(|n| n.attr_ints(attr) == Some(vals)).map(|n| n.output) }
    pub fn transpose(&self, in0: &str, perm: &[i64]) -> Option<&'a str> { self.unary_attr_ints("Transpose", in0, "perm", perm) }
    #[inline(never)]
    pub fn binary_other(&self, op: &str, in0: &str, comm: bool) -> Option<(&'a str, &'a str)> {
        let n = self.next_op(op).filter(|n| n.inputs.len() == 2)?;
        let other = if n.inputs[0] == in0 { n.inputs[1] } else if comm && n.inputs[1] == in0 { n.inputs[0] } else { return None };
        Some((n.output, other))
    }
    pub fn binary(&self, op: &str, a: &str, b: &str) -> Option<&'a str> { let (o, x) = self.binary_other(op, a, false)?; (x == b).then_some(o) }
    pub fn comm(&self, op: &str, a: &str, b: &str) -> Option<&'a str> { let (o, x) = self.binary_other(op, a, true)?; (x == b).then_some(o) }
    pub fn binary_scalar(&self, op: &str, in0: &str) -> Option<(&'a str, f32)> { let (o, x) = self.binary_other(op, in0, false)?; Some((o, self.init_scalar_f32(x)?)) }
    #[inline(never)] pub fn binary_init_f32(&self, op: &str, in0: &str, len: usize) -> Option<(&'a str, &'a [f32])> { let (o, x) = self.binary_other(op, in0, false)?; let (_, v) = self.init_f32(x)?; (v.len() == len).then_some((o, v)) }
    #[inline(never)] pub fn concat(&self, axis: i64, inputs: &[&str]) -> Option<&'a str> { self.next_op("Concat").filter(|n| n.attr_i("axis") == Some(axis) && n.inputs == inputs).map(|n| n.output) }
}

/// Fold `BatchNormalization` into Conv weights `[OC, IC_g, KH, KW]` and optional bias `[OC]` in `f64` precision.
#[inline(never)]
pub(crate) fn fold_bn(w: &[f32], b: Option<&[f32]>, oc: usize, gamma: &[f32], beta: &[f32], mean: &[f32], var: &[f32], eps: f32) -> Option<(Vec<f32>, Vec<f32>)> {
    if gamma.len() != oc || beta.len() != oc || mean.len() != oc || var.len() != oc || !w.len().is_multiple_of(oc) { return None; }
    let (inner, mut w_out, mut b_out) = (w.len() / oc, vec![0.0f32; w.len()], vec![0.0f32; oc]);
    for o in 0..oc {
        let scale = gamma[o] as f64 / (var[o] as f64 + eps as f64).sqrt();
        b_out[o] = ((b.map_or(0.0, |bs| bs[o] as f64) - mean[o] as f64) * scale + beta[o] as f64) as f32;
        for (dst, &src) in w_out[o * inner..(o + 1) * inner].iter_mut().zip(&w[o * inner..(o + 1) * inner]) { *dst = (src as f64 * scale) as f32; }
    }
    Some((w_out, b_out))
}

pub(crate) struct RawConv<'a> { pub out_name: &'a str, pub w: Vec<f32>, pub bias: Option<Vec<f32>>, pub oc: usize, pub ic: usize, pub kh: usize, pub kw: usize, pub sh: usize, pub sw: usize, pub is_dw: bool }

impl RawConv<'_> {
    pub fn is_pw(&self, ic: usize) -> bool { !self.is_dw && self.kh == 1 && self.kw == 1 && self.ic == ic }
    pub fn is_dense(&self, k: usize, s: usize, ic: usize) -> bool { !self.is_dw && self.kh == k && self.kw == k && self.sh == s && self.sw == s && self.ic == ic }
    pub fn is_dw_k(&self, kh: usize, kw: usize, ic: usize) -> bool { self.is_dw && self.kh == kh && self.kw == kw && self.ic == ic }
    pub fn into_dw(self) -> DwWeights { DwWeights::from_oihw(&self.w, self.bias.as_deref(), self.ic, self.kh, self.kw) }
    pub fn pack_w(&self, panel: PanelWidth) -> PackedB { PackedB::from_conv_oihw(&self.w, self.oc, self.ic, self.kh, self.kw, panel) }
    pub fn bias_or_zero(&self) -> AlignedBuf { AlignedBuf::from_opt_slice(self.bias.as_deref(), self.oc) }
}

/// Match `Conv` plus optional trailing bias `Add([1, OC, 1, 1])` and/or `BatchNormalization` (or `Squeeze(2)->BN`).
#[inline(never)]
pub(crate) fn match_conv<'a>(c: &Cursor<'a>, expected_in: &str, allow_squeeze_bn: bool) -> Option<RawConv<'a>> {
    let n = c.next_op("Conv")?;
    if n.inputs.len() < 2 || n.inputs[0] != expected_in || n.attr_ints("dilations").is_some_and(|d| d != [1, 1]) { return None; }
    let (&[oc, ic_g, kh, kw], w_slice) = c.init_f32(n.inputs[1])? else { return None };
    // Keep channel products and packed tiles representable on 32-bit targets (widest v6 is 768).
    if oc > 2 * GAP_CHANNELS || ic_g > 2 * GAP_CHANNELS || kh > 7 || kw > 7 || n.attr_ints("kernel_shape").is_some_and(|k| k != [kh as i64, kw as i64]) { return None; }
    let is_dw = match usize::try_from(n.attr_i("group").unwrap_or(1)).ok()? { 1 => false, g if g == oc && ic_g == 1 => true, _ => return None };
    let ic = if is_dw { oc } else { ic_g };
    let (sh, sw) = match n.attr_ints("strides").unwrap_or(&[1, 1]) { [1, 1] => (1, 1), [2, 1] if (kh, kw) == (3, 3) => (2, 1), [2, 2] if (kh, kw) == (3, 3) => (2, 2), _ => return None };
    let (pads, auto_pad) = (n.attr_ints("pads").unwrap_or(&[0; 4]), n.attr_s("auto_pad").unwrap_or("NOTSET"));
    if !if (kh, kw) == (2, 2) { auto_pad == "SAME_UPPER" && pads == [0; 4] } else { let (y, x) = ((kh / 2) as i64, (kw / 2) as i64); auto_pad == "NOTSET" && pads == [y, x, y, x] } { return None; }

    let (mut w, mut out_name) = (w_slice.to_vec(), n.output);
    let mut bias = if n.inputs.len() >= 3 && !n.inputs[2].is_empty() {
        let (bd, bs) = c.init_f32(n.inputs[2])?;
        if bs.len() != oc || bd.iter().product::<usize>() != oc { return None; }
        Some(bs.to_vec())
    } else { None };
    if bias.is_none() && let Some((next_out, bs)) = c.try_match(|c| {
        let (out, other) = c.binary_other("Add", out_name, false)?;
        let (bd, bs) = c.init_f32(other)?;
        (bs.len() == oc && (bd == [1, oc, 1, 1] || bd == [oc])).then_some((out, bs))
    }) { (bias, out_name) = (Some(bs.to_vec()), next_out); }

    let saved = c.pos.get();
    let bn_in = if allow_squeeze_bn { c.try_match(|c| c.unary_attr_ints("Squeeze", out_name, "axes", &[2])).unwrap_or(out_name) } else { out_name };
    if let Some(bn) = c.try_match(|c| c.next_op("BatchNormalization").filter(|n| n.inputs.len() == 5 && n.inputs[0] == bn_in)) {
        let (g, b, m, v) = (c.init_f32(bn.inputs[1])?.1, c.init_f32(bn.inputs[2])?.1, c.init_f32(bn.inputs[3])?.1, c.init_f32(bn.inputs[4])?.1);
        let (wf, bf) = fold_bn(&w, bias.as_deref(), oc, g, b, m, v, bn.attr_f("epsilon").unwrap_or(1e-5))?;
        (w, bias, out_name) = (wf, Some(bf), bn.output);
    } else { c.pos.set(saved); }
    Some(RawConv { out_name, w, bias, oc, ic, kh, kw, sh, sw, is_dw })
}

#[inline(never)] pub(crate) fn pack_dense_conv(rc: RawConv<'_>) -> Option<DenseConv> { (!rc.is_dw).then(|| DenseConv { w: rc.pack_w(PanelWidth::auto_kn(rc.ic * rc.kh * rc.kw, rc.oc)), bias: rc.bias.map(|b| AlignedBuf::from_slice(&b)) }) }
#[inline(never)] pub(crate) fn match_silu<'a>(c: &Cursor<'a>, inp: &str) -> Option<&'a str> { c.comm("Mul", inp, c.unary("Sigmoid", inp)?) }
#[inline(never)] pub(crate) fn match_hardswish<'a>(c: &Cursor<'a>, inp: &str) -> Option<(&'a str, f32, f32)> { let hs = c.unary_node("HardSigmoid", inp)?; Some((c.comm("Mul", inp, hs.output)?, hs.attr_f("alpha").unwrap_or(0.2), hs.attr_f("beta").unwrap_or(0.5))) }

#[inline(never)]
pub(crate) fn match_gelu<'a>(c: &Cursor<'a>, inp: &str) -> Option<&'a str> {
    let (div, d) = c.binary_scalar("Div", inp)?;
    let (add, a) = c.binary_scalar("Add", c.unary("Erf", div)?)?;
    let (mul2, other) = c.binary_other("Mul", c.comm("Mul", inp, add)?, true)?;
    ((d - std::f32::consts::SQRT_2).abs() <= 1e-4 && (a - 1.0).abs() <= 1e-5 && (c.init_scalar_f32(other)? - 0.5).abs() < 1e-5).then_some(mul2)
}

#[inline(never)]
pub(crate) fn match_se<'a>(c: &Cursor<'a>, x_name: &str, c_ch: usize, expect_add: bool) -> Option<(SeBlock, &'a str)> {
    let pool_out = match c.peek()?.op_type {
        "ReduceMean" if c.peek()?.attr_i("keepdims").unwrap_or(1) == 1 => c.unary_attr_ints("ReduceMean", x_name, "axes", &[2, 3])?,
        "GlobalAveragePool" => c.unary("GlobalAveragePool", x_name)?,
        _ => return None,
    };
    let fc1 = match_conv(c, pool_out, false)?;
    if !fc1.is_pw(c_ch) || fc1.oc > SE_MID { return None; }
    let fc2 = match_conv(c, c.unary("Relu", fc1.out_name)?, false)?;
    if !fc2.is_pw(fc1.oc) || fc2.oc != c_ch { return None; }
    let hs = c.unary_node("HardSigmoid", fc2.out_name)?;
    let (alpha, beta, mul) = (hs.attr_f("alpha").unwrap_or(0.2), hs.attr_f("beta").unwrap_or(0.5), c.comm("Mul", x_name, hs.output)?);
    let out = if expect_add { c.comm("Add", x_name, mul)? } else { mul };
    Some((SeBlock::new(&fc1.w, fc1.bias.as_deref(), &fc2.w, fc2.bias.as_deref(), c_ch, fc1.oc, alpha, beta), out))
}

#[inline(never)]
fn match_conv_relu<'a>(c: &Cursor<'a>, inp: &str, k: usize, s: usize, ic: usize, oc: Option<usize>, max_oc: usize) -> Option<(DenseConv, &'a str)> {
    let rc = match_conv(c, inp, false)?;
    if !rc.is_dense(k, s, ic) || rc.oc > max_oc || oc.is_some_and(|o| rc.oc != o) { return None; }
    let out = c.unary("Relu", rc.out_name)?;
    Some((pack_dense_conv(rc)?, out))
}

#[inline(never)]
pub(crate) fn match_stem_v6<'a>(c: &Cursor<'a>, x_name: &str) -> Option<(StemV6, &'a str)> {
    let (conv0, r0) = match_conv_relu(c, x_name, 3, 2, 3, None, 128)?;
    let c0 = conv0.w.n;
    let (conv1, r1) = match_conv_relu(c, r0, 2, 1, c0, None, 128)?;
    let (conv2, r2) = match_conv_relu(c, r1, 2, 1, conv1.w.n, Some(c0), 128)?;
    let mp = c.unary_node("MaxPool", r0)?;
    if mp.attr_ints("kernel_shape") != Some(&[2, 2]) || mp.attr_ints("strides") != Some(&[1, 1]) || mp.attr_s("auto_pad") != Some("SAME_UPPER")
        || mp.attr_ints("pads").unwrap_or(&[0; 4]) != [0; 4] || mp.attr_ints("dilations").unwrap_or(&[1, 1]) != [1, 1]
    { return None; }
    let (conv3, r3) = match_conv_relu(c, c.concat(1, &[mp.output, r2])?, 3, 2, 2 * c0, Some(c0), 128)?;
    let (conv4, r4) = match_conv_relu(c, r3, 1, 1, c0, None, usize::MAX)?;
    Some((StemV6 { conv0, conv1, conv2, conv3, conv4 }, r4))
}

#[inline(never)]
pub(crate) fn match_backbone_block<'a>(c: &Cursor<'a>, x_name: &str, expected_c_in: usize) -> Option<(BackboneBlock, &'a str, usize)> {
    let dw_raw = match_conv(c, x_name, false)?;
    if !dw_raw.is_dw_k(3, 3, expected_c_in) || expected_c_in > GAP_CHANNELS { return None; }
    let (sh, sw, dw_out, dw) = (dw_raw.sh, dw_raw.sw, dw_raw.out_name, dw_raw.into_dw());
    let (se, x_mid) = match c.try_match(|c| match_se(c, dw_out, expected_c_in, false)) { Some((s, o)) => (Some(s), o), None => (None, dw_out) };
    let pw1 = match_conv(c, x_mid, false)?;
    if !pw1.is_pw(expected_c_in) { return None; }
    let pw2 = match_conv(c, match_gelu(c, pw1.out_name)?, false)?;
    if !pw2.is_pw(pw1.oc) || pw2.oc > GAP_CHANNELS { return None; }
    let (c_out, pw2_out) = (pw2.oc, pw2.out_name);
    let (has_res, out_name) = match c.try_match(|c| c.comm("Add", x_mid, pw2_out)) { Some(out) => { if c_out != expected_c_in { return None; } (true, out) } None => (false, pw2_out) };
    // PW1 (+GELU) uses `PanelWidth::auto` so 16-divisible widths hit fused 6x16 Bias+GELU ASM; PW2 uses `auto_kn`.
    let (pw1_w, pw1_b, pw2_w, pw2_b) = (pw1.pack_w(PanelWidth::auto(pw1.oc)), pw1.bias_or_zero(), pw2.pack_w(PanelWidth::auto_kn(pw2.ic, pw2.oc)), pw2.bias_or_zero());
    Some((BackboneBlock { dw, sh, sw, se, pw1_w, pw1_b, pw2_w, pw2_b, has_res }, out_name, c_out))
}
