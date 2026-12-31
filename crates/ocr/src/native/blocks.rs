//! Shared PP-OCRv6 graph-matching primitives and execution blocks (StemV6, SE, ResBlock/DownBlock, BN folding).

use std::ops::Range;

use crate::image::ResizePlan;
use crate::native::conv::{
    conv_dense_row_ptrs_xrange, dw3x3_ffn_fused, dw_conv_nhwc, ffn_fused,
    maxpool2x2_same_upper_row_ext, DwWeights, FfnSpec,
};
use crate::native::gemm::{gemm_packed_tile, Activation, Epilogue, PackedB, PanelWidth};
use crate::native::math::hardsigmoid_scalar;
use crate::native::onnx::{Graph, Node};
use crate::native::pool::{AlignedBuf, EnginePool, ThreadScratch};
use crate::ImageRef;

// ---------- Shared Weight Blocks ----------

pub(crate) struct DenseConv {
    pub w: PackedB,
    pub bias: Option<AlignedBuf>,
}

const SE_MID: usize = 128;
pub(crate) const GAP_CHANNELS: usize = 512;

pub(crate) struct SeBlock {
    pub fc1_w: Vec<f32>, // [mid, c]
    pub fc1_b: Vec<f32>, // [mid]
    pub fc2_w: Vec<f32>, // [c, mid]
    pub fc2_b: Vec<f32>, // [c]
    pub alpha: f32,
    pub beta: f32,
}

impl SeBlock {
    /// Evaluate SE MLP on a single `[c]` GAP vector -> `out[c]`.
    /// When `add_one` is true (FPN SE-Add folding), computes `1.0 + HardSigmoid(...)`.
    pub fn eval(&self, gap: &[f32], out: &mut [f32], add_one: bool) {
        let (c, mid) = (self.fc2_b.len(), self.fc1_b.len());
        let mut mid_buf = [0.0f32; SE_MID];
        let mid_slice = &mut mid_buf[..mid];
        for (m, dst) in mid_slice.iter_mut().enumerate() {
            let acc = self.fc1_w[m * c..(m + 1) * c].iter().zip(gap).fold(self.fc1_b[m], |a, (&w, &g)| a + w * g);
            *dst = acc.max(0.0);
        }
        for (o, dst) in out.iter_mut().enumerate().take(c) {
            let acc = self.fc2_w[o * mid..(o + 1) * mid].iter().zip(mid_slice.iter()).fold(self.fc2_b[o], |a, (&w, &mv)| a + w * mv);
            let s = hardsigmoid_scalar(acc, self.alpha, self.beta);
            *dst = if add_one { 1.0 + s } else { s };
        }
    }
}

/// Evaluate `out[n] = sum_k x[k] * B[k, n]` directly from a `PackedB` (for exact FPN `W @ GAP(X)` hoisting).
pub(crate) fn matvec_packed(x: &[f32], b: &PackedB, out: &mut [f32]) {
    let nr = b.panel.nr();
    out.fill(0.0);
    for pb in 0..b.n.div_ceil(nr) {
        let n0 = pb * nr;
        let n_len = (b.n - n0).min(nr);
        let base = b.panel_ptr(pb, 0);
        for (kk, &xv) in x.iter().enumerate().take(b.k) {
            let bp = unsafe { base.add(kk * nr) };
            for l in 0..n_len {
                out[n0 + l] += xv * unsafe { *bp.add(l) };
            }
        }
    }
}

/// Input source for `StemV6::run_tile`: either on-the-fly resized BGR LUT rows from `ImageRef`
/// (`det`, zero full-image `rgb` buffer) or an already-normalized `f32` NHWC buffer (`rec`, zero `in_ring`).
pub(crate) enum StemInput<'a> {
    Image { img: ImageRef<'a>, plan: &'a ResizePlan, lut: &'a [[f32; 256]; 3] },
    F32(*const f32),
}

/// PP-OCRv6 stem shared by `small_det`, `tiny_det`, and `small_rec`:
/// `Conv0(3x3 s2)` -> `MaxPool(2x2 SAME_UPPER) || (Conv1(2x2 SAME_UPPER) -> Conv2(2x2 SAME_UPPER))`
/// -> `Concat` -> `Conv3(3x3 s2)` -> `Conv4(1x1)`.
pub(crate) struct StemV6 {
    pub conv0: DenseConv,
    pub conv1: DenseConv,
    pub conv2: DenseConv,
    pub conv3: DenseConv,
    pub conv4: DenseConv,
}

impl StemV6 {
    /// Execute one `[y4_range, x4_range]` tile of `[H/4, W/4, c1]` using 4-row rolling L2 rings.
    /// Full-width strips (`det` and narrow `rec` lines) batch 3 `conv3` rows into `conv4` so
    /// `3 * w4` stays divisible by 6; X-tiled lines (`rec`) write row-by-row with zero Y-halo.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn run_tile(
        &self,
        input: StemInput<'_>,
        h: usize,
        w: usize,
        y4_range: Range<usize>,
        x4_range: Range<usize>,
        out: *mut f32,
        scratch: &mut ThreadScratch,
    ) {
        let (y4_0, y4_1) = (y4_range.start, y4_range.end);
        let (x4_0, x4_1) = (x4_range.start, x4_range.end);
        if y4_0 >= y4_1 || x4_0 >= x4_1 {
            return;
        }
        let (h2, w2, w4) = (h / 2, w / 2, w / 4);
        let (c0, c_mid, c1) = (self.conv0.w.n, self.conv1.w.n, self.conv4.w.n);
        let tw4 = x4_1 - x4_0;
        let full_w = x4_0 == 0 && x4_1 == w4;
        let batch_max = if full_w { 3 } else { 1 };

        // X-bounds at /2 resolution (including 2x2 SAME_UPPER right halo for MaxPool/Conv1/Conv2).
        let x2_0 = (2 * x4_0).saturating_sub(1);
        let cat_x1 = (2 * (x4_1 - 1) + 2).min(w2);
        let c1_x1 = (cat_x1 + 1).min(w2);
        let c0_x1 = (c1_x1 + 1).min(w2);
        let (c0_w, c1_w, cat_w) = (c0_x1 - x2_0, c1_x1 - x2_0, cat_x1 - x2_0);
        let mp_has_right = cat_x1 < w2;

        // 4-row rolling rings (`y & 3`) keep active working set L2-resident (~192 KB for rec tiles).
        let c1_ring_len = 4 * c1_w * c_mid;
        scratch.buf_a.ensure_len(c1_ring_len + batch_max * tw4 * c0);
        scratch.buf_b.ensure_len(4 * c0_w * c0);
        scratch.buf_c.ensure_len(4 * cat_w * 2 * c0);

        let (in_x0, in_x1, in_w_buf) = match input {
            StemInput::Image { .. } => {
                let x0 = (2 * x2_0).saturating_sub(1);
                let x1 = (2 * (c0_x1 - 1) + 2).min(w);
                scratch.buf_d.ensure_len(4 * (x1 - x0) * 3);
                (x0, x1, x1 - x0)
            }
            StemInput::F32(_) => (0, w, w),
        };

        let c1_ring = scratch.buf_a.as_mut_ptr();
        let c3_buf = unsafe { c1_ring.add(c1_ring_len) };
        let c0_ring = scratch.buf_b.as_mut_ptr();
        let cat_ring = scratch.buf_c.as_mut_ptr();
        let in_ring = scratch.buf_d.as_mut_ptr();
        let row_sum = &mut scratch.row_sum;

        fn relu_epi(dc: &DenseConv) -> Epilogue<'_> {
            Epilogue::bias_act(dc.bias.as_ref().map(|b| b.as_slice()), Activation::Relu)
        }
        let (epi0, epi1, epi2, epi3, epi4) = (
            relu_epi(&self.conv0), relu_epi(&self.conv1), relu_epi(&self.conv2), relu_epi(&self.conv3), relu_epi(&self.conv4),
        );

        let y2_min = (2 * y4_0).saturating_sub(1);
        let mut in_next = (2 * y2_min).saturating_sub(1);
        let (mut c0_next, mut c1_next, mut cat_next) = (y2_min, y2_min, y2_min);

        let mut produce_c0 = |y2: usize| {
            let in_row = |y: usize| -> *const f32 {
                match input {
                    StemInput::Image { .. } => unsafe { in_ring.add((y & 3) * in_w_buf * 3) },
                    StemInput::F32(ptr) => unsafe { ptr.add(y * w * 3) },
                }
            };
            if let StemInput::Image { img, plan, lut } = input {
                let in_hi = (2 * y2 + 1).min(h - 1);
                while in_next <= in_hi {
                    let dst = unsafe { std::slice::from_raw_parts_mut(in_ring.add((in_next & 3) * in_w_buf * 3), in_w_buf * 3) };
                    img.resize_bgr_nhwc_row_range(plan, in_next, in_x0, in_x1, lut, dst, row_sum);
                    in_next += 1;
                }
            }
            let r0 = (y2 > 0).then(|| in_row(2 * y2 - 1));
            let r1 = Some(in_row(2 * y2));
            let r2 = (2 * y2 + 1 < h).then(|| in_row(2 * y2 + 1));
            unsafe {
                conv_dense_row_ptrs_xrange(
                    &[r0, r1, r2], w, in_x0, 3, &self.conv0.w, 3, 2, 1, x2_0..c0_x1,
                    c0_ring.add((y2 & 3) * c0_w * c0), c0, epi0,
                );
            }
        };

        let mut produce_c1 = |y2: usize| {
            let c0_hi = (y2 + 1).min(h2 - 1);
            while c0_next <= c0_hi {
                produce_c0(c0_next);
                c0_next += 1;
            }
            let r0 = Some(unsafe { c0_ring.add((y2 & 3) * c0_w * c0) as *const f32 });
            let r1 = (y2 + 1 < h2).then(|| unsafe { c0_ring.add(((y2 + 1) & 3) * c0_w * c0) as *const f32 });
            unsafe {
                conv_dense_row_ptrs_xrange(
                    &[r0, r1], w2, x2_0, c0, &self.conv1.w, 2, 1, 0, x2_0..c1_x1,
                    c1_ring.add((y2 & 3) * c1_w * c_mid), c_mid, epi1,
                );
            }
        };

        let mut produce_cat = |y2: usize| {
            let c1_hi = (y2 + 1).min(h2 - 1);
            while c1_next <= c1_hi {
                produce_c1(c1_next);
                c1_next += 1;
            }
            let dst_cat = unsafe { cat_ring.add((y2 & 3) * cat_w * 2 * c0) };
            let m0 = unsafe { c0_ring.add((y2 & 3) * c0_w * c0) as *const f32 };
            let m1 = (y2 + 1 < h2).then(|| unsafe { c0_ring.add(((y2 + 1) & 3) * c0_w * c0) as *const f32 });
            let k0 = Some(unsafe { c1_ring.add((y2 & 3) * c1_w * c_mid) as *const f32 });
            let k1 = (y2 + 1 < h2).then(|| unsafe { c1_ring.add(((y2 + 1) & 3) * c1_w * c_mid) as *const f32 });
            unsafe {
                maxpool2x2_same_upper_row_ext(m0, m1, cat_w, c0, dst_cat, 2 * c0, mp_has_right);
                conv_dense_row_ptrs_xrange(
                    &[k0, k1], w2, x2_0, c_mid, &self.conv2.w, 2, 1, 0, x2_0..cat_x1,
                    dst_cat.add(c0), 2 * c0, epi2,
                );
            }
        };

        let (mut batch_start, mut batch_cnt) = (y4_0, 0usize);
        for oy4 in y4_0..y4_1 {
            let cat_hi = (2 * oy4 + 1).min(h2 - 1);
            while cat_next <= cat_hi {
                produce_cat(cat_next);
                cat_next += 1;
            }
            let r0 = (oy4 > 0).then(|| unsafe { cat_ring.add(((2 * oy4 - 1) & 3) * cat_w * 2 * c0) as *const f32 });
            let r1 = Some(unsafe { cat_ring.add(((2 * oy4) & 3) * cat_w * 2 * c0) as *const f32 });
            let r2 = (2 * oy4 + 1 < h2).then(|| unsafe { cat_ring.add(((2 * oy4 + 1) & 3) * cat_w * 2 * c0) as *const f32 });
            unsafe {
                conv_dense_row_ptrs_xrange(
                    &[r0, r1, r2], w2, x2_0, 2 * c0, &self.conv3.w, 3, 2, 1, x4_0..x4_1,
                    c3_buf.add(batch_cnt * tw4 * c0), c0, epi3,
                );
            }
            batch_cnt += 1;
            if batch_cnt == batch_max || oy4 + 1 == y4_1 {
                unsafe {
                    let dst = out.add((batch_start * w4 + x4_0) * c1);
                    gemm_packed_tile(c3_buf, c0, &self.conv4.w, dst, c1, batch_cnt * tw4, epi4);
                }
                batch_start = oy4 + 1;
                batch_cnt = 0;
            }
        }
    }
}

/// Backbone block: `DW(3x3, sh, sw) -> optional SE -> PW1(1x1) + GELU -> PW2(1x1) -> optional ResAdd`.
pub(crate) struct BackboneBlock {
    pub dw: DwWeights,
    pub sh: usize,
    pub sw: usize,
    pub se: Option<SeBlock>,
    pub pw1_w: PackedB,
    pub pw1_b: AlignedBuf,
    pub pw2_w: PackedB,
    pub pw2_b: AlignedBuf,
    pub has_res: bool,
}

impl BackboneBlock {
    #[inline]
    fn ffn_spec(&self) -> FfnSpec<'_> {
        FfnSpec {
            pw1: &self.pw1_w,
            b1: self.pw1_b.as_slice(),
            act1: Activation::Gelu,
            pw2: &self.pw2_w,
            b2: self.pw2_b.as_slice(),
            has_res: self.has_res,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn dw_and_se(
        &self,
        pool: Option<&EnginePool>,
        se: &SeBlock,
        inp: &[f32],
        (in_h, in_w, out_h, out_w): (usize, usize, usize, usize),
        mid: &mut AlignedBuf,
        scale_buf: &mut [f32; GAP_CHANNELS],
        scratch: &mut [ThreadScratch],
    ) {
        let c_in = self.dw.c;
        mid.ensure_len(out_h * out_w * c_in);
        let mut gap_buf = [0.0f32; GAP_CHANNELS];
        dw_conv_nhwc(
            pool, inp, in_h, in_w, &self.dw, self.sh, self.sw, 1, 1, out_h, out_w,
            mid.as_mut_slice(), Activation::None, Some(&mut gap_buf[..c_in]), scratch,
        );
        se.eval(&gap_buf[..c_in], &mut scale_buf[..c_in], false);
    }

    /// Execute into caller-chosen `out` (zero buffer swaps; preserves `DetArena` tap capacities).
    #[allow(clippy::too_many_arguments)]
    pub fn run_into(
        &self,
        pool: Option<&EnginePool>,
        inp: &[f32],
        in_h: usize,
        in_w: usize,
        mid: &mut AlignedBuf,
        out: &mut AlignedBuf,
        gap_out: Option<&mut [f32]>,
        scratch: &mut [ThreadScratch],
    ) -> (usize, usize) {
        let (out_h, out_w) = (in_h.div_ceil(self.sh), in_w.div_ceil(self.sw));
        let (c_in, c_out) = (self.dw.c, self.pw2_w.n);
        out.ensure_len(out_h * out_w * c_out);

        if let Some(se) = &self.se {
            let mut scale_buf = [0.0f32; GAP_CHANNELS];
            self.dw_and_se(pool, se, inp, (in_h, in_w, out_h, out_w), mid, &mut scale_buf, scratch);
            ffn_fused(
                pool, mid.as_slice(), out_h * out_w, c_in, Some(&scale_buf[..c_in]),
                self.ffn_spec(), out.as_mut_slice(), gap_out, scratch,
            );
        } else {
            // Non-SE block: fused single-pass `DW 3x3 -> PW1+GELU -> PW2+ResAdd` in L2 (never touches `mid`).
            dw3x3_ffn_fused(
                pool, inp, in_h, in_w, &self.dw, self.sh, self.sw,
                self.ffn_spec(), out.as_mut_slice(), gap_out, scratch,
            );
        }
        (out_h, out_w)
    }

    /// Two-buffer ping-pong execution (`cur` holds input on entry and output on exit), parallel or single.
    pub fn run_pingpong(
        &self,
        pool: Option<&EnginePool>,
        cur: &mut AlignedBuf,
        alt: &mut AlignedBuf,
        in_h: usize,
        in_w: usize,
        scratch: &mut [ThreadScratch],
    ) -> (usize, usize) {
        let (out_h, out_w) = (in_h.div_ceil(self.sh), in_w.div_ceil(self.sw));
        let (c_in, c_out) = (self.dw.c, self.pw2_w.n);

        if let Some(se) = &self.se {
            let mut scale_buf = [0.0f32; GAP_CHANNELS];
            self.dw_and_se(pool, se, cur.as_slice(), (in_h, in_w, out_h, out_w), alt, &mut scale_buf, scratch);
            cur.ensure_len(out_h * out_w * c_out);
            ffn_fused(
                pool, alt.as_slice(), out_h * out_w, c_in, Some(&scale_buf[..c_in]),
                self.ffn_spec(), cur.as_mut_slice(), None, scratch,
            );
        } else {
            alt.ensure_len(out_h * out_w * c_out);
            dw3x3_ffn_fused(
                pool, cur.as_slice(), in_h, in_w, &self.dw, self.sh, self.sw,
                self.ffn_spec(), alt.as_mut_slice(), None, scratch,
            );
            std::mem::swap(cur, alt);
        }
        (out_h, out_w)
    }
}

// ---------- Graph Matching Helpers ----------

pub(crate) struct Cursor<'a> {
    pub graph: &'a Graph,
    pub pos: usize,
}

impl<'a> Cursor<'a> {
    pub fn new(graph: &'a Graph) -> Self {
        Cursor { graph, pos: 0 }
    }

    pub fn peek(&self) -> Option<&'a Node> {
        self.graph.nodes.get(self.pos)
    }

    pub fn next_op(&mut self, op: &str) -> Option<&'a Node> {
        let n = self.graph.nodes.get(self.pos)?;
        if n.op_type != op {
            return None;
        }
        self.pos += 1;
        Some(n)
    }

    pub fn is_eof(&self) -> bool {
        self.pos == self.graph.nodes.len()
    }

    pub fn init_f32(&self, name: &str) -> Option<(&'a [usize], &'a [f32])> {
        let t = self.graph.initializers.get(name)?;
        Some((t.dims.as_slice(), t.as_f32()?))
    }

    pub fn init_scalar_f32(&self, name: &str) -> Option<f32> {
        self.graph.initializers.get(name)?.scalar_f32()
    }

    pub fn init_i64(&self, name: &str) -> Option<&'a [i64]> {
        self.graph.initializers.get(name)?.as_i64()
    }

    pub fn unary(&mut self, op: &str, in0: &str) -> Option<String> {
        let n = self.next_op(op)?;
        (n.inputs.len() == 1 && n.inputs[0] == in0 && n.outputs.len() == 1).then(|| n.outputs[0].clone())
    }

    pub fn unary_attr_i(&mut self, op: &str, in0: &str, attr: &str, val: i64) -> Option<String> {
        let n = self.next_op(op)?;
        (n.inputs.len() == 1 && n.inputs[0] == in0 && n.outputs.len() == 1 && n.attr_i(attr) == Some(val))
            .then(|| n.outputs[0].clone())
    }

    pub fn unary_attr_ints(&mut self, op: &str, in0: &str, attr: &str, vals: &[i64]) -> Option<String> {
        let n = self.next_op(op)?;
        (n.inputs.len() == 1 && n.inputs[0] == in0 && n.outputs.len() == 1 && n.attr_ints(attr) == Some(vals))
            .then(|| n.outputs[0].clone())
    }

    pub fn binary(&mut self, op: &str, a: &str, b: &str) -> Option<String> {
        let n = self.next_op(op)?;
        (n.inputs.len() == 2 && n.inputs[0] == a && n.inputs[1] == b && n.outputs.len() == 1)
            .then(|| n.outputs[0].clone())
    }

    pub fn comm(&mut self, op: &str, a: &str, b: &str) -> Option<String> {
        let n = self.next_op(op)?;
        let ok = n.inputs.len() == 2
            && n.outputs.len() == 1
            && ((n.inputs[0] == a && n.inputs[1] == b) || (n.inputs[0] == b && n.inputs[1] == a));
        ok.then(|| n.outputs[0].clone())
    }

    pub fn binary_scalar(&mut self, op: &str, in0: &str) -> Option<(String, f32)> {
        let n = self.next_op(op)?;
        if n.inputs.len() != 2 || n.inputs[0] != in0 || n.outputs.len() != 1 {
            return None;
        }
        Some((n.outputs[0].clone(), self.init_scalar_f32(&n.inputs[1])?))
    }

    pub fn comm_scalar(&mut self, op: &str, in0: &str) -> Option<(String, f32)> {
        let n = self.next_op(op)?;
        if n.inputs.len() != 2 || n.outputs.len() != 1 {
            return None;
        }
        let val = if n.inputs[0] == in0 {
            self.init_scalar_f32(&n.inputs[1])?
        } else if n.inputs[1] == in0 {
            self.init_scalar_f32(&n.inputs[0])?
        } else {
            return None;
        };
        Some((n.outputs[0].clone(), val))
    }

    pub fn binary_init_f32(&mut self, op: &str, in0: &str, len: usize) -> Option<(String, &'a [f32])> {
        let n = self.next_op(op)?;
        if n.inputs.len() != 2 || n.inputs[0] != in0 || n.outputs.len() != 1 {
            return None;
        }
        let (_, vals) = self.init_f32(&n.inputs[1])?;
        (vals.len() == len).then(|| (n.outputs[0].clone(), vals))
    }

    pub fn binary_init_i64(&mut self, op: &str, in0: &str, vals: &[i64]) -> Option<String> {
        let n = self.next_op(op)?;
        (n.inputs.len() == 2 && n.inputs[0] == in0 && n.outputs.len() == 1 && self.init_i64(&n.inputs[1])? == vals)
            .then(|| n.outputs[0].clone())
    }
}

/// Fold `BatchNormalization` into Conv weights `[OC, IC_g, KH, KW]` and optional bias `[OC]` in `f64` precision.
#[allow(clippy::too_many_arguments)]
pub(crate) fn fold_bn(
    w: &[f32],
    b: Option<&[f32]>,
    oc: usize,
    gamma: &[f32],
    beta: &[f32],
    mean: &[f32],
    var: &[f32],
    eps: f32,
) -> Option<(Vec<f32>, Vec<f32>)> {
    if gamma.len() != oc || beta.len() != oc || mean.len() != oc || var.len() != oc || !w.len().is_multiple_of(oc) {
        return None;
    }
    let inner = w.len() / oc;
    let mut w_out = vec![0.0f32; w.len()];
    let mut b_out = vec![0.0f32; oc];
    for o in 0..oc {
        let scale = gamma[o] as f64 / (var[o] as f64 + eps as f64).sqrt();
        let b0 = b.map_or(0.0, |bs| bs[o] as f64);
        b_out[o] = ((b0 - mean[o] as f64) * scale + beta[o] as f64) as f32;
        let off = o * inner;
        for i in 0..inner {
            w_out[off + i] = (w[off + i] as f64 * scale) as f32;
        }
    }
    Some((w_out, b_out))
}

pub(crate) struct RawConv {
    pub out_name: String,
    pub w: Vec<f32>,
    pub bias: Option<Vec<f32>>,
    pub oc: usize,
    pub ic: usize,
    pub kh: usize,
    pub kw: usize,
    pub sh: usize,
    pub sw: usize,
    pub pad_top: usize,
    pub pad_left: usize,
    pub is_dw: bool,
}

/// Match a `Conv` node (plus optional trailing `Add([1, OC, 1, 1])` or `BatchNormalization` or `Squeeze->BN`).
pub(crate) fn match_conv(c: &mut Cursor<'_>, expected_in: &str, allow_squeeze_bn: bool) -> Option<RawConv> {
    let n = c.next_op("Conv")?;
    if n.inputs.len() < 2 || n.inputs[0] != expected_in || n.outputs.len() != 1 {
        return None;
    }
    if n.attr_ints("dilations").is_some_and(|d| d != [1, 1]) {
        return None;
    }
    let (w_dims, w_slice) = c.init_f32(&n.inputs[1])?;
    if w_dims.len() != 4 {
        return None;
    }
    let (oc, ic_g, kh, kw) = (w_dims[0], w_dims[1], w_dims[2], w_dims[3]);
    // Keep channel products and packed tiles representable on 32-bit targets (widest v6 is 768).
    if oc > 2 * GAP_CHANNELS || ic_g > 2 * GAP_CHANNELS || kh > 7 || kw > 7 {
        return None;
    }
    if n.attr_ints("kernel_shape").is_some_and(|k| k != [kh as i64, kw as i64]) {
        return None;
    }
    let group = usize::try_from(n.attr_i("group").unwrap_or(1)).ok()?;
    let is_dw = match group {
        1 => false,
        g if g == oc && ic_g == 1 => true,
        _ => return None,
    };
    let ic = if is_dw { oc } else { ic_g };
    // Only 3x3 layers downsample. All other kernels preserve the spatial extent.
    let (sh, sw) = match n.attr_ints("strides").unwrap_or(&[1, 1]) {
        [1, 1] => (1, 1),
        [2, 1] if (kh, kw) == (3, 3) => (2, 1),
        [2, 2] if (kh, kw) == (3, 3) => (2, 2),
        _ => return None,
    };
    let pads = n.attr_ints("pads").unwrap_or(&[0; 4]);
    let auto_pad = n.attr_s("auto_pad").unwrap_or("NOTSET");
    let (pad_top, pad_left) = if (kh, kw) == (2, 2) {
        if auto_pad != "SAME_UPPER" || pads != [0; 4] {
            return None;
        }
        (0, 0)
    } else {
        let (y, x) = ((kh / 2) as i64, (kw / 2) as i64);
        if auto_pad != "NOTSET" || pads != [y, x, y, x] {
            return None;
        }
        (kh / 2, kw / 2)
    };

    let mut w = w_slice.to_vec();
    let mut bias = if n.inputs.len() >= 3 && !n.inputs[2].is_empty() {
        let (bd, bs) = c.init_f32(&n.inputs[2])?;
        if bs.len() != oc || bd.iter().product::<usize>() != oc {
            return None;
        }
        Some(bs.to_vec())
    } else {
        None
    };
    let mut out_name = n.outputs[0].clone();

    // Optional explicit bias Add(out, [1, OC, 1, 1]) (used in PP-OCRv6_small_rec / tiny_rec).
    if bias.is_none()
        && let Some(next) = c.peek()
        && next.op_type == "Add"
        && next.inputs.len() == 2
        && next.inputs[0] == out_name
        && let Some((bd, bs)) = c.init_f32(&next.inputs[1])
        && bs.len() == oc
        && (bd == [1, oc, 1, 1] || bd == [oc])
    {
        bias = Some(bs.to_vec());
        out_name = next.outputs[0].clone();
        c.pos += 1;
    }

    // Optional BatchNormalization directly after Conv (or after Squeeze(axis=2) for 1D neck convs).
    let saved_pos = c.pos;
    let saved_out = out_name.clone();
    if allow_squeeze_bn
        && let Some(sq) = c.peek()
        && sq.op_type == "Squeeze"
        && sq.inputs.len() == 1
        && sq.inputs[0] == out_name
        && sq.attr_ints("axes") == Some(&[2])
    {
        out_name = sq.outputs[0].clone();
        c.pos += 1;
    }
    if let Some(bn) = c.peek()
        && bn.op_type == "BatchNormalization"
        && bn.inputs.len() == 5
        && bn.inputs[0] == out_name
    {
        let eps = bn.attr_f("epsilon").unwrap_or(1e-5);
        let (_, gamma) = c.init_f32(&bn.inputs[1])?;
        let (_, beta) = c.init_f32(&bn.inputs[2])?;
        let (_, mean) = c.init_f32(&bn.inputs[3])?;
        let (_, var) = c.init_f32(&bn.inputs[4])?;
        let (wf, bf) = fold_bn(&w, bias.as_deref(), oc, gamma, beta, mean, var, eps)?;
        w = wf;
        bias = Some(bf);
        out_name = bn.outputs[0].clone();
        c.pos += 1;
    } else if c.pos != saved_pos {
        c.pos = saved_pos;
        out_name = saved_out;
    }

    Some(RawConv { out_name, w, bias, oc, ic, kh, kw, sh, sw, pad_top, pad_left, is_dw })
}

pub(crate) fn pack_dense_conv(rc: RawConv) -> Option<DenseConv> {
    if rc.is_dw {
        return None;
    }
    let panel = PanelWidth::auto_kn(rc.ic * rc.kh * rc.kw, rc.oc);
    let w = PackedB::from_conv_oihw(&rc.w, rc.oc, rc.ic, rc.kh, rc.kw, panel);
    let bias = rc.bias.map(|b| AlignedBuf::from_slice(&b));
    Some(DenseConv { w, bias })
}

pub(crate) fn match_silu(c: &mut Cursor<'_>, expected_in: &str) -> Option<String> {
    let sig = c.unary("Sigmoid", expected_in)?;
    c.comm("Mul", expected_in, &sig)
}

pub(crate) fn match_hardswish(c: &mut Cursor<'_>, expected_in: &str) -> Option<(String, f32, f32)> {
    let hs = c.next_op("HardSigmoid")?;
    if hs.inputs.len() != 1 || hs.inputs[0] != expected_in || hs.outputs.len() != 1 {
        return None;
    }
    let (alpha, beta) = (hs.attr_f("alpha").unwrap_or(0.2), hs.attr_f("beta").unwrap_or(0.5));
    Some((c.comm("Mul", expected_in, &hs.outputs[0])?, alpha, beta))
}

pub(crate) fn match_gelu(c: &mut Cursor<'_>, expected_in: &str) -> Option<String> {
    let (div, d_val) = c.binary_scalar("Div", expected_in)?;
    if (d_val - std::f32::consts::SQRT_2).abs() > 1e-4 {
        return None;
    }
    let erf = c.unary("Erf", &div)?;
    let (add, a_val) = c.binary_scalar("Add", &erf)?;
    if (a_val - 1.0).abs() > 1e-5 {
        return None;
    }
    let mul1 = c.comm("Mul", expected_in, &add)?;
    let (mul2, m_val) = c.comm_scalar("Mul", &mul1)?;
    ((m_val - 0.5).abs() < 1e-5).then_some(mul2)
}

/// Match SE block: `(ReduceMean([2,3]) | GlobalAveragePool) -> Conv1x1 -> Relu -> Conv1x1 -> HardSigmoid -> Mul(x, hs) -> optional Add(x, mul)`.
pub(crate) fn match_se(c: &mut Cursor<'_>, x_name: &str, c_ch: usize, expect_add: bool) -> Option<(SeBlock, String)> {
    let pool = c.peek()?;
    let pool_out = match pool.op_type.as_str() {
        "ReduceMean" if pool.attr_i("keepdims").unwrap_or(1) == 1 => c.unary_attr_ints("ReduceMean", x_name, "axes", &[2, 3])?,
        "GlobalAveragePool" => c.unary("GlobalAveragePool", x_name)?,
        _ => return None,
    };
    let fc1 = match_conv(c, &pool_out, false)?;
    if fc1.is_dw || fc1.kh != 1 || fc1.kw != 1 || fc1.ic != c_ch || fc1.oc > SE_MID {
        return None;
    }
    let mid = fc1.oc;
    let r1 = c.unary("Relu", &fc1.out_name)?;
    let fc2 = match_conv(c, &r1, false)?;
    if fc2.is_dw || fc2.kh != 1 || fc2.kw != 1 || fc2.ic != mid || fc2.oc != c_ch {
        return None;
    }
    let hs = c.next_op("HardSigmoid")?;
    if hs.inputs.len() != 1 || hs.inputs[0] != fc2.out_name || hs.outputs.len() != 1 {
        return None;
    }
    let (alpha, beta) = (hs.attr_f("alpha").unwrap_or(0.2), hs.attr_f("beta").unwrap_or(0.5));
    let mul = c.comm("Mul", x_name, &hs.outputs[0])?;
    let out_name = if expect_add { c.comm("Add", x_name, &mul)? } else { mul };
    Some((
        SeBlock {
            fc1_w: fc1.w,
            fc1_b: fc1.bias.unwrap_or_else(|| vec![0.0; mid]),
            fc2_w: fc2.w,
            fc2_b: fc2.bias.unwrap_or_else(|| vec![0.0; c_ch]),
            alpha,
            beta,
        },
        out_name,
    ))
}

/// Match `StemV6` starting from input `x_name`.
pub(crate) fn match_stem_v6(c: &mut Cursor<'_>, x_name: &str) -> Option<(StemV6, String)> {
    let rc0 = match_conv(c, x_name, false)?;
    if rc0.kh != 3 || rc0.kw != 3 || rc0.sh != 2 || rc0.sw != 2 || rc0.ic != 3 || rc0.oc > 128 {
        return None;
    }
    let c0 = rc0.oc;
    let r0 = c.unary("Relu", &rc0.out_name)?;

    let rc1 = match_conv(c, &r0, false)?;
    if rc1.kh != 2 || rc1.kw != 2 || rc1.ic != c0 || rc1.oc > 128 {
        return None;
    }
    let r1 = c.unary("Relu", &rc1.out_name)?;

    let rc2 = match_conv(c, &r1, false)?;
    if rc2.kh != 2 || rc2.kw != 2 || rc2.ic != rc1.oc || rc2.oc != c0 {
        return None;
    }
    let r2 = c.unary("Relu", &rc2.out_name)?;

    let mp = c.next_op("MaxPool")?;
    if mp.inputs.len() != 1
        || mp.inputs[0] != r0
        || mp.attr_ints("kernel_shape") != Some(&[2, 2])
        || mp.attr_ints("strides") != Some(&[1, 1])
        || mp.attr_s("auto_pad") != Some("SAME_UPPER")
        || mp.attr_ints("pads").unwrap_or(&[0; 4]) != [0; 4]
        || mp.attr_ints("dilations").unwrap_or(&[1, 1]) != [1, 1]
    {
        return None;
    }
    let cat = c.next_op("Concat")?;
    if cat.attr_i("axis") != Some(1) || cat.inputs != [mp.outputs[0].as_str(), r2.as_str()] {
        return None;
    }

    let rc3 = match_conv(c, &cat.outputs[0], false)?;
    if rc3.kh != 3 || rc3.kw != 3 || rc3.sh != 2 || rc3.sw != 2 || rc3.ic != 2 * c0 || rc3.oc != c0 {
        return None;
    }
    let r3 = c.unary("Relu", &rc3.out_name)?;

    let rc4 = match_conv(c, &r3, false)?;
    if rc4.kh != 1 || rc4.kw != 1 || rc4.ic != c0 {
        return None;
    }
    let r4 = c.unary("Relu", &rc4.out_name)?;

    Some((
        StemV6 {
            conv0: pack_dense_conv(rc0)?,
            conv1: pack_dense_conv(rc1)?,
            conv2: pack_dense_conv(rc2)?,
            conv3: pack_dense_conv(rc3)?,
            conv4: pack_dense_conv(rc4)?,
        },
        r4,
    ))
}

/// Match one `BackboneBlock` (`ResBlock` with or without SE, or `DownBlock`).
pub(crate) fn match_backbone_block(c: &mut Cursor<'_>, x_name: &str, expected_c_in: usize) -> Option<(BackboneBlock, String, usize)> {
    let dw_raw = match_conv(c, x_name, false)?;
    if !dw_raw.is_dw || dw_raw.kh != 3 || dw_raw.kw != 3 || dw_raw.ic != expected_c_in || expected_c_in > GAP_CHANNELS {
        return None;
    }
    let (sh, sw, dw_out) = (dw_raw.sh, dw_raw.sw, dw_raw.out_name);
    let dw = DwWeights::from_oihw(&dw_raw.w, dw_raw.bias.as_deref(), expected_c_in, 3, 3);

    let (se, x_mid) = if c.peek().is_some_and(|n| matches!(n.op_type.as_str(), "ReduceMean" | "GlobalAveragePool")) {
        let (se_b, se_out) = match_se(c, &dw_out, expected_c_in, false)?;
        (Some(se_b), se_out)
    } else {
        (None, dw_out)
    };

    let pw1 = match_conv(c, &x_mid, false)?;
    if pw1.is_dw || pw1.kh != 1 || pw1.kw != 1 || pw1.ic != expected_c_in {
        return None;
    }
    let gelu_out = match_gelu(c, &pw1.out_name)?;
    let pw2 = match_conv(c, &gelu_out, false)?;
    if pw2.is_dw || pw2.kh != 1 || pw2.kw != 1 || pw2.ic != pw1.oc || pw2.oc > GAP_CHANNELS {
        return None;
    }
    let (c_out, pw2_out) = (pw2.oc, pw2.out_name);

    let (has_res, out_name) = if c.peek().is_some_and(|n| {
        n.op_type == "Add"
            && n.inputs.len() == 2
            && ((n.inputs[0] == x_mid && n.inputs[1] == pw2_out) || (n.inputs[1] == x_mid && n.inputs[0] == pw2_out))
    }) {
        if c_out != expected_c_in {
            return None;
        }
        (true, c.comm("Add", &x_mid, &pw2_out)?)
    } else {
        (false, pw2_out)
    };

    // PW1 (with GELU) uses `PanelWidth::auto(oc)` (N16 for all 16-divisible widths) so every PW1
    // executes fused `ukernel_6x16_bias_gelu_store_asm`; PW2 uses hybrid `auto_kn`.
    let bias = |values: Option<&[f32]>, n| values.map_or_else(|| AlignedBuf::zeroed(n), AlignedBuf::from_slice);
    let pw1_w = PackedB::from_conv_oihw(&pw1.w, pw1.oc, pw1.ic, 1, 1, PanelWidth::auto(pw1.oc));
    let pw1_b = bias(pw1.bias.as_deref(), pw1.oc);
    let pw2_w = PackedB::from_conv_oihw(&pw2.w, pw2.oc, pw2.ic, 1, 1, PanelWidth::auto_kn(pw2.ic, pw2.oc));
    let pw2_b = bias(pw2.bias.as_deref(), pw2.oc);

    Some((BackboneBlock { dw, sh, sw, se, pw1_w, pw1_b, pw2_w, pw2_b, has_res }, out_name, c_out))
}
