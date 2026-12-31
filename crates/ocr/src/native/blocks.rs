//! Shared PP-OCRv6 graph-matching primitives and execution blocks (StemV6, SE, ResBlock/DownBlock, BN folding).

use crate::image::ResizePlan;
use crate::native::conv::{
    conv_dense_row_ptrs, conv_dense_row_xrange, dw3x3_ffn_fused_par, dw3x3_ffn_fused_single,
    dw_conv_nhwc, dw_conv_nhwc_single, ffn_fused_par, ffn_fused_single, maxpool2x2_same_upper_row,
    maxpool2x2_same_upper_row_ext, DwWeights,
};
#[cfg(test)]
use crate::native::conv::conv_dense_row;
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
        let c = self.fc2_b.len();
        let mid = self.fc1_b.len();
        let mut mid_buf = [0.0f32; SE_MID];
        let mid_slice = &mut mid_buf[..mid];
        for (m, dst) in mid_slice.iter_mut().enumerate() {
            let row = &self.fc1_w[m * c..(m + 1) * c];
            let mut acc = self.fc1_b[m];
            for (w, &g) in row.iter().zip(gap.iter()) {
                acc += w * g;
            }
            *dst = acc.max(0.0);
        }
        for (o, dst) in out.iter_mut().enumerate().take(c) {
            let row = &self.fc2_w[o * mid..(o + 1) * mid];
            let mut acc = self.fc2_b[o];
            for (w, &mv) in row.iter().zip(mid_slice.iter()) {
                acc += w * mv;
            }
            let s = hardsigmoid_scalar(acc, self.alpha, self.beta);
            *dst = if add_one { 1.0 + s } else { s };
        }
    }
}

/// Evaluate `out[n] = sum_k x[k] * B[k, n]` directly from a `PackedB` (for exact FPN `W @ GAP(X)` hoisting).
pub(crate) fn matvec_packed(x: &[f32], b: &PackedB, out: &mut [f32]) {
    let nr = b.panel.nr();
    let n_panels = b.n.div_ceil(nr);
    out.fill(0.0);
    for pb in 0..n_panels {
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
    /// Execute one strip of `H/4` output rows `y4_0..y4_1` directly from `ImageRef<'_>` using
    /// 4-row rolling L2 ring buffers (zero intermediate full-image `rgb` buffer, zero X-halo!).
    /// Large strips (`STRIP_H4 = 16`) stay L2-hot with minimal Y-halo recomputation.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn run_strip_from_image(
        &self,
        img: ImageRef<'_>,
        plan: &ResizePlan,
        lut: &[[f32; 256]; 3],
        h: usize,
        w: usize,
        y4_0: usize,
        y4_1: usize,
        out: *mut f32,
        scratch: &mut ThreadScratch,
    ) {
        let h2 = h / 2;
        let w2 = w / 2;
        let w4 = w / 4;
        let c0 = self.conv0.w.n;
        let c_mid = self.conv1.w.n;
        let c1 = self.conv4.w.n;

        // 4-row rolling rings (`y & 3`) keep active working set tiny and L2-resident!
        // `buf_a`: `c1_ring[4, w2, c_mid]` + `c3_batch[3, w4, c0]` (3 rows => `3*w4` divisible by 6!)
        // `buf_b`: `c0_ring[4, w2, c0]`
        // `buf_c`: `cat_ring[4, w2, 2*c0]`
        // `buf_d`: `in_ring[4, w, 3]`
        let c1_ring_len = 4 * w2 * c_mid;
        let c3_batch_len = 3 * w4 * c0;
        scratch.buf_a.ensure_len(c1_ring_len + c3_batch_len);
        scratch.buf_b.ensure_len(4 * w2 * c0);
        scratch.buf_c.ensure_len(4 * w2 * 2 * c0);
        scratch.buf_d.ensure_len(4 * w * 3);

        let c1_ring = scratch.buf_a.as_mut_ptr();
        let c3_buf = unsafe { c1_ring.add(c1_ring_len) };
        let c0_ring = scratch.buf_b.as_mut_ptr();
        let cat_ring = scratch.buf_c.as_mut_ptr();
        let in_ring = scratch.buf_d.as_mut_ptr();
        let row_sum = &mut scratch.row_sum;

        let epi0 = Epilogue::bias_act(self.conv0.bias.as_ref().map(|b| b.as_slice()), Activation::Relu);
        let epi1 = Epilogue::bias_act(self.conv1.bias.as_ref().map(|b| b.as_slice()), Activation::Relu);
        let epi2 = Epilogue::bias_act(self.conv2.bias.as_ref().map(|b| b.as_slice()), Activation::Relu);
        let epi3 = Epilogue::bias_act(self.conv3.bias.as_ref().map(|b| b.as_slice()), Activation::Relu);
        let epi4 = Epilogue::bias_act(self.conv4.bias.as_ref().map(|b| b.as_slice()), Activation::Relu);

        let y2_min = (2 * y4_0).saturating_sub(1);
        let mut in_next = (2 * y2_min).saturating_sub(1);
        let mut c0_next = y2_min;
        let mut c1_next = y2_min;
        let mut cat_next = y2_min;

        let mut produce_in = |y: usize| {
            let dst_slice = unsafe { std::slice::from_raw_parts_mut(in_ring.add((y & 3) * w * 3), w * 3) };
            img.resize_bgr_nhwc_row_range(plan, y, 0, w, lut, dst_slice, row_sum);
        };

        let mut produce_c0 = |y2: usize| {
            let in_hi = (2 * y2 + 1).min(h - 1);
            while in_next <= in_hi {
                produce_in(in_next);
                in_next += 1;
            }
            let r0 = if y2 > 0 { Some(unsafe { in_ring.add(((2 * y2 - 1) & 3) * w * 3) as *const f32 }) } else { None };
            let r1 = Some(unsafe { in_ring.add(((2 * y2) & 3) * w * 3) as *const f32 });
            let r2 = if 2 * y2 + 1 < h { Some(unsafe { in_ring.add(((2 * y2 + 1) & 3) * w * 3) as *const f32 }) } else { None };
            unsafe {
                conv_dense_row_ptrs(&[r0, r1, r2], w, 3, &self.conv0.w, 3, 2, 1, w2, c0_ring.add((y2 & 3) * w2 * c0), c0, epi0);
            }
        };

        let mut produce_c1 = |y2: usize| {
            let c0_hi = (y2 + 1).min(h2 - 1);
            while c0_next <= c0_hi {
                produce_c0(c0_next);
                c0_next += 1;
            }
            let r0 = Some(unsafe { c0_ring.add((y2 & 3) * w2 * c0) as *const f32 });
            let r1 = (y2 + 1 < h2).then(|| unsafe { c0_ring.add(((y2 + 1) & 3) * w2 * c0) as *const f32 });
            unsafe {
                conv_dense_row_ptrs(&[r0, r1], w2, c0, &self.conv1.w, 2, 1, 0, w2, c1_ring.add((y2 & 3) * w2 * c_mid), c_mid, epi1);
            }
        };

        let mut produce_cat = |y2: usize| {
            let c1_hi = (y2 + 1).min(h2 - 1);
            while c1_next <= c1_hi {
                produce_c1(c1_next);
                c1_next += 1;
            }
            let dst_cat = unsafe { cat_ring.add((y2 & 3) * w2 * 2 * c0) };
            let m0 = unsafe { c0_ring.add((y2 & 3) * w2 * c0) as *const f32 };
            let m1 = (y2 + 1 < h2).then(|| unsafe { c0_ring.add(((y2 + 1) & 3) * w2 * c0) as *const f32 });
            let k0 = Some(unsafe { c1_ring.add((y2 & 3) * w2 * c_mid) as *const f32 });
            let k1 = (y2 + 1 < h2).then(|| unsafe { c1_ring.add(((y2 + 1) & 3) * w2 * c_mid) as *const f32 });
            unsafe {
                maxpool2x2_same_upper_row(m0, m1, w2, c0, dst_cat, 2 * c0);
                conv_dense_row_ptrs(&[k0, k1], w2, c_mid, &self.conv2.w, 2, 1, 0, w2, dst_cat.add(c0), 2 * c0, epi2);
            }
        };

        let mut batch_start = y4_0;
        let mut batch_cnt = 0usize;
        for oy4 in y4_0..y4_1 {
            let cat_hi = (2 * oy4 + 1).min(h2 - 1);
            while cat_next <= cat_hi {
                produce_cat(cat_next);
                cat_next += 1;
            }
            let r0 = if oy4 > 0 { Some(unsafe { cat_ring.add(((2 * oy4 - 1) & 3) * w2 * 2 * c0) as *const f32 }) } else { None };
            let r1 = Some(unsafe { cat_ring.add(((2 * oy4) & 3) * w2 * 2 * c0) as *const f32 });
            let r2 = if 2 * oy4 + 1 < h2 { Some(unsafe { cat_ring.add(((2 * oy4 + 1) & 3) * w2 * 2 * c0) as *const f32 }) } else { None };
            unsafe {
                conv_dense_row_ptrs(
                    &[r0, r1, r2],
                    w2,
                    2 * c0,
                    &self.conv3.w,
                    3,
                    2,
                    1,
                    w4,
                    c3_buf.add(batch_cnt * w4 * c0),
                    c0,
                    epi3,
                );
            }
            batch_cnt += 1;
            if batch_cnt == 3 || oy4 + 1 == y4_1 {
                unsafe {
                    gemm_packed_tile(
                        c3_buf,
                        c0,
                        &self.conv4.w,
                        out.add(batch_start * w4 * c1),
                        c1,
                        batch_cnt * w4,
                        epi4,
                    );
                }
                batch_start = oy4 + 1;
                batch_cnt = 0;
            }
        }
    }

    /// Execute one strip of `H/4` output rows `y4_0..y4_1` from already-normalized `f32` NHWC `[H, W, 3]`.
    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn run_strip_from_f32(
        &self,
        inp: *const f32,
        h: usize,
        w: usize,
        y4_0: usize,
        y4_1: usize,
        out: *mut f32,
        scratch: &mut ThreadScratch,
    ) {
        let h2 = h / 2;
        let w2 = w / 2;
        let w4 = w / 4;
        let c0 = self.conv0.w.n;
        let c_mid = self.conv1.w.n;
        let c1 = self.conv4.w.n;

        let y2_start = (2 * y4_0).saturating_sub(1);
        let y2_end = (2 * (y4_1 - 1) + 2).min(h2);
        let c1_end = (y2_end + 1).min(h2);
        let c0_end = (c1_end + 1).min(h2);
        let c0_rows = c0_end - y2_start;
        let c1_rows = c1_end - y2_start;
        let cat_rows = y2_end - y2_start;
        let out_rows = y4_1 - y4_0;

        scratch.buf_a.ensure_len((c1_rows * w2 * c_mid).max(out_rows * w4 * c0));
        scratch.buf_b.ensure_len(c0_rows * w2 * c0);
        scratch.buf_c.ensure_len(cat_rows * w2 * (2 * c0));

        // 1. Conv0 directly from `inp` (global y offset = 0).
        let c0_ptr = scratch.buf_b.as_mut_ptr();
        let epi0 = Epilogue::bias_act(self.conv0.bias.as_ref().map(|b| b.as_slice()), Activation::Relu);
        for oy in y2_start..c0_end {
            unsafe {
                conv_dense_row(
                    inp,
                    h,
                    0,
                    w,
                    3,
                    &self.conv0.w,
                    3,
                    3,
                    2,
                    2,
                    1,
                    1,
                    oy,
                    w2,
                    c0_ptr.add((oy - y2_start) * w2 * c0),
                    c0,
                    epi0,
                );
            }
        }

        // 2. Conv1 -> `buf_a`.
        let c1_ptr = scratch.buf_a.as_mut_ptr();
        let epi1 = Epilogue::bias_act(self.conv1.bias.as_ref().map(|b| b.as_slice()), Activation::Relu);
        for oy in y2_start..c1_end {
            unsafe {
                conv_dense_row(
                    c0_ptr,
                    h2,
                    y2_start,
                    w2,
                    c0,
                    &self.conv1.w,
                    2,
                    2,
                    1,
                    1,
                    0,
                    0,
                    oy,
                    w2,
                    c1_ptr.add((oy - y2_start) * w2 * c_mid),
                    c_mid,
                    epi1,
                );
            }
        }

        // 3. MaxPool + Conv2 -> `buf_c`.
        let cat_ptr = scratch.buf_c.as_mut_ptr();
        let epi2 = Epilogue::bias_act(self.conv2.bias.as_ref().map(|b| b.as_slice()), Activation::Relu);
        for oy in y2_start..y2_end {
            let local_y = oy - y2_start;
            let dst_cat = unsafe { cat_ptr.add(local_y * w2 * 2 * c0) };
            let r0 = unsafe { c0_ptr.add(local_y * w2 * c0) as *const f32 };
            let r1 = (oy + 1 < h2).then(|| unsafe { c0_ptr.add((local_y + 1) * w2 * c0) as *const f32 });
            unsafe {
                maxpool2x2_same_upper_row(r0, r1, w2, c0, dst_cat, 2 * c0);
                conv_dense_row(
                    c1_ptr,
                    h2,
                    y2_start,
                    w2,
                    c_mid,
                    &self.conv2.w,
                    2,
                    2,
                    1,
                    1,
                    0,
                    0,
                    oy,
                    w2,
                    dst_cat.add(c0),
                    2 * c0,
                    epi2,
                );
            }
        }

        // 4. Conv3 -> `buf_a`.
        let c3_ptr = scratch.buf_a.as_mut_ptr();
        let epi3 = Epilogue::bias_act(self.conv3.bias.as_ref().map(|b| b.as_slice()), Activation::Relu);
        for oy in y4_0..y4_1 {
            unsafe {
                conv_dense_row(
                    cat_ptr,
                    h2,
                    y2_start,
                    w2,
                    2 * c0,
                    &self.conv3.w,
                    3,
                    3,
                    2,
                    2,
                    1,
                    1,
                    oy,
                    w4,
                    c3_ptr.add((oy - y4_0) * w4 * c0),
                    c0,
                    epi3,
                );
            }
        }

        // 5. Conv4 -> `out`.
        let epi4 = Epilogue::bias_act(self.conv4.bias.as_ref().map(|b| b.as_slice()), Activation::Relu);
        unsafe {
            gemm_packed_tile(
                c3_ptr,
                c0,
                &self.conv4.w,
                out.add(y4_0 * w4 * c1),
                c1,
                out_rows * w4,
                epi4,
            );
        }
    }

    /// Execute one full-height X-tile `x4_0..x4_1` (zero Y-halo!) of `[H/4, W/4, c1]` from
    /// normalized `f32` NHWC `[H, W, 3]`, writing directly into `out[0..H/4, x4_0..x4_1, c1]`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn run_xtile_from_f32(
        &self,
        inp: *const f32,
        h: usize,
        w: usize,
        x4_0: usize,
        x4_1: usize,
        out: *mut f32,
        scratch: &mut ThreadScratch,
    ) {
        let h2 = h / 2;
        let w2 = w / 2;
        let h4 = h / 4;
        let w4 = w / 4;
        let c0 = self.conv0.w.n;
        let c_mid = self.conv1.w.n;
        let c1 = self.conv4.w.n;
        let tw4 = x4_1 - x4_0;

        let x2_start = (2 * x4_0).saturating_sub(1);
        let cat_x_end = (2 * (x4_1 - 1) + 2).min(w2);
        let c1_x_end = (cat_x_end + 1).min(w2);
        let c0_x_end = (c1_x_end + 1).min(w2);
        let c0_w = c0_x_end - x2_start;
        let c1_w = c1_x_end - x2_start;
        let cat_w = cat_x_end - x2_start;

        scratch.buf_a.ensure_len((h2 * c1_w * c_mid).max(h4 * tw4 * c0));
        scratch.buf_b.ensure_len(h2 * c0_w * c0);
        scratch.buf_c.ensure_len(h2 * cat_w * (2 * c0));

        // 1. Conv0 (3x3 s2 p1 + ReLU) -> `buf_b` (`[h2, c0_w, c0]`)
        let c0_ptr = scratch.buf_b.as_mut_ptr();
        let epi0 = Epilogue::bias_act(self.conv0.bias.as_ref().map(|b| b.as_slice()), Activation::Relu);
        for oy in 0..h2 {
            unsafe {
                conv_dense_row_xrange(
                    inp,
                    h,
                    0,
                    w,
                    0,
                    w,
                    3,
                    &self.conv0.w,
                    3,
                    3,
                    2,
                    2,
                    1,
                    1,
                    oy,
                    x2_start,
                    c0_x_end,
                    c0_ptr.add(oy * c0_w * c0),
                    c0,
                    epi0,
                );
            }
        }

        // 2. Conv1 (2x2 s1 SAME_UPPER + ReLU) -> `buf_a` (`[h2, c1_w, c_mid]`)
        let c1_ptr = scratch.buf_a.as_mut_ptr();
        let epi1 = Epilogue::bias_act(self.conv1.bias.as_ref().map(|b| b.as_slice()), Activation::Relu);
        for oy in 0..h2 {
            unsafe {
                conv_dense_row_xrange(
                    c0_ptr,
                    h2,
                    0,
                    w2,
                    x2_start,
                    c0_w,
                    c0,
                    &self.conv1.w,
                    2,
                    2,
                    1,
                    1,
                    0,
                    0,
                    oy,
                    x2_start,
                    c1_x_end,
                    c1_ptr.add(oy * c1_w * c_mid),
                    c_mid,
                    epi1,
                );
            }
        }

        // 3. MaxPool (channels 0..c0) & Conv2 (channels c0..2*c0) -> `buf_c` (`[h2, cat_w, 2*c0]`)
        let cat_ptr = scratch.buf_c.as_mut_ptr();
        let epi2 = Epilogue::bias_act(self.conv2.bias.as_ref().map(|b| b.as_slice()), Activation::Relu);
        let mp_has_right = cat_x_end < w2;
        for oy in 0..h2 {
            let dst_cat = unsafe { cat_ptr.add(oy * cat_w * 2 * c0) };
            let r0 = unsafe { c0_ptr.add(oy * c0_w * c0) as *const f32 };
            let r1 = (oy + 1 < h2).then(|| unsafe { c0_ptr.add((oy + 1) * c0_w * c0) as *const f32 });
            unsafe {
                maxpool2x2_same_upper_row_ext(r0, r1, cat_w, c0, dst_cat, 2 * c0, mp_has_right);
                conv_dense_row_xrange(
                    c1_ptr,
                    h2,
                    0,
                    w2,
                    x2_start,
                    c1_w,
                    c_mid,
                    &self.conv2.w,
                    2,
                    2,
                    1,
                    1,
                    0,
                    0,
                    oy,
                    x2_start,
                    cat_x_end,
                    dst_cat.add(c0),
                    2 * c0,
                    epi2,
                );
            }
        }

        // 4. Conv3 (3x3 s2 p1 + ReLU) -> `buf_a` (`[h4, tw4, c0]`)
        let c3_ptr = scratch.buf_a.as_mut_ptr();
        let epi3 = Epilogue::bias_act(self.conv3.bias.as_ref().map(|b| b.as_slice()), Activation::Relu);
        for oy in 0..h4 {
            unsafe {
                conv_dense_row_xrange(
                    cat_ptr,
                    h2,
                    0,
                    w2,
                    x2_start,
                    cat_w,
                    2 * c0,
                    &self.conv3.w,
                    3,
                    3,
                    2,
                    2,
                    1,
                    1,
                    oy,
                    x4_0,
                    x4_1,
                    c3_ptr.add(oy * tw4 * c0),
                    c0,
                    epi3,
                );
            }
        }

        // 5. Conv4 (1x1 + ReLU) -> `out[0..h4, x4_0..x4_1, c1]`
        let epi4 = Epilogue::bias_act(self.conv4.bias.as_ref().map(|b| b.as_slice()), Activation::Relu);
        if x4_0 == 0 && x4_1 == w4 {
            unsafe {
                gemm_packed_tile(c3_ptr, c0, &self.conv4.w, out, c1, h4 * w4, epi4);
            }
        } else {
            for oy in 0..h4 {
                unsafe {
                    gemm_packed_tile(
                        c3_ptr.add(oy * tw4 * c0),
                        c0,
                        &self.conv4.w,
                        out.add((oy * w4 + x4_0) * c1),
                        c1,
                        tw4,
                        epi4,
                    );
                }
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
    #[allow(clippy::too_many_arguments)]
    pub fn run_par(
        &self,
        pool: &EnginePool,
        inp: &[f32],
        in_h: usize,
        in_w: usize,
        mid: &mut AlignedBuf,
        out: &mut AlignedBuf,
        gap_out: Option<&mut [f32]>,
        scratch: &mut [ThreadScratch],
    ) -> (usize, usize) {
        let out_h = in_h.div_ceil(self.sh);
        let out_w = in_w.div_ceil(self.sw);
        let c_in = self.dw.c;
        let c_out = self.pw2_w.n;
        out.ensure_len(out_h * out_w * c_out);

        if let Some(se) = &self.se {
            mid.ensure_len(out_h * out_w * c_in);
            let mut gap_buf = [0.0f32; GAP_CHANNELS];
            let mut scale_buf = [0.0f32; GAP_CHANNELS];
            dw_conv_nhwc(
                pool,
                inp,
                in_h,
                in_w,
                &self.dw,
                self.sh,
                self.sw,
                1,
                1,
                out_h,
                out_w,
                mid.as_mut_slice(),
                Activation::None,
                Some(&mut gap_buf[..c_in]),
                scratch,
            );
            se.eval(&gap_buf[..c_in], &mut scale_buf[..c_in], false);
            ffn_fused_par(
                pool,
                mid.as_slice(),
                out_h * out_w,
                c_in,
                Some(&scale_buf[..c_in]),
                &self.pw1_w,
                self.pw1_b.as_slice(),
                Activation::Gelu,
                &self.pw2_w,
                self.pw2_b.as_slice(),
                self.has_res,
                out.as_mut_slice(),
                gap_out,
                scratch,
            );
        } else {
            // Non-SE block: fused single-pass `DW 3x3 -> PW1+GELU -> PW2+ResAdd` in L2!
            // Never touches `mid` (saves DRAM traffic AND prevents `arena.b` Stage 0 bloat!).
            dw3x3_ffn_fused_par(
                pool,
                inp,
                in_h,
                in_w,
                &self.dw,
                self.sh,
                self.sw,
                &self.pw1_w,
                self.pw1_b.as_slice(),
                Activation::Gelu,
                &self.pw2_w,
                self.pw2_b.as_slice(),
                self.has_res,
                out.as_mut_slice(),
                gap_out,
                scratch,
            );
        }
        (out_h, out_w)
    }

    /// Parallel ping-pong execution using ONLY 2 buffers (`cur` holds input on entry and output on exit):
    /// - Non-SE: fused single-pass `DW 3x3 -> FFN` (`cur -> alt`) + O(1) swap -> zero `mid` traffic!
    /// - SE: `DW(cur -> alt, GAP) -> SE -> FFN(alt -> cur)`.
    pub fn run_par_pingpong(
        &self,
        pool: &EnginePool,
        cur: &mut AlignedBuf,
        alt: &mut AlignedBuf,
        in_h: usize,
        in_w: usize,
        scratch: &mut [ThreadScratch],
    ) -> (usize, usize) {
        let out_h = in_h.div_ceil(self.sh);
        let out_w = in_w.div_ceil(self.sw);
        let c_in = self.dw.c;
        let c_out = self.pw2_w.n;

        if let Some(se) = &self.se {
            alt.ensure_len(out_h * out_w * c_in);
            let mut gap_buf = [0.0f32; GAP_CHANNELS];
            let mut scale_buf = [0.0f32; GAP_CHANNELS];
            dw_conv_nhwc(
                pool,
                cur.as_slice(),
                in_h,
                in_w,
                &self.dw,
                self.sh,
                self.sw,
                1,
                1,
                out_h,
                out_w,
                alt.as_mut_slice(),
                Activation::None,
                Some(&mut gap_buf[..c_in]),
                scratch,
            );
            se.eval(&gap_buf[..c_in], &mut scale_buf[..c_in], false);
            cur.ensure_len(out_h * out_w * c_out);
            ffn_fused_par(
                pool,
                alt.as_slice(),
                out_h * out_w,
                c_in,
                Some(&scale_buf[..c_in]),
                &self.pw1_w,
                self.pw1_b.as_slice(),
                Activation::Gelu,
                &self.pw2_w,
                self.pw2_b.as_slice(),
                self.has_res,
                cur.as_mut_slice(),
                None,
                scratch,
            );
        } else {
            alt.ensure_len(out_h * out_w * c_out);
            dw3x3_ffn_fused_par(
                pool,
                cur.as_slice(),
                in_h,
                in_w,
                &self.dw,
                self.sh,
                self.sw,
                &self.pw1_w,
                self.pw1_b.as_slice(),
                Activation::Gelu,
                &self.pw2_w,
                self.pw2_b.as_slice(),
                self.has_res,
                alt.as_mut_slice(),
                None,
                scratch,
            );
            std::mem::swap(cur, alt);
        }
        (out_h, out_w)
    }

    /// Single-threaded ping-pong execution (`cur` holds input on entry and output on exit),
    /// fusing `DW 3x3 -> FFN` in L2 for all non-SE blocks!
    pub fn run_single_pingpong(
        &self,
        cur: &mut AlignedBuf,
        alt: &mut AlignedBuf,
        in_h: usize,
        in_w: usize,
        scratch: &mut ThreadScratch,
    ) -> (usize, usize) {
        let out_h = in_h.div_ceil(self.sh);
        let out_w = in_w.div_ceil(self.sw);
        let c_in = self.dw.c;
        let c_out = self.pw2_w.n;

        if let Some(se) = &self.se {
            alt.ensure_len(out_h * out_w * c_in);
            let mut gap_buf = [0.0f32; GAP_CHANNELS];
            let mut scale_buf = [0.0f32; GAP_CHANNELS];
            dw_conv_nhwc_single(
                cur.as_slice(),
                in_h,
                in_w,
                &self.dw,
                self.sh,
                self.sw,
                1,
                1,
                out_h,
                out_w,
                alt.as_mut_slice(),
                Activation::None,
                Some(&mut gap_buf[..c_in]),
            );
            se.eval(&gap_buf[..c_in], &mut scale_buf[..c_in], false);
            cur.ensure_len(out_h * out_w * c_out);
            ffn_fused_single(
                alt.as_slice(),
                out_h * out_w,
                c_in,
                Some(&scale_buf[..c_in]),
                &self.pw1_w,
                self.pw1_b.as_slice(),
                Activation::Gelu,
                &self.pw2_w,
                self.pw2_b.as_slice(),
                self.has_res,
                cur.as_mut_slice(),
                scratch,
            );
        } else {
            alt.ensure_len(out_h * out_w * c_out);
            dw3x3_ffn_fused_single(
                cur.as_slice(),
                in_h,
                in_w,
                &self.dw,
                self.sh,
                self.sw,
                &self.pw1_w,
                self.pw1_b.as_slice(),
                Activation::Gelu,
                &self.pw2_w,
                self.pw2_b.as_slice(),
                self.has_res,
                alt.as_mut_slice(),
                scratch,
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
    if let Some(dil) = n.attr_ints("dilations")
        && dil != [1, 1]
    {
        return None;
    }
    let (w_dims, w_slice) = c.init_f32(&n.inputs[1])?;
    if w_dims.len() != 4 {
        return None;
    }
    let (oc, ic_g, kh, kw) = (w_dims[0], w_dims[1], w_dims[2], w_dims[3]);
    // Keep channel products and the packed tiles representable on 32-bit targets.
    // The widest v6 expansion is 768; larger graphs go through the general runtime.
    if oc > 2 * GAP_CHANNELS || ic_g > 2 * GAP_CHANNELS || kh > 7 || kw > 7 {
        return None;
    }
    if let Some(kernel) = n.attr_ints("kernel_shape")
        && kernel != [kh as i64, kw as i64]
    {
        return None;
    }
    let group = usize::try_from(n.attr_i("group").unwrap_or(1)).ok()?;
    let is_dw = if group == 1 {
        false
    } else if group == oc && ic_g == 1 {
        true
    } else {
        return None;
    };
    let ic = if is_dw { oc } else { ic_g };
    let strides = n.attr_ints("strides").unwrap_or(&[1, 1]);
    // Only 3x3 layers downsample. All other kernels preserve the spatial extent.
    let (sh, sw) = match strides {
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
    let mut bias: Option<Vec<f32>> = if n.inputs.len() >= 3 && !n.inputs[2].is_empty() {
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
    let mut squeezed = false;
    let saved_pos = c.pos;
    if allow_squeeze_bn
        && let Some(sq) = c.peek()
        && sq.op_type == "Squeeze"
        && sq.inputs.len() == 1
        && sq.inputs[0] == out_name
        && sq.attr_ints("axes") == Some(&[2])
    {
        squeezed = true;
        out_name = sq.outputs[0].clone();
        c.pos += 1;
    }
    if let Some(bn) = c.peek() {
        if bn.op_type == "BatchNormalization" && bn.inputs.len() == 5 && bn.inputs[0] == out_name {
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
        } else if squeezed {
            // Undo speculative squeeze if no BN followed.
            c.pos = saved_pos;
            out_name = n.outputs[0].clone();
        }
    } else if squeezed {
        c.pos = saved_pos;
        out_name = n.outputs[0].clone();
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

pub(crate) fn match_relu(c: &mut Cursor<'_>, expected_in: &str) -> Option<String> {
    let n = c.next_op("Relu")?;
    if n.inputs.len() != 1 || n.inputs[0] != expected_in || n.outputs.len() != 1 {
        return None;
    }
    Some(n.outputs[0].clone())
}

pub(crate) fn match_silu(c: &mut Cursor<'_>, expected_in: &str) -> Option<String> {
    let sig = c.next_op("Sigmoid")?;
    if sig.inputs.len() != 1 || sig.inputs[0] != expected_in {
        return None;
    }
    let sig_out = &sig.outputs[0];
    let mul = c.next_op("Mul")?;
    if mul.inputs.len() != 2 {
        return None;
    }
    let ok = (mul.inputs[0] == expected_in && mul.inputs[1] == *sig_out)
        || (mul.inputs[1] == expected_in && mul.inputs[0] == *sig_out);
    if !ok {
        return None;
    }
    Some(mul.outputs[0].clone())
}

pub(crate) fn match_hardswish(c: &mut Cursor<'_>, expected_in: &str) -> Option<(String, f32, f32)> {
    let hs = c.next_op("HardSigmoid")?;
    if hs.inputs.len() != 1 || hs.inputs[0] != expected_in {
        return None;
    }
    let alpha = hs.attr_f("alpha").unwrap_or(0.2);
    let beta = hs.attr_f("beta").unwrap_or(0.5);
    let hs_out = &hs.outputs[0];
    let mul = c.next_op("Mul")?;
    if mul.inputs.len() != 2 {
        return None;
    }
    let ok = (mul.inputs[0] == expected_in && mul.inputs[1] == *hs_out)
        || (mul.inputs[1] == expected_in && mul.inputs[0] == *hs_out);
    if !ok {
        return None;
    }
    Some((mul.outputs[0].clone(), alpha, beta))
}

pub(crate) fn match_gelu(c: &mut Cursor<'_>, expected_in: &str) -> Option<String> {
    let div = c.next_op("Div")?;
    if div.inputs.len() != 2 || div.inputs[0] != expected_in {
        return None;
    }
    let d_val = c.init_scalar_f32(&div.inputs[1])?;
    if (d_val - std::f32::consts::SQRT_2).abs() > 1e-4 {
        return None;
    }
    let erf = c.next_op("Erf")?;
    if erf.inputs.len() != 1 || erf.inputs[0] != div.outputs[0] {
        return None;
    }
    let add = c.next_op("Add")?;
    if add.inputs.len() != 2 || add.inputs[0] != erf.outputs[0] {
        return None;
    }
    if (c.init_scalar_f32(&add.inputs[1])? - 1.0).abs() > 1e-5 {
        return None;
    }
    let mul1 = c.next_op("Mul")?;
    if mul1.inputs.len() != 2 {
        return None;
    }
    let ok1 = (mul1.inputs[0] == expected_in && mul1.inputs[1] == add.outputs[0])
        || (mul1.inputs[1] == expected_in && mul1.inputs[0] == add.outputs[0]);
    if !ok1 {
        return None;
    }
    let mul2 = c.next_op("Mul")?;
    if mul2.inputs.len() != 2 {
        return None;
    }
    let ok2 = (mul2.inputs[0] == mul1.outputs[0] && (c.init_scalar_f32(&mul2.inputs[1])? - 0.5).abs() < 1e-5)
        || (mul2.inputs[1] == mul1.outputs[0] && (c.init_scalar_f32(&mul2.inputs[0])? - 0.5).abs() < 1e-5);
    if !ok2 {
        return None;
    }
    Some(mul2.outputs[0].clone())
}

pub(crate) fn match_add_pair(c: &mut Cursor<'_>, a: &str, b: &str) -> Option<String> {
    let n = c.next_op("Add")?;
    if n.inputs.len() != 2 {
        return None;
    }
    let ok = (n.inputs[0] == a && n.inputs[1] == b) || (n.inputs[0] == b && n.inputs[1] == a);
    ok.then(|| n.outputs[0].clone())
}

/// Match SE block: `(ReduceMean([2,3]) | GlobalAveragePool) -> Conv1x1 -> Relu -> Conv1x1 -> HardSigmoid -> Mul(x, hs) -> optional Add(x, mul)`.
pub(crate) fn match_se(c: &mut Cursor<'_>, x_name: &str, c_ch: usize, expect_add: bool) -> Option<(SeBlock, String)> {
    let pool = c.peek()?;
    let pool_out = if pool.op_type == "ReduceMean" {
        if pool.inputs.len() != 1 || pool.inputs[0] != x_name || pool.attr_ints("axes") != Some(&[2, 3])
            || pool.attr_i("keepdims").unwrap_or(1) != 1
        {
            return None;
        }
        let out = pool.outputs[0].clone();
        c.pos += 1;
        out
    } else if pool.op_type == "GlobalAveragePool" {
        if pool.inputs.len() != 1 || pool.inputs[0] != x_name {
            return None;
        }
        let out = pool.outputs[0].clone();
        c.pos += 1;
        out
    } else {
        return None;
    };

    let fc1 = match_conv(c, &pool_out, false)?;
    if fc1.is_dw || fc1.kh != 1 || fc1.kw != 1 || fc1.ic != c_ch || fc1.oc > SE_MID {
        return None;
    }
    let mid = fc1.oc;
    let r1 = match_relu(c, &fc1.out_name)?;
    let fc2 = match_conv(c, &r1, false)?;
    if fc2.is_dw || fc2.kh != 1 || fc2.kw != 1 || fc2.ic != mid || fc2.oc != c_ch {
        return None;
    }
    let hs = c.next_op("HardSigmoid")?;
    if hs.inputs.len() != 1 || hs.inputs[0] != fc2.out_name {
        return None;
    }
    let alpha = hs.attr_f("alpha").unwrap_or(0.2);
    let beta = hs.attr_f("beta").unwrap_or(0.5);
    let mul = c.next_op("Mul")?;
    if mul.inputs.len() != 2 {
        return None;
    }
    let ok = (mul.inputs[0] == x_name && mul.inputs[1] == hs.outputs[0])
        || (mul.inputs[1] == x_name && mul.inputs[0] == hs.outputs[0]);
    if !ok {
        return None;
    }
    let out_name = if expect_add {
        match_add_pair(c, x_name, &mul.outputs[0])?
    } else {
        mul.outputs[0].clone()
    };

    let se = SeBlock {
        fc1_w: fc1.w,
        fc1_b: fc1.bias.unwrap_or_else(|| vec![0.0; mid]),
        fc2_w: fc2.w,
        fc2_b: fc2.bias.unwrap_or_else(|| vec![0.0; c_ch]),
        alpha,
        beta,
    };
    Some((se, out_name))
}

/// Match `StemV6` starting from input `x_name`.
pub(crate) fn match_stem_v6(c: &mut Cursor<'_>, x_name: &str) -> Option<(StemV6, String)> {
    let rc0 = match_conv(c, x_name, false)?;
    if rc0.kh != 3 || rc0.kw != 3 || rc0.sh != 2 || rc0.sw != 2 || rc0.ic != 3 || rc0.oc > 128 {
        return None;
    }
    let c0 = rc0.oc;
    let r0 = match_relu(c, &rc0.out_name)?;

    let rc1 = match_conv(c, &r0, false)?;
    if rc1.kh != 2 || rc1.kw != 2 || rc1.ic != c0 || rc1.oc > 128 {
        return None;
    }
    let r1 = match_relu(c, &rc1.out_name)?;

    let rc2 = match_conv(c, &r1, false)?;
    if rc2.kh != 2 || rc2.kw != 2 || rc2.ic != rc1.oc || rc2.oc != c0 {
        return None;
    }
    let r2 = match_relu(c, &rc2.out_name)?;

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
    if cat.attr_i("axis") != Some(1) || cat.inputs.len() != 2 || cat.inputs[0] != mp.outputs[0] || cat.inputs[1] != r2 {
        return None;
    }

    let rc3 = match_conv(c, &cat.outputs[0], false)?;
    if rc3.kh != 3 || rc3.kw != 3 || rc3.sh != 2 || rc3.sw != 2 || rc3.ic != 2 * c0 || rc3.oc != c0 {
        return None;
    }
    let r3 = match_relu(c, &rc3.out_name)?;

    let rc4 = match_conv(c, &r3, false)?;
    if rc4.kh != 1 || rc4.kw != 1 || rc4.ic != c0 {
        return None;
    }
    let r4 = match_relu(c, &rc4.out_name)?;

    let stem = StemV6 {
        conv0: pack_dense_conv(rc0)?,
        conv1: pack_dense_conv(rc1)?,
        conv2: pack_dense_conv(rc2)?,
        conv3: pack_dense_conv(rc3)?,
        conv4: pack_dense_conv(rc4)?,
    };
    Some((stem, r4))
}

/// Match one `BackboneBlock` (`ResBlock` with or without SE, or `DownBlock`).
pub(crate) fn match_backbone_block(c: &mut Cursor<'_>, x_name: &str, expected_c_in: usize) -> Option<(BackboneBlock, String, usize)> {
    let dw_raw = match_conv(c, x_name, false)?;
    if !dw_raw.is_dw || dw_raw.kh != 3 || dw_raw.kw != 3 || dw_raw.ic != expected_c_in || expected_c_in > GAP_CHANNELS {
        return None;
    }
    let sh = dw_raw.sh;
    let sw = dw_raw.sw;
    let dw_out = dw_raw.out_name.clone();
    let dw = DwWeights::from_oihw(&dw_raw.w, dw_raw.bias.as_deref(), expected_c_in, 3, 3);

    // Optional SE block
    let (se, x_mid) = if c.peek().is_some_and(|n| n.op_type == "ReduceMean" || n.op_type == "GlobalAveragePool") {
        let (se_b, se_out) = match_se(c, &dw_out, expected_c_in, false)?;
        (Some(se_b), se_out)
    } else {
        (None, dw_out)
    };

    // FFN: PW1 -> GELU -> PW2
    let pw1 = match_conv(c, &x_mid, false)?;
    if pw1.is_dw || pw1.kh != 1 || pw1.kw != 1 || pw1.ic != expected_c_in {
        return None;
    }
    let gelu_out = match_gelu(c, &pw1.out_name)?;
    let pw2 = match_conv(c, &gelu_out, false)?;
    if pw2.is_dw || pw2.kh != 1 || pw2.kw != 1 || pw2.ic != pw1.oc || pw2.oc > GAP_CHANNELS {
        return None;
    }
    let c_out = pw2.oc;
    let pw2_out = pw2.out_name;

    // Optional Residual Add(x_mid, pw2_out)
    let (has_res, out_name) = if c.peek().is_some_and(|n| {
        n.op_type == "Add"
            && n.inputs.len() == 2
            && ((n.inputs[0] == x_mid && n.inputs[1] == pw2_out) || (n.inputs[1] == x_mid && n.inputs[0] == pw2_out))
    }) {
        if c_out != expected_c_in {
            return None;
        }
        let add_out = c.next_op("Add")?.outputs[0].clone();
        (true, add_out)
    } else {
        (false, pw2_out)
    };

    // PW1 (with GELU) stays on `PanelWidth::auto(oc)` (N16 for all 16-divisible expansion widths)
    // so every PW1 layer executes the single-call fused `ukernel_6x16_bias_gelu_store_asm`!
    // PW2 uses hybrid `auto_kn` (N24 for K<=256, N16 with L1d-pinned KC_N16=384 for K>256).
    let bias = |values: Option<&[f32]>, n| values.map_or_else(|| AlignedBuf::zeroed(n), AlignedBuf::from_slice);
    let pw1_w = PackedB::from_conv_oihw(&pw1.w, pw1.oc, pw1.ic, 1, 1, PanelWidth::auto(pw1.oc));
    let pw1_b = bias(pw1.bias.as_deref(), pw1.oc);
    let pw2_w = PackedB::from_conv_oihw(&pw2.w, pw2.oc, pw2.ic, 1, 1, PanelWidth::auto_kn(pw2.ic, pw2.oc));
    let pw2_b = bias(pw2.bias.as_deref(), pw2.oc);

    Some((
        BackboneBlock { dw, sh, sw, se, pw1_w, pw1_b, pw2_w, pw2_b, has_res },
        out_name,
        c_out,
    ))
}
