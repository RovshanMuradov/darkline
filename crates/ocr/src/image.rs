use crate::OcrError;

/// A borrowed RGBA8 image (straight alpha; transparent pixels count as white).
#[derive(Clone, Copy, Debug)]
pub struct ImageRef<'a> {
    data: &'a [u8],
    width: u32,
    height: u32,
    stride: usize,
}

/// Integer pixel rectangle.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PixelRect {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
}

// For box sums a <= 255*n and 1 <= n <= 32, (a * ceil(2^32 / n)) >> 32 equals floor(a / n).
#[cfg(feature = "paddle")]
const RECIP_LUT: [u64; 33] = {
    let (mut t, mut n) = ([0; 33], 1);
    while n < 33 { t[n] = (1u64 << 32).div_ceil(n as u64); n += 1; }
    t
};

#[cfg(feature = "paddle")]
#[inline]
fn box_span(o: usize, scale: f32, lim: u32) -> (usize, usize) {
    let a = ((o as f32 * scale) as u32).min(lim - 1);
    (a as usize, (((o + 1) as f32 * scale).ceil() as u32).clamp(a + 1, lim) as usize)
}

#[cfg(feature = "paddle")]
#[inline]
fn up_coord(o: usize, scale: f32, lim: u32) -> (u32, u32, f32) {
    let f = ((o as f32 + 0.5) * scale - 0.5).clamp(0.0, (lim - 1) as f32);
    let a = (f as u32).min(lim - 1);
    (a, (a + 1).min(lim - 1), f - a as f32)
}

/// Precomputed horizontal sampling plan for zero-`rgb` direct-resize stem execution.
#[cfg(feature = "paddle")]
pub(crate) enum ResizePlan {
    Down { sy: f32, x_bounds: Vec<(usize, usize)> },
    Up { sy: f32, x0: Vec<u32>, x1: Vec<u32>, tx: Vec<f32> },
}

#[cfg(feature = "paddle")]
impl ResizePlan {
    pub(crate) fn new(src_w: u32, src_h: u32, dst_w: usize, dst_h: usize) -> Self {
        let (sx, sy) = (src_w as f32 / dst_w as f32, src_h as f32 / dst_h as f32);
        if sx > 1.0 || sy > 1.0 {
            ResizePlan::Down { sy, x_bounds: (0..dst_w).map(|ox| box_span(ox, sx, src_w)).collect() }
        } else {
            let (mut x0, mut x1, mut tx) = (Vec::with_capacity(dst_w), Vec::with_capacity(dst_w), Vec::with_capacity(dst_w));
            for ox in 0..dst_w { let (a, b, t) = up_coord(ox, sx, src_w); x0.push(a); x1.push(b); tx.push(t); }
            ResizePlan::Up { sy, x0, x1, tx }
        }
    }
}

#[cfg(feature = "paddle")]
#[inline]
fn div_box(a: [u32; 3], n: usize) -> [usize; 3] {
    if n <= 32 { let rc = RECIP_LUT[n]; a.map(|v| (((v as u64 * rc) >> 32) as u8) as usize) }
    else { let nu = n as u32; a.map(|v| ((v / nu) as u8) as usize) }
}

// Function-pointer dispatch avoids emitting `FnOnce::call_once` vtable shims for `&dyn Fn`.
#[inline(never)]
fn par_ranges_raw(enable: bool, total: usize, min_chunk: usize, align: usize, func: fn(*const (), usize, usize), data: *const ()) {
    #[cfg(all(feature = "paddle", not(target_arch = "wasm32")))]
    if enable && let Some(pool) = crate::native::pool::active_pool() && pool.num_threads() > 1 {
        let mut chunk = total.div_ceil(pool.num_threads() * 2).max(min_chunk);
        if align > 1 { chunk = chunk.div_ceil(align) * align; }
        let data_addr = data as usize;
        pool.try_par_for(total.div_ceil(chunk), |_tid, ci| func(data_addr as *const (), ci * chunk, ((ci + 1) * chunk).min(total)));
        return;
    }
    let _ = (enable, min_chunk, align);
    func(data, 0, total);
}

#[inline]
fn par_ranges<F: Fn(usize, usize) + Sync>(enable: bool, total: usize, min_chunk: usize, align: usize, f: F) {
    fn call<F: Fn(usize, usize) + Sync>(d: *const (), a: usize, b: usize) { unsafe { (&*(d as *const F))(a, b) }; }
    par_ranges_raw(enable, total, min_chunk, align, call::<F>, std::ptr::from_ref(&f).cast());
}

fn rgba_row_bytes(width: u32) -> Result<usize, OcrError> {
    (width as usize).checked_mul(4).ok_or_else(|| OcrError::InvalidImage("row size overflow".into()))
}

impl<'a> ImageRef<'a> {
    /// `stride` is bytes per row (at least `width * 4`).
    pub fn new(data: &'a [u8], width: u32, height: u32, stride: usize) -> Result<Self, OcrError> {
        if width == 0 || height == 0 {
            return Err(OcrError::InvalidImage("empty image".into()));
        }
        let row_bytes = rgba_row_bytes(width)?;
        if stride < row_bytes {
            return Err(OcrError::InvalidImage(format!("stride {stride} < width*4")));
        }
        let need = (height as usize - 1)
            .checked_mul(stride)
            .and_then(|offset| offset.checked_add(row_bytes))
            .ok_or_else(|| OcrError::InvalidImage("image size overflow".into()))?;
        if data.len() < need {
            return Err(OcrError::InvalidImage(format!("buffer is {} bytes, need {need}", data.len())));
        }
        Ok(ImageRef { data, width, height, stride })
    }

    pub fn width(&self) -> u32 {
        self.width
    }
    pub fn height(&self) -> u32 {
        self.height
    }
    pub fn stride(&self) -> usize {
        self.stride
    }
    /// Raw bytes, starting at the first pixel. Rows are `stride` apart.
    pub fn data(&self) -> &'a [u8] {
        self.data
    }

    #[inline]
    pub fn row(&self, y: u32) -> &'a [u8] {
        let o = y as usize * self.stride;
        &self.data[o..o + self.width as usize * 4]
    }

    /// Zero-copy sub-image. The rectangle is clamped to the image.
    pub fn crop(&self, r: PixelRect) -> ImageRef<'a> {
        let x = r.x.min(self.width - 1);
        let y = r.y.min(self.height - 1);
        let w = r.width.min(self.width - x).max(1);
        let h = r.height.min(self.height - y).max(1);
        let o = y as usize * self.stride + x as usize * 4;
        let end = o + (h as usize - 1) * self.stride + w as usize * 4;
        ImageRef { data: &self.data[o..end], width: w, height: h, stride: self.stride }
    }

    /// Opaque RGB of a pixel, alpha composited over white.
    #[inline]
    pub fn rgb(&self, x: u32, y: u32) -> [u8; 3] {
        let o = y as usize * self.stride + x as usize * 4;
        let p = &self.data[o..o + 4];
        if p[3] == 255 {
            [p[0], p[1], p[2]]
        } else {
            let a = p[3] as u32;
            let f = |c: u8| ((c as u32 * a + 255 * (255 - a)) / 255) as u8;
            [f(p[0]), f(p[1]), f(p[2])]
        }
    }

    /// Bilinear sample of RGB at a fractional position (pixel centres at +0.5).
    #[cfg(feature = "paddle")]
    #[inline]
    pub(crate) fn sample(&self, x: f32, y: f32) -> [f32; 3] {
        let fx = (x - 0.5).clamp(0.0, (self.width - 1) as f32);
        let fy = (y - 0.5).clamp(0.0, (self.height - 1) as f32);
        let x0 = (fx as u32).min(self.width - 1);
        let y0 = (fy as u32).min(self.height - 1);
        let x1 = (x0 + 1).min(self.width - 1);
        let y1 = (y0 + 1).min(self.height - 1);
        let tx = fx - x0 as f32;
        let ty = fy - y0 as f32;
        let p00 = self.rgb(x0, y0);
        let p10 = self.rgb(x1, y0);
        let p01 = self.rgb(x0, y1);
        let p11 = self.rgb(x1, y1);
        let mut out = [0f32; 3];
        for c in 0..3 {
            let top = p00[c] as f32 * (1.0 - tx) + p10[c] as f32 * tx;
            let bot = p01[c] as f32 * (1.0 - tx) + p11[c] as f32 * tx;
            out[c] = top * (1.0 - ty) + bot * ty;
        }
        out
    }

    #[cfg(feature = "paddle")]
    #[cold] #[inline(never)]
    fn resize_row_slow(&self, plan: &ResizePlan, oy: usize, x0_out: usize, x1_out: usize, dst: &mut [[u8; 3]]) {
        match plan {
            ResizePlan::Down { sy, x_bounds } => {
                let (y0u, y1u) = box_span(oy, *sy, self.height);
                for (out, &(bx0, bx1)) in dst.iter_mut().zip(&x_bounds[x0_out..x1_out]) {
                    let mut a = [0u32; 3];
                    for y in y0u..y1u {
                        for x in bx0..bx1 { let p = self.rgb(x as u32, y as u32); for c in 0..3 { a[c] += p[c] as u32; } }
                    }
                    *out = div_box(a, (bx1 - bx0) * (y1u - y0u)).map(|v| v as u8);
                }
            }
            ResizePlan::Up { sy, x0, x1, tx } => {
                let (y0, y1, ty) = up_coord(oy, *sy, self.height);
                let omt_y = 1.0 - ty;
                for (out, ox) in dst.iter_mut().zip(x0_out..x1_out) {
                    let (txv, omt_x) = (tx[ox], 1.0 - tx[ox]);
                    let (p00, p10, p01, p11) = (self.rgb(x0[ox], y0), self.rgb(x1[ox], y0), self.rgb(x0[ox], y1), self.rgb(x1[ox], y1));
                    *out = std::array::from_fn(|c| ((p00[c] as f32 * omt_x + p10[c] as f32 * txv) * omt_y + (p01[c] as f32 * omt_x + p11[c] as f32 * txv) * ty) as u8);
                }
            }
        }
    }

    #[cfg(feature = "paddle")]
    #[inline]
    fn box_avg(rsum: &[[u32; 4]], bx0: usize, bx1: usize, sx0: usize, dy: usize) -> [usize; 3] {
        let mut a = [0u32; 3];
        for px in &rsum[bx0 - sx0..bx1 - sx0] { for c in 0..3 { a[c] += px[c]; } }
        div_box(a, (bx1 - bx0) * dy)
    }

    #[cfg(feature = "paddle")]
    fn down_opaque_row<'s>(&self, plan: &ResizePlan, oy: usize, x0_out: usize, x1_out: usize, row_sum: &'s mut Vec<[u32; 4]>) -> Option<(usize, usize, &'s [[u32; 4]])> {
        let ResizePlan::Down { sy, x_bounds } = plan else { return None };
        let (y0u, y1u) = box_span(oy, *sy, self.height);
        let (dy, sx0, sx1) = (y1u - y0u, x_bounds[x0_out].0, x_bounds[x1_out - 1].1);
        let span = sx1 - sx0;
        if dy > 8 { return None; }
        let mut rows = [&[][..]; 8];
        for (ri, y) in (y0u..y1u).enumerate() { let b = y * self.stride + sx0 * 4; rows[ri] = &self.data[b..b + span * 4]; }
        row_sum.resize(span, [0; 4]);
        crate::simd_img::accumulate_rgba_rows_if_opaque(&rows[..dy], span, &mut row_sum[..span]).then_some((sx0, dy, &row_sum[..span]))
    }

    /// Resize to `w` x `h` RGB (area average when shrinking, bilinear when growing).
    #[cfg(feature = "paddle")]
    #[inline(never)]
    pub(crate) fn resize_rgb(&self, w: u32, h: u32) -> Vec<[u8; 3]> {
        let (nw, nh) = (w as usize, h as usize);
        let mut out = vec![[0u8; 3]; nw.checked_mul(nh).expect("resize dimensions overflow")];
        if !out.is_empty() {
            let (plan, mut row_sum) = (ResizePlan::new(self.width, self.height, nw, nh), Vec::new());
            for (oy, row) in out.chunks_exact_mut(nw).enumerate() {
                if let (ResizePlan::Down { x_bounds, .. }, Some((sx0, dy, rsum))) = (&plan, self.down_opaque_row(&plan, oy, 0, nw, &mut row_sum)) {
                    for (dst, &(bx0, bx1)) in row.iter_mut().zip(x_bounds) { *dst = Self::box_avg(rsum, bx0, bx1, sx0, dy).map(|v| v as u8); }
                } else {
                    self.resize_row_slow(&plan, oy, 0, nw, row);
                }
            }
        }
        out
    }

    /// Resized & ImageNet-BGR-LUT-normalized NHWC row slice `x0_out..x1_out` of row `oy`
    /// directly from `ImageRef` (bit-exact `as u8` before LUT; zero intermediate `rgb` buffer).
    #[cfg(feature = "paddle")]
    #[inline(never)] #[allow(clippy::too_many_arguments)]
    pub(crate) fn resize_bgr_nhwc_row_range(&self, plan: &ResizePlan, oy: usize, x0_out: usize, x1_out: usize, lut: &[[f32; 256]; 3], out_bgr: &mut [f32], row_sum_scratch: &mut Vec<[u32; 4]>) {
        if x0_out >= x1_out { return; }
        match plan {
            ResizePlan::Down { x_bounds, .. } => {
                if let Some((sx0, dy, rsum)) = self.down_opaque_row(plan, oy, x0_out, x1_out, row_sum_scratch) {
                    for (dst, &(bx0, bx1)) in out_bgr[..(x1_out - x0_out) * 3].as_chunks_mut::<3>().0.iter_mut().zip(&x_bounds[x0_out..x1_out]) {
                        let [r, g, b] = Self::box_avg(rsum, bx0, bx1, sx0, dy);
                        *dst = [lut[0][b], lut[1][g], lut[2][r]];
                    }
                    return;
                }
            }
            ResizePlan::Up { sy, x0, x1, tx } => {
                let (y0, y1, ty) = up_coord(oy, *sy, self.height);
                if crate::simd_img::resize_up_rgba_to_bgr_if_opaque(
                    self.row(y0), self.row(y1), &x0[x0_out..x1_out], &x1[x0_out..x1_out], &tx[x0_out..x1_out], ty, lut, out_bgr,
                ) { return; }
            }
        }
        let (mut tmp, mut cx) = ([[0u8; 3]; 256], x0_out);
        while cx < x1_out {
            let len = (x1_out - cx).min(tmp.len());
            self.resize_row_slow(plan, oy, cx, cx + len, &mut tmp[..len]);
            let base = (cx - x0_out) * 3;
            for (dst, &[r, g, b]) in out_bgr[base..base + len * 3].as_chunks_mut::<3>().0.iter_mut().zip(&tmp[..len]) {
                *dst = [lut[0][b as usize], lut[1][g as usize], lut[2][r as usize]];
            }
            cx += len;
        }
    }

    pub fn to_owned(&self) -> OwnedImage {
        let mut data = Vec::with_capacity(self.width as usize * self.height as usize * 4);
        for y in 0..self.height {
            data.extend_from_slice(self.row(y));
        }
        OwnedImage { data, width: self.width, height: self.height }
    }

    /// 8-bit luminance (bit-exact AVX2 fast path + portable scalar fallback).
    pub fn to_gray(&self) -> GrayImage {
        let (w, h) = (self.width as usize, self.height as usize);
        let mut data = vec![0u8; w * h];
        let dst_addr = data.as_mut_ptr() as usize;
        par_ranges(w * h >= 262_144, h, 32, 1, |y0, y1| {
            for y in y0..y1 {
                rgba_to_gray_row(self.row(y as u32), unsafe { std::slice::from_raw_parts_mut((dst_addr as *mut u8).add(y * w), w) });
            }
        });
        GrayImage { width: self.width, height: self.height, data }
    }
}

/// An owned, tightly packed RGBA8 image.
#[derive(Clone, Debug)]
pub struct OwnedImage {
    pub data: Vec<u8>,
    pub width: u32,
    pub height: u32,
}

impl OwnedImage {
    pub fn new(data: Vec<u8>, width: u32, height: u32) -> Result<Self, OcrError> {
        ImageRef::new(&data, width, height, rgba_row_bytes(width)?)?;
        Ok(OwnedImage { data, width, height })
    }

    /// Panics if the public fields no longer describe a valid RGBA image.
    pub fn as_ref(&self) -> ImageRef<'_> {
        rgba_row_bytes(self.width)
            .and_then(|stride| ImageRef::new(&self.data, self.width, self.height, stride))
            .expect("invalid OwnedImage")
    }

    /// Rotate clockwise by `quarter_turns` * 90 degrees.
    pub fn rotate(&self, quarter_turns: u32) -> OwnedImage {
        let (w, h) = (self.width as usize, self.height as usize);
        let q = quarter_turns % 4;
        if q == 0 {
            return self.clone();
        }
        let (nw, nh) = if q % 2 == 1 { (h, w) } else { (w, h) };
        let mut out = vec![0u8; nw * nh * 4];
        for y in 0..h {
            for x in 0..w {
                let (nx, ny) = match q {
                    1 => (h - 1 - y, x),
                    2 => (w - 1 - x, h - 1 - y),
                    _ => (y, w - 1 - x),
                };
                let s = (y * w + x) * 4;
                let d = (ny * nw + nx) * 4;
                out[d..d + 4].copy_from_slice(&self.data[s..s + 4]);
            }
        }
        OwnedImage { data: out, width: nw as u32, height: nh as u32 }
    }
}

/// 8-bit grayscale image.
#[derive(Clone, Debug)]
pub struct GrayImage {
    pub width: u32,
    pub height: u32,
    pub data: Vec<u8>,
}

impl GrayImage {
    pub(crate) fn valid_dimensions(&self) -> bool {
        self.width != 0 && self.height != 0 && u64::from(self.width) * u64::from(self.height) <= self.data.len() as u64
    }

    /// Whether the image is blank paper, so a recogniser has nothing to read.
    ///
    /// Conservative by design: anything that could be text keeps the image
    /// (see Marks::could_be_text); when in doubt it says "not blank". Measured
    /// against the image's own noise, so faint, small, light-grey and
    /// light-coloured marks (pencil, a footnote, a page number, a light stamp,
    /// show-through from the back of the leaf) all keep it. Only dust, specks
    /// and faint paper stains, alone on the page, make it blank.
    ///
    /// px_per_mm: the image's resolution (a guess on the low side is safe).
    pub fn is_blank(&self, px_per_mm: f32) -> bool {
        match self.marks_inner(px_per_mm, true) {
            Some(m) => !m.could_be_text(),
            None => false,
        }
    }

    /// Everything that stands out from the paper, at half resolution.
    pub fn marks(&self, px_per_mm: f32) -> Option<Marks> {
        self.marks_inner(px_per_mm, false)
    }

    fn marks_inner(&self, px_per_mm: f32, early_exit: bool) -> Option<Marks> {
        let (w, h) = (self.width as usize, self.height as usize);
        if w < 64 || h < 64 || !self.valid_dimensions() || px_per_mm.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater) {
            return None;
        }
        // Halve the resolution (2x2 mean) fused per 16-row strip with 16x16 local background mean
        // so `half` stays hot in L1d/L2 while computing `bg` (100% bit-exact).
        let (hw, hh) = (w / 2, h / 2);
        const B: usize = 16;
        let (bw, bh) = (hw.div_ceil(B), hh.div_ceil(B));
        let total = hw * hh;
        let mut half = vec![0u8; total];
        let mut bg = vec![0f32; bw * bh];
        let can_par = total >= 131_072;
        let (half_addr, bg_addr) = (half.as_mut_ptr() as usize, bg.as_mut_ptr() as usize);
        par_ranges(can_par, bh, 2, 1, |by0, by1| {
            for by in by0..by1 {
                let (y0, y1) = (by * B, ((by + 1) * B).min(hh));
                for y in y0..y1 {
                    let dst = unsafe { std::slice::from_raw_parts_mut((half_addr as *mut u8).add(y * hw), hw) };
                    downsample2x2_row(&self.data[2 * y * w..2 * y * w + 2 * hw], &self.data[(2 * y + 1) * w..(2 * y + 1) * w + 2 * hw], dst);
                }
                for bx in 0..bw {
                    let ((x0, x1), mut s) = ((bx * B, ((bx + 1) * B).min(hw)), 0u32);
                    for y in y0..y1 { s += unsafe { std::slice::from_raw_parts((half_addr as *const u8).add(y * hw + x0), x1 - x0) }.iter().map(|&v| v as u32).sum::<u32>(); }
                    unsafe { *(bg_addr as *mut f32).add(by * bw + bx) = s as f32 / ((x1 - x0) * (y1 - y0)) as f32 };
                }
            }
        });

        let mut diff = vec![0f32; total];
        let diff_addr = diff.as_mut_ptr() as usize;
        par_ranges(can_par, hh, 16, 1, |ry0, ry1| {
            for y in ry0..ry1 {
                let fy = ((y as f32 + 0.5) / B as f32 - 0.5).clamp(0.0, (bh - 1) as f32);
                let (y0, y1) = ((fy as usize).min(bh - 1), ((fy as usize).min(bh - 1) + 1).min(bh - 1));
                let drow = unsafe { std::slice::from_raw_parts_mut((diff_addr as *mut f32).add(y * hw), hw) };
                crate::simd_img::marks_diff_row(&half[y * hw..(y + 1) * hw], &bg[y0 * bw..(y0 + 1) * bw], &bg[y1 * bw..(y1 + 1) * bw], fy - y0 as f32, drow);
            }
        });
        // Noise: median absolute deviation from the background, as a sigma.
        let mut sample: Vec<f32> = diff.iter().step_by(7).map(|d| d.abs()).collect();
        let mid = sample.len() / 2;
        let mad = *sample.select_nth_unstable_by(mid, |a, b| a.partial_cmp(b).unwrap()).1;
        let sigma = (mad * 1.4826).max(0.5);
        // Ink: 4 sigma from the paper and at least 6 levels.
        let thr = (4.0 * sigma).max(6.0);
        let mut ink = vec![0u8; total];
        let ink_addr = ink.as_mut_ptr() as usize;
        par_ranges(can_par, total, 16_384, 16, |start, end| {
            crate::simd_img::gt_mask_f32::<true, true>(&diff[start..end], thr, unsafe { std::slice::from_raw_parts_mut((ink_addr as *mut u8).add(start), end - start) });
        });
        let mm = px_per_mm / 2.0; // half-resolution pixels per mm
        let mut marks = Vec::new();
        let mut stack = Vec::new();
        let edge = (hw as f32 * 0.02).max(2.0) as usize;
        let mut inner_count = 0usize;
        let mut idx = 0usize;
        while idx < total {
            idx = crate::simd_img::find_next_nonzero_u8(&ink, idx);
            if idx >= total {
                break;
            }
            let start = idx;
            idx += 1;
            let (mut x0, mut y0, mut x1, mut y1) = (usize::MAX, usize::MAX, 0, 0);
            let (mut n, mut peak) = (0usize, 0f32);
            crate::simd_img::flood_component_8(&mut ink, hw, hh, start, &mut stack, |x, y, i| {
                n += 1;
                peak = peak.max(diff[i].abs());
                x0 = x0.min(x);
                x1 = x1.max(x);
                y0 = y0.min(y);
                y1 = y1.max(y);
            });
            let size = (x1 - x0 + 1).max(y1 - y0 + 1) as f32 / mm;
            // Smaller than 0.3 mm: dust and noise, never part of legible text.
            if size < 0.3 {
                continue;
            }
            let in_margin = x1 < edge || y1 < edge || x0 + edge >= hw || y0 + edge >= hh;
            let mark = Mark {
                x0: x0 as f32 / mm,
                y0: y0 as f32 / mm,
                x1: (x1 + 1) as f32 / mm,
                y1: (y1 + 1) as f32 / mm,
                pixels: n,
                contrast: peak,
                in_margin,
            };
            // Every clause in `Marks::could_be_text` is monotone in non-margin marks: once any
            // single-mark or count threshold trips, `is_blank` is guaranteed `false`.
            let done = early_exit && !in_margin && {
                inner_count += 1;
                inner_count >= 24 || mark.alone_could_be_text()
            };
            marks.push(mark);
            if done {
                break;
            }
        }
        Some(Marks { marks, sigma })
    }
}

/// A connected mark that stands out from the paper. Coordinates in mm.
#[derive(Clone, Debug)]
pub struct Mark {
    pub x0: f32,
    pub y0: f32,
    pub x1: f32,
    pub y1: f32,
    /// Its size in half-resolution pixels.
    pub pixels: usize,
    /// Largest difference from the paper, in grey levels.
    pub contrast: f32,
    /// It lies in the outer 2% of the image (scanner edges, frames).
    pub in_margin: bool,
}

impl Mark {
    pub fn size(&self) -> f32 {
        (self.x1 - self.x0).max(self.y1 - self.y0)
    }

    fn alone_could_be_text(&self) -> bool {
        let s = self.size();
        s >= 25.0 || (s >= 0.8 && self.contrast >= 20.0) || (s >= 1.2 && self.contrast >= 12.0)
    }
}

/// The marks on an image (see GrayImage::marks).
#[derive(Clone, Debug)]
pub struct Marks {
    pub marks: Vec<Mark>,
    /// Paper noise, in grey levels.
    pub sigma: f32,
}

impl Marks {
    /// Whether anything here could be text. True when any of:
    /// - a mark 0.8 mm or larger with 20 grey levels (8%) of contrast or more,
    ///   or 1.2 mm or larger with 12 levels (5%): one letter of 6 pt type is
    ///   about 1 mm, a lone page number digit 2 mm;
    /// - two marks of 0.6 mm or more side by side, about the same height and
    ///   8 levels of contrast or more (the letters of a faint word, the digits
    ///   of a faint page number; Vision reads a word at 10 levels);
    /// - many marks (show-through, a texture, a picture): the recogniser
    ///   decides;
    /// - anything 25 mm or larger inside the page: a picture, a frame, a rule.
    ///
    /// Marks in the outer 2% of the image (scanner edges) don't count. What is
    /// left out: dust and specks under 0.8 mm, and lone marks fainter than 5%
    /// (under 1.2 mm: 8%), which on scans are paper stains.
    pub fn could_be_text(&self) -> bool {
        let inner: Vec<&Mark> = self.marks.iter().filter(|m| !m.in_margin).collect();
        if inner.len() >= 24 || inner.iter().any(|m| m.alone_could_be_text()) {
            return true;
        }
        let glyphs: Vec<&&Mark> = inner.iter().filter(|m| m.size() >= 0.6 && m.contrast >= 8.0).collect();
        for (i, a) in glyphs.iter().enumerate() {
            for b in &glyphs[i + 1..] {
                let (ha, hb) = (a.y1 - a.y0, b.y1 - b.y0);
                let similar = ha.max(hb) <= 2.0 * ha.min(hb).max(0.3);
                let gap = (a.x0.max(b.x0) - a.x1.min(b.x1)).max(0.0);
                let overlap_y = a.y1.min(b.y1) - a.y0.max(b.y0);
                if similar && gap <= 1.5 * ha.max(hb) && overlap_y > 0.3 * ha.min(hb) {
                    return true;
                }
            }
        }
        false
    }
}

impl GrayImage {
    #[inline]
    pub fn get(&self, x: u32, y: u32) -> u8 {
        self.data[y as usize * self.width as usize + x as usize]
    }

    #[inline]
    pub fn sample(&self, x: f32, y: f32) -> f32 {
        let fx = (x - 0.5).clamp(0.0, (self.width - 1) as f32);
        let fy = (y - 0.5).clamp(0.0, (self.height - 1) as f32);
        let x0 = (fx as u32).min(self.width - 1);
        let y0 = (fy as u32).min(self.height - 1);
        let x1 = (x0 + 1).min(self.width - 1);
        let y1 = (y0 + 1).min(self.height - 1);
        let tx = fx - x0 as f32;
        let ty = fy - y0 as f32;
        let top = self.get(x0, y0) as f32 * (1.0 - tx) + self.get(x1, y0) as f32 * tx;
        let bot = self.get(x0, y1) as f32 * (1.0 - tx) + self.get(x1, y1) as f32 * tx;
        top * (1.0 - ty) + bot * ty
    }
}

// ---------- Bit-exact scalar + AVX2 image kernels ----------

#[inline]
fn rgba_to_gray_row(src: &[u8], dst: &mut [u8]) {
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") { unsafe { rgba_to_gray_row_avx2(src, dst) }; return; }
    rgba_to_gray_row_scalar(src, dst);
}

#[inline(never)]
pub(crate) fn rgba_to_gray_row_scalar(src: &[u8], dst: &mut [u8]) {
    for (x, out) in dst.iter_mut().enumerate() {
        let (r, g, b, a) = (src[x * 4] as u32, src[x * 4 + 1] as u32, src[x * 4 + 2] as u32, src[x * 4 + 3] as u32);
        let (r, g, b) = if a == 255 { (r, g, b) } else { let inv = 255 * (255 - a); ((r * a + inv) / 255, (g * a + inv) / 255, (b * a + inv) / 255) };
        *out = ((r * 77 + g * 150 + b * 29) >> 8) as u8;
    }
}

#[cfg(target_arch = "x86_64")]
#[inline(never)] #[target_feature(enable = "avx2")]
pub(crate) unsafe fn rgba_to_gray_row_avx2(src: &[u8], dst: &mut [u8]) {
    use std::arch::x86_64::*;
    let (w, sp, dp, mut x) = (dst.len(), src.as_ptr(), dst.as_mut_ptr(), 0usize);
    let (mask_ff, alpha_mask) = (_mm256_set1_epi32(0xff), _mm256_set1_epi32(0xff00_0000u32 as i32));
    let (c77, c150, c29) = (_mm256_set1_epi32(77), _mm256_set1_epi32(150), _mm256_set1_epi32(29));
    while x + 8 <= w {
        let px = unsafe { _mm256_loadu_si256(sp.add(x * 4) as *const __m256i) };
        if _mm256_movemask_epi8(_mm256_cmpeq_epi32(_mm256_and_si256(px, alpha_mask), alpha_mask)) == -1 {
            let (r, g, b) = (_mm256_and_si256(px, mask_ff), _mm256_and_si256(_mm256_srli_epi32(px, 8), mask_ff), _mm256_and_si256(_mm256_srli_epi32(px, 16), mask_ff));
            let y = _mm256_add_epi32(_mm256_add_epi32(_mm256_mullo_epi32(r, c77), _mm256_mullo_epi32(g, c150)), _mm256_mullo_epi32(b, c29));
            unsafe { crate::simd_img::store_u32x8_as_u8x8(_mm256_srli_epi32(y, 8), dp.add(x)) };
        } else { rgba_to_gray_row_scalar(&src[x * 4..(x + 8) * 4], &mut dst[x..x + 8]); }
        x += 8;
    }
    if x < w { rgba_to_gray_row_scalar(&src[x * 4..w * 4], &mut dst[x..w]); }
}

#[inline]
fn downsample2x2_row(r0: &[u8], r1: &[u8], dst: &mut [u8]) {
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") { unsafe { downsample2x2_row_avx2(r0, r1, dst) }; return; }
    downsample2x2_row_scalar(r0, r1, dst);
}

#[inline(never)]
pub(crate) fn downsample2x2_row_scalar(r0: &[u8], r1: &[u8], dst: &mut [u8]) {
    for (x, out) in dst.iter_mut().enumerate() {
        *out = ((r0[2 * x] as u32 + r0[2 * x + 1] as u32 + r1[2 * x] as u32 + r1[2 * x + 1] as u32) >> 2) as u8;
    }
}

#[cfg(target_arch = "x86_64")]
#[inline(never)] #[target_feature(enable = "avx2")]
pub(crate) unsafe fn downsample2x2_row_avx2(r0: &[u8], r1: &[u8], dst: &mut [u8]) {
    use std::arch::x86_64::*;
    let (hw, p0, p1, dp, ones, mut x) = (dst.len(), r0.as_ptr(), r1.as_ptr(), dst.as_mut_ptr(), _mm256_set1_epi8(1), 0usize);
    while x + 16 <= hw {
        let s0 = _mm256_maddubs_epi16(unsafe { _mm256_loadu_si256(p0.add(2 * x) as *const __m256i) }, ones);
        let s1 = _mm256_maddubs_epi16(unsafe { _mm256_loadu_si256(p1.add(2 * x) as *const __m256i) }, ones);
        let avg = _mm256_srli_epi16(_mm256_add_epi16(s0, s1), 2);
        let ordered = _mm256_permute4x64_epi64(_mm256_packus_epi16(avg, avg), 0xD8);
        unsafe { _mm_storeu_si128(dp.add(x) as *mut __m128i, _mm256_castsi256_si128(ordered)) };
        x += 16;
    }
    if x < hw { downsample2x2_row_scalar(&r0[2 * x..2 * hw], &r1[2 * x..2 * hw], &mut dst[x..hw]); }
}
