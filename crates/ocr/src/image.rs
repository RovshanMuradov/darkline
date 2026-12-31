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
    let mut table = [0; 33];
    let mut n = 1;
    while n < table.len() {
        table[n] = (1u64 << 32).div_ceil(n as u64);
        n += 1;
    }
    table
};

/// Precomputed horizontal sampling plan for zero-`rgb` direct-resize stem execution.
#[cfg(feature = "paddle")]
pub(crate) enum ResizePlan {
    Down { sy: f32, x_bounds: Vec<(usize, usize)> },
    Up { sy: f32, x: crate::simd_img::BilerpAxis },
}

#[cfg(feature = "paddle")]
impl ResizePlan {
    pub(crate) fn new(src_w: u32, src_h: u32, dst_w: usize, dst_h: usize) -> Self {
        let sx = src_w as f32 / dst_w as f32;
        let sy = src_h as f32 / dst_h as f32;
        if sx > 1.0 || sy > 1.0 {
            let x_bounds = (0..dst_w)
                .map(|ox| {
                    let x0 = ((ox as f32 * sx) as u32).min(src_w - 1);
                    let x1 = (((ox + 1) as f32 * sx).ceil() as u32).clamp(x0 + 1, src_w);
                    (x0 as usize, x1 as usize)
                })
                .collect();
            ResizePlan::Down { sy, x_bounds }
        } else {
            ResizePlan::Up { sy, x: crate::simd_img::BilerpAxis::new(dst_w, src_w as usize, sx) }
        }
    }
}

#[cfg(feature = "paddle")]
#[inline]
fn div_box_u8(a0: u32, a1: u32, a2: u32, n: usize) -> [u8; 3] {
    if n <= 32 {
        let rc = RECIP_LUT[n];
        [((a0 as u64 * rc) >> 32) as u8, ((a1 as u64 * rc) >> 32) as u8, ((a2 as u64 * rc) >> 32) as u8]
    } else {
        let nu = n as u32;
        [(a0 / nu) as u8, (a1 / nu) as u8, (a2 / nu) as u8]
    }
}

/// Run `f(start, end)` across `0..total` in parallel when an active pool is idle and `enable` is true.
fn par_ranges(enable: bool, total: usize, min_chunk: usize, align: usize, f: impl Fn(usize, usize) + Sync) {
    #[cfg(all(feature = "paddle", not(target_arch = "wasm32")))]
    if enable
        && let Some(pool) = crate::native::pool::active_pool()
        && pool.num_threads() > 1
    {
        let mut chunk = total.div_ceil(pool.num_threads() * 2).max(min_chunk);
        if align > 1 {
            chunk = chunk.div_ceil(align) * align;
        }
        pool.try_par_for(total.div_ceil(chunk), |_tid, ci| {
            let start = ci * chunk;
            f(start, (start + chunk).min(total));
        });
        return;
    }
    let _ = (enable, min_chunk, align);
    f(0, total);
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
        let omt_x = 1.0 - tx;
        let omt_y = 1.0 - ty;
        let o0 = y0 as usize * self.stride;
        let o1 = y1 as usize * self.stride;
        let x0b = x0 as usize * 4;
        let x1b = x1 as usize * 4;
        let d = self.data;
        let a00 = d[o0 + x0b + 3];
        let a10 = d[o0 + x1b + 3];
        let a01 = d[o1 + x0b + 3];
        let a11 = d[o1 + x1b + 3];
        let (p00, p10, p01, p11) = if (a00 & a10 & a01 & a11) == 255 {
            (
                [d[o0 + x0b], d[o0 + x0b + 1], d[o0 + x0b + 2]],
                [d[o0 + x1b], d[o0 + x1b + 1], d[o0 + x1b + 2]],
                [d[o1 + x0b], d[o1 + x0b + 1], d[o1 + x0b + 2]],
                [d[o1 + x1b], d[o1 + x1b + 1], d[o1 + x1b + 2]],
            )
        } else {
            (self.rgb(x0, y0), self.rgb(x1, y0), self.rgb(x0, y1), self.rgb(x1, y1))
        };
        [
            (p00[0] as f32 * omt_x + p10[0] as f32 * tx) * omt_y + (p01[0] as f32 * omt_x + p11[0] as f32 * tx) * ty,
            (p00[1] as f32 * omt_x + p10[1] as f32 * tx) * omt_y + (p01[1] as f32 * omt_x + p11[1] as f32 * tx) * ty,
            (p00[2] as f32 * omt_x + p10[2] as f32 * tx) * omt_y + (p01[2] as f32 * omt_x + p11[2] as f32 * tx) * ty,
        ]
    }

    #[cfg(feature = "paddle")]
    #[allow(clippy::too_many_arguments)]
    fn resize_down_row(
        &self,
        sy: f32,
        x_bounds: &[(usize, usize)],
        oy: usize,
        x0_out: usize,
        x1_out: usize,
        row_sum_scratch: &mut Vec<[u32; 4]>,
        mut emit: impl FnMut(usize, [u8; 3]),
    ) {
        let y0 = ((oy as f32 * sy) as u32).min(self.height - 1);
        let y1 = (((oy + 1) as f32 * sy).ceil() as u32).clamp(y0 + 1, self.height);
        let (y0u, y1u, dy) = (y0 as usize, y1 as usize, (y1 - y0) as usize);
        let (sx0, sx1) = (x_bounds[x0_out].0, x_bounds[x1_out - 1].1);
        let src_span = sx1 - sx0;

        let mut row_slices = [&[][..]; 8];
        let all_opaque = dy <= 8 && (y0u..y1u).enumerate().all(|(ri, y)| {
            let base = y * self.stride + sx0 * 4;
            let s = &self.data[base..base + src_span * 4];
            row_slices[ri] = s;
            crate::simd_img::rgba_row_is_opaque(s, src_span)
        });

        if all_opaque {
            row_sum_scratch.resize(src_span, [0u32; 4]);
            let rsum = &mut row_sum_scratch[..src_span];
            crate::simd_img::accumulate_rgba_rows_rgb(&row_slices[..dy], src_span, rsum);
            for (i, &(bx0, bx1)) in x_bounds[x0_out..x1_out].iter().enumerate() {
                let (mut a0, mut a1, mut a2) = (0u32, 0u32, 0u32);
                for px in &rsum[(bx0 - sx0)..(bx1 - sx0)] {
                    a0 += px[0];
                    a1 += px[1];
                    a2 += px[2];
                }
                emit(i, div_box_u8(a0, a1, a2, (bx1 - bx0) * dy));
            }
        } else {
            for (i, &(bx0, bx1)) in x_bounds[x0_out..x1_out].iter().enumerate() {
                let (mut a0, mut a1, mut a2) = (0u32, 0u32, 0u32);
                for y in y0u..y1u {
                    for x in bx0..bx1 {
                        let [r, g, b] = self.rgb(x as u32, y as u32);
                        a0 += r as u32;
                        a1 += g as u32;
                        a2 += b as u32;
                    }
                }
                emit(i, div_box_u8(a0, a1, a2, (bx1 - bx0) * dy));
            }
        }
    }

    #[cfg(feature = "paddle")]
    fn resize_up_row_scalar(
        &self,
        x: &crate::simd_img::BilerpAxis,
        (y0, y1, ty): (u32, u32, f32),
        x0_out: usize,
        x1_out: usize,
        mut emit: impl FnMut(usize, [u8; 3]),
    ) {
        let omt_y = 1.0 - ty;
        for (i, ox) in (x0_out..x1_out).enumerate() {
            let (x0, x1, tx) = (x.x0s[ox], x.x1s[ox], x.txs[ox]);
            let omt_x = 1.0 - tx;
            let (p00, p10, p01, p11) = (self.rgb(x0, y0), self.rgb(x1, y0), self.rgb(x0, y1), self.rgb(x1, y1));
            let mut px = [0u8; 3];
            for c in 0..3 {
                let top = p00[c] as f32 * omt_x + p10[c] as f32 * tx;
                let bot = p01[c] as f32 * omt_x + p11[c] as f32 * tx;
                px[c] = (top * omt_y + bot * ty) as u8;
            }
            emit(i, px);
        }
    }

    #[cfg(feature = "paddle")]
    #[inline]
    fn up_y_coords(&self, sy: f32, oy: usize) -> (u32, u32, f32) {
        let fy = ((oy as f32 + 0.5) * sy - 0.5).clamp(0.0, (self.height - 1) as f32);
        let y0 = (fy as u32).min(self.height - 1);
        (y0, (y0 + 1).min(self.height - 1), fy - y0 as f32)
    }

    /// Resize to `w` x `h` RGB (area average when shrinking, bilinear when growing).
    #[cfg(feature = "paddle")]
    pub(crate) fn resize_rgb(&self, w: u32, h: u32) -> Vec<[u8; 3]> {
        let (nw, nh) = (w as usize, h as usize);
        let mut out = vec![[0u8; 3]; nw.checked_mul(nh).expect("resize dimensions overflow")];
        if out.is_empty() {
            return out;
        }
        let plan = ResizePlan::new(self.width, self.height, nw, nh);
        let mut row_sum = Vec::new();
        for (oy, row) in out.chunks_exact_mut(nw).enumerate() {
            match &plan {
                ResizePlan::Down { sy, x_bounds } => {
                    self.resize_down_row(*sy, x_bounds, oy, 0, nw, &mut row_sum, |i, px| row[i] = px);
                }
                ResizePlan::Up { sy, x } => {
                    self.resize_up_row_scalar(x, self.up_y_coords(*sy, oy), 0, nw, |i, px| row[i] = px);
                }
            }
        }
        out
    }

    /// Compute resized & ImageNet-BGR-LUT-normalized NHWC row slice `x0_out..x1_out` of row `oy`
    /// directly from `ImageRef` into `out_bgr[(x1_out - x0_out) * 3]`, preserving bit-exact `as u8`
    /// truncation before LUT lookup (zero intermediate full-image `rgb` buffer!).
    #[cfg(feature = "paddle")]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn resize_bgr_nhwc_row_range(
        &self,
        plan: &ResizePlan,
        oy: usize,
        x0_out: usize,
        x1_out: usize,
        lut: &[[f32; 256]; 3],
        out_bgr: &mut [f32],
        row_sum_scratch: &mut Vec<[u32; 4]>,
    ) {
        if x0_out >= x1_out {
            return;
        }
        let write_bgr = |out: &mut [f32], i: usize, [r, g, b]: [u8; 3]| {
            let d = i * 3;
            out[d] = lut[0][b as usize];
            out[d + 1] = lut[1][g as usize];
            out[d + 2] = lut[2][r as usize];
        };
        match plan {
            ResizePlan::Down { sy, x_bounds } => {
                self.resize_down_row(*sy, x_bounds, oy, x0_out, x1_out, row_sum_scratch, |i, px| write_bgr(out_bgr, i, px));
            }
            ResizePlan::Up { sy, x } => {
                self.resize_up_row_scalar(x, self.up_y_coords(*sy, oy), x0_out, x1_out, |i, px| write_bgr(out_bgr, i, px));
            }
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
        #[cfg(target_arch = "x86_64")]
        let use_avx2 = is_x86_feature_detected!("avx2");
        let dst_addr = data.as_mut_ptr() as usize;
        par_ranges(w * h >= 262_144, h, 32, 1, |y0, y1| {
            for y in y0..y1 {
                let src_row = self.row(y as u32);
                let dst_row = unsafe { std::slice::from_raw_parts_mut((dst_addr as *mut u8).add(y * w), w) };
                #[cfg(target_arch = "x86_64")]
                if use_avx2 {
                    unsafe { rgba_to_gray_row_avx2(src_row, dst_row) };
                    continue;
                }
                rgba_to_gray_row_scalar(src_row, dst_row);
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
        // so `half` stays hot in L1d/L2 while computing `bg` (100% bit-exact!).
        let (hw, hh) = (w / 2, h / 2);
        const B: usize = 16;
        let (bw, bh) = (hw.div_ceil(B), hh.div_ceil(B));
        let total = hw * hh;
        let mut half = vec![0u8; total];
        let mut bg = vec![0f32; bw * bh];
        #[cfg(target_arch = "x86_64")]
        let use_avx2 = is_x86_feature_detected!("avx2");

        let do_block_row = |by: usize, half_ptr: *mut u8, bg_ptr: *mut f32| {
            let y0 = by * B;
            let y1 = ((by + 1) * B).min(hh);
            for y in y0..y1 {
                let (r0, r1) = (&self.data[2 * y * w..2 * y * w + 2 * hw], &self.data[(2 * y + 1) * w..(2 * y + 1) * w + 2 * hw]);
                let dst = unsafe { std::slice::from_raw_parts_mut(half_ptr.add(y * hw), hw) };
                #[cfg(target_arch = "x86_64")]
                if use_avx2 {
                    unsafe { downsample2x2_row_avx2(r0, r1, dst) };
                    continue;
                }
                downsample2x2_row_scalar(r0, r1, dst);
            }
            let dy = y1 - y0;
            for bx in 0..bw {
                let x0 = bx * B;
                let x1 = ((bx + 1) * B).min(hw);
                let dx = x1 - x0;
                let mut s = 0u32;
                for y in y0..y1 {
                    let slice = unsafe { std::slice::from_raw_parts(half_ptr.add(y * hw + x0), dx) };
                    s += slice.iter().map(|&v| v as u32).sum::<u32>();
                }
                unsafe { *bg_ptr.add(by * bw + bx) = s as f32 / (dx * dy) as f32 };
            }
        };

        let can_par = total >= 131_072;
        let (half_addr, bg_addr) = (half.as_mut_ptr() as usize, bg.as_mut_ptr() as usize);
        par_ranges(can_par, bh, 2, 1, |by0, by1| {
            for by in by0..by1 {
                do_block_row(by, half_addr as *mut u8, bg_addr as *mut f32);
            }
        });

        let x_axis = crate::simd_img::BilerpAxis::new(hw, bw, 1.0 / B as f32);
        let mut diff = vec![0f32; total];
        let diff_addr = diff.as_mut_ptr() as usize;
        par_ranges(can_par, hh, 16, 1, |ry0, ry1| {
            for y in ry0..ry1 {
                let fy = ((y as f32 + 0.5) / B as f32 - 0.5).clamp(0.0, (bh - 1) as f32);
                let y0 = (fy as usize).min(bh - 1);
                let y1 = (y0 + 1).min(bh - 1);
                let drow = unsafe { std::slice::from_raw_parts_mut((diff_addr as *mut f32).add(y * hw), hw) };
                crate::simd_img::marks_diff_row(
                    &half[y * hw..(y + 1) * hw], &bg[y0 * bw..(y0 + 1) * bw], &bg[y1 * bw..(y1 + 1) * bw],
                    &x_axis, fy - y0 as f32, drow,
                );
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
            let i_slice = unsafe { std::slice::from_raw_parts_mut((ink_addr as *mut u8).add(start), end - start) };
            crate::simd_img::gt_mask_f32::<true, true>(&diff[start..end], thr, i_slice);
        });
        let mm = px_per_mm / 2.0; // half-resolution pixels per mm
        let mut marks = Vec::new();
        let mut stack: Vec<(usize, usize)> = Vec::new();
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
            ink[start] = 0;
            stack.push((start % hw, start / hw));
            let (mut x0, mut y0, mut x1, mut y1) = (usize::MAX, usize::MAX, 0, 0);
            let (mut n, mut peak) = (0usize, 0f32);
            while let Some((x, y)) = stack.pop() {
                let i = y * hw + x;
                n += 1;
                peak = peak.max(diff[i].abs());
                x0 = x0.min(x);
                x1 = x1.max(x);
                y0 = y0.min(y);
                y1 = y1.max(y);
                if x > 0 && x + 1 < hw && y > 0 && y + 1 < hh {
                    for &(nx, ny, j) in &[
                        (x - 1, y - 1, i - hw - 1),
                        (x, y - 1, i - hw),
                        (x + 1, y - 1, i - hw + 1),
                        (x - 1, y, i - 1),
                        (x + 1, y, i + 1),
                        (x - 1, y + 1, i + hw - 1),
                        (x, y + 1, i + hw),
                        (x + 1, y + 1, i + hw + 1),
                    ] {
                        if ink[j] != 0 {
                            ink[j] = 0;
                            stack.push((nx, ny));
                        }
                    }
                } else {
                    let ny0 = y.saturating_sub(1);
                    let ny1 = (y + 1).min(hh - 1);
                    let nx0 = x.saturating_sub(1);
                    let nx1 = (x + 1).min(hw - 1);
                    for ny in ny0..=ny1 {
                        let row_off = ny * hw;
                        for nx in nx0..=nx1 {
                            let j = row_off + nx;
                            if ink[j] != 0 {
                                ink[j] = 0;
                                stack.push((nx, ny));
                            }
                        }
                    }
                }
            }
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
            let done = if early_exit && !in_margin {
                inner_count += 1;
                let ms = mark.size();
                inner_count >= 24
                    || ms >= 25.0
                    || (ms >= 0.8 && mark.contrast >= 20.0)
                    || (ms >= 1.2 && mark.contrast >= 12.0)
            } else {
                false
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
        let mut glyphs = Vec::new();
        for (i, m) in self.marks.iter().filter(|m| !m.in_margin).enumerate() {
            let size = m.size();
            if i + 1 >= 24
                || size >= 25.0
                || (size >= 0.8 && m.contrast >= 20.0)
                || (size >= 1.2 && m.contrast >= 12.0)
            {
                return true;
            }
            if size >= 0.6 && m.contrast >= 8.0 {
                glyphs.push(m);
            }
        }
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

pub(crate) fn rgba_to_gray_row_scalar(src: &[u8], dst: &mut [u8]) {
    for (x, out) in dst.iter_mut().enumerate() {
        let o = x * 4;
        let (r, g, b, a) = (src[o], src[o + 1], src[o + 2], src[o + 3]);
        let (r, g, b) = if a == 255 {
            (r as u32, g as u32, b as u32)
        } else {
            let a = a as u32;
            let inv = 255 * (255 - a);
            ((r as u32 * a + inv) / 255, (g as u32 * a + inv) / 255, (b as u32 * a + inv) / 255)
        };
        *out = ((r * 77 + g * 150 + b * 29) >> 8) as u8;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn rgba_to_gray_row_avx2(src: &[u8], dst: &mut [u8]) {
    use std::arch::x86_64::*;
    let w = dst.len();
    let sp = src.as_ptr();
    let dp = dst.as_mut_ptr();
    let mask_ff = _mm256_set1_epi32(0xff);
    let alpha_mask = _mm256_set1_epi32(0xff00_0000u32 as i32);
    let c77 = _mm256_set1_epi32(77);
    let c150 = _mm256_set1_epi32(150);
    let c29 = _mm256_set1_epi32(29);

    let mut x = 0usize;
    while x + 8 <= w {
        let px = unsafe { _mm256_loadu_si256(sp.add(x * 4) as *const __m256i) };
        let a_eq = _mm256_cmpeq_epi32(_mm256_and_si256(px, alpha_mask), alpha_mask);
        if _mm256_movemask_epi8(a_eq) == -1 {
            let r = _mm256_and_si256(px, mask_ff);
            let g = _mm256_and_si256(_mm256_srli_epi32(px, 8), mask_ff);
            let b = _mm256_and_si256(_mm256_srli_epi32(px, 16), mask_ff);
            let y = _mm256_add_epi32(
                _mm256_add_epi32(_mm256_mullo_epi32(r, c77), _mm256_mullo_epi32(g, c150)),
                _mm256_mullo_epi32(b, c29),
            );
            let y8 = _mm256_srli_epi32(y, 8);
            unsafe { crate::simd_img::store_u32x8_as_u8x8(y8, dp.add(x)) };
        } else {
            rgba_to_gray_row_scalar(&src[x * 4..(x + 8) * 4], &mut dst[x..x + 8]);
        }
        x += 8;
    }
    if x < w {
        rgba_to_gray_row_scalar(&src[x * 4..w * 4], &mut dst[x..w]);
    }
}

pub(crate) fn downsample2x2_row_scalar(r0: &[u8], r1: &[u8], dst: &mut [u8]) {
    for (x, out) in dst.iter_mut().enumerate() {
        let s = r0[2 * x] as u32 + r0[2 * x + 1] as u32 + r1[2 * x] as u32 + r1[2 * x + 1] as u32;
        *out = (s >> 2) as u8;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn downsample2x2_row_avx2(r0: &[u8], r1: &[u8], dst: &mut [u8]) {
    use std::arch::x86_64::*;
    let hw = dst.len();
    let p0 = r0.as_ptr();
    let p1 = r1.as_ptr();
    let dp = dst.as_mut_ptr();
    let ones = _mm256_set1_epi8(1);
    let mut x = 0usize;
    while x + 16 <= hw {
        let v0 = unsafe { _mm256_loadu_si256(p0.add(2 * x) as *const __m256i) };
        let v1 = unsafe { _mm256_loadu_si256(p1.add(2 * x) as *const __m256i) };
        // Adjacent unsigned byte pair sums in 16 x i16 (max 510)
        let s0 = _mm256_maddubs_epi16(v0, ones);
        let s1 = _mm256_maddubs_epi16(v1, ones);
        // 2x2 sum >> 2 (max 1020 -> 255)
        let avg = _mm256_srli_epi16(_mm256_add_epi16(s0, s1), 2);
        let packed = _mm256_packus_epi16(avg, avg);
        let ordered = _mm256_permute4x64_epi64(packed, 0xD8);
        unsafe {
            _mm_storeu_si128(dp.add(x) as *mut __m128i, _mm256_castsi256_si128(ordered));
        }
        x += 16;
    }
    if x < hw {
        downsample2x2_row_scalar(&r0[2 * x..2 * hw], &r1[2 * x..2 * hw], &mut dst[x..hw]);
    }
}
