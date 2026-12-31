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

/// Precomputed horizontal sampling plan for zero-`rgb` direct-resize stem execution.
#[cfg(feature = "paddle")]
#[allow(clippy::large_enum_variant)]
pub(crate) enum ResizePlan {
    Down {
        sy: f32,
        x_bounds: Vec<(usize, usize)>,
        recip_lut: [u64; 33],
    },
    Up {
        sy: f32,
        x0s: Vec<u32>,
        x1s: Vec<u32>,
        txs: Vec<f32>,
    },
}

#[cfg(feature = "paddle")]
impl ResizePlan {
    pub(crate) fn new(src_w: u32, src_h: u32, dst_w: usize, dst_h: usize) -> Self {
        let sx = src_w as f32 / dst_w as f32;
        let sy = src_h as f32 / dst_h as f32;
        if sx > 1.0 || sy > 1.0 {
            let mut x_bounds = Vec::with_capacity(dst_w);
            for ox in 0..dst_w {
                let x0 = (ox as f32 * sx) as u32;
                let x1 = (((ox + 1) as f32 * sx).ceil() as u32).clamp(x0 + 1, src_w);
                x_bounds.push((x0 as usize, x1 as usize));
            }
            let mut recip_lut = [0u64; 33];
            for (n, slot) in recip_lut.iter_mut().enumerate().skip(1) {
                *slot = (1u64 << 32).div_ceil(n as u64);
            }
            ResizePlan::Down { sy, x_bounds, recip_lut }
        } else {
            let mut x0s = Vec::with_capacity(dst_w);
            let mut x1s = Vec::with_capacity(dst_w);
            let mut txs = Vec::with_capacity(dst_w);
            let max_x = (src_w - 1) as f32;
            for ox in 0..dst_w {
                let fx = ((ox as f32 + 0.5) * sx - 0.5).clamp(0.0, max_x);
                let x0 = fx.floor() as u32;
                x0s.push(x0);
                x1s.push((x0 + 1).min(src_w - 1));
                txs.push(fx - x0 as f32);
            }
            ResizePlan::Up { sy, x0s, x1s, txs }
        }
    }
}

impl<'a> ImageRef<'a> {
    /// `stride` is bytes per row (at least `width * 4`).
    pub fn new(data: &'a [u8], width: u32, height: u32, stride: usize) -> Result<Self, OcrError> {
        if width == 0 || height == 0 {
            return Err(OcrError::InvalidImage("empty image".into()));
        }
        if stride < width as usize * 4 {
            return Err(OcrError::InvalidImage(format!("stride {stride} < width*4")));
        }
        let need = (height as usize - 1) * stride + width as usize * 4;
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
        let x0 = fx as u32;
        let y0 = fy as u32;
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

    /// Resize to `w` x `h` RGB (area average when shrinking, bilinear when growing),
    /// writing into `out` and using `pool` when available. Preserves exact `u8` truncation.
    #[cfg(feature = "paddle")]
    pub(crate) fn resize_rgb_into(
        &self,
        w: u32,
        h: u32,
        out: &mut Vec<[u8; 3]>,
        pool: Option<&crate::native::EnginePool>,
    ) {
        let sx = self.width as f32 / w as f32;
        let sy = self.height as f32 / h as f32;
        let nw = w as usize;
        let nh = h as usize;
        out.resize(nw * nh, [0u8; 3]);

        if sx > 1.0 || sy > 1.0 {
            let mut x_bounds = Vec::with_capacity(nw);
            for ox in 0..nw {
                let x0 = (ox as f32 * sx) as u32;
                let x1 = (((ox + 1) as f32 * sx).ceil() as u32).clamp(x0 + 1, self.width);
                x_bounds.push((x0 as usize, x1 as usize));
            }
            // Bit-exact reciprocal table for box area `n` in 1..=32 (for `a <= 255*n`,
            // `((a as u64 * ceil(2^32 / n)) >> 32) == (a / n)` identically, avoiding hardware `div`).
            let mut recip_lut = [0u64; 33];
            for (n, slot) in recip_lut.iter_mut().enumerate().skip(1) {
                *slot = (1u64 << 32).div_ceil(n as u64);
            }
            let do_row = |oy: usize, row: &mut [[u8; 3]]| {
                let y0 = (oy as f32 * sy) as u32;
                let y1 = (((oy + 1) as f32 * sy).ceil() as u32).clamp(y0 + 1, self.height);
                let dy = (y1 - y0) as usize;
                let y0u = y0 as usize;
                let y1u = y1 as usize;
                let data = self.data;
                let stride = self.stride;
                for (ox, px) in row.iter_mut().enumerate() {
                    let (x0, x1) = x_bounds[ox];
                    let mut a0 = 0u32;
                    let mut a1 = 0u32;
                    let mut a2 = 0u32;
                    for y in y0u..y1u {
                        let base = y * stride;
                        for x in x0..x1 {
                            let o = base + x * 4;
                            let alpha = data[o + 3];
                            if alpha == 255 {
                                a0 += data[o] as u32;
                                a1 += data[o + 1] as u32;
                                a2 += data[o + 2] as u32;
                            } else {
                                let a = alpha as u32;
                                let inv = 255 * (255 - a);
                                a0 += (data[o] as u32 * a + inv) / 255;
                                a1 += (data[o + 1] as u32 * a + inv) / 255;
                                a2 += (data[o + 2] as u32 * a + inv) / 255;
                            }
                        }
                    }
                    let n = (x1 - x0) * dy;
                    if n <= 32 {
                        let r = recip_lut[n];
                        *px = [((a0 as u64 * r) >> 32) as u8, ((a1 as u64 * r) >> 32) as u8, ((a2 as u64 * r) >> 32) as u8];
                    } else {
                        let nu = n as u32;
                        *px = [(a0 / nu) as u8, (a1 / nu) as u8, (a2 / nu) as u8];
                    }
                }
            };
            if let Some(p) = pool {
                let out_addr = out.as_mut_ptr() as usize;
                let rows_per_task = (nh / (p.num_threads() * 4)).clamp(1, 16);
                let tasks = nh.div_ceil(rows_per_task);
                p.par_for(tasks, |_tid, t| {
                    let y0 = t * rows_per_task;
                    let y1 = (y0 + rows_per_task).min(nh);
                    for oy in y0..y1 {
                        let row = unsafe { std::slice::from_raw_parts_mut((out_addr as *mut [u8; 3]).add(oy * nw), nw) };
                        do_row(oy, row);
                    }
                });
            } else {
                for (oy, row) in out.chunks_exact_mut(nw).enumerate() {
                    do_row(oy, row);
                }
            }
        } else {
            let mut x_coords = Vec::with_capacity(nw);
            let max_x = (self.width - 1) as f32;
            for ox in 0..nw {
                let fx = ((ox as f32 + 0.5) * sx - 0.5).clamp(0.0, max_x);
                let x0 = fx.floor() as u32;
                let x1 = (x0 + 1).min(self.width - 1);
                let tx = fx - x0 as f32;
                x_coords.push((x0, x1, tx));
            }
            let max_y = (self.height - 1) as f32;
            let do_row = |oy: usize, row: &mut [[u8; 3]]| {
                let fy = ((oy as f32 + 0.5) * sy - 0.5).clamp(0.0, max_y);
                let y0 = fy.floor() as u32;
                let y1 = (y0 + 1).min(self.height - 1);
                let ty = fy - y0 as f32;
                let omt_y = 1.0 - ty;
                for (ox, px) in row.iter_mut().enumerate() {
                    let (x0, x1, tx) = x_coords[ox];
                    let omt_x = 1.0 - tx;
                    let p00 = self.rgb(x0, y0);
                    let p10 = self.rgb(x1, y0);
                    let p01 = self.rgb(x0, y1);
                    let p11 = self.rgb(x1, y1);
                    let mut out_px = [0u8; 3];
                    for c in 0..3 {
                        let top = p00[c] as f32 * omt_x + p10[c] as f32 * tx;
                        let bot = p01[c] as f32 * omt_x + p11[c] as f32 * tx;
                        out_px[c] = (top * omt_y + bot * ty) as u8;
                    }
                    *px = out_px;
                }
            };
            if let Some(p) = pool {
                let out_addr = out.as_mut_ptr() as usize;
                let rows_per_task = (nh / (p.num_threads() * 4)).clamp(1, 16);
                let tasks = nh.div_ceil(rows_per_task);
                p.par_for(tasks, |_tid, t| {
                    let y0 = t * rows_per_task;
                    let y1 = (y0 + rows_per_task).min(nh);
                    for oy in y0..y1 {
                        let row = unsafe { std::slice::from_raw_parts_mut((out_addr as *mut [u8; 3]).add(oy * nw), nw) };
                        do_row(oy, row);
                    }
                });
            } else {
                for (oy, row) in out.chunks_exact_mut(nw).enumerate() {
                    do_row(oy, row);
                }
            }
        }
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
        let lut_b = &lut[0];
        let lut_g = &lut[1];
        let lut_r = &lut[2];
        match plan {
            ResizePlan::Down { sy, x_bounds, recip_lut } => {
                let y0 = (oy as f32 * *sy) as u32;
                let y1 = (((oy + 1) as f32 * *sy).ceil() as u32).clamp(y0 + 1, self.height);
                let dy = (y1 - y0) as usize;
                let y0u = y0 as usize;
                let y1u = y1 as usize;
                let sx0 = x_bounds[x0_out].0;
                let sx1 = x_bounds[x1_out - 1].1;
                let src_span = sx1 - sx0;

                let mut row_slices = [&[][..]; 8];
                let all_opaque = if dy <= 8 {
                    let mut ok = true;
                    for (ri, y) in (y0u..y1u).enumerate() {
                        let base = y * self.stride + sx0 * 4;
                        let s = &self.data[base..base + src_span * 4];
                        row_slices[ri] = s;
                        if !crate::simd_img::rgba_row_is_opaque(s, src_span) {
                            ok = false;
                            break;
                        }
                    }
                    ok
                } else {
                    false
                };

                if all_opaque {
                    row_sum_scratch.resize(src_span, [0u32; 4]);
                    let rsum = &mut row_sum_scratch[..src_span];
                    crate::simd_img::accumulate_rgba_rows_rgb(&row_slices[..dy], src_span, rsum);
                    for (i, &(bx0, bx1)) in x_bounds[x0_out..x1_out].iter().enumerate() {
                        let mut a0 = 0u32;
                        let mut a1 = 0u32;
                        let mut a2 = 0u32;
                        for px in &rsum[(bx0 - sx0)..(bx1 - sx0)] {
                            a0 += px[0];
                            a1 += px[1];
                            a2 += px[2];
                        }
                        let n = (bx1 - bx0) * dy;
                        let (r, g, b) = if n <= 32 {
                            let rc = recip_lut[n];
                            (((a0 as u64 * rc) >> 32) as u8, ((a1 as u64 * rc) >> 32) as u8, ((a2 as u64 * rc) >> 32) as u8)
                        } else {
                            let nu = n as u32;
                            ((a0 / nu) as u8, (a1 / nu) as u8, (a2 / nu) as u8)
                        };
                        let d = i * 3;
                        out_bgr[d] = lut_b[b as usize];
                        out_bgr[d + 1] = lut_g[g as usize];
                        out_bgr[d + 2] = lut_r[r as usize];
                    }
                } else {
                    let data = self.data;
                    let stride = self.stride;
                    for (i, &(bx0, bx1)) in x_bounds[x0_out..x1_out].iter().enumerate() {
                        let mut a0 = 0u32;
                        let mut a1 = 0u32;
                        let mut a2 = 0u32;
                        for y in y0u..y1u {
                            let base = y * stride;
                            for x in bx0..bx1 {
                                let o = base + x * 4;
                                let alpha = data[o + 3];
                                if alpha == 255 {
                                    a0 += data[o] as u32;
                                    a1 += data[o + 1] as u32;
                                    a2 += data[o + 2] as u32;
                                } else {
                                    let a = alpha as u32;
                                    let inv = 255 * (255 - a);
                                    a0 += (data[o] as u32 * a + inv) / 255;
                                    a1 += (data[o + 1] as u32 * a + inv) / 255;
                                    a2 += (data[o + 2] as u32 * a + inv) / 255;
                                }
                            }
                        }
                        let n = (bx1 - bx0) * dy;
                        let (r, g, b) = if n <= 32 {
                            let rc = recip_lut[n];
                            (((a0 as u64 * rc) >> 32) as u8, ((a1 as u64 * rc) >> 32) as u8, ((a2 as u64 * rc) >> 32) as u8)
                        } else {
                            let nu = n as u32;
                            ((a0 / nu) as u8, (a1 / nu) as u8, (a2 / nu) as u8)
                        };
                        let d = i * 3;
                        out_bgr[d] = lut_b[b as usize];
                        out_bgr[d + 1] = lut_g[g as usize];
                        out_bgr[d + 2] = lut_r[r as usize];
                    }
                }
            }
            ResizePlan::Up { sy, x0s, x1s, txs } => {
                let max_y = (self.height - 1) as f32;
                let fy = ((oy as f32 + 0.5) * *sy - 0.5).clamp(0.0, max_y);
                let y0 = fy.floor() as u32;
                let y1 = (y0 + 1).min(self.height - 1);
                let ty = fy - y0 as f32;
                let r0 = self.row(y0);
                let r1 = self.row(y1);
                let sx0 = x0s[x0_out] as usize;
                let sx1 = x1s[x1_out - 1] as usize + 1;
                let span = sx1 - sx0;
                if crate::simd_img::rgba_row_is_opaque(&r0[sx0 * 4..sx1 * 4], span)
                    && crate::simd_img::rgba_row_is_opaque(&r1[sx0 * 4..sx1 * 4], span)
                {
                    crate::simd_img::bilinear_opaque_bgr_nhwc_row(
                        r0,
                        r1,
                        &x0s[x0_out..x1_out],
                        &x1s[x0_out..x1_out],
                        &txs[x0_out..x1_out],
                        ty,
                        lut,
                        out_bgr,
                    );
                } else {
                    let omt_y = 1.0 - ty;
                    for (i, ox) in (x0_out..x1_out).enumerate() {
                        let x0 = x0s[ox];
                        let x1 = x1s[ox];
                        let tx = txs[ox];
                        let omt_x = 1.0 - tx;
                        let p00 = self.rgb(x0, y0);
                        let p10 = self.rgb(x1, y0);
                        let p01 = self.rgb(x0, y1);
                        let p11 = self.rgb(x1, y1);
                        let rr = ((p00[0] as f32 * omt_x + p10[0] as f32 * tx) * omt_y
                            + (p01[0] as f32 * omt_x + p11[0] as f32 * tx) * ty) as u8;
                        let gg = ((p00[1] as f32 * omt_x + p10[1] as f32 * tx) * omt_y
                            + (p01[1] as f32 * omt_x + p11[1] as f32 * tx) * ty) as u8;
                        let bb = ((p00[2] as f32 * omt_x + p10[2] as f32 * tx) * omt_y
                            + (p01[2] as f32 * omt_x + p11[2] as f32 * tx) * ty) as u8;
                        let d = i * 3;
                        out_bgr[d] = lut_b[bb as usize];
                        out_bgr[d + 1] = lut_g[gg as usize];
                        out_bgr[d + 2] = lut_r[rr as usize];
                    }
                }
            }
        }
    }

    /// Resize to `w` x `h` RGB (area average when shrinking, bilinear when growing).
    #[cfg(feature = "paddle")]
    pub(crate) fn resize_rgb(&self, w: u32, h: u32) -> Vec<[u8; 3]> {
        let mut out = Vec::new();
        self.resize_rgb_into(w, h, &mut out, None);
        out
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
        let w = self.width as usize;
        let h = self.height as usize;
        let mut data = vec![0u8; w * h];
        #[cfg(target_arch = "x86_64")]
        let use_avx2 = is_x86_feature_detected!("avx2");
        #[cfg(all(feature = "paddle", not(target_arch = "wasm32")))]
        if w * h >= 262_144
            && let Some(pool) = crate::native::pool::active_pool()
            && pool.num_threads() > 1
        {
            let rows_per_task = h.div_ceil(pool.num_threads() * 2).max(32);
            let n_tasks = h.div_ceil(rows_per_task);
            let dst_addr = data.as_mut_ptr() as usize;
            pool.try_par_for(n_tasks, |_tid, ti| {
                let y0 = ti * rows_per_task;
                let y1 = (y0 + rows_per_task).min(h);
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
            return GrayImage { width: self.width, height: self.height, data };
        }
        for (y, dst_row) in data.chunks_exact_mut(w).enumerate() {
            let src_row = self.row(y as u32);
            #[cfg(target_arch = "x86_64")]
            if use_avx2 {
                unsafe { rgba_to_gray_row_avx2(src_row, dst_row) };
                continue;
            }
            rgba_to_gray_row_scalar(src_row, dst_row);
        }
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
        ImageRef::new(&data, width, height, width as usize * 4)?;
        Ok(OwnedImage { data, width, height })
    }

    pub fn as_ref(&self) -> ImageRef<'_> {
        ImageRef { data: &self.data, width: self.width, height: self.height, stride: self.width as usize * 4 }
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
        if w < 64 || h < 64 || px_per_mm.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater) {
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
                if dx == B {
                    for y in y0..y1 {
                        let slice = unsafe { std::slice::from_raw_parts(half_ptr.add(y * hw + x0), B) };
                        s += crate::simd_img::sum_u8_16(slice);
                    }
                } else {
                    for y in y0..y1 {
                        let slice = unsafe { std::slice::from_raw_parts(half_ptr.add(y * hw + x0), dx) };
                        s += slice.iter().map(|&v| v as u32).sum::<u32>();
                    }
                }
                unsafe { *bg_ptr.add(by * bw + bx) = s as f32 / (dx * dy) as f32 };
            }
        };

        #[cfg(all(feature = "paddle", not(target_arch = "wasm32")))]
        let par_pool = if total >= 131_072 {
            crate::native::pool::active_pool().filter(|p| p.num_threads() > 1)
        } else {
            None
        };
        #[cfg(all(feature = "paddle", not(target_arch = "wasm32")))]
        if let Some(pool) = par_pool.as_deref() {
            let half_addr = half.as_mut_ptr() as usize;
            let bg_addr = bg.as_mut_ptr() as usize;
            let blocks_per_task = bh.div_ceil(pool.num_threads() * 2).max(2);
            let n_tasks = bh.div_ceil(blocks_per_task);
            pool.try_par_for(n_tasks, |_tid, ti| {
                let by0 = ti * blocks_per_task;
                let by1 = (by0 + blocks_per_task).min(bh);
                for by in by0..by1 {
                    do_block_row(by, half_addr as *mut u8, bg_addr as *mut f32);
                }
            });
        } else {
            let half_ptr = half.as_mut_ptr();
            let bg_ptr = bg.as_mut_ptr();
            for by in 0..bh {
                do_block_row(by, half_ptr, bg_ptr);
            }
        }
        #[cfg(not(all(feature = "paddle", not(target_arch = "wasm32"))))]
        {
            let half_ptr = half.as_mut_ptr();
            let bg_ptr = bg.as_mut_ptr();
            for by in 0..bh {
                do_block_row(by, half_ptr, bg_ptr);
            }
        }

        let mut x0s = Vec::with_capacity(hw);
        let mut x1s = Vec::with_capacity(hw);
        let mut txs = Vec::with_capacity(hw);
        for x in 0..hw {
            let fx = ((x as f32 + 0.5) / B as f32 - 0.5).clamp(0.0, (bw - 1) as f32);
            let x0 = fx as usize;
            let x1 = (x0 + 1).min(bw - 1);
            let tx = fx - x0 as f32;
            x0s.push(x0 as u32);
            x1s.push(x1 as u32);
            txs.push(tx);
        }
        let mut diff = vec![0f32; total];
        #[cfg(all(feature = "paddle", not(target_arch = "wasm32")))]
        if let Some(pool) = par_pool.as_deref() {
            let diff_addr = diff.as_mut_ptr() as usize;
            let rows_per_task = hh.div_ceil(pool.num_threads() * 2).max(16);
            let n_tasks = hh.div_ceil(rows_per_task);
            pool.try_par_for(n_tasks, |_tid, ti| {
                let ry0 = ti * rows_per_task;
                let ry1 = (ry0 + rows_per_task).min(hh);
                for y in ry0..ry1 {
                    let fy = ((y as f32 + 0.5) / B as f32 - 0.5).clamp(0.0, (bh - 1) as f32);
                    let y0 = fy as usize;
                    let y1 = (y0 + 1).min(bh - 1);
                    let ty = fy - y0 as f32;
                    let bg0 = &bg[y0 * bw..(y0 + 1) * bw];
                    let bg1 = &bg[y1 * bw..(y1 + 1) * bw];
                    let hrow = &half[y * hw..(y + 1) * hw];
                    let drow = unsafe { std::slice::from_raw_parts_mut((diff_addr as *mut f32).add(y * hw), hw) };
                    crate::simd_img::marks_diff_row(hrow, bg0, bg1, &x0s, &x1s, &txs, ty, drow);
                }
            });
        } else {
            for y in 0..hh {
                let fy = ((y as f32 + 0.5) / B as f32 - 0.5).clamp(0.0, (bh - 1) as f32);
                let y0 = fy as usize;
                let y1 = (y0 + 1).min(bh - 1);
                let ty = fy - y0 as f32;
                let bg0 = &bg[y0 * bw..(y0 + 1) * bw];
                let bg1 = &bg[y1 * bw..(y1 + 1) * bw];
                let hrow = &half[y * hw..(y + 1) * hw];
                let drow = &mut diff[y * hw..(y + 1) * hw];
                crate::simd_img::marks_diff_row(hrow, bg0, bg1, &x0s, &x1s, &txs, ty, drow);
            }
        }
        #[cfg(not(all(feature = "paddle", not(target_arch = "wasm32"))))]
        for y in 0..hh {
            let fy = ((y as f32 + 0.5) / B as f32 - 0.5).clamp(0.0, (bh - 1) as f32);
            let y0 = fy as usize;
            let y1 = (y0 + 1).min(bh - 1);
            let ty = fy - y0 as f32;
            let bg0 = &bg[y0 * bw..(y0 + 1) * bw];
            let bg1 = &bg[y1 * bw..(y1 + 1) * bw];
            let hrow = &half[y * hw..(y + 1) * hw];
            let drow = &mut diff[y * hw..(y + 1) * hw];
            crate::simd_img::marks_diff_row(hrow, bg0, bg1, &x0s, &x1s, &txs, ty, drow);
        }
        // Noise: median absolute deviation from the background, as a sigma.
        let mut sample: Vec<f32> = diff.iter().step_by(7).map(|d| d.abs()).collect();
        let mid = sample.len() / 2;
        let mad = *sample.select_nth_unstable_by(mid, |a, b| a.partial_cmp(b).unwrap()).1;
        let sigma = (mad * 1.4826).max(0.5);
        // Ink: 4 sigma from the paper and at least 6 levels.
        let thr = (4.0 * sigma).max(6.0);
        let mut ink = vec![0u8; total];
        #[cfg(all(feature = "paddle", not(target_arch = "wasm32")))]
        if let Some(pool) = par_pool.as_deref() {
            let chunk = (total / (pool.num_threads() * 2)).max(16_384).div_ceil(16) * 16;
            let n_chunks = total.div_ceil(chunk);
            let d_addr = diff.as_ptr() as usize;
            let i_addr = ink.as_mut_ptr() as usize;
            pool.try_par_for(n_chunks, |_tid, ci| {
                let start = ci * chunk;
                let len = (total - start).min(chunk);
                let d_slice = unsafe { std::slice::from_raw_parts((d_addr as *const f32).add(start), len) };
                let i_slice = unsafe { std::slice::from_raw_parts_mut((i_addr as *mut u8).add(start), len) };
                crate::simd_img::abs_gt_mask_f32(d_slice, thr, i_slice);
            });
        } else {
            crate::simd_img::abs_gt_mask_f32(&diff, thr, &mut ink);
        }
        #[cfg(not(all(feature = "paddle", not(target_arch = "wasm32"))))]
        crate::simd_img::abs_gt_mask_f32(&diff, thr, &mut ink);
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
        let inner: Vec<&Mark> = self.marks.iter().filter(|m| !m.in_margin).collect();
        if inner.len() >= 24 || inner.iter().any(|m| m.size() >= 25.0) {
            return true;
        }
        if inner.iter().any(|m| (m.size() >= 0.8 && m.contrast >= 20.0) || (m.size() >= 1.2 && m.contrast >= 12.0)) {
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
        let x0 = fx.floor() as u32;
        let y0 = fy.floor() as u32;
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
            // Pack 8 u32s -> 8 u8s
            let lo = _mm256_castsi256_si128(y8);
            let hi = _mm256_extracti128_si256(y8, 1);
            let p16 = _mm_packus_epi32(lo, hi);
            let p8 = _mm_packus_epi16(p16, p16);
            unsafe {
                std::ptr::write_unaligned(dp.add(x) as *mut u64, _mm_cvtsi128_si64(p8) as u64);
            }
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