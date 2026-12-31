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
        let itx = 1.0 - tx;
        let ity = 1.0 - ty;
        let r0 = y0 as usize * self.stride;
        let r1 = y1 as usize * self.stride;
        let ox0 = x0 as usize * 4;
        let ox1 = x1 as usize * 4;
        let p00 = &self.data[r0 + ox0..r0 + ox0 + 4];
        let p10 = &self.data[r0 + ox1..r0 + ox1 + 4];
        let p01 = &self.data[r1 + ox0..r1 + ox0 + 4];
        let p11 = &self.data[r1 + ox1..r1 + ox1 + 4];
        if (p00[3] & p10[3] & p01[3] & p11[3]) == 255 {
            let w00 = itx * ity;
            let w10 = tx * ity;
            let w01 = itx * ty;
            let w11 = tx * ty;
            [
                p00[0] as f32 * w00 + p10[0] as f32 * w10 + p01[0] as f32 * w01 + p11[0] as f32 * w11,
                p00[1] as f32 * w00 + p10[1] as f32 * w10 + p01[1] as f32 * w01 + p11[1] as f32 * w11,
                p00[2] as f32 * w00 + p10[2] as f32 * w10 + p01[2] as f32 * w01 + p11[2] as f32 * w11,
            ]
        } else {
            let c00 = self.rgb(x0, y0);
            let c10 = self.rgb(x1, y0);
            let c01 = self.rgb(x0, y1);
            let c11 = self.rgb(x1, y1);
            let w00 = itx * ity;
            let w10 = tx * ity;
            let w01 = itx * ty;
            let w11 = tx * ty;
            [
                c00[0] as f32 * w00 + c10[0] as f32 * w10 + c01[0] as f32 * w01 + c11[0] as f32 * w11,
                c00[1] as f32 * w00 + c10[1] as f32 * w10 + c01[1] as f32 * w01 + c11[1] as f32 * w11,
                c00[2] as f32 * w00 + c10[2] as f32 * w10 + c01[2] as f32 * w01 + c11[2] as f32 * w11,
            ]
        }
    }

    /// Fused resize + BGR CHW ImageNet normalization for PP-OCR detection.
    /// Avoids the intermediate `[u8; 3]` buffer and normalizes in one pass.
    #[cfg(feature = "paddle")]
    pub(crate) fn resize_bgr_chw(&self, w: usize, h: usize, parallel: bool) -> Vec<f32> {
        use rayon::prelude::*;
        const MEAN: [f32; 3] = [0.485, 0.456, 0.406];
        const STD: [f32; 3] = [0.229, 0.224, 0.225];
        const SCALE: [f32; 3] = [
            1.0 / (255.0 * STD[0]),
            1.0 / (255.0 * STD[1]),
            1.0 / (255.0 * STD[2]),
        ];
        const BIAS: [f32; 3] = [
            -MEAN[0] / STD[0],
            -MEAN[1] / STD[1],
            -MEAN[2] / STD[2],
        ];
        let sx = self.width as f32 / w as f32;
        let sy = self.height as f32 / h as f32;
        let shrink = sx > 1.0 || sy > 1.0;
        let plane = w * h;
        let mut data = vec![0f32; 3 * plane];
        let (b_plane, rest) = data.split_at_mut(plane);
        let (g_plane, r_plane) = rest.split_at_mut(plane);

        let fill_row = |oy: usize, b_row: &mut [f32], g_row: &mut [f32], r_row: &mut [f32]| {
            if shrink {
                let y0 = (oy as f32 * sy) as u32;
                let y1 = (((oy + 1) as f32 * sy).ceil() as u32).clamp(y0 + 1, self.height);
                let dy = y1 - y0;
                for ox in 0..w {
                    let x0 = (ox as f32 * sx) as u32;
                    let x1 = (((ox + 1) as f32 * sx).ceil() as u32).clamp(x0 + 1, self.width);
                    let mut acc_r = 0u32;
                    let mut acc_g = 0u32;
                    let mut acc_b = 0u32;
                    let x0_off = x0 as usize * 4;
                    let x1_off = x1 as usize * 4;
                    for y in y0..y1 {
                        let base = y as usize * self.stride;
                        let row = &self.data[base + x0_off..base + x1_off];
                        for px in row.as_chunks::<4>().0 {
                            if px[3] == 255 {
                                acc_r += px[0] as u32;
                                acc_g += px[1] as u32;
                                acc_b += px[2] as u32;
                            } else {
                                let a = px[3] as u32;
                                let inv_a = 255 * (255 - a);
                                acc_r += (px[0] as u32 * a + inv_a) / 255;
                                acc_g += (px[1] as u32 * a + inv_a) / 255;
                                acc_b += (px[2] as u32 * a + inv_a) / 255;
                            }
                        }
                    }
                    let inv_n = 1.0 / ((x1 - x0) * dy) as f32;
                    b_row[ox] = (acc_b as f32 * inv_n) * SCALE[0] + BIAS[0];
                    g_row[ox] = (acc_g as f32 * inv_n) * SCALE[1] + BIAS[1];
                    r_row[ox] = (acc_r as f32 * inv_n) * SCALE[2] + BIAS[2];
                }
            } else {
                let fy = (oy as f32 + 0.5) * sy;
                for ox in 0..w {
                    let s = self.sample((ox as f32 + 0.5) * sx, fy);
                    b_row[ox] = s[2] * SCALE[0] + BIAS[0];
                    g_row[ox] = s[1] * SCALE[1] + BIAS[1];
                    r_row[ox] = s[0] * SCALE[2] + BIAS[2];
                }
            }
        };

        if parallel {
            b_plane
                .par_chunks_mut(w)
                .zip(g_plane.par_chunks_mut(w))
                .zip(r_plane.par_chunks_mut(w))
                .enumerate()
                .for_each(|(oy, ((b_row, g_row), r_row))| fill_row(oy, b_row, g_row, r_row));
        } else {
            b_plane
                .chunks_mut(w)
                .zip(g_plane.chunks_mut(w))
                .zip(r_plane.chunks_mut(w))
                .enumerate()
                .for_each(|(oy, ((b_row, g_row), r_row))| fill_row(oy, b_row, g_row, r_row));
        }
        data
    }

    /// Resize to `w` x `h` RGB (area average when shrinking, bilinear when growing).
    #[cfg(feature = "paddle")]
    pub(crate) fn resize_rgb(&self, w: u32, h: u32) -> Vec<[u8; 3]> {
        use rayon::prelude::*;
        let sx = self.width as f32 / w as f32;
        let sy = self.height as f32 / h as f32;
        let mut out = vec![[0u8; 3]; w as usize * h as usize];
        out.par_chunks_mut(w as usize).enumerate().for_each(|(oy, row)| {
            for (ox, px) in row.iter_mut().enumerate() {
                if sx > 1.0 || sy > 1.0 {
                    let x0 = (ox as f32 * sx) as u32;
                    let x1 = (((ox + 1) as f32 * sx).ceil() as u32).clamp(x0 + 1, self.width);
                    let y0 = (oy as f32 * sy) as u32;
                    let y1 = (((oy + 1) as f32 * sy).ceil() as u32).clamp(y0 + 1, self.height);
                    let mut acc = [0u32; 3];
                    for y in y0..y1 {
                        for x in x0..x1 {
                            let p = self.rgb(x, y);
                            acc[0] += p[0] as u32;
                            acc[1] += p[1] as u32;
                            acc[2] += p[2] as u32;
                        }
                    }
                    let n = (x1 - x0) * (y1 - y0);
                    *px = [(acc[0] / n) as u8, (acc[1] / n) as u8, (acc[2] / n) as u8];
                } else {
                    let s = self.sample((ox as f32 + 0.5) * sx, (oy as f32 + 0.5) * sy);
                    *px = [s[0] as u8, s[1] as u8, s[2] as u8];
                }
            }
        });
        out
    }

    pub fn to_owned(&self) -> OwnedImage {
        let mut data = Vec::with_capacity(self.width as usize * self.height as usize * 4);
        for y in 0..self.height {
            data.extend_from_slice(self.row(y));
        }
        OwnedImage { data, width: self.width, height: self.height }
    }

    /// 8-bit luminance.
    pub fn to_gray(&self) -> GrayImage {
        use rayon::prelude::*;
        let mut data = vec![0u8; self.width as usize * self.height as usize];
        data.par_chunks_mut(self.width as usize).enumerate().for_each(|(y, row)| {
            for (x, v) in row.iter_mut().enumerate() {
                let [r, g, b] = self.rgb(x as u32, y as u32);
                *v = ((r as u32 * 77 + g as u32 * 150 + b as u32 * 29) >> 8) as u8;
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
        match self.marks(px_per_mm) {
            Some(m) => !m.could_be_text(),
            None => false,
        }
    }

    /// Everything that stands out from the paper, at half resolution.
    pub fn marks(&self, px_per_mm: f32) -> Option<Marks> {
        use rayon::prelude::*;
        let (w, h) = (self.width as usize, self.height as usize);
        if w < 64 || h < 64 || px_per_mm.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater) {
            return None;
        }
        // Halve the resolution (2x2 mean): halves uncorrelated noise, keeps strokes.
        let (hw, hh) = (w / 2, h / 2);
        let mut half = vec![0u8; hw * hh];
        half.par_chunks_mut(hw).enumerate().for_each(|(y, out_row)| {
            let r0 = &self.data[2 * y * w..2 * y * w + w];
            let r1 = &self.data[(2 * y + 1) * w..(2 * y + 1) * w + w];
            for (x, v) in out_row.iter_mut().enumerate() {
                let s = r0[2 * x] as u32 + r0[2 * x + 1] as u32 + r1[2 * x] as u32 + r1[2 * x + 1] as u32;
                *v = (s / 4) as u8;
            }
        });
        // Local background: the mean of each 16x16 block, sampled bilinearly,
        // so smooth shading, vignetting and yellowing drop out.
        const B: usize = 16;
        let (bw, bh) = (hw.div_ceil(B), hh.div_ceil(B));
        let mut bg = vec![0f32; bw * bh];
        bg.par_chunks_mut(bw).enumerate().for_each(|(by, bg_row)| {
            let y0 = by * B;
            let y1 = ((by + 1) * B).min(hh);
            for (bx, cell) in bg_row.iter_mut().enumerate() {
                let x0 = bx * B;
                let x1 = ((bx + 1) * B).min(hw);
                let mut s = 0u32;
                for y in y0..y1 {
                    s += half[y * hw + x0..y * hw + x1].iter().map(|&v| v as u32).sum::<u32>();
                }
                *cell = s as f32 / ((x1 - x0) * (y1 - y0)) as f32;
            }
        });
        let mut diff = vec![0f32; hw * hh];
        diff.par_chunks_mut(hw).enumerate().for_each(|(y, diff_row)| {
            let fy = ((y as f32 + 0.5) / B as f32 - 0.5).clamp(0.0, (bh - 1) as f32);
            let y0 = fy as usize;
            let y1 = (y0 + 1).min(bh - 1);
            let ty = fy - y0 as f32;
            let ity = 1.0 - ty;
            let bg0 = &bg[y0 * bw..(y0 + 1) * bw];
            let bg1 = &bg[y1 * bw..(y1 + 1) * bw];
            let hrow = &half[y * hw..(y + 1) * hw];
            for x in 0..hw {
                let fx = ((x as f32 + 0.5) / B as f32 - 0.5).clamp(0.0, (bw - 1) as f32);
                let x0 = fx as usize;
                let x1 = (x0 + 1).min(bw - 1);
                let tx = fx - x0 as f32;
                let top = bg0[x0] * (1.0 - tx) + bg0[x1] * tx;
                let bot = bg1[x0] * (1.0 - tx) + bg1[x1] * tx;
                diff_row[x] = hrow[x] as f32 - (top * ity + bot * ty);
            }
        });
        // Noise: median absolute deviation from the background, as a sigma.
        let mut sample: Vec<f32> = diff.iter().step_by(7).map(|d| d.abs()).collect();
        let mid = sample.len() / 2;
        let mad = *sample.select_nth_unstable_by(mid, |a, b| a.partial_cmp(b).unwrap()).1;
        let sigma = (mad * 1.4826).max(0.5);
        // Ink: 4 sigma from the paper and at least 6 levels.
        let thr = (4.0 * sigma).max(6.0);
        let ink: Vec<bool> = diff.par_iter().map(|d| d.abs() > thr).collect();
        let mm = px_per_mm / 2.0; // half-resolution pixels per mm
        let mut marks = Vec::new();
        let mut seen = vec![false; hw * hh];
        let mut stack = Vec::new();
        for start in 0..hw * hh {
            if !ink[start] || seen[start] {
                continue;
            }
            seen[start] = true;
            stack.push(start);
            let (mut x0, mut y0, mut x1, mut y1) = (usize::MAX, usize::MAX, 0, 0);
            let (mut n, mut peak) = (0usize, 0f32);
            while let Some(i) = stack.pop() {
                let (x, y) = (i % hw, i / hw);
                n += 1;
                peak = peak.max(diff[i].abs());
                x0 = x0.min(x);
                x1 = x1.max(x);
                y0 = y0.min(y);
                y1 = y1.max(y);
                for (dx, dy) in [(-1i32, 0i32), (1, 0), (0, -1), (0, 1), (-1, -1), (1, -1), (-1, 1), (1, 1)] {
                    let (nx, ny) = (x as i32 + dx, y as i32 + dy);
                    if nx < 0 || ny < 0 || nx >= hw as i32 || ny >= hh as i32 {
                        continue;
                    }
                    let j = ny as usize * hw + nx as usize;
                    if ink[j] && !seen[j] {
                        seen[j] = true;
                        stack.push(j);
                    }
                }
            }
            let size = (x1 - x0 + 1).max(y1 - y0 + 1) as f32 / mm;
            // Smaller than 0.3 mm: dust and noise, never part of legible text.
            if size < 0.3 {
                continue;
            }
            let edge = (hw as f32 * 0.02).max(2.0) as usize;
            let in_margin = x1 < edge || y1 < edge || x0 + edge >= hw || y0 + edge >= hh;
            marks.push(Mark {
                x0: x0 as f32 / mm,
                y0: y0 as f32 / mm,
                x1: (x1 + 1) as f32 / mm,
                y1: (y1 + 1) as f32 / mm,
                pixels: n,
                contrast: peak,
                in_margin,
            });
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