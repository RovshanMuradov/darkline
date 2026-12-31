//! Shared post-processing of engine output: confidence filtering, snapping
//! boxes to the visible glyphs, and building line text with word ranges.

use crate::engine::RawLine;
use crate::image::GrayImage;
use crate::types::{is_cjk, is_rtl, Direction, Line, Point, Quad, Word};

struct WorkWord {
    text: String,
    conf: f32,
    s0: f32,
    s1: f32,
    /// The engine's own box, kept for curved lines.
    own: Quad,
}

/// Fraction of `p` along the writing direction of `q` and across it.
fn project(q: &Quad, p: Point) -> (f32, f32) {
    let o = q.0[0];
    let ux = q.0[1].x - o.x;
    let uy = q.0[1].y - o.y;
    let vx = q.0[3].x - o.x;
    let vy = q.0[3].y - o.y;
    let lu = ux * ux + uy * uy;
    let lv = vx * vx + vy * vy;
    let dx = p.x - o.x;
    let dy = p.y - o.y;
    let s = if lu > 0.0 { (dx * ux + dy * uy) / lu } else { 0.0 };
    let t = if lv > 0.0 { (dx * vx + dy * vy) / lv } else { 0.0 };
    (s, t)
}

fn is_word_char(c: char) -> bool {
    c.is_alphanumeric()
}

/// Reusable scratch buffers for `snap_to_ink`, avoiding per-line heap churn.
#[derive(Default)]
struct SnapScratch {
    crop: Vec<u8>,
    top_x: Vec<f32>,
    top_y: Vec<f32>,
    dx: Vec<f32>,
    dy: Vec<f32>,
    row_ink: Vec<usize>,
    col_ink: Vec<u8>,
    segs: Vec<(usize, usize)>,
    owner: Vec<Option<usize>>,
    shared: Vec<bool>,
}

/// Turn engine lines into finished lines: drop low-confidence words and
/// junk, snap boxes to ink, compute text, ranges and direction.
pub(crate) fn finish_lines(raw: Vec<RawLine>, gray: Option<&GrayImage>, min_conf: f32) -> Vec<Line> {
    let gray = gray.filter(|g| g.valid_dimensions());
    #[cfg(all(feature = "paddle", not(target_arch = "wasm32")))]
    if raw.len() > 4
        && let Some(pool) = crate::native::pool::active_pool()
        && pool.num_threads() > 1
    {
        return finish_lines_par(&pool, raw, gray, min_conf);
    }
    let mut scratch = SnapScratch::default();
    raw.into_iter().filter_map(|l| finish_line(l, gray, min_conf, &mut scratch)).collect()
}

/// Parallel `finish_lines` running on the shared physical-core `EnginePool` (zero rayon threads,
/// respects `PaddleEngine`'s configured thread cap, and preserves exact input line order).
#[cfg(all(feature = "paddle", not(target_arch = "wasm32")))]
fn finish_lines_par(
    pool: &crate::native::EnginePool,
    raw: Vec<RawLine>,
    gray: Option<&GrayImage>,
    min_conf: f32,
) -> Vec<Line> {
    let n = raw.len();
    let nt = pool.num_threads();
    let mut raw_slots: Vec<Option<RawLine>> = raw.into_iter().map(Some).collect();
    let mut out_slots: Vec<Option<Line>> = (0..n).map(|_| None).collect();
    let mut scratches: Vec<SnapScratch> = (0..nt).map(|_| SnapScratch::default()).collect();

    let raw_addr = raw_slots.as_mut_ptr() as usize;
    let out_addr = out_slots.as_mut_ptr() as usize;
    let sc_addr = scratches.as_mut_ptr() as usize;

    pool.try_par_for(n, |tid, i| {
        // SAFETY: `i` is unique per task in `0..n`, and `tid` is unique per concurrent thread in `0..nt`.
        let line = unsafe { (*(raw_addr as *mut Option<RawLine>).add(i)).take().unwrap() };
        // SAFETY: scratches stays allocated until the pool joins, with one exclusive slot per tid.
        let scratch = unsafe { &mut *(sc_addr as *mut SnapScratch).add(tid) };
        let finished = finish_line(line, gray, min_conf, scratch);
        unsafe { *(out_addr as *mut Option<Line>).add(i) = finished };
    });

    out_slots.into_iter().flatten().collect()
}

fn is_axis_aligned(q: &Quad) -> bool {
    (q.0[0].y - q.0[1].y).abs() < 0.5 && (q.0[0].x - q.0[3].x).abs() < 0.5
}

/// Engines like Vision report axis-aligned line boxes. For slanted lines (a
/// photo, a skewed scan) those boxes overlap the neighbouring lines, so fit
/// the line's real direction through its word centres and rebuild an
/// oriented quad around the words.
fn orient_line(raw: &mut RawLine) {
    if raw.words.len() < 3 || !is_axis_aligned(&raw.quad) || raw.quad.length() < raw.quad.thickness() {
        return;
    }
    let cs: Vec<Point> = raw.words.iter().map(|w| w.quad.center()).collect();
    let n = cs.len() as f32;
    let mx = cs.iter().map(|p| p.x).sum::<f32>() / n;
    let my = cs.iter().map(|p| p.y).sum::<f32>() / n;
    let sxx: f32 = cs.iter().map(|p| (p.x - mx).powi(2)).sum();
    let sxy: f32 = cs.iter().map(|p| (p.x - mx) * (p.y - my)).sum();
    if sxx <= 0.0 {
        return;
    }
    let slope = sxy / sxx;
    if slope.abs() < 0.004 || slope.abs() > 0.3 {
        return;
    }
    let len = (1.0 + slope * slope).sqrt();
    let u = Point::new(1.0 / len, slope / len);
    let v = Point::new(-u.y, u.x);
    // Text height: each axis-aligned word box is taller than the text by its
    // width times the slope.
    let mut heights: Vec<f32> = raw
        .words
        .iter()
        .map(|w| {
            let b = w.quad.bounds();
            (b.height - b.width * slope.abs()).max(b.height * 0.3)
        })
        .collect();
    heights.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let th = heights[heights.len() / 2];
    let proj = |p: Point| ((p.x - mx) * u.x + (p.y - my) * u.y, (p.x - mx) * v.x + (p.y - my) * v.y);
    let (mut a0, mut a1) = (f32::MAX, f32::MIN);
    for w in &raw.words {
        for p in &w.quad.0 {
            let (a, _) = proj(*p);
            a0 = a0.min(a);
            a1 = a1.max(a);
        }
    }
    let at = |a: f32, b: f32| Point::new(mx + u.x * a + v.x * b, my + u.y * a + v.y * b);
    let new = Quad([at(a0, -th / 2.0), at(a1, -th / 2.0), at(a1, th / 2.0), at(a0, th / 2.0)]);
    // Words become slices of the oriented line.
    for w in &mut raw.words {
        let (mut b0, mut b1) = (f32::MAX, f32::MIN);
        for p in &w.quad.0 {
            let (a, _) = proj(*p);
            b0 = b0.min(a);
            b1 = b1.max(a);
        }
        // An axis-aligned word box overhangs the slanted text by half its slant.
        let trim = (th * slope.abs() * 0.5).min((b1 - b0) * 0.25);
        let (s0, s1) = (((b0 + trim) - a0) / (a1 - a0), ((b1 - trim) - a0) / (a1 - a0));
        w.quad = new.sub(s0.clamp(0.0, 1.0), s1.clamp(0.0, 1.0), 0.0, 1.0);
    }
    raw.quad = new;
}

fn finish_line(mut raw: RawLine, gray: Option<&GrayImage>, min_conf: f32, scratch: &mut SnapScratch) -> Option<Line> {
    if raw.quad.length() < 1.0 || raw.quad.thickness() < 1.0 {
        return None;
    }
    orient_line(&mut raw);
    let mut words: Vec<WorkWord> = raw
        .words
        .iter()
        .filter(|w| !w.text.trim().is_empty() && w.confidence >= min_conf)
        .map(|w| {
            let (mut s0, mut s1) = (f32::MAX, f32::MIN);
            for p in &w.quad.0 {
                let (s, _) = project(&raw.quad, *p);
                s0 = s0.min(s);
                s1 = s1.max(s);
            }
            WorkWord { text: w.text.trim().to_string(), conf: w.confidence, s0: s0.clamp(0.0, 1.0), s1: s1.clamp(0.0, 1.0), own: w.quad }
        })
        .collect();
    if words.is_empty() {
        return None;
    }
    let text_all: String = words.iter().map(|w| w.text.as_str()).collect();
    let letters = text_all.chars().filter(|c| is_word_char(*c)).count();
    let chars = text_all.chars().count();
    let line_conf = words.iter().map(|w| w.conf * w.text.chars().count() as f32).sum::<f32>() / chars.max(1) as f32;
    // Junk: no letters or digits at all, or mostly symbols with middling confidence.
    if letters == 0 {
        return None;
    }
    if (letters as f32) < 0.5 * chars as f32 && line_conf < 0.9 {
        return None;
    }
    // Very short lines need more confidence: they are what phantom text on
    // photos and charts looks like.
    if chars <= 2 && line_conf < min_conf.max(0.5) + 0.3 {
        return None;
    }
    let cjk = text_all.chars().filter(|c| is_cjk(*c)).count();
    let rtl = text_all.chars().filter(|c| is_rtl(*c)).count();
    let angle = raw.quad.angle().to_degrees();
    let vertical_in_image = (angle - 90.0).abs() < 30.0 || (angle + 90.0).abs() < 30.0;
    let direction = if cjk * 2 > letters && vertical_in_image {
        Direction::Ttb
    } else if rtl * 2 > letters {
        Direction::Rtl
    } else {
        Direction::Ltr
    };

    // Words that sit off the line's chord belong to a curved line (a
    // photographed book page): keep their own boxes, which follow the curve.
    let curved = words.iter().any(|w| {
        let (_, t) = project(&raw.quad, w.own.center());
        (t - 0.5).abs() > 0.2
    });
    let mut quad = raw.quad;
    if let (Some(gray), true) = (gray, direction != Direction::Ttb && !curved)
        && let Some(q) = snap_to_ink(gray, &raw.quad, &mut words, cjk > 0, scratch)
    {
        quad = q;
    }

    // Build the text and ranges.
    let mut text = String::new();
    let mut n = 0u32;
    let mut out_words = Vec::with_capacity(words.len());
    for (i, w) in words.iter().enumerate() {
        if i > 0 {
            let a = words[i - 1].text.chars().last().unwrap();
            let b = w.text.chars().next().unwrap();
            if !(is_cjk(a) && is_cjk(b)) {
                text.push(' ');
                n += 1;
            }
        }
        let len = w.text.chars().count() as u32;
        text.push_str(&w.text);
        out_words.push(Word {
            text: w.text.clone(),
            quad: if curved { w.own } else { quad.sub(w.s0, w.s1, 0.0, 1.0) },
            confidence: w.conf,
            range: [n, n + len],
        });
        n += len;
    }
    // Line quad spans its words.
    let s0 = words.iter().map(|w| w.s0).fold(f32::MAX, f32::min);
    let s1 = words.iter().map(|w| w.s1).fold(f32::MIN, f32::max);
    let quad = if curved { quad } else { quad.sub(s0, s1, 0.0, 1.0) };
    Some(Line { text, quad, confidence: line_conf, direction, hyphenated: false, words: out_words })
}

fn otsu(hist: &[u32; 256], total: u32) -> (u8, f32) {
    let sum: f64 = hist.iter().enumerate().map(|(i, &c)| i as f64 * c as f64).sum();
    let (mut sum_b, mut w_b) = (0f64, 0f64);
    let (mut best, mut best_t) = (0f64, 128u8);
    let mut sep = 0f32;
    for (t, &count) in hist.iter().enumerate() {
        w_b += count as f64;
        if w_b == 0.0 {
            continue;
        }
        let w_f = total as f64 - w_b;
        if w_f == 0.0 {
            break;
        }
        sum_b += t as f64 * count as f64;
        let m_b = sum_b / w_b;
        let m_f = (sum - sum_b) / w_f;
        let between = w_b * w_f * (m_b - m_f) * (m_b - m_f);
        if between > best {
            best = between;
            best_t = t as u8;
            sep = (m_f - m_b) as f32;
        }
    }
    (best_t, sep)
}

/// Snap the line and its words to the glyphs. Returns the adjusted line quad
/// (words' s0/s1 are updated in place, relative to it).
fn snap_to_ink(gray: &GrayImage, q: &Quad, words: &mut [WorkWord], cjk: bool, sc: &mut SnapScratch) -> Option<Quad> {
    let len = q.length();
    let thick = q.thickness();
    if thick < 6.0 || len < 4.0 {
        return None;
    }
    // Sample an expanded crop: 30% above and below, a little left and right.
    let pad_t = 0.3f32;
    let pad_s = (0.3 * thick / len).min(0.2);
    let ext = q.sub(-pad_s, 1.0 + pad_s, -pad_t, 1.0 + pad_t);
    let cw = (ext.length().round() as usize).clamp(4, 6000);
    let ch = (ext.thickness().round() as usize).clamp(4, 600);
    sc.crop.resize(cw * ch, 0);
    sc.top_x.resize(cw, 0.0);
    sc.top_y.resize(cw, 0.0);
    sc.dx.resize(cw, 0.0);
    sc.dy.resize(cw, 0.0);
    let inv_cw = 1.0 / cw as f32;
    let inv_ch = 1.0 / ch as f32;
    for x in 0..cw {
        let s = (x as f32 + 0.5) * inv_cw;
        let top = ext.0[0].lerp(ext.0[1], s);
        let bot = ext.0[3].lerp(ext.0[2], s);
        sc.top_x[x] = top.x;
        sc.top_y[x] = top.y;
        sc.dx[x] = bot.x - top.x;
        sc.dy[x] = bot.y - top.y;
    }
    let max_ix = gray.width as f32 - 1.501;
    let max_iy = gray.height as f32 - 1.501;
    // AVX2 uses signed 32-bit offsets. Keep f32 interpolation error well below
    // the spare pixel at the far edge; larger images use clamped sampling.
    let interior = gray.data.len() <= i32::MAX as usize
        && (2..=1 << 20).contains(&gray.width)
        && (2..=1 << 20).contains(&gray.height)
        && ext.0.iter().all(|p| p.x >= 0.501 && p.x <= max_ix && p.y >= 0.501 && p.y <= max_iy);

    // Threshold on the core band only, so neighbouring lines do not skew it.
    let core0 = (ch as f32 * pad_t / (1.0 + 2.0 * pad_t)) as usize;
    let core1 = ch - core0;
    let mut h0 = [0u32; 256];
    let mut h1 = [0u32; 256];
    let mut h2 = [0u32; 256];
    let mut h3 = [0u32; 256];
    let total = ((core1 - core0) * cw) as u32;
    for y in 0..ch {
        let t = (y as f32 + 0.5) * inv_ch;
        let row = &mut sc.crop[y * cw..(y + 1) * cw];
        let in_core = y >= core0 && y < core1;
        if interior {
            crate::simd_img::sample_gray_row_interior(
                &gray.data,
                gray.width as usize,
                &sc.top_x,
                &sc.top_y,
                &sc.dx,
                &sc.dy,
                t,
                row,
            );
            if in_core {
                let (chunks, rem) = row.as_chunks::<4>();
                for &[a, b, c, d] in chunks {
                    h0[a as usize] += 1;
                    h1[b as usize] += 1;
                    h2[c as usize] += 1;
                    h3[d as usize] += 1;
                }
                for &v in rem {
                    h0[v as usize] += 1;
                }
            }
        } else {
            for (x, out) in row.iter_mut().enumerate().take(cw) {
                let px = sc.top_x[x] + sc.dx[x] * t;
                let py = sc.top_y[x] + sc.dy[x] * t;
                let v = gray.sample(px, py).round().clamp(0.0, 255.0) as u8;
                *out = v;
                if in_core {
                    h0[v as usize] += 1;
                }
            }
        }
    }
    for i in 0..256 {
        h0[i] += h1[i] + h2[i] + h3[i];
    }
    let (thr, sep) = otsu(&h0, total);
    if sep < 40.0 {
        return None;
    }
    let dark: u32 = h0[..=thr as usize].iter().sum();
    let ink_dark = dark * 2 <= total;

    // Rows: grow from the core band while rows keep some ink.
    sc.row_ink.clear();
    sc.row_ink.reserve(ch);
    for y in 0..ch {
        sc.row_ink.push(crate::simd_img::count_ink_row(&sc.crop[y * cw..(y + 1) * cw], thr, ink_dark));
    }
    let max_row = *sc.row_ink[core0..core1].iter().max().unwrap_or(&0);
    if max_row == 0 {
        return None;
    }
    let min_row = (max_row / 40).max(1);
    let mut top = (core0..core1).find(|&y| sc.row_ink[y] >= min_row)?;
    let mut bot = (core0..core1).rev().find(|&y| sc.row_ink[y] >= min_row)?;
    while top > 0 && sc.row_ink[top - 1] >= min_row {
        top -= 1;
    }
    while bot + 1 < ch && sc.row_ink[bot + 1] >= min_row {
        bot += 1;
    }
    // A run that reaches the crop edge is probably a neighbouring line; stop at the core.
    if top == 0 {
        top = core0;
    }
    if bot == ch - 1 {
        bot = core1 - 1;
    }
    let bot = bot + 1;
    let t0 = top as f32 / ch as f32 * (1.0 + 2.0 * pad_t) - pad_t;
    let t1 = bot as f32 / ch as f32 * (1.0 + 2.0 * pad_t) - pad_t;
    let adjusted = q.sub(0.0, 1.0, t0, t1);
    if cjk {
        return Some(adjusted);
    }

    // Columns within those rows (branchless AVX2 OR).
    sc.col_ink.clear();
    sc.col_ink.resize(cw, 0);
    for y in top..bot {
        crate::simd_img::or_ink_row(&sc.crop[y * cw..(y + 1) * cw], thr, ink_dark, &mut sc.col_ink);
    }
    let to_col = |s: f32| ((s + pad_s) / (1.0 + 2.0 * pad_s) * cw as f32).clamp(0.0, cw as f32);
    let to_s = |c: f32| c / cw as f32 * (1.0 + 2.0 * pad_s) - pad_s;
    let height = (bot - top) as f32;

    // Ink segments: runs of ink columns, merging gaps narrower than a letter gap.
    let gap = (0.2 * height).max(2.0) as usize;
    sc.segs.clear();
    for (x, &inked) in sc.col_ink.iter().enumerate() {
        if inked != 0 {
            match sc.segs.last_mut() {
                Some(s) if x - s.1 <= gap => s.1 = x + 1,
                _ => sc.segs.push((x, x + 1)),
            }
        }
    }
    if !sc.segs.is_empty() {
        let tol = 0.15 * height;
        let n_segs = sc.segs.len();
        sc.owner.clear();
        sc.owner.resize(n_segs, None);
        sc.shared.clear();
        sc.shared.resize(n_segs, false);
        for (wi, w) in words.iter().enumerate() {
            let (c0, c1) = (to_col(w.s0) - tol, to_col(w.s1) + tol);
            for (si, &(a, b)) in sc.segs.iter().enumerate() {
                let (a, b) = (a as f32, b as f32);
                let ov = (b.min(c1) - a.max(c0)).max(0.0);
                if ov > 0.5 * (b - a) {
                    sc.shared[si] |= sc.owner[si].replace(wi).is_some();
                }
            }
        }
        let mut prev_end = 0f32;
        for (wi, w) in words.iter_mut().enumerate() {
            let (c0, c1) = (to_col(w.s0), to_col(w.s1));
            let mut first_seg: Option<usize> = None;
            let mut last_seg: usize = 0;
            for si in 0..n_segs {
                let owned = sc.owner[si] == Some(wi)
                    || (sc.shared[si] && ((sc.segs[si].1 as f32).min(c1) - (sc.segs[si].0 as f32).max(c0)) > 0.0);
                if owned {
                    if first_seg.is_none() {
                        first_seg = Some(si);
                    }
                    last_seg = si;
                }
            }
            let Some(first_seg) = first_seg else {
                continue;
            };
            let mut n0 = sc.segs[first_seg].0 as f32;
            let mut n1 = sc.segs[last_seg].1 as f32;
            // On a segment shared with a neighbour, keep the engine's boundary,
            // pulled in to the nearest ink.
            if sc.shared[first_seg] {
                let mut x = c0.max(n0) as usize;
                while x < cw && sc.col_ink[x] == 0 {
                    x += 1;
                }
                n0 = x as f32;
            }
            if sc.shared[last_seg] {
                let mut x = (c1.min(n1) as usize).min(cw);
                while x > 0 && sc.col_ink[x - 1] == 0 {
                    x -= 1;
                }
                n1 = x as f32;
            }
            n0 = n0.max(prev_end);
            if n1 <= n0 {
                continue;
            }
            prev_end = n1;
            w.s0 = to_s(n0);
            w.s1 = to_s(n1);
        }
    }
    Some(adjusted)
}
