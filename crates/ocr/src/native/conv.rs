//! NHWC direct dense convolution, register-tiled AVX2+FMA depthwise convolution,
//! tile-pipelined fused FFN, pooling, nearest resize, fused dual-ConvTranspose,
//! LayerNorm, and SVTR multi-head attention (each paired with a portable scalar oracle).

use crate::native::gemm::{
    apply_act_scalar, gemm_packed_multi_k, gemm_packed_tile, has_avx2_fma, Activation, Epilogue,
    PackedB, PanelWidth, MC,
};
use crate::native::math::softmax_inplace;
use crate::native::pool::{AlignedBuf, EnginePool, ThreadScratch};

// ---------- Depthwise weights ([KH, KW, C] NHWC) ----------

pub(crate) struct DwWeights {
    pub data: AlignedBuf,
    pub bias: Option<AlignedBuf>,
    pub kh: usize,
    pub kw: usize,
    pub c: usize,
}

impl DwWeights {
    /// Convert ONNX depthwise weights `[C, 1, KH, KW]` into contiguous `[KH, KW, C]`.
    pub fn from_oihw(w: &[f32], bias: Option<&[f32]>, c: usize, kh: usize, kw: usize) -> Self {
        let mut data = AlignedBuf::zeroed(kh * kw * c);
        let dst = data.as_mut_slice();
        for ch in 0..c {
            for ky in 0..kh {
                for kx in 0..kw {
                    dst[(ky * kw + kx) * c + ch] = w[(ch * kh + ky) * kw + kx];
                }
            }
        }
        let bias = bias.map(AlignedBuf::from_slice);
        DwWeights { data, bias, kh, kw, c }
    }
}

// ---------- Direct NHWC Dense Conv (zero im2col) ----------

/// Compute one output row of a dense NHWC convolution directly from explicit per-`ky` input
/// row pointers (`rows[ky] = Some(row_base)` or `None` when out of vertical bounds).
/// Enables rolling-row ring buffers (`StemV6`) with zero intermediate copies and zero im2col!
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn conv_dense_row_ptrs(
    rows: &[Option<*const f32>],
    in_w: usize,
    ic: usize,
    w: &PackedB,
    kw: usize,
    sw: usize,
    pad_left: usize,
    out_w: usize,
    out_row: *mut f32,
    out_stride: usize,
    epi: Epilogue<'_>,
) {
    let kh = rows.len();
    let ox_start = pad_left.div_ceil(sw).min(out_w);
    let ox_end = if in_w + pad_left >= kw {
        ((in_w + pad_left - kw) / sw + 1).min(out_w)
    } else {
        0
    };
    let has_interior = ox_start < ox_end;

    // 1. Interior pixels: call `gemm_packed_multi_k` across valid `ky` rows directly on NHWC!
    if has_interior {
        let mut slices = [(std::ptr::null::<f32>(), 0usize, 0usize); 4];
        let mut ns = 0usize;
        let ix0 = ox_start * sw - pad_left;
        for (ky, row_opt) in rows.iter().enumerate() {
            if let Some(row_ptr) = *row_opt {
                let a_ptr = unsafe { row_ptr.add(ix0 * ic) };
                slices[ns] = (a_ptr, ky * kw * ic, kw * ic);
                ns += 1;
            }
        }
        unsafe {
            gemm_packed_multi_k(
                &slices[..ns],
                sw * ic,
                w,
                out_row.add(ox_start * out_stride),
                out_stride,
                ox_end - ox_start,
                epi,
            );
        }
    }

    // 2. Border pixels: pack single-pixel zero-padded patch on stack and call `gemm_packed_tile`.
    let border_ranges = if has_interior {
        [(0, ox_start), (ox_end, out_w)]
    } else {
        [(0, out_w), (0, 0)]
    };
    if border_ranges[0].0 < border_ranges[0].1 || border_ranges[1].0 < border_ranges[1].1 {
        let k_total = kh * kw * ic;
        let mut patch_stack = [std::mem::MaybeUninit::<f32>::uninit(); 1024];
        let mut patch_heap = Vec::new();
        let patch_ptr: *mut f32 = if k_total <= patch_stack.len() {
            patch_stack.as_mut_ptr() as *mut f32
        } else {
            patch_heap.resize(k_total, 0.0);
            patch_heap.as_mut_ptr()
        };

        for (bx0, bx1) in border_ranges {
            for ox in bx0..bx1 {
                unsafe { std::ptr::write_bytes(patch_ptr, 0, k_total) };
                let ix_base = ox as isize * sw as isize - pad_left as isize;
                for (ky, row_opt) in rows.iter().enumerate() {
                    let Some(row_ptr) = *row_opt else {
                        continue;
                    };
                    for kx in 0..kw {
                        let ix = ix_base + kx as isize;
                        if ix < 0 || (ix as usize) >= in_w {
                            continue;
                        }
                        let dst_off = (ky * kw + kx) * ic;
                        unsafe {
                            std::ptr::copy_nonoverlapping(
                                row_ptr.add(ix as usize * ic),
                                patch_ptr.add(dst_off),
                                ic,
                            );
                        }
                    }
                }
                unsafe {
                    gemm_packed_tile(
                        patch_ptr,
                        k_total,
                        w,
                        out_row.add(ox * out_stride),
                        out_stride,
                        1,
                        epi,
                    );
                }
            }
        }
    }
}

/// Compute one output row `oy` of a dense NHWC convolution over global output x range `ox0..ox1`,
/// reading from a tile buffer `inp` whose `(0, 0)` element maps to global `(in_y_offset, in_x_offset)`
/// with row width `in_w_buf`, writing `ox1 - ox0` pixels starting at `out_row`.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn conv_dense_row_xrange(
    inp: *const f32,
    in_h_global: usize,
    in_y_offset: usize,
    in_w_global: usize,
    in_x_offset: usize,
    in_w_buf: usize,
    ic: usize,
    w: &PackedB,
    kh: usize,
    kw: usize,
    sh: usize,
    sw: usize,
    pad_top: usize,
    pad_left: usize,
    oy: usize,
    ox0: usize,
    ox1: usize,
    out_row: *mut f32,
    out_stride: usize,
    epi: Epilogue<'_>,
) {
    if ox0 >= ox1 {
        return;
    }
    let iy_base = oy as isize * sh as isize - pad_top as isize;
    let ox_start = pad_left.div_ceil(sw).max(ox0).min(ox1);
    let ox_end = if in_w_global + pad_left >= kw {
        ((in_w_global + pad_left - kw) / sw + 1).max(ox0).min(ox1)
    } else {
        ox0
    };
    let has_interior = ox_start < ox_end;

    // 1. Interior pixels: call `gemm_packed_multi_k` across valid `ky` rows directly on NHWC!
    if has_interior {
        let mut slices = [(std::ptr::null::<f32>(), 0usize, 0usize); 4];
        let mut ns = 0usize;
        let ix0_local = (ox_start * sw - pad_left) - in_x_offset;
        for ky in 0..kh {
            let iy = iy_base + ky as isize;
            if iy >= 0 && (iy as usize) < in_h_global {
                let local_y = iy as usize - in_y_offset;
                let a_ptr = unsafe { inp.add((local_y * in_w_buf + ix0_local) * ic) };
                slices[ns] = (a_ptr, ky * kw * ic, kw * ic);
                ns += 1;
            }
        }
        unsafe {
            gemm_packed_multi_k(
                &slices[..ns],
                sw * ic,
                w,
                out_row.add((ox_start - ox0) * out_stride),
                out_stride,
                ox_end - ox_start,
                epi,
            );
        }
    }

    // 2. Border pixels: pack single-pixel zero-padded patch on stack and call `gemm_packed_tile`.
    let border_ranges = if has_interior {
        [(ox0, ox_start), (ox_end, ox1)]
    } else {
        [(ox0, ox1), (0, 0)]
    };
    if border_ranges[0].0 < border_ranges[0].1 || border_ranges[1].0 < border_ranges[1].1 {
        let k_total = kh * kw * ic;
        let mut patch_stack = [std::mem::MaybeUninit::<f32>::uninit(); 1024];
        let mut patch_heap = Vec::new();
        let patch_ptr: *mut f32 = if k_total <= patch_stack.len() {
            patch_stack.as_mut_ptr() as *mut f32
        } else {
            patch_heap.resize(k_total, 0.0);
            patch_heap.as_mut_ptr()
        };

        for (bx0, bx1) in border_ranges {
            for ox in bx0..bx1 {
                unsafe { std::ptr::write_bytes(patch_ptr, 0, k_total) };
                let ix_base = ox as isize * sw as isize - pad_left as isize;
                for ky in 0..kh {
                    let iy = iy_base + ky as isize;
                    if iy < 0 || (iy as usize) >= in_h_global {
                        continue;
                    }
                    let local_y = iy as usize - in_y_offset;
                    let row_ptr = unsafe { inp.add(local_y * in_w_buf * ic) };
                    for kx in 0..kw {
                        let ix = ix_base + kx as isize;
                        if ix < 0 || (ix as usize) >= in_w_global {
                            continue;
                        }
                        let local_x = ix as usize - in_x_offset;
                        let dst_off = (ky * kw + kx) * ic;
                        unsafe {
                            std::ptr::copy_nonoverlapping(
                                row_ptr.add(local_x * ic),
                                patch_ptr.add(dst_off),
                                ic,
                            );
                        }
                    }
                }
                unsafe {
                    gemm_packed_tile(
                        patch_ptr,
                        k_total,
                        w,
                        out_row.add((ox - ox0) * out_stride),
                        out_stride,
                        1,
                        epi,
                    );
                }
            }
        }
    }
}

/// Compute one full output row `oy` of a dense NHWC convolution using direct unpacked `PackedB` slices.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn conv_dense_row(
    inp: *const f32,
    in_h_global: usize,
    in_y_offset: usize,
    in_w: usize,
    ic: usize,
    w: &PackedB,
    kh: usize,
    kw: usize,
    sh: usize,
    sw: usize,
    pad_top: usize,
    pad_left: usize,
    oy: usize,
    out_w: usize,
    out_row: *mut f32,
    out_stride: usize,
    epi: Epilogue<'_>,
) {
    unsafe {
        conv_dense_row_xrange(
            inp,
            in_h_global,
            in_y_offset,
            in_w,
            0,
            in_w,
            ic,
            w,
            kh,
            kw,
            sh,
            sw,
            pad_top,
            pad_left,
            oy,
            0,
            out_w,
            out_row,
            out_stride,
            epi,
        );
    }
}

/// Scalar oracle for dense NHWC conv (full image, `in_y_offset = 0`).
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn conv_dense_nhwc_scalar(
    inp: &[f32],
    in_h: usize,
    in_w: usize,
    ic: usize,
    w_oihw: &[f32],
    bias: Option<&[f32]>,
    oc: usize,
    kh: usize,
    kw: usize,
    sh: usize,
    sw: usize,
    pad_top: usize,
    pad_left: usize,
    out_h: usize,
    out_w: usize,
    out: &mut [f32],
    out_stride: usize,
    act: Activation,
) {
    for oy in 0..out_h {
        let iy_base = oy as isize * sh as isize - pad_top as isize;
        for ox in 0..out_w {
            let ix_base = ox as isize * sw as isize - pad_left as isize;
            let o_base = (oy * out_w + ox) * out_stride;
            for o in 0..oc {
                let mut acc = bias.map_or(0.0, |b| b[o]);
                for ky in 0..kh {
                    let iy = iy_base + ky as isize;
                    if iy < 0 || (iy as usize) >= in_h {
                        continue;
                    }
                    for kx in 0..kw {
                        let ix = ix_base + kx as isize;
                        if ix < 0 || (ix as usize) >= in_w {
                            continue;
                        }
                        let in_off = (iy as usize * in_w + ix as usize) * ic;
                        for c in 0..ic {
                            let w_idx = ((o * ic + c) * kh + ky) * kw + kx;
                            acc += inp[in_off + c] * w_oihw[w_idx];
                        }
                    }
                }
                out[o_base + o] = apply_act_scalar(acc, act);
            }
        }
    }
}

// ---------- Single-Pass AVX2+FMA NHWC Depthwise Conv ----------

/// Run NHWC depthwise convolution for a single image `[in_h, in_w, C]` -> `[out_h, out_w, C]`,
/// optionally accumulating channel sums (`gap_out`) in the same pass!
#[allow(clippy::too_many_arguments)]
pub(crate) fn dw_conv_nhwc(
    pool: &EnginePool,
    inp: &[f32],
    in_h: usize,
    in_w: usize,
    w: &DwWeights,
    sh: usize,
    sw: usize,
    pad_top: usize,
    pad_left: usize,
    out_h: usize,
    out_w: usize,
    out: &mut [f32],
    act: Activation,
    gap_out: Option<&mut [f32]>,
    scratch: &mut [ThreadScratch],
) {
    let c = w.c;
    let nt = pool.num_threads();
    let compute_gap = gap_out.is_some();
    if compute_gap {
        for s in scratch.iter_mut().take(nt) {
            s.gap.clear();
            s.gap.resize(c, 0.0);
        }
    }

    let inp_addr = inp.as_ptr() as usize;
    let out_addr = out.as_mut_ptr() as usize;
    let gap_ptrs: Vec<usize> = if compute_gap {
        scratch.iter_mut().take(nt).map(|s| s.gap.as_mut_ptr() as usize).collect()
    } else {
        Vec::new()
    };

    // Group rows into chunks so pool dispatch overhead is negligible even for large H.
    let rows_per_task = (out_h / (nt * 4)).clamp(1, 16);
    let n_tasks = out_h.div_ceil(rows_per_task);
    let use_avx2 = has_avx2_fma();

    pool.par_for(n_tasks, |tid, task| {
        let y0 = task * rows_per_task;
        let y1 = (y0 + rows_per_task).min(out_h);
        let gap_ptr = if compute_gap { Some(gap_ptrs[tid] as *mut f32) } else { None };
        for oy in y0..y1 {
            #[cfg(target_arch = "x86_64")]
            if use_avx2 {
                unsafe {
                    dw_conv_row_avx2(
                        inp_addr as *const f32,
                        in_h,
                        in_w,
                        w,
                        sh,
                        sw,
                        pad_top,
                        pad_left,
                        oy,
                        out_w,
                        (out_addr as *mut f32).add(oy * out_w * c),
                        act,
                        gap_ptr,
                    );
                }
                continue;
            }
            let _ = use_avx2;
            unsafe {
                dw_conv_row_scalar(
                    inp_addr as *const f32,
                    in_h,
                    in_w,
                    w,
                    sh,
                    sw,
                    pad_top,
                    pad_left,
                    oy,
                    out_w,
                    (out_addr as *mut f32).add(oy * out_w * c),
                    act,
                    gap_ptr,
                );
            }
        }
    });

    if let Some(gap) = gap_out {
        gap.fill(0.0);
        for s in scratch.iter().take(nt) {
            for (d, &v) in gap.iter_mut().zip(s.gap.iter()) {
                *d += v;
            }
        }
        let inv = 1.0 / (out_h * out_w) as f32;
        for d in gap.iter_mut() {
            *d *= inv;
        }
    }
}

/// Single-threaded single-image depthwise conv (used inside batched recognition where
/// outer parallelism runs over batch items or rows).
#[allow(clippy::too_many_arguments)]
pub(crate) fn dw_conv_nhwc_single(
    inp: &[f32],
    in_h: usize,
    in_w: usize,
    w: &DwWeights,
    sh: usize,
    sw: usize,
    pad_top: usize,
    pad_left: usize,
    out_h: usize,
    out_w: usize,
    out: &mut [f32],
    act: Activation,
    mut gap_out: Option<&mut [f32]>,
) {
    let c = w.c;
    if let Some(g) = gap_out.as_deref_mut() {
        g.fill(0.0);
    }
    let gap_ptr = gap_out.as_deref_mut().map(|g| g.as_mut_ptr());
    let use_avx2 = has_avx2_fma();
    for oy in 0..out_h {
        #[cfg(target_arch = "x86_64")]
        if use_avx2 {
            unsafe {
                dw_conv_row_avx2(
                    inp.as_ptr(),
                    in_h,
                    in_w,
                    w,
                    sh,
                    sw,
                    pad_top,
                    pad_left,
                    oy,
                    out_w,
                    out.as_mut_ptr().add(oy * out_w * c),
                    act,
                    gap_ptr,
                );
            }
            continue;
        }
        let _ = use_avx2;
        unsafe {
            dw_conv_row_scalar(
                inp.as_ptr(),
                in_h,
                in_w,
                w,
                sh,
                sw,
                pad_top,
                pad_left,
                oy,
                out_w,
                out.as_mut_ptr().add(oy * out_w * c),
                act,
                gap_ptr,
            );
        }
    }
    if let Some(gap) = gap_out {
        let inv = 1.0 / (out_h * out_w) as f32;
        for d in gap.iter_mut() {
            *d *= inv;
        }
    }
}

/// Scalar oracle for depthwise NHWC conv.
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn dw_conv_nhwc_scalar(
    inp: &[f32],
    in_h: usize,
    in_w: usize,
    w: &DwWeights,
    sh: usize,
    sw: usize,
    pad_top: usize,
    pad_left: usize,
    out_h: usize,
    out_w: usize,
    out: &mut [f32],
    act: Activation,
    mut gap_out: Option<&mut [f32]>,
) {
    let c = w.c;
    if let Some(g) = gap_out.as_deref_mut() {
        g.fill(0.0);
    }
    let gap_ptr = gap_out.as_deref_mut().map(|g| g.as_mut_ptr());
    for oy in 0..out_h {
        unsafe {
            dw_conv_row_scalar(
                inp.as_ptr(),
                in_h,
                in_w,
                w,
                sh,
                sw,
                pad_top,
                pad_left,
                oy,
                out_w,
                out.as_mut_ptr().add(oy * out_w * c),
                act,
                gap_ptr,
            );
        }
    }
    if let Some(gap) = gap_out {
        let inv = 1.0 / (out_h * out_w) as f32;
        for d in gap.iter_mut() {
            *d *= inv;
        }
    }
}

#[allow(clippy::too_many_arguments)]
unsafe fn dw_conv_row_scalar(
    inp: *const f32,
    in_h: usize,
    in_w: usize,
    w: &DwWeights,
    sh: usize,
    sw: usize,
    pad_top: usize,
    pad_left: usize,
    oy: usize,
    out_w: usize,
    out_row: *mut f32,
    act: Activation,
    gap_acc: Option<*mut f32>,
) {
    let c = w.c;
    let kh = w.kh;
    let kw = w.kw;
    let w_ptr = w.data.as_ptr();
    let b_ptr = w.bias.as_ref().map(|b| b.as_ptr());
    let iy_base = oy as isize * sh as isize - pad_top as isize;

    for ox in 0..out_w {
        let ix_base = ox as isize * sw as isize - pad_left as isize;
        let dst = unsafe { out_row.add(ox * c) };
        if let Some(bp) = b_ptr {
            unsafe { std::ptr::copy_nonoverlapping(bp, dst, c) };
        } else {
            unsafe { std::ptr::write_bytes(dst, 0, c) };
        }
        for ky in 0..kh {
            let iy = iy_base + ky as isize;
            if iy < 0 || (iy as usize) >= in_h {
                continue;
            }
            let in_y = unsafe { inp.add(iy as usize * in_w * c) };
            for kx in 0..kw {
                let ix = ix_base + kx as isize;
                if ix < 0 || (ix as usize) >= in_w {
                    continue;
                }
                let src = unsafe { in_y.add(ix as usize * c) };
                let wp = unsafe { w_ptr.add((ky * kw + kx) * c) };
                for ch in 0..c {
                    unsafe {
                        *dst.add(ch) += *src.add(ch) * *wp.add(ch);
                    }
                }
            }
        }
        if act != Activation::None {
            for ch in 0..c {
                unsafe { *dst.add(ch) = apply_act_scalar(*dst.add(ch), act) };
            }
        }
        if let Some(gp) = gap_acc {
            for ch in 0..c {
                unsafe { *gp.add(ch) += *dst.add(ch) };
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[repr(C, align(32))]
struct DwStripAcc {
    data: [f32; 64 * 8],
}

/// Portable scalar oracle for a sub-range `x0..x1` of one row `oy` of `3x3` pad-1 depthwise conv.
/// Writes `(x1 - x0) * c` floats into `out_buf`.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn dw3x3_row_range_scalar(
    inp: *const f32,
    in_h: usize,
    in_w: usize,
    w: &DwWeights,
    sh: usize,
    sw: usize,
    oy: usize,
    x0: usize,
    x1: usize,
    out_buf: *mut f32,
    act: Activation,
    gap_acc: Option<*mut f32>,
) {
    let c = w.c;
    let w_ptr = w.data.as_ptr();
    let b_ptr = w.bias.as_ref().map(|b| b.as_ptr());
    let iy_base = oy as isize * sh as isize - 1;

    for ox in x0..x1 {
        let ix_base = ox as isize * sw as isize - 1;
        let dst = unsafe { out_buf.add((ox - x0) * c) };
        if let Some(bp) = b_ptr {
            unsafe { std::ptr::copy_nonoverlapping(bp, dst, c) };
        } else {
            unsafe { std::ptr::write_bytes(dst, 0, c) };
        }
        for ky in 0..3 {
            let iy = iy_base + ky as isize;
            if iy < 0 || (iy as usize) >= in_h {
                continue;
            }
            let in_y = unsafe { inp.add(iy as usize * in_w * c) };
            for kx in 0..3 {
                let ix = ix_base + kx as isize;
                if ix < 0 || (ix as usize) >= in_w {
                    continue;
                }
                let src = unsafe { in_y.add(ix as usize * c) };
                let wp = unsafe { w_ptr.add((ky * 3 + kx) * c) };
                for ch in 0..c {
                    unsafe { *dst.add(ch) += *src.add(ch) * *wp.add(ch) };
                }
            }
        }
        if act != Activation::None {
            for ch in 0..c {
                unsafe { *dst.add(ch) = apply_act_scalar(*dst.add(ch), act) };
            }
        }
        if let Some(gp) = gap_acc {
            for ch in 0..c {
                unsafe { *gp.add(ch) += *dst.add(ch) };
            }
        }
    }
}

/// Dispatch `3x3` pad-1 depthwise conv for sub-range `x0..x1` of row `oy` into `out_buf`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn dw3x3_row_range(
    inp: *const f32,
    in_h: usize,
    in_w: usize,
    w: &DwWeights,
    sh: usize,
    sw: usize,
    oy: usize,
    x0: usize,
    x1: usize,
    out_buf: *mut f32,
    act: Activation,
    gap_acc: Option<*mut f32>,
) {
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() && (sw == 1 || sw == 2) {
        unsafe { dw3x3_row_range_avx2(inp, in_h, in_w, w, sh, sw, oy, x0, x1, out_buf, act, gap_acc) };
        return;
    }
    unsafe { dw3x3_row_range_scalar(inp, in_h, in_w, w, sh, sw, oy, x0, x1, out_buf, act, gap_acc) };
}

/// Tight zero-spill interior `3x3` stride-1 depthwise kernel (`Activation::None`, no GAP):
/// Pins all 9 weights (`w00..w22`) + `bvec` + 4 accumulators (`a0..a3`) + 1 sliding input reg
/// in 15 YMMs (zero stack spills, weights loaded once per L1d tile `(tx0..tx1)`).
#[cfg(target_arch = "x86_64")]
#[inline(never)]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn dw3x3_interior_s1_plain_avx2(
    r0_base: *const f32,
    r1_base: *const f32,
    r2_base: *const f32,
    w_ptr: *const f32,
    b_ptr: Option<*const f32>,
    c: usize,
    c8: usize,
    x0: usize,
    tx0: usize,
    tx1: usize,
    out_buf: *mut f32,
) {
    use std::arch::x86_64::*;
    let n_quads = (tx1 - tx0) >> 2;
    let in_off0 = (tx0 - 1) * c;
    let out_off0 = (tx0 - x0) * c;
    let c2 = 2 * c;
    let c3 = 3 * c;
    let c4 = 4 * c;
    let c5 = 5 * c;
    let mut ch = 0usize;
    while ch < c8 {
        let bvec = if let Some(bp) = b_ptr {
            unsafe { _mm256_loadu_ps(bp.add(ch)) }
        } else {
            _mm256_setzero_ps()
        };
        let wr0 = unsafe { w_ptr.add(ch) };
        let wr1 = unsafe { w_ptr.add(c3 + ch) };
        let wr2 = unsafe { w_ptr.add(6 * c + ch) };
        let w00 = unsafe { _mm256_loadu_ps(wr0) };
        let w01 = unsafe { _mm256_loadu_ps(wr0.add(c)) };
        let w02 = unsafe { _mm256_loadu_ps(wr0.add(c2)) };
        let w10 = unsafe { _mm256_loadu_ps(wr1) };
        let w11 = unsafe { _mm256_loadu_ps(wr1.add(c)) };
        let w12 = unsafe { _mm256_loadu_ps(wr1.add(c2)) };
        let w20 = unsafe { _mm256_loadu_ps(wr2) };
        let w21 = unsafe { _mm256_loadu_ps(wr2.add(c)) };
        let w22 = unsafe { _mm256_loadu_ps(wr2.add(c2)) };

        let mut p0 = unsafe { r0_base.add(in_off0 + ch) };
        let mut p1 = unsafe { r1_base.add(in_off0 + ch) };
        let mut p2 = unsafe { r2_base.add(in_off0 + ch) };
        let mut dst = unsafe { out_buf.add(out_off0 + ch) };
        let mut rem = n_quads;

        macro_rules! row_accum {
            ($p:expr, $wa:expr, $wb:expr, $wc:expr, $a0:expr, $a1:expr, $a2:expr, $a3:expr) => {{
                let p = $p;
                let v = unsafe { _mm256_loadu_ps(p) };
                $a0 = _mm256_fmadd_ps(v, $wa, $a0);
                let v = unsafe { _mm256_loadu_ps(p.add(c)) };
                $a0 = _mm256_fmadd_ps(v, $wb, $a0);
                $a1 = _mm256_fmadd_ps(v, $wa, $a1);
                let v = unsafe { _mm256_loadu_ps(p.add(c2)) };
                $a0 = _mm256_fmadd_ps(v, $wc, $a0);
                $a1 = _mm256_fmadd_ps(v, $wb, $a1);
                $a2 = _mm256_fmadd_ps(v, $wa, $a2);
                let v = unsafe { _mm256_loadu_ps(p.add(c3)) };
                $a1 = _mm256_fmadd_ps(v, $wc, $a1);
                $a2 = _mm256_fmadd_ps(v, $wb, $a2);
                $a3 = _mm256_fmadd_ps(v, $wa, $a3);
                let v = unsafe { _mm256_loadu_ps(p.add(c4)) };
                $a2 = _mm256_fmadd_ps(v, $wc, $a2);
                $a3 = _mm256_fmadd_ps(v, $wb, $a3);
                let v = unsafe { _mm256_loadu_ps(p.add(c5)) };
                $a3 = _mm256_fmadd_ps(v, $wc, $a3);
            }};
        }

        while rem > 0 {
            let (mut a0, mut a1, mut a2, mut a3) = (bvec, bvec, bvec, bvec);
            row_accum!(p0, w00, w01, w02, a0, a1, a2, a3);
            row_accum!(p1, w10, w11, w12, a0, a1, a2, a3);
            row_accum!(p2, w20, w21, w22, a0, a1, a2, a3);
            unsafe {
                _mm256_storeu_ps(dst, a0);
                _mm256_storeu_ps(dst.add(c), a1);
                _mm256_storeu_ps(dst.add(c2), a2);
                _mm256_storeu_ps(dst.add(c3), a3);
                p0 = p0.add(c4);
                p1 = p1.add(c4);
                p2 = p2.add(c4);
                dst = dst.add(c4);
            }
            rem -= 1;
        }
        ch += 8;
    }
}

/// Zero-stack direct 3-row AVX2+FMA `3x3` pad-1 depthwise kernel (`sw in {1, 2}`):
/// Keeps all 3 input rows + output strip inside L1d and avoids `DwStripAcc` stack traffic.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn dw3x3_row_range_avx2(
    inp: *const f32,
    in_h: usize,
    in_w: usize,
    w: &DwWeights,
    sh: usize,
    sw: usize,
    oy: usize,
    x0: usize,
    x1: usize,
    out_buf: *mut f32,
    act: Activation,
    gap_acc: Option<*mut f32>,
) {
    use std::arch::x86_64::*;
    if x0 >= x1 {
        return;
    }
    let c = w.c;
    let c8 = c & !7;
    let w_ptr = w.data.as_ptr();
    let b_ptr = w.bias.as_ref().map(|b| b.as_ptr());
    let iy_base = oy as isize * sh as isize - 1;
    let has_r0 = iy_base >= 0 && (iy_base as usize) < in_h;
    let has_r1 = iy_base + 1 >= 0 && ((iy_base + 1) as usize) < in_h;
    let has_r2 = iy_base + 2 >= 0 && ((iy_base + 2) as usize) < in_h;

    let g_int0 = 1usize;
    let g_int1 = if in_w >= 2 { (in_w - 2) / sw + 1 } else { 0 };
    let int0 = g_int0.clamp(x0, x1);
    let int1 = g_int1.clamp(int0, x1);
    let quad_end = int0 + ((int1 - int0) & !3);

    let do_pixel = |ox: usize| {
        let ix_base = ox as isize * sw as isize - 1;
        let dst = unsafe { out_buf.add((ox - x0) * c) };
        let mut ch = 0usize;
        while ch + 8 <= c {
            let mut acc = if let Some(bp) = b_ptr {
                unsafe { _mm256_loadu_ps(bp.add(ch)) }
            } else {
                _mm256_setzero_ps()
            };
            for ky in 0..3 {
                let iy = iy_base + ky as isize;
                if iy < 0 || (iy as usize) >= in_h {
                    continue;
                }
                let in_y = unsafe { inp.add(iy as usize * in_w * c + ch) };
                for kx in 0..3 {
                    let ix = ix_base + kx as isize;
                    if ix < 0 || (ix as usize) >= in_w {
                        continue;
                    }
                    let src = unsafe { _mm256_loadu_ps(in_y.add(ix as usize * c)) };
                    let wv = unsafe { _mm256_loadu_ps(w_ptr.add((ky * 3 + kx) * c + ch)) };
                    acc = _mm256_fmadd_ps(src, wv, acc);
                }
            }
            if act != Activation::None {
                acc = unsafe { apply_act_vec(acc, act) };
            }
            unsafe { _mm256_storeu_ps(dst.add(ch), acc) };
            if let Some(gp) = gap_acc {
                let g = unsafe { _mm256_loadu_ps(gp.add(ch)) };
                unsafe { _mm256_storeu_ps(gp.add(ch), _mm256_add_ps(g, acc)) };
            }
            ch += 8;
        }
        while ch < c {
            let mut acc = b_ptr.map_or(0.0, |bp| unsafe { *bp.add(ch) });
            for ky in 0..3 {
                let iy = iy_base + ky as isize;
                if iy < 0 || (iy as usize) >= in_h {
                    continue;
                }
                for kx in 0..3 {
                    let ix = ix_base + kx as isize;
                    if ix < 0 || (ix as usize) >= in_w {
                        continue;
                    }
                    acc += unsafe {
                        *inp.add((iy as usize * in_w + ix as usize) * c + ch)
                            * *w_ptr.add((ky * 3 + kx) * c + ch)
                    };
                }
            }
            acc = apply_act_scalar(acc, act);
            unsafe { *dst.add(ch) = acc };
            if let Some(gp) = gap_acc {
                unsafe { *gp.add(ch) += acc };
            }
            ch += 1;
        }
    };

    for ox in x0..int0 {
        do_pixel(ox);
    }

    if int0 < quad_end && c8 > 0 {
        let r0_base = if has_r0 { unsafe { inp.add(iy_base as usize * in_w * c) } } else { std::ptr::null() };
        let r1_base = if has_r1 { unsafe { inp.add((iy_base + 1) as usize * in_w * c) } } else { std::ptr::null() };
        let r2_base = if has_r2 { unsafe { inp.add((iy_base + 2) as usize * in_w * c) } } else { std::ptr::null() };
        let all3 = has_r0 && has_r1 && has_r2;

        // Keep all 3 input rows + output strip resident inside Zen 3's 32 KB L1d across `ch` passes!
        let tx_step = (2048 / c.max(1)).clamp(4, 32) & !3;
        let fast_plain = act == Activation::None && gap_acc.is_none();
        let mut tx0 = int0;
        while tx0 < quad_end {
            let tx1 = (tx0 + tx_step).min(quad_end);
            if sw == 1 && all3 && fast_plain {
                unsafe {
                    dw3x3_interior_s1_plain_avx2(
                        r0_base, r1_base, r2_base, w_ptr, b_ptr, c, c8, x0, tx0, tx1, out_buf,
                    );
                }
            } else {
                let mut ch = 0usize;
                while ch < c8 {
                    let bvec = if let Some(bp) = b_ptr {
                        unsafe { _mm256_loadu_ps(bp.add(ch)) }
                    } else {
                        _mm256_setzero_ps()
                    };
                    let mut gsum = _mm256_setzero_ps();

                    // Load 3 weights per row on demand -> peak 10-11 YMMs <= 16 YMMs (ZERO stack spills!).
                    macro_rules! accum_row_sw1 {
                        ($p:expr, $wbase:expr, $a0:expr, $a1:expr, $a2:expr, $a3:expr) => {{
                            let ptr = $p;
                            let wb_ptr = $wbase;
                            let wa = unsafe { _mm256_loadu_ps(wb_ptr) };
                            let wb = unsafe { _mm256_loadu_ps(wb_ptr.add(c)) };
                            let wc = unsafe { _mm256_loadu_ps(wb_ptr.add(2 * c)) };
                            let x = unsafe { _mm256_loadu_ps(ptr) };
                            let y = unsafe { _mm256_loadu_ps(ptr.add(c)) };
                            $a0 = _mm256_fmadd_ps(x, wa, $a0);
                            $a0 = _mm256_fmadd_ps(y, wb, $a0);
                            $a1 = _mm256_fmadd_ps(y, wa, $a1);
                            let x = unsafe { _mm256_loadu_ps(ptr.add(2 * c)) };
                            let y = unsafe { _mm256_loadu_ps(ptr.add(3 * c)) };
                            $a0 = _mm256_fmadd_ps(x, wc, $a0);
                            $a1 = _mm256_fmadd_ps(x, wb, $a1);
                            $a2 = _mm256_fmadd_ps(x, wa, $a2);
                            $a1 = _mm256_fmadd_ps(y, wc, $a1);
                            $a2 = _mm256_fmadd_ps(y, wb, $a2);
                            $a3 = _mm256_fmadd_ps(y, wa, $a3);
                            let x = unsafe { _mm256_loadu_ps(ptr.add(4 * c)) };
                            let y = unsafe { _mm256_loadu_ps(ptr.add(5 * c)) };
                            $a2 = _mm256_fmadd_ps(x, wc, $a2);
                            $a3 = _mm256_fmadd_ps(x, wb, $a3);
                            $a3 = _mm256_fmadd_ps(y, wc, $a3);
                        }};
                    }

                    macro_rules! accum_row_sw2 {
                        ($p:expr, $wbase:expr, $a0:expr, $a1:expr, $a2:expr, $a3:expr) => {{
                            let ptr = $p;
                            let wb_ptr = $wbase;
                            let wa = unsafe { _mm256_loadu_ps(wb_ptr) };
                            let wb = unsafe { _mm256_loadu_ps(wb_ptr.add(c)) };
                            let wc = unsafe { _mm256_loadu_ps(wb_ptr.add(2 * c)) };
                            let x = unsafe { _mm256_loadu_ps(ptr) };
                            let y = unsafe { _mm256_loadu_ps(ptr.add(c)) };
                            $a0 = _mm256_fmadd_ps(x, wa, $a0);
                            $a0 = _mm256_fmadd_ps(y, wb, $a0);
                            let x = unsafe { _mm256_loadu_ps(ptr.add(2 * c)) };
                            let y = unsafe { _mm256_loadu_ps(ptr.add(3 * c)) };
                            $a0 = _mm256_fmadd_ps(x, wc, $a0);
                            $a1 = _mm256_fmadd_ps(x, wa, $a1);
                            $a1 = _mm256_fmadd_ps(y, wb, $a1);
                            let x = unsafe { _mm256_loadu_ps(ptr.add(4 * c)) };
                            let y = unsafe { _mm256_loadu_ps(ptr.add(5 * c)) };
                            $a1 = _mm256_fmadd_ps(x, wc, $a1);
                            $a2 = _mm256_fmadd_ps(x, wa, $a2);
                            $a2 = _mm256_fmadd_ps(y, wb, $a2);
                            let x = unsafe { _mm256_loadu_ps(ptr.add(6 * c)) };
                            let y = unsafe { _mm256_loadu_ps(ptr.add(7 * c)) };
                            $a2 = _mm256_fmadd_ps(x, wc, $a2);
                            $a3 = _mm256_fmadd_ps(x, wa, $a3);
                            $a3 = _mm256_fmadd_ps(y, wb, $a3);
                            let x = unsafe { _mm256_loadu_ps(ptr.add(8 * c)) };
                            $a3 = _mm256_fmadd_ps(x, wc, $a3);
                        }};
                    }

                    let wr0 = unsafe { w_ptr.add(ch) };
                    let wr1 = unsafe { w_ptr.add(3 * c + ch) };
                    let wr2 = unsafe { w_ptr.add(6 * c + ch) };

                    if sw == 1 {
                        let mut ox = tx0;
                        while ox < tx1 {
                            let ix_off = (ox - 1) * c + ch;
                            let (mut a0, mut a1, mut a2, mut a3) = (bvec, bvec, bvec, bvec);
                            if has_r0 { accum_row_sw1!(unsafe { r0_base.add(ix_off) }, wr0, a0, a1, a2, a3); }
                            if has_r1 { accum_row_sw1!(unsafe { r1_base.add(ix_off) }, wr1, a0, a1, a2, a3); }
                            if has_r2 { accum_row_sw1!(unsafe { r2_base.add(ix_off) }, wr2, a0, a1, a2, a3); }
                            if act != Activation::None {
                                a0 = unsafe { apply_act_vec(a0, act) };
                                a1 = unsafe { apply_act_vec(a1, act) };
                                a2 = unsafe { apply_act_vec(a2, act) };
                                a3 = unsafe { apply_act_vec(a3, act) };
                            }
                            let d0 = unsafe { out_buf.add((ox - x0) * c + ch) };
                            unsafe {
                                _mm256_storeu_ps(d0, a0);
                                _mm256_storeu_ps(d0.add(c), a1);
                                _mm256_storeu_ps(d0.add(2 * c), a2);
                                _mm256_storeu_ps(d0.add(3 * c), a3);
                            }
                            if gap_acc.is_some() {
                                gsum = _mm256_add_ps(gsum, _mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3)));
                            }
                            ox += 4;
                        }
                    } else if all3 && fast_plain {
                        let mut ox = tx0;
                        while ox < tx1 {
                            let ix_off = (ox * 2 - 1) * c + ch;
                            let (mut a0, mut a1, mut a2, mut a3) = (bvec, bvec, bvec, bvec);
                            accum_row_sw2!(unsafe { r0_base.add(ix_off) }, wr0, a0, a1, a2, a3);
                            accum_row_sw2!(unsafe { r1_base.add(ix_off) }, wr1, a0, a1, a2, a3);
                            accum_row_sw2!(unsafe { r2_base.add(ix_off) }, wr2, a0, a1, a2, a3);
                            let d0 = unsafe { out_buf.add((ox - x0) * c + ch) };
                            unsafe {
                                _mm256_storeu_ps(d0, a0);
                                _mm256_storeu_ps(d0.add(c), a1);
                                _mm256_storeu_ps(d0.add(2 * c), a2);
                                _mm256_storeu_ps(d0.add(3 * c), a3);
                            }
                            ox += 4;
                        }
                    } else {
                        let mut ox = tx0;
                        while ox < tx1 {
                            let ix_off = (ox * 2 - 1) * c + ch;
                            let (mut a0, mut a1, mut a2, mut a3) = (bvec, bvec, bvec, bvec);
                            if has_r0 { accum_row_sw2!(unsafe { r0_base.add(ix_off) }, wr0, a0, a1, a2, a3); }
                            if has_r1 { accum_row_sw2!(unsafe { r1_base.add(ix_off) }, wr1, a0, a1, a2, a3); }
                            if has_r2 { accum_row_sw2!(unsafe { r2_base.add(ix_off) }, wr2, a0, a1, a2, a3); }
                            if act != Activation::None {
                                a0 = unsafe { apply_act_vec(a0, act) };
                                a1 = unsafe { apply_act_vec(a1, act) };
                                a2 = unsafe { apply_act_vec(a2, act) };
                                a3 = unsafe { apply_act_vec(a3, act) };
                            }
                            let d0 = unsafe { out_buf.add((ox - x0) * c + ch) };
                            unsafe {
                                _mm256_storeu_ps(d0, a0);
                                _mm256_storeu_ps(d0.add(c), a1);
                                _mm256_storeu_ps(d0.add(2 * c), a2);
                                _mm256_storeu_ps(d0.add(3 * c), a3);
                            }
                            if gap_acc.is_some() {
                                gsum = _mm256_add_ps(gsum, _mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3)));
                            }
                            ox += 4;
                        }
                    }
                    if let Some(gp) = gap_acc {
                        let prev = unsafe { _mm256_loadu_ps(gp.add(ch)) };
                        unsafe { _mm256_storeu_ps(gp.add(ch), _mm256_add_ps(prev, gsum)) };
                    }
                    ch += 8;
                }
            }
            if c8 < c {
                for ox in tx0..tx1 {
                    let ix_base = ox * sw - 1;
                    let dst = unsafe { out_buf.add((ox - x0) * c) };
                    for ch in c8..c {
                        let mut acc = b_ptr.map_or(0.0, |bp| unsafe { *bp.add(ch) });
                        for ky in 0..3 {
                            let iy = iy_base + ky as isize;
                            if iy < 0 || (iy as usize) >= in_h {
                                continue;
                            }
                            for kx in 0..3 {
                                acc += unsafe {
                                    *inp.add((iy as usize * in_w + ix_base + kx) * c + ch)
                                        * *w_ptr.add((ky * 3 + kx) * c + ch)
                                };
                            }
                        }
                        acc = apply_act_scalar(acc, act);
                        unsafe { *dst.add(ch) = acc };
                        if let Some(gp) = gap_acc {
                            unsafe { *gp.add(ch) += acc };
                        }
                    }
                }
            }
            tx0 = tx1;
        }
    }

    for ox in quad_end..x1 {
        do_pixel(ox);
    }
}

/// Scalar depthwise row kernel from an explicit `kh`-length table of row pointers (for ring buffers).
#[allow(clippy::too_many_arguments)]
unsafe fn dw_conv_row_ptrs_scalar(
    row_ptrs: &[Option<*const f32>],
    in_w: usize,
    w: &DwWeights,
    pad_left: usize,
    out_w: usize,
    out_row: *mut f32,
    act: Activation,
    gap_acc: Option<*mut f32>,
) {
    let c = w.c;
    let kw = w.kw;
    let w_ptr = w.data.as_ptr();
    let b_ptr = w.bias.as_ref().map(|b| b.as_ptr());

    for ox in 0..out_w {
        let ix_base = ox as isize - pad_left as isize;
        let dst = unsafe { out_row.add(ox * c) };
        if let Some(bp) = b_ptr {
            unsafe { std::ptr::copy_nonoverlapping(bp, dst, c) };
        } else {
            unsafe { std::ptr::write_bytes(dst, 0, c) };
        }
        for (ky, rp_opt) in row_ptrs.iter().enumerate() {
            let Some(in_y) = *rp_opt else { continue };
            for kx in 0..kw {
                let ix = ix_base + kx as isize;
                if ix < 0 || (ix as usize) >= in_w {
                    continue;
                }
                let src = unsafe { in_y.add(ix as usize * c) };
                let wp = unsafe { w_ptr.add((ky * kw + kx) * c) };
                for ch in 0..c {
                    unsafe {
                        *dst.add(ch) += *src.add(ch) * *wp.add(ch);
                    }
                }
            }
        }
        if act != Activation::None {
            for ch in 0..c {
                unsafe { *dst.add(ch) = apply_act_scalar(*dst.add(ch), act) };
            }
        }
        if let Some(gp) = gap_acc {
            for ch in 0..c {
                unsafe { *gp.add(ch) += *dst.add(ch) };
            }
        }
    }
}

/// Zero-4K-aliasing `ky`-outer sliding-register AVX2+FMA depthwise row kernel for `sw == 1`
/// and `kw in {3, 5, 7}` reading from explicit row pointers `row_ptrs[0..kh]` (supports both
/// contiguous tensors and L2 rolling ring buffers!).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn dw_conv_row_ptrs_avx2(
    row_ptrs: &[Option<*const f32>],
    in_w: usize,
    w: &DwWeights,
    pad_left: usize,
    out_w: usize,
    out_row: *mut f32,
    act: Activation,
    gap_acc: Option<*mut f32>,
) {
    use std::arch::x86_64::*;
    let c = w.c;
    let kh = w.kh;
    let kw = w.kw;
    let w_ptr = w.data.as_ptr();
    let b_ptr = w.bias.as_ref().map(|b| b.as_ptr());

    let ox_start = pad_left.min(out_w);
    let ox_end = if in_w + pad_left >= kw {
        (in_w + pad_left - kw + 1).min(out_w)
    } else {
        0
    };
    let c8 = c & !7;

    let mut ky_first = kh;
    let mut ky_last = 0usize;
    for (ky, rp) in row_ptrs.iter().enumerate().take(kh) {
        if rp.is_some() {
            if ky_first == kh {
                ky_first = ky;
            }
            ky_last = ky;
        }
    }

    if ox_start + 4 <= ox_end && c8 > 0 && ky_first < kh {
        let mut strip = std::mem::MaybeUninit::<DwStripAcc>::uninit();
        let acc_base = strip.as_mut_ptr() as *mut f32;
        let ox_quad_end = ox_start + ((ox_end - ox_start) & !3);

        let mut tx0 = ox_start;
        while tx0 < ox_quad_end {
            let tx1 = (tx0 + 64).min(ox_quad_end);
            let tile_w = tx1 - tx0; // multiple of 4, <= 64
            let ix_tile = tx0 - pad_left;

            let mut ch = 0usize;
            while ch < c8 {
                let bvec = if let Some(bp) = b_ptr {
                    unsafe { _mm256_loadu_ps(bp.add(ch)) }
                } else {
                    _mm256_setzero_ps()
                };
                let mut gsum = _mm256_setzero_ps();

                for (ky, rp_opt) in row_ptrs.iter().enumerate().take(ky_last + 1).skip(ky_first) {
                    let Some(rp) = *rp_opt else { continue };
                    let in_row = unsafe { rp.add(ix_tile * c + ch) };
                    let w_ky = unsafe { w_ptr.add(ky * kw * c + ch) };
                    let is_first = ky == ky_first;
                    let is_last = ky == ky_last;

                    if kw == 7 {
                        let w0 = unsafe { _mm256_loadu_ps(w_ky) };
                        let w1 = unsafe { _mm256_loadu_ps(w_ky.add(c)) };
                        let w2 = unsafe { _mm256_loadu_ps(w_ky.add(2 * c)) };
                        let w3 = unsafe { _mm256_loadu_ps(w_ky.add(3 * c)) };
                        let w4 = unsafe { _mm256_loadu_ps(w_ky.add(4 * c)) };
                        let w5 = unsafe { _mm256_loadu_ps(w_ky.add(5 * c)) };
                        let w6 = unsafe { _mm256_loadu_ps(w_ky.add(6 * c)) };

                        let mut dx = 0usize;
                        while dx < tile_w {
                            let (mut a0, mut a1, mut a2, mut a3) = if is_first {
                                (bvec, bvec, bvec, bvec)
                            } else {
                                let ap = unsafe { acc_base.add(dx * 8) };
                                unsafe {
                                    (
                                        _mm256_load_ps(ap),
                                        _mm256_load_ps(ap.add(8)),
                                        _mm256_load_ps(ap.add(16)),
                                        _mm256_load_ps(ap.add(24)),
                                    )
                                }
                            };
                            let p = unsafe { in_row.add(dx * c) };
                            let mut x0 = unsafe { _mm256_loadu_ps(p) };
                            let mut x1 = unsafe { _mm256_loadu_ps(p.add(c)) };
                            let mut x2 = unsafe { _mm256_loadu_ps(p.add(2 * c)) };
                            let mut x3 = unsafe { _mm256_loadu_ps(p.add(3 * c)) };
                            a0 = _mm256_fmadd_ps(x0, w0, a0);
                            a1 = _mm256_fmadd_ps(x1, w0, a1);
                            a2 = _mm256_fmadd_ps(x2, w0, a2);
                            a3 = _mm256_fmadd_ps(x3, w0, a3);

                            x0 = unsafe { _mm256_loadu_ps(p.add(4 * c)) };
                            a0 = _mm256_fmadd_ps(x1, w1, a0);
                            a1 = _mm256_fmadd_ps(x2, w1, a1);
                            a2 = _mm256_fmadd_ps(x3, w1, a2);
                            a3 = _mm256_fmadd_ps(x0, w1, a3);

                            x1 = unsafe { _mm256_loadu_ps(p.add(5 * c)) };
                            a0 = _mm256_fmadd_ps(x2, w2, a0);
                            a1 = _mm256_fmadd_ps(x3, w2, a1);
                            a2 = _mm256_fmadd_ps(x0, w2, a2);
                            a3 = _mm256_fmadd_ps(x1, w2, a3);

                            x2 = unsafe { _mm256_loadu_ps(p.add(6 * c)) };
                            a0 = _mm256_fmadd_ps(x3, w3, a0);
                            a1 = _mm256_fmadd_ps(x0, w3, a1);
                            a2 = _mm256_fmadd_ps(x1, w3, a2);
                            a3 = _mm256_fmadd_ps(x2, w3, a3);

                            x3 = unsafe { _mm256_loadu_ps(p.add(7 * c)) };
                            a0 = _mm256_fmadd_ps(x0, w4, a0);
                            a1 = _mm256_fmadd_ps(x1, w4, a1);
                            a2 = _mm256_fmadd_ps(x2, w4, a2);
                            a3 = _mm256_fmadd_ps(x3, w4, a3);

                            x0 = unsafe { _mm256_loadu_ps(p.add(8 * c)) };
                            a0 = _mm256_fmadd_ps(x1, w5, a0);
                            a1 = _mm256_fmadd_ps(x2, w5, a1);
                            a2 = _mm256_fmadd_ps(x3, w5, a2);
                            a3 = _mm256_fmadd_ps(x0, w5, a3);

                            x1 = unsafe { _mm256_loadu_ps(p.add(9 * c)) };
                            a0 = _mm256_fmadd_ps(x2, w6, a0);
                            a1 = _mm256_fmadd_ps(x3, w6, a1);
                            a2 = _mm256_fmadd_ps(x0, w6, a2);
                            a3 = _mm256_fmadd_ps(x1, w6, a3);

                            if is_last {
                                if act != Activation::None {
                                    a0 = unsafe { apply_act_vec(a0, act) };
                                    a1 = unsafe { apply_act_vec(a1, act) };
                                    a2 = unsafe { apply_act_vec(a2, act) };
                                    a3 = unsafe { apply_act_vec(a3, act) };
                                }
                                let d0 = unsafe { out_row.add((tx0 + dx) * c + ch) };
                                unsafe {
                                    _mm256_storeu_ps(d0, a0);
                                    _mm256_storeu_ps(d0.add(c), a1);
                                    _mm256_storeu_ps(d0.add(2 * c), a2);
                                    _mm256_storeu_ps(d0.add(3 * c), a3);
                                }
                                if gap_acc.is_some() {
                                    gsum = _mm256_add_ps(gsum, _mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3)));
                                }
                            } else {
                                let ap = unsafe { acc_base.add(dx * 8) };
                                unsafe {
                                    _mm256_store_ps(ap, a0);
                                    _mm256_store_ps(ap.add(8), a1);
                                    _mm256_store_ps(ap.add(16), a2);
                                    _mm256_store_ps(ap.add(24), a3);
                                }
                            }
                            dx += 4;
                        }
                    } else if kw == 5 {
                        let w0 = unsafe { _mm256_loadu_ps(w_ky) };
                        let w1 = unsafe { _mm256_loadu_ps(w_ky.add(c)) };
                        let w2 = unsafe { _mm256_loadu_ps(w_ky.add(2 * c)) };
                        let w3 = unsafe { _mm256_loadu_ps(w_ky.add(3 * c)) };
                        let w4 = unsafe { _mm256_loadu_ps(w_ky.add(4 * c)) };

                        let mut dx = 0usize;
                        while dx < tile_w {
                            let (mut a0, mut a1, mut a2, mut a3) = if is_first {
                                (bvec, bvec, bvec, bvec)
                            } else {
                                let ap = unsafe { acc_base.add(dx * 8) };
                                unsafe {
                                    (
                                        _mm256_load_ps(ap),
                                        _mm256_load_ps(ap.add(8)),
                                        _mm256_load_ps(ap.add(16)),
                                        _mm256_load_ps(ap.add(24)),
                                    )
                                }
                            };
                            let p = unsafe { in_row.add(dx * c) };
                            let mut x0 = unsafe { _mm256_loadu_ps(p) };
                            let mut x1 = unsafe { _mm256_loadu_ps(p.add(c)) };
                            let mut x2 = unsafe { _mm256_loadu_ps(p.add(2 * c)) };
                            let mut x3 = unsafe { _mm256_loadu_ps(p.add(3 * c)) };
                            a0 = _mm256_fmadd_ps(x0, w0, a0);
                            a1 = _mm256_fmadd_ps(x1, w0, a1);
                            a2 = _mm256_fmadd_ps(x2, w0, a2);
                            a3 = _mm256_fmadd_ps(x3, w0, a3);

                            x0 = unsafe { _mm256_loadu_ps(p.add(4 * c)) };
                            a0 = _mm256_fmadd_ps(x1, w1, a0);
                            a1 = _mm256_fmadd_ps(x2, w1, a1);
                            a2 = _mm256_fmadd_ps(x3, w1, a2);
                            a3 = _mm256_fmadd_ps(x0, w1, a3);

                            x1 = unsafe { _mm256_loadu_ps(p.add(5 * c)) };
                            a0 = _mm256_fmadd_ps(x2, w2, a0);
                            a1 = _mm256_fmadd_ps(x3, w2, a1);
                            a2 = _mm256_fmadd_ps(x0, w2, a2);
                            a3 = _mm256_fmadd_ps(x1, w2, a3);

                            x2 = unsafe { _mm256_loadu_ps(p.add(6 * c)) };
                            a0 = _mm256_fmadd_ps(x3, w3, a0);
                            a1 = _mm256_fmadd_ps(x0, w3, a1);
                            a2 = _mm256_fmadd_ps(x1, w3, a2);
                            a3 = _mm256_fmadd_ps(x2, w3, a3);

                            x3 = unsafe { _mm256_loadu_ps(p.add(7 * c)) };
                            a0 = _mm256_fmadd_ps(x0, w4, a0);
                            a1 = _mm256_fmadd_ps(x1, w4, a1);
                            a2 = _mm256_fmadd_ps(x2, w4, a2);
                            a3 = _mm256_fmadd_ps(x3, w4, a3);

                            if is_last {
                                if act != Activation::None {
                                    a0 = unsafe { apply_act_vec(a0, act) };
                                    a1 = unsafe { apply_act_vec(a1, act) };
                                    a2 = unsafe { apply_act_vec(a2, act) };
                                    a3 = unsafe { apply_act_vec(a3, act) };
                                }
                                let d0 = unsafe { out_row.add((tx0 + dx) * c + ch) };
                                unsafe {
                                    _mm256_storeu_ps(d0, a0);
                                    _mm256_storeu_ps(d0.add(c), a1);
                                    _mm256_storeu_ps(d0.add(2 * c), a2);
                                    _mm256_storeu_ps(d0.add(3 * c), a3);
                                }
                                if gap_acc.is_some() {
                                    gsum = _mm256_add_ps(gsum, _mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3)));
                                }
                            } else {
                                let ap = unsafe { acc_base.add(dx * 8) };
                                unsafe {
                                    _mm256_store_ps(ap, a0);
                                    _mm256_store_ps(ap.add(8), a1);
                                    _mm256_store_ps(ap.add(16), a2);
                                    _mm256_store_ps(ap.add(24), a3);
                                }
                            }
                            dx += 4;
                        }
                    } else {
                        // kw == 3
                        let w0 = unsafe { _mm256_loadu_ps(w_ky) };
                        let w1 = unsafe { _mm256_loadu_ps(w_ky.add(c)) };
                        let w2 = unsafe { _mm256_loadu_ps(w_ky.add(2 * c)) };

                        let mut dx = 0usize;
                        while dx < tile_w {
                            let (mut a0, mut a1, mut a2, mut a3) = if is_first {
                                (bvec, bvec, bvec, bvec)
                            } else {
                                let ap = unsafe { acc_base.add(dx * 8) };
                                unsafe {
                                    (
                                        _mm256_load_ps(ap),
                                        _mm256_load_ps(ap.add(8)),
                                        _mm256_load_ps(ap.add(16)),
                                        _mm256_load_ps(ap.add(24)),
                                    )
                                }
                            };
                            let p = unsafe { in_row.add(dx * c) };
                            let x0 = unsafe { _mm256_loadu_ps(p) };
                            let x1 = unsafe { _mm256_loadu_ps(p.add(c)) };
                            let x2 = unsafe { _mm256_loadu_ps(p.add(2 * c)) };
                            let x3 = unsafe { _mm256_loadu_ps(p.add(3 * c)) };
                            let x4 = unsafe { _mm256_loadu_ps(p.add(4 * c)) };
                            let x5 = unsafe { _mm256_loadu_ps(p.add(5 * c)) };

                            a0 = _mm256_fmadd_ps(x0, w0, a0);
                            a1 = _mm256_fmadd_ps(x1, w0, a1);
                            a2 = _mm256_fmadd_ps(x2, w0, a2);
                            a3 = _mm256_fmadd_ps(x3, w0, a3);

                            a0 = _mm256_fmadd_ps(x1, w1, a0);
                            a1 = _mm256_fmadd_ps(x2, w1, a1);
                            a2 = _mm256_fmadd_ps(x3, w1, a2);
                            a3 = _mm256_fmadd_ps(x4, w1, a3);

                            a0 = _mm256_fmadd_ps(x2, w2, a0);
                            a1 = _mm256_fmadd_ps(x3, w2, a1);
                            a2 = _mm256_fmadd_ps(x4, w2, a2);
                            a3 = _mm256_fmadd_ps(x5, w2, a3);

                            if is_last {
                                if act != Activation::None {
                                    a0 = unsafe { apply_act_vec(a0, act) };
                                    a1 = unsafe { apply_act_vec(a1, act) };
                                    a2 = unsafe { apply_act_vec(a2, act) };
                                    a3 = unsafe { apply_act_vec(a3, act) };
                                }
                                let d0 = unsafe { out_row.add((tx0 + dx) * c + ch) };
                                unsafe {
                                    _mm256_storeu_ps(d0, a0);
                                    _mm256_storeu_ps(d0.add(c), a1);
                                    _mm256_storeu_ps(d0.add(2 * c), a2);
                                    _mm256_storeu_ps(d0.add(3 * c), a3);
                                }
                                if gap_acc.is_some() {
                                    gsum = _mm256_add_ps(gsum, _mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3)));
                                }
                            } else {
                                let ap = unsafe { acc_base.add(dx * 8) };
                                unsafe {
                                    _mm256_store_ps(ap, a0);
                                    _mm256_store_ps(ap.add(8), a1);
                                    _mm256_store_ps(ap.add(16), a2);
                                    _mm256_store_ps(ap.add(24), a3);
                                }
                            }
                            dx += 4;
                        }
                    }
                }
                if let Some(gp) = gap_acc {
                    let prev = unsafe { _mm256_loadu_ps(gp.add(ch)) };
                    unsafe { _mm256_storeu_ps(gp.add(ch), _mm256_add_ps(prev, gsum)) };
                }
                ch += 8;
            }
            // Scalar tail if c is not a multiple of 8 (for test shapes)
            if c8 < c {
                for ox in tx0..tx1 {
                    let ix_base = ox - pad_left;
                    let dst = unsafe { out_row.add(ox * c) };
                    for ch in c8..c {
                        let mut acc = b_ptr.map_or(0.0, |bp| unsafe { *bp.add(ch) });
                        for (ky, rp_opt) in row_ptrs.iter().enumerate().take(ky_last + 1).skip(ky_first) {
                            let Some(rp) = *rp_opt else { continue };
                            for kx in 0..kw {
                                acc += unsafe {
                                    *rp.add((ix_base + kx) * c + ch)
                                        * *w_ptr.add((ky * kw + kx) * c + ch)
                                };
                            }
                        }
                        acc = apply_act_scalar(acc, act);
                        unsafe { *dst.add(ch) = acc };
                        if let Some(gp) = gap_acc {
                            unsafe { *gp.add(ch) += acc };
                        }
                    }
                }
            }
            tx0 = tx1;
        }

        // Left border + remaining interior tail + right border
        let do_border = |ox: usize| {
            let ix_base = ox as isize - pad_left as isize;
            let dst = unsafe { out_row.add(ox * c) };
            let mut ch = 0usize;
            while ch + 8 <= c {
                let mut acc = if let Some(bp) = b_ptr {
                    unsafe { _mm256_loadu_ps(bp.add(ch)) }
                } else {
                    _mm256_setzero_ps()
                };
                for (ky, rp_opt) in row_ptrs.iter().enumerate().take(ky_last + 1).skip(ky_first) {
                    let Some(rp) = *rp_opt else { continue };
                    let in_y = unsafe { rp.add(ch) };
                    for kx in 0..kw {
                        let ix = ix_base + kx as isize;
                        if ix < 0 || (ix as usize) >= in_w {
                            continue;
                        }
                        let src = unsafe { _mm256_loadu_ps(in_y.add(ix as usize * c)) };
                        let wv = unsafe { _mm256_loadu_ps(w_ptr.add((ky * kw + kx) * c + ch)) };
                        acc = _mm256_fmadd_ps(src, wv, acc);
                    }
                }
                acc = unsafe { apply_act_vec(acc, act) };
                unsafe { _mm256_storeu_ps(dst.add(ch), acc) };
                if let Some(gp) = gap_acc {
                    let g = unsafe { _mm256_loadu_ps(gp.add(ch)) };
                    unsafe { _mm256_storeu_ps(gp.add(ch), _mm256_add_ps(g, acc)) };
                }
                ch += 8;
            }
            while ch < c {
                let mut acc = b_ptr.map_or(0.0, |bp| unsafe { *bp.add(ch) });
                for (ky, rp_opt) in row_ptrs.iter().enumerate().take(ky_last + 1).skip(ky_first) {
                    let Some(rp) = *rp_opt else { continue };
                    for kx in 0..kw {
                        let ix = ix_base + kx as isize;
                        if ix < 0 || (ix as usize) >= in_w {
                            continue;
                        }
                        acc += unsafe {
                            *rp.add(ix as usize * c + ch)
                                * *w_ptr.add((ky * kw + kx) * c + ch)
                        };
                    }
                }
                acc = apply_act_scalar(acc, act);
                unsafe { *dst.add(ch) = acc };
                if let Some(gp) = gap_acc {
                    unsafe { *gp.add(ch) += acc };
                }
                ch += 1;
            }
        };
        for ox in 0..ox_start {
            do_border(ox);
        }
        for ox in ox_quad_end..out_w {
            do_border(ox);
        }
        return;
    }

    // Tiny-width fallback (e.g. width < 4 + 2*pad)
    unsafe { dw_conv_row_ptrs_scalar(row_ptrs, in_w, w, pad_left, out_w, out_row, act, gap_acc) };
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn dw_conv_row_avx2(
    inp: *const f32,
    in_h: usize,
    in_w: usize,
    w: &DwWeights,
    sh: usize,
    sw: usize,
    pad_top: usize,
    pad_left: usize,
    oy: usize,
    out_w: usize,
    out_row: *mut f32,
    act: Activation,
    gap_acc: Option<*mut f32>,
) {
    if w.kh == 3 && w.kw == 3 && pad_top == 1 && pad_left == 1 && (sw == 1 || sw == 2) {
        unsafe { dw3x3_row_range_avx2(inp, in_h, in_w, w, sh, sw, oy, 0, out_w, out_row, act, gap_acc) };
        return;
    }
    if sw == 1 && (w.kw == 3 || w.kw == 5 || w.kw == 7) && w.kh <= 7 {
        let c = w.c;
        let iy_base = oy as isize * sh as isize - pad_top as isize;
        let mut row_ptrs = [None::<*const f32>; 7];
        for (ky, slot) in row_ptrs.iter_mut().enumerate().take(w.kh) {
            let iy = iy_base + ky as isize;
            if iy >= 0 && (iy as usize) < in_h {
                *slot = Some(unsafe { inp.add(iy as usize * in_w * c) });
            }
        }
        unsafe { dw_conv_row_ptrs_avx2(&row_ptrs[..w.kh], in_w, w, pad_left, out_w, out_row, act, gap_acc) };
        return;
    }
    unsafe { dw_conv_row_avx2_general(inp, in_h, in_w, w, sh, sw, pad_top, pad_left, oy, out_w, out_row, act, gap_acc) };
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn dw_conv_row_avx2_general(
    inp: *const f32,
    in_h: usize,
    in_w: usize,
    w: &DwWeights,
    sh: usize,
    sw: usize,
    pad_top: usize,
    pad_left: usize,
    oy: usize,
    out_w: usize,
    out_row: *mut f32,
    act: Activation,
    gap_acc: Option<*mut f32>,
) {
    use std::arch::x86_64::*;
    let c = w.c;
    let kh = w.kh;
    let kw = w.kw;
    let w_ptr = w.data.as_ptr();
    let b_ptr = w.bias.as_ref().map(|b| b.as_ptr());
    let iy_base = oy as isize * sh as isize - pad_top as isize;
    let y_interior = iy_base >= 0 && (iy_base as usize) + kh <= in_h;

    let ox_start = pad_left.div_ceil(sw).min(out_w);
    let ox_end = if in_w + pad_left >= kw {
        ((in_w + pad_left - kw) / sw + 1).min(out_w)
    } else {
        0
    };

    // Helper for a single pixel (handles border rows/columns with AVX2 over C).
    let do_pixel = |ox: usize| {
        let ix_base = ox as isize * sw as isize - pad_left as isize;
        let dst = unsafe { out_row.add(ox * c) };
        let mut ch = 0usize;
        while ch + 8 <= c {
            let mut acc = if let Some(bp) = b_ptr {
                unsafe { _mm256_loadu_ps(bp.add(ch)) }
            } else {
                _mm256_setzero_ps()
            };
            for ky in 0..kh {
                let iy = iy_base + ky as isize;
                if iy < 0 || (iy as usize) >= in_h {
                    continue;
                }
                let in_y = unsafe { inp.add(iy as usize * in_w * c + ch) };
                for kx in 0..kw {
                    let ix = ix_base + kx as isize;
                    if ix < 0 || (ix as usize) >= in_w {
                        continue;
                    }
                    let src = unsafe { _mm256_loadu_ps(in_y.add(ix as usize * c)) };
                    let wv = unsafe { _mm256_loadu_ps(w_ptr.add((ky * kw + kx) * c + ch)) };
                    acc = _mm256_fmadd_ps(src, wv, acc);
                }
            }
            acc = unsafe { apply_act_vec(acc, act) };
            unsafe { _mm256_storeu_ps(dst.add(ch), acc) };
            if let Some(gp) = gap_acc {
                let g = unsafe { _mm256_loadu_ps(gp.add(ch)) };
                unsafe { _mm256_storeu_ps(gp.add(ch), _mm256_add_ps(g, acc)) };
            }
            ch += 8;
        }
        while ch < c {
            let mut acc = b_ptr.map_or(0.0, |bp| unsafe { *bp.add(ch) });
            for ky in 0..kh {
                let iy = iy_base + ky as isize;
                if iy < 0 || (iy as usize) >= in_h {
                    continue;
                }
                for kx in 0..kw {
                    let ix = ix_base + kx as isize;
                    if ix < 0 || (ix as usize) >= in_w {
                        continue;
                    }
                    acc += unsafe {
                        *inp.add((iy as usize * in_w + ix as usize) * c + ch)
                            * *w_ptr.add((ky * kw + kx) * c + ch)
                    };
                }
            }
            acc = apply_act_scalar(acc, act);
            unsafe { *dst.add(ch) = acc };
            if let Some(gp) = gap_acc {
                unsafe { *gp.add(ch) += acc };
            }
            ch += 1;
        }
    };

    if !y_interior || ox_start >= ox_end {
        for ox in 0..out_w {
            do_pixel(ox);
        }
        return;
    }

    // Left border
    for ox in 0..ox_start {
        do_pixel(ox);
    }

    // Interior: register-tiled `4 pixels x 16 channels` (8 YMM accumulators)!
    // Weights `[KH, KW, C]` stay hot in L1d; each weight load serves 4 output pixels!
    let step_x = sw * c;
    let iy0 = iy_base as usize;
    let mut ox = ox_start;
    while ox + 4 <= ox_end {
        let ix0 = ox * sw - pad_left;
        let d0 = unsafe { out_row.add(ox * c) };
        let d1 = unsafe { out_row.add((ox + 1) * c) };
        let d2 = unsafe { out_row.add((ox + 2) * c) };
        let d3 = unsafe { out_row.add((ox + 3) * c) };

        let mut ch = 0usize;
        while ch + 16 <= c {
            let (bl, bh) = if let Some(bp) = b_ptr {
                unsafe { (_mm256_loadu_ps(bp.add(ch)), _mm256_loadu_ps(bp.add(ch + 8))) }
            } else {
                (_mm256_setzero_ps(), _mm256_setzero_ps())
            };
            let (mut a0l, mut a0h) = (bl, bh);
            let (mut a1l, mut a1h) = (bl, bh);
            let (mut a2l, mut a2h) = (bl, bh);
            let (mut a3l, mut a3h) = (bl, bh);

            for ky in 0..kh {
                let row_in = unsafe { inp.add(((iy0 + ky) * in_w + ix0) * c + ch) };
                let w_ky = unsafe { w_ptr.add(ky * kw * c + ch) };
                for kx in 0..kw {
                    let wp = unsafe { w_ky.add(kx * c) };
                    let wl = unsafe { _mm256_loadu_ps(wp) };
                    let wh = unsafe { _mm256_loadu_ps(wp.add(8)) };
                    let p0 = unsafe { row_in.add(kx * c) };
                    let p1 = unsafe { p0.add(step_x) };
                    let p2 = unsafe { p1.add(step_x) };
                    let p3 = unsafe { p2.add(step_x) };

                    a0l = _mm256_fmadd_ps(unsafe { _mm256_loadu_ps(p0) }, wl, a0l);
                    a0h = _mm256_fmadd_ps(unsafe { _mm256_loadu_ps(p0.add(8)) }, wh, a0h);
                    a1l = _mm256_fmadd_ps(unsafe { _mm256_loadu_ps(p1) }, wl, a1l);
                    a1h = _mm256_fmadd_ps(unsafe { _mm256_loadu_ps(p1.add(8)) }, wh, a1h);
                    a2l = _mm256_fmadd_ps(unsafe { _mm256_loadu_ps(p2) }, wl, a2l);
                    a2h = _mm256_fmadd_ps(unsafe { _mm256_loadu_ps(p2.add(8)) }, wh, a2h);
                    a3l = _mm256_fmadd_ps(unsafe { _mm256_loadu_ps(p3) }, wl, a3l);
                    a3h = _mm256_fmadd_ps(unsafe { _mm256_loadu_ps(p3.add(8)) }, wh, a3h);
                }
            }

            if act != Activation::None {
                a0l = unsafe { apply_act_vec(a0l, act) };
                a0h = unsafe { apply_act_vec(a0h, act) };
                a1l = unsafe { apply_act_vec(a1l, act) };
                a1h = unsafe { apply_act_vec(a1h, act) };
                a2l = unsafe { apply_act_vec(a2l, act) };
                a2h = unsafe { apply_act_vec(a2h, act) };
                a3l = unsafe { apply_act_vec(a3l, act) };
                a3h = unsafe { apply_act_vec(a3h, act) };
            }

            unsafe {
                _mm256_storeu_ps(d0.add(ch), a0l);
                _mm256_storeu_ps(d0.add(ch + 8), a0h);
                _mm256_storeu_ps(d1.add(ch), a1l);
                _mm256_storeu_ps(d1.add(ch + 8), a1h);
                _mm256_storeu_ps(d2.add(ch), a2l);
                _mm256_storeu_ps(d2.add(ch + 8), a2h);
                _mm256_storeu_ps(d3.add(ch), a3l);
                _mm256_storeu_ps(d3.add(ch + 8), a3h);
            }

            if let Some(gp) = gap_acc {
                let sl = _mm256_add_ps(_mm256_add_ps(a0l, a1l), _mm256_add_ps(a2l, a3l));
                let shv = _mm256_add_ps(_mm256_add_ps(a0h, a1h), _mm256_add_ps(a2h, a3h));
                let gl = _mm256_add_ps(unsafe { _mm256_loadu_ps(gp.add(ch)) }, sl);
                let gh = _mm256_add_ps(unsafe { _mm256_loadu_ps(gp.add(ch + 8)) }, shv);
                unsafe {
                    _mm256_storeu_ps(gp.add(ch), gl);
                    _mm256_storeu_ps(gp.add(ch + 8), gh);
                }
            }
            ch += 16;
        }
        // 8-channel tail (e.g. C = 120 = 7*16 + 8)
        while ch + 8 <= c {
            let bl = if let Some(bp) = b_ptr {
                unsafe { _mm256_loadu_ps(bp.add(ch)) }
            } else {
                _mm256_setzero_ps()
            };
            let (mut a0, mut a1, mut a2, mut a3) = (bl, bl, bl, bl);
            for ky in 0..kh {
                let row_in = unsafe { inp.add(((iy0 + ky) * in_w + ix0) * c + ch) };
                let w_ky = unsafe { w_ptr.add(ky * kw * c + ch) };
                for kx in 0..kw {
                    let wl = unsafe { _mm256_loadu_ps(w_ky.add(kx * c)) };
                    let p0 = unsafe { row_in.add(kx * c) };
                    a0 = _mm256_fmadd_ps(unsafe { _mm256_loadu_ps(p0) }, wl, a0);
                    a1 = _mm256_fmadd_ps(unsafe { _mm256_loadu_ps(p0.add(step_x)) }, wl, a1);
                    a2 = _mm256_fmadd_ps(unsafe { _mm256_loadu_ps(p0.add(2 * step_x)) }, wl, a2);
                    a3 = _mm256_fmadd_ps(unsafe { _mm256_loadu_ps(p0.add(3 * step_x)) }, wl, a3);
                }
            }
            if act != Activation::None {
                a0 = unsafe { apply_act_vec(a0, act) };
                a1 = unsafe { apply_act_vec(a1, act) };
                a2 = unsafe { apply_act_vec(a2, act) };
                a3 = unsafe { apply_act_vec(a3, act) };
            }
            unsafe {
                _mm256_storeu_ps(d0.add(ch), a0);
                _mm256_storeu_ps(d1.add(ch), a1);
                _mm256_storeu_ps(d2.add(ch), a2);
                _mm256_storeu_ps(d3.add(ch), a3);
            }
            if let Some(gp) = gap_acc {
                let s = _mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3));
                let g = _mm256_add_ps(unsafe { _mm256_loadu_ps(gp.add(ch)) }, s);
                unsafe { _mm256_storeu_ps(gp.add(ch), g) };
            }
            ch += 8;
        }
        // Scalar channel tail (for arbitrary non-multiple-of-8 C in tests)
        while ch < c {
            let b0 = b_ptr.map_or(0.0, |bp| unsafe { *bp.add(ch) });
            let mut acc = [b0; 4];
            for ky in 0..kh {
                let row_in = unsafe { inp.add(((iy0 + ky) * in_w + ix0) * c + ch) };
                let w_ky = unsafe { w_ptr.add(ky * kw * c + ch) };
                for kx in 0..kw {
                    let wv = unsafe { *w_ky.add(kx * c) };
                    let p0 = unsafe { row_in.add(kx * c) };
                    for (p, acc_p) in acc.iter_mut().enumerate() {
                        *acc_p += unsafe { *p0.add(p * step_x) } * wv;
                    }
                }
            }
            for (p, &acc_p) in acc.iter().enumerate() {
                let v = apply_act_scalar(acc_p, act);
                unsafe { *out_row.add((ox + p) * c + ch) = v };
                if let Some(gp) = gap_acc {
                    unsafe { *gp.add(ch) += v };
                }
            }
            ch += 1;
        }
        ox += 4;
    }

    // Remainder interior + right border
    while ox < out_w {
        do_pixel(ox);
        ox += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn apply_act_vec(v: std::arch::x86_64::__m256, act: Activation) -> std::arch::x86_64::__m256 {
    use crate::native::math::{avx2_gelu_ps, avx2_hardswish_ps, avx2_sigmoid_ps, avx2_silu_ps};
    use std::arch::x86_64::*;
    match act {
        Activation::None => v,
        Activation::Relu => _mm256_max_ps(v, _mm256_setzero_ps()),
        Activation::Gelu => unsafe { avx2_gelu_ps(v) },
        Activation::Silu => unsafe { avx2_silu_ps(v) },
        Activation::Sigmoid => unsafe { avx2_sigmoid_ps(v) },
        Activation::HardSwish { alpha, beta } => unsafe { avx2_hardswish_ps(v, alpha, beta) },
    }
}

// ---------- Tile-Pipelined Fused FFN (optional SE scale + PW1+GELU -> PW2 + optional ResAdd + optional GAP) ----------

/// Multiply `src[0..m, 0..c]` by per-channel `scale[0..c]` into `dst[0..m, 0..c]` (L2 strip).
pub(crate) unsafe fn scale_channels_strip(src: *const f32, dst: *mut f32, m: usize, c: usize, scale: &[f32]) {
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        unsafe { scale_channels_strip_avx2(src, dst, m, c, scale) };
        return;
    }
    for r in 0..m {
        let s = unsafe { src.add(r * c) };
        let d = unsafe { dst.add(r * c) };
        for (ch, &sv) in scale.iter().enumerate().take(c) {
            unsafe { *d.add(ch) = *s.add(ch) * sv };
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn scale_channels_strip_avx2(src: *const f32, dst: *mut f32, m: usize, c: usize, scale: &[f32]) {
    use std::arch::x86_64::*;
    let sp = scale.as_ptr();
    for r in 0..m {
        let s = unsafe { src.add(r * c) };
        let d = unsafe { dst.add(r * c) };
        let mut ch = 0usize;
        while ch + 8 <= c {
            let v = _mm256_mul_ps(unsafe { _mm256_loadu_ps(s.add(ch)) }, unsafe { _mm256_loadu_ps(sp.add(ch)) });
            unsafe { _mm256_storeu_ps(d.add(ch), v) };
            ch += 8;
        }
        while ch < c {
            unsafe { *d.add(ch) = *s.add(ch) * *sp.add(ch) };
            ch += 1;
        }
    }
}

/// Tile-pipelined L2-resident fused FFN:
/// `x_mid = se_scale ? inp * se_scale : inp` -> `h = act1(pw1(x_mid) + b1)` -> `out = pw2(h) + b2 + (has_res ? x_mid : 0)`.
/// Eliminates the full `[M, C_exp]` expansion buffer and eliminates separate Mul/Gelu/Add passes!
#[allow(clippy::too_many_arguments)]
pub(crate) fn ffn_fused_par(
    pool: &EnginePool,
    inp: &[f32],
    m: usize,
    c_in: usize,
    se_scale: Option<&[f32]>,
    pw1: &PackedB,
    b1: &[f32],
    act1: Activation,
    pw2: &PackedB,
    b2: &[f32],
    has_res: bool,
    out: &mut [f32],
    gap_out: Option<&mut [f32]>,
    scratch: &mut [ThreadScratch],
) {
    let c_exp = pw1.n;
    let c_out = pw2.n;
    debug_assert_eq!(pw1.k, c_in);
    debug_assert_eq!(pw2.k, c_exp);
    if has_res {
        debug_assert_eq!(c_out, c_in);
    }

    let nt = pool.num_threads();
    let compute_gap = gap_out.is_some();
    // Keep L2 working set (`buf_a + buf_b + B_panel`) comfortably under 512 KB Zen 3 L2!
    let mc_eff = if c_exp >= 512 { 48 } else if c_exp >= 256 { 72 } else { MC };
    for s in scratch.iter_mut().take(nt) {
        if se_scale.is_some() {
            s.buf_a.ensure_len(mc_eff * c_in);
        }
        s.buf_b.ensure_len(mc_eff * c_exp);
        if compute_gap {
            s.gap.clear();
            s.gap.resize(c_out, 0.0);
        }
    }

    let inp_addr = inp.as_ptr() as usize;
    let out_addr = out.as_mut_ptr() as usize;
    let buf_a_ptrs: Vec<usize> = scratch.iter_mut().take(nt).map(|s| s.buf_a.as_mut_ptr() as usize).collect();
    let buf_b_ptrs: Vec<usize> = scratch.iter_mut().take(nt).map(|s| s.buf_b.as_mut_ptr() as usize).collect();
    let gap_ptrs: Vec<usize> = if compute_gap {
        scratch.iter_mut().take(nt).map(|s| s.gap.as_mut_ptr() as usize).collect()
    } else {
        Vec::new()
    };

    let tiles = m.div_ceil(mc_eff);
    pool.par_for(tiles, |tid, ti| {
        let r0 = ti * mc_eff;
        let rm = (m - r0).min(mc_eff);
        let in_ptr = unsafe { (inp_addr as *const f32).add(r0 * c_in) };
        let x_mid_ptr = if let Some(scale) = se_scale {
            let dst = buf_a_ptrs[tid] as *mut f32;
            unsafe { scale_channels_strip(in_ptr, dst, rm, c_in, scale) };
            dst as *const f32
        } else {
            in_ptr
        };
        let hidden_ptr = buf_b_ptrs[tid] as *mut f32;
        let out_ptr = unsafe { (out_addr as *mut f32).add(r0 * c_out) };
        let gap_ptr = if compute_gap { Some(gap_ptrs[tid] as *mut f32) } else { None };
        unsafe {
            gemm_packed_tile(
                x_mid_ptr,
                c_in,
                pw1,
                hidden_ptr,
                c_exp,
                rm,
                Epilogue::bias_act(Some(b1), act1),
            );
            gemm_packed_tile(
                hidden_ptr,
                c_exp,
                pw2,
                out_ptr,
                c_out,
                rm,
                Epilogue {
                    bias: Some(b2),
                    se_scale: None,
                    residual: has_res.then_some((x_mid_ptr, c_in)),
                    act: Activation::None,
                    gap_acc: gap_ptr,
                },
            );
        }
    });

    if let Some(gap) = gap_out {
        gap.fill(0.0);
        for s in scratch.iter().take(nt) {
            for (d, &v) in gap.iter_mut().zip(s.gap.iter()) {
                *d += v;
            }
        }
        let inv = 1.0 / m as f32;
        for d in gap.iter_mut() {
            *d *= inv;
        }
    }
}

/// Single-threaded tile-pipelined FFN (used inside per-batch recognition loops).
#[allow(clippy::too_many_arguments)]
pub(crate) fn ffn_fused_single(
    inp: &[f32],
    m: usize,
    c_in: usize,
    se_scale: Option<&[f32]>,
    pw1: &PackedB,
    b1: &[f32],
    act1: Activation,
    pw2: &PackedB,
    b2: &[f32],
    has_res: bool,
    out: &mut [f32],
    scratch: &mut ThreadScratch,
) {
    let c_exp = pw1.n;
    let c_out = pw2.n;
    let mc_eff = if c_exp >= 512 { 48 } else if c_exp >= 256 { 72 } else { MC };
    if se_scale.is_some() {
        scratch.buf_a.ensure_len(mc_eff * c_in);
    }
    scratch.buf_b.ensure_len(mc_eff * c_exp);

    let mut r0 = 0usize;
    while r0 < m {
        let rm = (m - r0).min(mc_eff);
        let in_ptr = unsafe { inp.as_ptr().add(r0 * c_in) };
        let x_mid_ptr = if let Some(scale) = se_scale {
            let dst = scratch.buf_a.as_mut_ptr();
            unsafe { scale_channels_strip(in_ptr, dst, rm, c_in, scale) };
            dst as *const f32
        } else {
            in_ptr
        };
        let hidden_ptr = scratch.buf_b.as_mut_ptr();
        let out_ptr = unsafe { out.as_mut_ptr().add(r0 * c_out) };
        unsafe {
            gemm_packed_tile(
                x_mid_ptr,
                c_in,
                pw1,
                hidden_ptr,
                c_exp,
                rm,
                Epilogue::bias_act(Some(b1), act1),
            );
            gemm_packed_tile(
                hidden_ptr,
                c_exp,
                pw2,
                out_ptr,
                c_out,
                rm,
                Epilogue {
                    bias: Some(b2),
                    se_scale: None,
                    residual: has_res.then_some((x_mid_ptr, c_in)),
                    act: Activation::None,
                    gap_acc: None,
                },
            );
        }
        r0 += rm;
    }
}

/// Fused Single-Pass `DW 3x3 (pad=1) -> PW1 + act1 -> PW2 + optional ResAdd + optional GAP` (parallel).
/// Eliminates writing & reading the full `[out_h, out_w, c_in]` intermediate `mid` buffer for all
/// non-SE backbone blocks (half of all blocks in det & rec)!
#[allow(clippy::too_many_arguments)]
pub(crate) fn dw3x3_ffn_fused_par(
    pool: &EnginePool,
    inp: &[f32],
    in_h: usize,
    in_w: usize,
    dw: &DwWeights,
    sh: usize,
    sw: usize,
    pw1: &PackedB,
    b1: &[f32],
    act1: Activation,
    pw2: &PackedB,
    b2: &[f32],
    has_res: bool,
    out: &mut [f32],
    gap_out: Option<&mut [f32]>,
    scratch: &mut [ThreadScratch],
) {
    let out_h = in_h.div_ceil(sh);
    let out_w = in_w.div_ceil(sw);
    let c_in = dw.c;
    let c_exp = pw1.n;
    let c_out = pw2.n;
    let nt = pool.num_threads();
    let compute_gap = gap_out.is_some();

    let mc_eff = MC;
    for s in scratch.iter_mut().take(nt) {
        s.buf_a.ensure_len(mc_eff * c_in);
        s.buf_b.ensure_len(mc_eff * c_exp);
        if compute_gap {
            s.gap.clear();
            s.gap.resize(c_out, 0.0);
        }
    }

    let inp_addr = inp.as_ptr() as usize;
    let out_addr = out.as_mut_ptr() as usize;
    let buf_a_ptrs: Vec<usize> = scratch.iter_mut().take(nt).map(|s| s.buf_a.as_mut_ptr() as usize).collect();
    let buf_b_ptrs: Vec<usize> = scratch.iter_mut().take(nt).map(|s| s.buf_b.as_mut_ptr() as usize).collect();
    let gap_ptrs: Vec<usize> = if compute_gap {
        scratch.iter_mut().take(nt).map(|s| s.gap.as_mut_ptr() as usize).collect()
    } else {
        Vec::new()
    };

    if out_w >= mc_eff {
        let n_x = out_w.div_ceil(mc_eff);
        let chunk_w = (out_w.div_ceil(n_x).div_ceil(12) * 12).min(mc_eff);
        let rows_per_task = (out_h / (nt * 4)).clamp(1, 4);
        let tasks = out_h.div_ceil(rows_per_task);
        pool.par_for(tasks, |tid, ti| {
            let y0 = ti * rows_per_task;
            let y1 = (y0 + rows_per_task).min(out_h);
            let dw_buf = buf_a_ptrs[tid] as *mut f32;
            let hidden_buf = buf_b_ptrs[tid] as *mut f32;
            let gap_ptr = if compute_gap { Some(gap_ptrs[tid] as *mut f32) } else { None };
            for oy in y0..y1 {
                let out_row = unsafe { (out_addr as *mut f32).add(oy * out_w * c_out) };
                let mut x0 = 0usize;
                while x0 < out_w {
                    let x1 = (x0 + chunk_w).min(out_w);
                    let rm = x1 - x0;
                    unsafe {
                        dw3x3_row_range(inp_addr as *const f32, in_h, in_w, dw, sh, sw, oy, x0, x1, dw_buf, Activation::None, None);
                        gemm_packed_tile(dw_buf, c_in, pw1, hidden_buf, c_exp, rm, Epilogue::bias_act(Some(b1), act1));
                        gemm_packed_tile(
                            hidden_buf,
                            c_exp,
                            pw2,
                            out_row.add(x0 * c_out),
                            c_out,
                            rm,
                            Epilogue {
                                bias: Some(b2),
                                se_scale: None,
                                residual: has_res.then_some((dw_buf, c_in)),
                                act: Activation::None,
                                gap_acc: gap_ptr,
                            },
                        );
                    }
                    x0 = x1;
                }
            }
        });
    } else {
        let r_batch = (mc_eff / out_w.max(1)).clamp(1, (out_h / nt.max(1)).max(1));
        let tasks = out_h.div_ceil(r_batch);
        pool.par_for(tasks, |tid, ti| {
            let y0 = ti * r_batch;
            let y1 = (y0 + r_batch).min(out_h);
            let rows = y1 - y0;
            let rm = rows * out_w;
            let dw_buf = buf_a_ptrs[tid] as *mut f32;
            let hidden_buf = buf_b_ptrs[tid] as *mut f32;
            let gap_ptr = if compute_gap { Some(gap_ptrs[tid] as *mut f32) } else { None };
            for dy in 0..rows {
                unsafe {
                    dw3x3_row_range(
                        inp_addr as *const f32,
                        in_h,
                        in_w,
                        dw,
                        sh,
                        sw,
                        y0 + dy,
                        0,
                        out_w,
                        dw_buf.add(dy * out_w * c_in),
                        Activation::None,
                        None,
                    );
                }
            }
            unsafe {
                gemm_packed_tile(dw_buf, c_in, pw1, hidden_buf, c_exp, rm, Epilogue::bias_act(Some(b1), act1));
                gemm_packed_tile(
                    hidden_buf,
                    c_exp,
                    pw2,
                    (out_addr as *mut f32).add(y0 * out_w * c_out),
                    c_out,
                    rm,
                    Epilogue {
                        bias: Some(b2),
                        se_scale: None,
                        residual: has_res.then_some((dw_buf, c_in)),
                        act: Activation::None,
                        gap_acc: gap_ptr,
                    },
                );
            }
        });
    }

    if let Some(gap) = gap_out {
        gap.fill(0.0);
        for s in scratch.iter().take(nt) {
            for (d, &v) in gap.iter_mut().zip(s.gap.iter()) {
                *d += v;
            }
        }
        let inv = 1.0 / (out_h * out_w) as f32;
        for d in gap.iter_mut() {
            *d *= inv;
        }
    }
}

/// Single-threaded fused single-pass `DW 3x3 (pad=1) -> PW1+GELU -> PW2+ResAdd` for `rec`!
/// Keeps `dw_tile + hidden` <= 220 KB in L2 across ANY line width and eliminates `lb.b` writes!
#[allow(clippy::too_many_arguments)]
pub(crate) fn dw3x3_ffn_fused_single(
    inp: &[f32],
    in_h: usize,
    in_w: usize,
    dw: &DwWeights,
    sh: usize,
    sw: usize,
    pw1: &PackedB,
    b1: &[f32],
    act1: Activation,
    pw2: &PackedB,
    b2: &[f32],
    has_res: bool,
    out: &mut [f32],
    scratch: &mut ThreadScratch,
) {
    let out_h = in_h.div_ceil(sh);
    let out_w = in_w.div_ceil(sw);
    let c_in = dw.c;
    let c_exp = pw1.n;
    let c_out = pw2.n;
    let mc_eff = if c_exp >= 512 { 48 } else if c_exp >= 256 { 72 } else { MC };
    scratch.buf_a.ensure_len(mc_eff * c_in);
    scratch.buf_b.ensure_len(mc_eff * c_exp);
    let dw_buf = scratch.buf_a.as_mut_ptr();
    let hidden_buf = scratch.buf_b.as_mut_ptr();

    if out_w >= mc_eff {
        let n_x = out_w.div_ceil(mc_eff);
        let chunk_w = (out_w.div_ceil(n_x).div_ceil(12) * 12).min(mc_eff);
        for oy in 0..out_h {
            let out_row = unsafe { out.as_mut_ptr().add(oy * out_w * c_out) };
            let mut x0 = 0usize;
            while x0 < out_w {
                let x1 = (x0 + chunk_w).min(out_w);
                let rm = x1 - x0;
                unsafe {
                    dw3x3_row_range(inp.as_ptr(), in_h, in_w, dw, sh, sw, oy, x0, x1, dw_buf, Activation::None, None);
                    gemm_packed_tile(dw_buf, c_in, pw1, hidden_buf, c_exp, rm, Epilogue::bias_act(Some(b1), act1));
                    gemm_packed_tile(
                        hidden_buf,
                        c_exp,
                        pw2,
                        out_row.add(x0 * c_out),
                        c_out,
                        rm,
                        Epilogue {
                            bias: Some(b2),
                            se_scale: None,
                            residual: has_res.then_some((dw_buf, c_in)),
                            act: Activation::None,
                            gap_acc: None,
                        },
                    );
                }
                x0 = x1;
            }
        }
    } else {
        let r_batch = (mc_eff / out_w.max(1)).clamp(1, out_h);
        let mut y0 = 0usize;
        while y0 < out_h {
            let y1 = (y0 + r_batch).min(out_h);
            let rows = y1 - y0;
            let rm = rows * out_w;
            for dy in 0..rows {
                unsafe {
                    dw3x3_row_range(
                        inp.as_ptr(),
                        in_h,
                        in_w,
                        dw,
                        sh,
                        sw,
                        y0 + dy,
                        0,
                        out_w,
                        dw_buf.add(dy * out_w * c_in),
                        Activation::None,
                        None,
                    );
                }
            }
            unsafe {
                gemm_packed_tile(dw_buf, c_in, pw1, hidden_buf, c_exp, rm, Epilogue::bias_act(Some(b1), act1));
                gemm_packed_tile(
                    hidden_buf,
                    c_exp,
                    pw2,
                    out.as_mut_ptr().add(y0 * out_w * c_out),
                    c_out,
                    rm,
                    Epilogue {
                        bias: Some(b2),
                        se_scale: None,
                        residual: has_res.then_some((dw_buf, c_in)),
                        act: Activation::None,
                        gap_acc: None,
                    },
                );
            }
            y0 = y1;
        }
    }
}

// ---------- MaxPool 2x2 s1 SAME_UPPER (exact ONNX pad exclusion) ----------

/// Compute one output row of `MaxPool(2x2, stride=1, auto_pad=SAME_UPPER)` into `out_row`
/// with pixel stride `out_stride`. When `has_right_edge` is true (X-tiled stem), column `w` exists
/// in `row0`/`row1` so even `ox = w - 1` pools with its right neighbor!
pub(crate) unsafe fn maxpool2x2_same_upper_row_ext(
    row0: *const f32,
    row1: Option<*const f32>,
    w: usize,
    c: usize,
    out_row: *mut f32,
    out_stride: usize,
    has_right_edge: bool,
) {
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        unsafe { maxpool2x2_same_upper_row_avx2(row0, row1, w, c, out_row, out_stride, has_right_edge) };
        return;
    }
    unsafe { maxpool2x2_same_upper_row_scalar_ext(row0, row1, w, c, out_row, out_stride, has_right_edge) };
}

pub(crate) unsafe fn maxpool2x2_same_upper_row(
    row0: *const f32,
    row1: Option<*const f32>,
    w: usize,
    c: usize,
    out_row: *mut f32,
    out_stride: usize,
) {
    unsafe { maxpool2x2_same_upper_row_ext(row0, row1, w, c, out_row, out_stride, false) };
}

#[cfg(test)]
pub(crate) unsafe fn maxpool2x2_same_upper_row_scalar(
    row0: *const f32,
    row1: Option<*const f32>,
    w: usize,
    c: usize,
    out_row: *mut f32,
    out_stride: usize,
) {
    unsafe { maxpool2x2_same_upper_row_scalar_ext(row0, row1, w, c, out_row, out_stride, false) };
}

pub(crate) unsafe fn maxpool2x2_same_upper_row_scalar_ext(
    row0: *const f32,
    row1: Option<*const f32>,
    w: usize,
    c: usize,
    out_row: *mut f32,
    out_stride: usize,
    has_right_edge: bool,
) {
    for ox in 0..w {
        let has_right = has_right_edge || ox + 1 < w;
        let p00 = unsafe { row0.add(ox * c) };
        let dst = unsafe { out_row.add(ox * out_stride) };
        match (row1, has_right) {
            (Some(r1), true) => {
                let p01 = unsafe { p00.add(c) };
                let p10 = unsafe { r1.add(ox * c) };
                let p11 = unsafe { p10.add(c) };
                for ch in 0..c {
                    unsafe {
                        let m0 = (*p00.add(ch)).max(*p01.add(ch));
                        let m1 = (*p10.add(ch)).max(*p11.add(ch));
                        *dst.add(ch) = m0.max(m1);
                    }
                }
            }
            (Some(r1), false) => {
                let p10 = unsafe { r1.add(ox * c) };
                for ch in 0..c {
                    unsafe { *dst.add(ch) = (*p00.add(ch)).max(*p10.add(ch)) };
                }
            }
            (None, true) => {
                let p01 = unsafe { p00.add(c) };
                for ch in 0..c {
                    unsafe { *dst.add(ch) = (*p00.add(ch)).max(*p01.add(ch)) };
                }
            }
            (None, false) => {
                unsafe { std::ptr::copy_nonoverlapping(p00, dst, c) };
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn maxpool2x2_same_upper_row_avx2(
    row0: *const f32,
    row1: Option<*const f32>,
    w: usize,
    c: usize,
    out_row: *mut f32,
    out_stride: usize,
    has_right_edge: bool,
) {
    use std::arch::x86_64::*;
    let pair_end = if has_right_edge { w } else { w.saturating_sub(1) };
    if let Some(r1) = row1 {
        for ox in 0..pair_end {
            let p00 = unsafe { row0.add(ox * c) };
            let p01 = unsafe { p00.add(c) };
            let p10 = unsafe { r1.add(ox * c) };
            let p11 = unsafe { p10.add(c) };
            let dst = unsafe { out_row.add(ox * out_stride) };
            let mut ch = 0usize;
            while ch + 8 <= c {
                let m0 = _mm256_max_ps(unsafe { _mm256_loadu_ps(p00.add(ch)) }, unsafe { _mm256_loadu_ps(p01.add(ch)) });
                let m1 = _mm256_max_ps(unsafe { _mm256_loadu_ps(p10.add(ch)) }, unsafe { _mm256_loadu_ps(p11.add(ch)) });
                unsafe { _mm256_storeu_ps(dst.add(ch), _mm256_max_ps(m0, m1)) };
                ch += 8;
            }
            while ch < c {
                unsafe {
                    let m0 = (*p00.add(ch)).max(*p01.add(ch));
                    let m1 = (*p10.add(ch)).max(*p11.add(ch));
                    *dst.add(ch) = m0.max(m1);
                }
                ch += 1;
            }
        }
        if !has_right_edge && w > 0 {
            let ox = w - 1;
            let p00 = unsafe { row0.add(ox * c) };
            let p10 = unsafe { r1.add(ox * c) };
            let dst = unsafe { out_row.add(ox * out_stride) };
            let mut ch = 0usize;
            while ch + 8 <= c {
                let m = _mm256_max_ps(unsafe { _mm256_loadu_ps(p00.add(ch)) }, unsafe { _mm256_loadu_ps(p10.add(ch)) });
                unsafe { _mm256_storeu_ps(dst.add(ch), m) };
                ch += 8;
            }
            while ch < c {
                unsafe { *dst.add(ch) = (*p00.add(ch)).max(*p10.add(ch)) };
                ch += 1;
            }
        }
    } else {
        for ox in 0..pair_end {
            let p00 = unsafe { row0.add(ox * c) };
            let p01 = unsafe { p00.add(c) };
            let dst = unsafe { out_row.add(ox * out_stride) };
            let mut ch = 0usize;
            while ch + 8 <= c {
                let m = _mm256_max_ps(unsafe { _mm256_loadu_ps(p00.add(ch)) }, unsafe { _mm256_loadu_ps(p01.add(ch)) });
                unsafe { _mm256_storeu_ps(dst.add(ch), m) };
                ch += 8;
            }
            while ch < c {
                unsafe { *dst.add(ch) = (*p00.add(ch)).max(*p01.add(ch)) };
                ch += 1;
            }
        }
        if !has_right_edge && w > 0 {
            let ox = w - 1;
            unsafe { std::ptr::copy_nonoverlapping(row0.add(ox * c), out_row.add(ox * out_stride), c) };
        }
    }
}

// ---------- AveragePool 3x2 stride (3,2) ----------

/// Pool `[3, in_w, C]` -> `[out_w, C]` where `out_w = in_w / 2` (exact `AveragePool(3x2, s=(3,2))`).
pub(crate) fn avgpool_3x2_nhwc(inp: &[f32], in_w: usize, c: usize, out: &mut [f32]) {
    let out_w = in_w / 2;
    debug_assert!(inp.len() >= 3 * in_w * c);
    debug_assert!(out.len() >= out_w * c);
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        unsafe { avgpool_3x2_nhwc_avx2(inp, in_w, c, out) };
        return;
    }
    avgpool_3x2_nhwc_scalar(inp, in_w, c, out);
}

pub(crate) fn avgpool_3x2_nhwc_scalar(inp: &[f32], in_w: usize, c: usize, out: &mut [f32]) {
    let out_w = in_w / 2;
    let inv6 = 1.0f32 / 6.0;
    let r0 = &inp[0..in_w * c];
    let r1 = &inp[in_w * c..2 * in_w * c];
    let r2 = &inp[2 * in_w * c..3 * in_w * c];
    for ox in 0..out_w {
        let i0 = (2 * ox) * c;
        let i1 = (2 * ox + 1) * c;
        let dst = &mut out[ox * c..(ox + 1) * c];
        for ch in 0..c {
            dst[ch] = (r0[i0 + ch] + r0[i1 + ch] + r1[i0 + ch] + r1[i1 + ch] + r2[i0 + ch] + r2[i1 + ch]) * inv6;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn avgpool_3x2_nhwc_avx2(inp: &[f32], in_w: usize, c: usize, out: &mut [f32]) {
    use std::arch::x86_64::*;
    let out_w = in_w / 2;
    let vinv6 = _mm256_set1_ps(1.0 / 6.0);
    let r0 = inp.as_ptr();
    let r1 = unsafe { inp.as_ptr().add(in_w * c) };
    let r2 = unsafe { inp.as_ptr().add(2 * in_w * c) };
    let dst_base = out.as_mut_ptr();
    for ox in 0..out_w {
        let i0 = (2 * ox) * c;
        let i1 = (2 * ox + 1) * c;
        let dst = unsafe { dst_base.add(ox * c) };
        let mut ch = 0usize;
        while ch + 8 <= c {
            let s0 = _mm256_add_ps(unsafe { _mm256_loadu_ps(r0.add(i0 + ch)) }, unsafe { _mm256_loadu_ps(r0.add(i1 + ch)) });
            let s1 = _mm256_add_ps(unsafe { _mm256_loadu_ps(r1.add(i0 + ch)) }, unsafe { _mm256_loadu_ps(r1.add(i1 + ch)) });
            let s2 = _mm256_add_ps(unsafe { _mm256_loadu_ps(r2.add(i0 + ch)) }, unsafe { _mm256_loadu_ps(r2.add(i1 + ch)) });
            let avg = _mm256_mul_ps(_mm256_add_ps(_mm256_add_ps(s0, s1), s2), vinv6);
            unsafe { _mm256_storeu_ps(dst.add(ch), avg) };
            ch += 8;
        }
        while ch < c {
            unsafe {
                let s = *r0.add(i0 + ch) + *r0.add(i1 + ch) + *r1.add(i0 + ch) + *r1.add(i1 + ch) + *r2.add(i0 + ch) + *r2.add(i1 + ch);
                *dst.add(ch) = s * (1.0 / 6.0);
            }
            ch += 1;
        }
    }
}

/// Compute 100% mathematically exact `GAP(DW(inp))` for stride-1 zero-padded depthwise conv
/// directly from `inp` without running or materializing `DW(inp)`!
///
/// Exploits linearity: every interior pixel contributes `sum_{ky,kx} W[ky,kx,c]`, while border
/// pixels contribute the exact subset of kernel taps whose output stays inside `[0..h) x [0..w)`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn compute_dw_gap_exact(
    pool: &EnginePool,
    inp: &[f32],
    h: usize,
    w: usize,
    dw: &DwWeights,
    pad: usize,
    out_gap: &mut [f32],
    scratch: &mut [ThreadScratch],
) {
    let c = dw.c;
    let kh = dw.kh;
    let kw = dw.kw;
    let w_data = dw.data.as_slice();
    // Precompute full kernel sum per channel: w_full[c] = sum_{ky,kx} W[ky,kx,c]
    let mut w_full = vec![0.0f32; c];
    for ky in 0..kh {
        for kx in 0..kw {
            let wp = &w_data[(ky * kw + kx) * c..(ky * kw + kx + 1) * c];
            for ch in 0..c {
                w_full[ch] += wp[ch];
            }
        }
    }

    let nt = pool.num_threads();
    for s in scratch.iter_mut().take(nt) {
        s.gap.clear();
        s.gap.resize(c, 0.0);
    }

    let inp_addr = inp.as_ptr() as usize;
    let gap_ptrs: Vec<usize> = scratch.iter_mut().take(nt).map(|s| s.gap.as_mut_ptr() as usize).collect();
    let rows_per_task = (h / (nt * 4)).clamp(1, 32);
    let tasks = h.div_ceil(rows_per_task);
    let use_avx2 = has_avx2_fma();

    pool.par_for(tasks, |tid, t| {
        let y0 = t * rows_per_task;
        let y1 = (y0 + rows_per_task).min(h);
        let acc = unsafe { std::slice::from_raw_parts_mut(gap_ptrs[tid] as *mut f32, c) };
        let mut row_int_sum = vec![0.0f32; c];
        let mut w_eff = vec![0.0f32; c];
        for iy in y0..y1 {
            let ky_lo = (iy + pad + 1).saturating_sub(h);
            let ky_hi = (iy + pad + 1).min(kh);
            let y_int = ky_lo == 0 && ky_hi == kh;
            let row = unsafe { std::slice::from_raw_parts((inp_addr as *const f32).add(iy * w * c), w * c) };

            let x_int_start = pad.min(w);
            let x_int_end = w.saturating_sub(pad).max(x_int_start);

            // Interior x range on this row
            if x_int_start < x_int_end {
                if y_int {
                    // Accumulate into row_int_sum (will multiply once by w_full at end of task!)
                    add_pixels_to_acc(&row[x_int_start * c..x_int_end * c], x_int_end - x_int_start, c, &mut row_int_sum, use_avx2);
                } else {
                    // Border y row, interior x: effective weight is sum_{ky in ky_lo..ky_hi, kx in 0..kw} W
                    w_eff.fill(0.0);
                    for ky in ky_lo..ky_hi {
                        for kx in 0..kw {
                            let wp = &w_data[(ky * kw + kx) * c..(ky * kw + kx + 1) * c];
                            for ch in 0..c {
                                w_eff[ch] += wp[ch];
                            }
                        }
                    }
                    let mut tmp = vec![0.0f32; c];
                    add_pixels_to_acc(&row[x_int_start * c..x_int_end * c], x_int_end - x_int_start, c, &mut tmp, use_avx2);
                    for ch in 0..c {
                        acc[ch] += tmp[ch] * w_eff[ch];
                    }
                }
            }
            // Border x pixels on this row
            for ix in (0..x_int_start).chain(x_int_end..w) {
                let kx_lo = (ix + pad + 1).saturating_sub(w);
                let kx_hi = (ix + pad + 1).min(kw);
                w_eff.fill(0.0);
                for ky in ky_lo..ky_hi {
                    for kx in kx_lo..kx_hi {
                        let wp = &w_data[(ky * kw + kx) * c..(ky * kw + kx + 1) * c];
                        for ch in 0..c {
                            w_eff[ch] += wp[ch];
                        }
                    }
                }
                let px = &row[ix * c..(ix + 1) * c];
                for ch in 0..c {
                    acc[ch] += px[ch] * w_eff[ch];
                }
            }
        }
        for ch in 0..c {
            acc[ch] += row_int_sum[ch] * w_full[ch];
        }
    });

    out_gap.fill(0.0);
    for s in scratch.iter().take(nt) {
        for (d, &v) in out_gap.iter_mut().zip(s.gap.iter()) {
            *d += v;
        }
    }
    let inv = 1.0 / (h * w) as f32;
    if let Some(bias) = &dw.bias {
        for ((d, &b), _) in out_gap.iter_mut().zip(bias.as_slice().iter()).zip(0..c) {
            *d = *d * inv + b;
        }
    } else {
        for d in out_gap.iter_mut() {
            *d *= inv;
        }
    }
}

fn add_pixels_to_acc(pixels: &[f32], n_px: usize, c: usize, acc: &mut [f32], use_avx2: bool) {
    #[cfg(target_arch = "x86_64")]
    if use_avx2 {
        unsafe { add_pixels_to_acc_avx2(pixels.as_ptr(), n_px, c, acc.as_mut_ptr()) };
        return;
    }
    let _ = use_avx2;
    for p in 0..n_px {
        let row = &pixels[p * c..(p + 1) * c];
        for (d, &v) in acc.iter_mut().zip(row.iter()) {
            *d += v;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn add_pixels_to_acc_avx2(pixels: *const f32, n_px: usize, c: usize, acc: *mut f32) {
    use std::arch::x86_64::*;
    let mut ch = 0usize;
    while ch + 16 <= c {
        let mut s0 = unsafe { _mm256_loadu_ps(acc.add(ch)) };
        let mut s1 = unsafe { _mm256_loadu_ps(acc.add(ch + 8)) };
        let mut p = unsafe { pixels.add(ch) };
        for _ in 0..n_px {
            s0 = _mm256_add_ps(s0, unsafe { _mm256_loadu_ps(p) });
            s1 = _mm256_add_ps(s1, unsafe { _mm256_loadu_ps(p.add(8)) });
            p = unsafe { p.add(c) };
        }
        unsafe {
            _mm256_storeu_ps(acc.add(ch), s0);
            _mm256_storeu_ps(acc.add(ch + 8), s1);
        }
        ch += 16;
    }
    while ch + 8 <= c {
        let mut s0 = unsafe { _mm256_loadu_ps(acc.add(ch)) };
        let mut p = unsafe { pixels.add(ch) };
        for _ in 0..n_px {
            s0 = _mm256_add_ps(s0, unsafe { _mm256_loadu_ps(p) });
            p = unsafe { p.add(c) };
        }
        unsafe { _mm256_storeu_ps(acc.add(ch), s0) };
        ch += 8;
    }
    while ch < c {
        let mut s = unsafe { *acc.add(ch) };
        for px in 0..n_px {
            s += unsafe { *pixels.add(px * c + ch) };
        }
        unsafe { *acc.add(ch) = s };
        ch += 1;
    }
}

/// Fused L2-resident FPN PAN Head: runs `DW(kxk)` row-by-row into L2 scratch and IMMEDIATELY
/// feeds each row to `PW(1x1) * se_scale` -> `out`, eliminating the 63 MB `dw_buf` completely!
#[allow(clippy::too_many_arguments)]
pub(crate) fn dw_then_pw_se_fused(
    pool: &EnginePool,
    inp: &[f32],
    h: usize,
    w: usize,
    dw: &DwWeights,
    pad: usize,
    pw: &PackedB,
    se_scale: Option<&[f32]>,
    out: &mut [f32],
    scratch: &mut [ThreadScratch],
) {
    let fpn_c = dw.c;
    let c_head = pw.n;
    let nt = pool.num_threads();
    for s in scratch.iter_mut().take(nt) {
        s.buf_a.ensure_len(w * fpn_c);
    }

    let inp_addr = inp.as_ptr() as usize;
    let out_addr = out.as_mut_ptr() as usize;
    let buf_ptrs: Vec<usize> = scratch.iter_mut().take(nt).map(|s| s.buf_a.as_mut_ptr() as usize).collect();
    let rows_per_task = (h / (nt * 4)).clamp(1, 8);
    let tasks = h.div_ceil(rows_per_task);
    let use_avx2 = has_avx2_fma();
    let epi = Epilogue {
        bias: None,
        se_scale,
        residual: None,
        act: Activation::None,
        gap_acc: None,
    };

    pool.par_for(tasks, |tid, t| {
        let y0 = t * rows_per_task;
        let y1 = (y0 + rows_per_task).min(h);
        let row_buf = buf_ptrs[tid] as *mut f32;
        for oy in y0..y1 {
            #[cfg(target_arch = "x86_64")]
            if use_avx2 {
                unsafe {
                    dw_conv_row_avx2(inp_addr as *const f32, h, w, dw, 1, 1, pad, pad, oy, w, row_buf, Activation::None, None);
                }
            } else {
                unsafe {
                    dw_conv_row_scalar(inp_addr as *const f32, h, w, dw, 1, 1, pad, pad, oy, w, row_buf, Activation::None, None);
                }
            }
            #[cfg(not(target_arch = "x86_64"))]
            {
                let _ = use_avx2;
                unsafe {
                    dw_conv_row_scalar(inp_addr as *const f32, h, w, dw, 1, 1, pad, pad, oy, w, row_buf, Activation::None, None);
                }
            }
            unsafe {
                gemm_packed_tile(row_buf, fpn_c, pw, (out_addr as *mut f32).add(oy * w * c_head), c_head, w, epi);
            }
        }
    });
}

/// Fused FPN Lateral + Nearest-2x Upsample Add:
/// `out[fy, fx] = (inp[fy, fx] @ W) * se_scale + coarse[fy/2, fx/2]` in ONE pass!
/// Passing `se_scale = None` with pre-scaled `W` runs the zero-spill fused inline ASM path!
#[allow(clippy::too_many_arguments)]
pub(crate) fn lateral_se_plus_up2_fused(
    pool: &EnginePool,
    inp: &[f32],
    fh: usize,
    fw: usize,
    w: &PackedB,
    se_scale: Option<&[f32]>,
    coarse: &[f32],
    ch: usize,
    cw: usize,
    out: &mut [f32],
    scratch: &mut [ThreadScratch],
) {
    let fpn_c = w.n;
    let in_c = w.k;
    let nt = pool.num_threads();
    for s in scratch.iter_mut().take(nt) {
        s.buf_a.ensure_len(fw * fpn_c);
    }

    let inp_addr = inp.as_ptr() as usize;
    let coarse_addr = coarse.as_ptr() as usize;
    let out_addr = out.as_mut_ptr() as usize;
    let buf_ptrs: Vec<usize> = scratch.iter_mut().take(nt).map(|s| s.buf_a.as_mut_ptr() as usize).collect();
    let rows_per_task = (fh / (nt * 4)).clamp(1, 8);
    let tasks = fh.div_ceil(rows_per_task);

    pool.par_for(tasks, |tid, t| {
        let y0 = t * rows_per_task;
        let y1 = (y0 + rows_per_task).min(fh);
        let up_row = buf_ptrs[tid] as *mut f32;
        let mut last_cy = usize::MAX;
        for fy in y0..y1 {
            let cy = (fy / 2).min(ch - 1);
            if cy != last_cy {
                let c_row = unsafe { (coarse_addr as *const f32).add(cy * cw * fpn_c) };
                for fx in 0..fw {
                    let cx = (fx / 2).min(cw - 1);
                    unsafe {
                        std::ptr::copy_nonoverlapping(c_row.add(cx * fpn_c), up_row.add(fx * fpn_c), fpn_c);
                    }
                }
                last_cy = cy;
            }
            unsafe {
                gemm_packed_tile(
                    (inp_addr as *const f32).add(fy * fw * in_c),
                    in_c,
                    w,
                    (out_addr as *mut f32).add(fy * fw * fpn_c),
                    fpn_c,
                    fw,
                    Epilogue {
                        bias: None,
                        se_scale,
                        residual: Some((up_row, fpn_c)),
                        act: Activation::None,
                        gap_acc: None,
                    },
                );
            }
        }
    });
}

/// Exact algebraic `GAP(DW(p2 @ W_lat_scaled + up2(out3)))` without ever materializing `out2`!
#[allow(clippy::too_many_arguments)]
pub(crate) fn compute_fused_lat_dw_gap_exact(
    pool: &EnginePool,
    p2: &[f32],
    h0: usize,
    w0: usize,
    scaled_lat_w: &PackedB,
    out3: &[f32],
    h1: usize,
    w1: usize,
    dw: &DwWeights,
    pad: usize,
    out_gap: &mut [f32],
    scratch: &mut [ThreadScratch],
) {
    use crate::native::blocks::matvec_packed;
    let in_c = scaled_lat_w.k;
    let fpn_c = dw.c;
    let kh = dw.kh;
    let kw = dw.kw;
    let w_data = dw.data.as_slice();
    let use_avx2 = has_avx2_fma();

    let mut acc_total = vec![0.0f32; fpn_c];
    let mut w_eff = vec![0.0f32; fpn_c];
    let mut tmp_lat = vec![0.0f32; fpn_c];

    if h0 <= 2 * pad || w0 <= 2 * pad {
        // Tiny image fallback (e.g. unit test where kernel >= image): exact per-pixel sum.
        for iy in 0..h0 {
            let ky_lo = (iy + pad + 1).saturating_sub(h0);
            let ky_hi = (iy + pad + 1).min(kh);
            let cy = (iy / 2).min(h1 - 1);
            for ix in 0..w0 {
                let kx_lo = (ix + pad + 1).saturating_sub(w0);
                let kx_hi = (ix + pad + 1).min(kw);
                w_eff.fill(0.0);
                for ky in ky_lo..ky_hi {
                    for kx in kx_lo..kx_hi {
                        let wp = &w_data[(ky * kw + kx) * fpn_c..(ky * kw + kx + 1) * fpn_c];
                        for ch in 0..fpn_c {
                            w_eff[ch] += wp[ch];
                        }
                    }
                }
                let p2_px = &p2[(iy * w0 + ix) * in_c..(iy * w0 + ix + 1) * in_c];
                matvec_packed(p2_px, scaled_lat_w, &mut tmp_lat);
                let cx = (ix / 2).min(w1 - 1);
                let o3_px = &out3[(cy * w1 + cx) * fpn_c..(cy * w1 + cx + 1) * fpn_c];
                for ch in 0..fpn_c {
                    acc_total[ch] += (tmp_lat[ch] + o3_px[ch]) * w_eff[ch];
                }
            }
        }
    } else {
        // 1. Precompute full kernel sum per channel.
        let mut w_full = vec![0.0f32; fpn_c];
        for ky in 0..kh {
            for kx in 0..kw {
                let wp = &w_data[(ky * kw + kx) * fpn_c..(ky * kw + kx + 1) * fpn_c];
                for ch in 0..fpn_c {
                    w_full[ch] += wp[ch];
                }
            }
        }

        // 2. Parallel AVX2 sum of interior `p2[pad..h0-pad, pad..w0-pad]` (`in_c` channels).
        let int_y0 = pad;
        let int_y1 = h0 - pad;
        let int_x0 = pad;
        let int_x1 = w0 - pad;
        let int_h = int_y1 - int_y0;
        let int_w = int_x1 - int_x0;
        let nt = pool.num_threads();
        for s in scratch.iter_mut().take(nt) {
            s.gap.clear();
            s.gap.resize(in_c, 0.0);
        }
        let p2_addr = p2.as_ptr() as usize;
        let gap_ptrs: Vec<usize> = scratch.iter_mut().take(nt).map(|s| s.gap.as_mut_ptr() as usize).collect();
        let rows_per_task = (int_h / (nt * 4)).clamp(1, 32);
        let tasks = int_h.div_ceil(rows_per_task);
        pool.par_for(tasks, |tid, t| {
            let y0 = int_y0 + t * rows_per_task;
            let y1 = (y0 + rows_per_task).min(int_y1);
            let acc = unsafe { std::slice::from_raw_parts_mut(gap_ptrs[tid] as *mut f32, in_c) };
            for iy in y0..y1 {
                let row = unsafe {
                    std::slice::from_raw_parts((p2_addr as *const f32).add((iy * w0 + int_x0) * in_c), int_w * in_c)
                };
                add_pixels_to_acc(row, int_w, in_c, acc, use_avx2);
            }
        });
        let mut sum_p2_int = vec![0.0f32; in_c];
        for s in scratch.iter().take(nt) {
            for (d, &v) in sum_p2_int.iter_mut().zip(s.gap.iter()) {
                *d += v;
            }
        }
        matvec_packed(&sum_p2_int, scaled_lat_w, &mut tmp_lat);

        // 3. Weighted interior sum of `out3` (`h1 * w1` pixels — 4x smaller than `out2`!).
        let mut wy = vec![0u32; h1];
        for iy in int_y0..int_y1 {
            wy[(iy / 2).min(h1 - 1)] += 1;
        }
        let mut wx = vec![0u32; w1];
        for ix in int_x0..int_x1 {
            wx[(ix / 2).min(w1 - 1)] += 1;
        }
        let mut sum_o3_int = vec![0.0f32; fpn_c];
        let mut row_o3 = vec![0.0f32; fpn_c];
        for (cy, &my) in wy.iter().enumerate() {
            if my == 0 {
                continue;
            }
            row_o3.fill(0.0);
            let c_row = &out3[cy * w1 * fpn_c..(cy + 1) * w1 * fpn_c];
            for (cx, &mx) in wx.iter().enumerate() {
                if mx == 0 {
                    continue;
                }
                let px = &c_row[cx * fpn_c..(cx + 1) * fpn_c];
                let f = mx as f32;
                for ch in 0..fpn_c {
                    row_o3[ch] += px[ch] * f;
                }
            }
            let fy = my as f32;
            for ch in 0..fpn_c {
                sum_o3_int[ch] += row_o3[ch] * fy;
            }
        }
        for ch in 0..fpn_c {
            acc_total[ch] += (tmp_lat[ch] + sum_o3_int[ch]) * w_full[ch];
        }

        // 4. Top & bottom border rows (`iy` border, `ix` interior).
        let mut sum_p2_b = vec![0.0f32; in_c];
        for iy in (0..pad).chain(int_y1..h0) {
            let ky_lo = (iy + pad + 1).saturating_sub(h0);
            let ky_hi = (iy + pad + 1).min(kh);
            w_eff.fill(0.0);
            for ky in ky_lo..ky_hi {
                for kx in 0..kw {
                    let wp = &w_data[(ky * kw + kx) * fpn_c..(ky * kw + kx + 1) * fpn_c];
                    for ch in 0..fpn_c {
                        w_eff[ch] += wp[ch];
                    }
                }
            }
            sum_p2_b.fill(0.0);
            add_pixels_to_acc(&p2[(iy * w0 + int_x0) * in_c..(iy * w0 + int_x1) * in_c], int_w, in_c, &mut sum_p2_b, use_avx2);
            matvec_packed(&sum_p2_b, scaled_lat_w, &mut tmp_lat);
            let cy = (iy / 2).min(h1 - 1);
            let c_row = &out3[cy * w1 * fpn_c..(cy + 1) * w1 * fpn_c];
            row_o3.fill(0.0);
            for (cx, &mx) in wx.iter().enumerate() {
                if mx == 0 {
                    continue;
                }
                let px = &c_row[cx * fpn_c..(cx + 1) * fpn_c];
                let f = mx as f32;
                for ch in 0..fpn_c {
                    row_o3[ch] += px[ch] * f;
                }
            }
            for ch in 0..fpn_c {
                acc_total[ch] += (tmp_lat[ch] + row_o3[ch]) * w_eff[ch];
            }
        }

        // 5. Left & right border columns (`ix` border, `iy` interior).
        for ix in (0..pad).chain(int_x1..w0) {
            let kx_lo = (ix + pad + 1).saturating_sub(w0);
            let kx_hi = (ix + pad + 1).min(kw);
            w_eff.fill(0.0);
            for ky in 0..kh {
                for kx in kx_lo..kx_hi {
                    let wp = &w_data[(ky * kw + kx) * fpn_c..(ky * kw + kx + 1) * fpn_c];
                    for ch in 0..fpn_c {
                        w_eff[ch] += wp[ch];
                    }
                }
            }
            sum_p2_b.fill(0.0);
            for iy in int_y0..int_y1 {
                let px = &p2[(iy * w0 + ix) * in_c..(iy * w0 + ix + 1) * in_c];
                for ch in 0..in_c {
                    sum_p2_b[ch] += px[ch];
                }
            }
            matvec_packed(&sum_p2_b, scaled_lat_w, &mut tmp_lat);
            let cx = (ix / 2).min(w1 - 1);
            row_o3.fill(0.0);
            for (cy, &my) in wy.iter().enumerate() {
                if my == 0 {
                    continue;
                }
                let px = &out3[(cy * w1 + cx) * fpn_c..(cy * w1 + cx + 1) * fpn_c];
                let f = my as f32;
                for ch in 0..fpn_c {
                    row_o3[ch] += px[ch] * f;
                }
            }
            for ch in 0..fpn_c {
                acc_total[ch] += (tmp_lat[ch] + row_o3[ch]) * w_eff[ch];
            }
        }

        // 6. Corner pixels (`4 * pad * pad <= 36`).
        for iy in (0..pad).chain(int_y1..h0) {
            let ky_lo = (iy + pad + 1).saturating_sub(h0);
            let ky_hi = (iy + pad + 1).min(kh);
            let cy = (iy / 2).min(h1 - 1);
            for ix in (0..pad).chain(int_x1..w0) {
                let kx_lo = (ix + pad + 1).saturating_sub(w0);
                let kx_hi = (ix + pad + 1).min(kw);
                w_eff.fill(0.0);
                for ky in ky_lo..ky_hi {
                    for kx in kx_lo..kx_hi {
                        let wp = &w_data[(ky * kw + kx) * fpn_c..(ky * kw + kx + 1) * fpn_c];
                        for ch in 0..fpn_c {
                            w_eff[ch] += wp[ch];
                        }
                    }
                }
                let p2_px = &p2[(iy * w0 + ix) * in_c..(iy * w0 + ix + 1) * in_c];
                matvec_packed(p2_px, scaled_lat_w, &mut tmp_lat);
                let cx = (ix / 2).min(w1 - 1);
                let o3_px = &out3[(cy * w1 + cx) * fpn_c..(cy * w1 + cx + 1) * fpn_c];
                for ch in 0..fpn_c {
                    acc_total[ch] += (tmp_lat[ch] + o3_px[ch]) * w_eff[ch];
                }
            }
        }
    }

    let inv = 1.0 / (h0 * w0) as f32;
    if let Some(bias) = &dw.bias {
        for ch in 0..fpn_c {
            out_gap[ch] = acc_total[ch] * inv + bias.as_slice()[ch];
        }
    } else {
        for ch in 0..fpn_c {
            out_gap[ch] = acc_total[ch] * inv;
        }
    }
}

/// Fused rolling-ring Level-2 FPN (`lat[3] + up2(out3) -> 8-row full-width ring -> DW -> PW_scaled -> pan2`):
/// Eliminates the 63-75 MB `out2` buffer AND avoids all X-tiling halo recomputation!
#[allow(clippy::too_many_arguments)]
pub(crate) fn fused_lat_up2_pan_head(
    pool: &EnginePool,
    p2: &[f32],
    h0: usize,
    w0: usize,
    scaled_lat_w: &PackedB,
    out3: &[f32],
    h1: usize,
    w1: usize,
    dw: &DwWeights,
    pad: usize,
    scaled_pw: &PackedB,
    pan_out: &mut [f32],
    scratch: &mut [ThreadScratch],
) {
    if h0 == 0 || w0 == 0 {
        return;
    }
    let in_c = scaled_lat_w.k;
    let fpn_c = dw.c;
    let c_head = scaled_pw.n;
    let kh = dw.kh;
    debug_assert!(kh <= 7);

    let nt = pool.num_threads();
    // 8-row power-of-2 rolling ring (`y & 7` fits `kh <= 7`), full width `w0` (zero X-halo!).
    for s in scratch.iter_mut().take(nt) {
        s.buf_a.ensure_len(w0 * fpn_c);      // upsampled out3 row
        s.buf_b.ensure_len(8 * w0 * fpn_c);  // rolling 8-row ring buffer (~1.5 MB/thread)
        s.buf_c.ensure_len(w0 * fpn_c);      // DW output row
    }

    let p2_addr = p2.as_ptr() as usize;
    let o3_addr = out3.as_ptr() as usize;
    let pan_addr = pan_out.as_mut_ptr() as usize;
    let up_ptrs: Vec<usize> = scratch.iter_mut().take(nt).map(|s| s.buf_a.as_mut_ptr() as usize).collect();
    let ring_ptrs: Vec<usize> = scratch.iter_mut().take(nt).map(|s| s.buf_b.as_mut_ptr() as usize).collect();
    let dw_ptrs: Vec<usize> = scratch.iter_mut().take(nt).map(|s| s.buf_c.as_mut_ptr() as usize).collect();

    // Tall full-width strips minimize vertical halo recomputation while keeping all `nt` cores busy!
    let strip_h = h0.div_ceil(nt).clamp(16, 64);
    let n_strips = h0.div_ceil(strip_h);
    let use_avx2 = has_avx2_fma();
    let epi_pw = Epilogue::bias_act(None, Activation::None);

    pool.par_for(n_strips, |tid, si| {
        let y0 = si * strip_h;
        let y1 = (y0 + strip_h).min(h0);
        let up_row = up_ptrs[tid] as *mut f32;
        let ring = ring_ptrs[tid] as *mut f32;
        let dw_row = dw_ptrs[tid] as *mut f32;

        let mut next_iy = y0.saturating_sub(pad);
        let mut last_cy = usize::MAX;

        for oy in y0..y1 {
            let need_end = (oy + pad + 1).min(h0);
            while next_iy < need_end {
                let cy = (next_iy / 2).min(h1 - 1);
                if cy != last_cy {
                    let c_row = unsafe { (o3_addr as *const f32).add(cy * w1 * fpn_c) };
                    for fx in 0..w0 {
                        let cx = (fx / 2).min(w1 - 1);
                        unsafe {
                            std::ptr::copy_nonoverlapping(c_row.add(cx * fpn_c), up_row.add(fx * fpn_c), fpn_c);
                        }
                    }
                    last_cy = cy;
                }
                let ring_slot = unsafe { ring.add((next_iy & 7) * w0 * fpn_c) };
                unsafe {
                    gemm_packed_tile(
                        (p2_addr as *const f32).add(next_iy * w0 * in_c),
                        in_c,
                        scaled_lat_w,
                        ring_slot,
                        fpn_c,
                        w0,
                        Epilogue {
                            bias: None,
                            se_scale: None,
                            residual: Some((up_row, fpn_c)),
                            act: Activation::None,
                            gap_acc: None,
                        },
                    );
                }
                next_iy += 1;
            }

            let mut rptrs = [None::<*const f32>; 7];
            let iy_base = oy as isize - pad as isize;
            for (ky, slot) in rptrs.iter_mut().enumerate().take(kh) {
                let iy = iy_base + ky as isize;
                if iy >= 0 && (iy as usize) < h0 {
                    *slot = Some(unsafe { ring.add(((iy as usize) & 7) * w0 * fpn_c) as *const f32 });
                }
            }

            #[cfg(target_arch = "x86_64")]
            if use_avx2 && (dw.kw == 3 || dw.kw == 5 || dw.kw == 7) {
                unsafe {
                    dw_conv_row_ptrs_avx2(&rptrs[..kh], w0, dw, pad, w0, dw_row, Activation::None, None);
                }
            } else {
                unsafe {
                    dw_conv_row_ptrs_scalar(&rptrs[..kh], w0, dw, pad, w0, dw_row, Activation::None, None);
                }
            }
            #[cfg(not(target_arch = "x86_64"))]
            {
                let _ = use_avx2;
                unsafe {
                    dw_conv_row_ptrs_scalar(&rptrs[..kh], w0, dw, pad, w0, dw_row, Activation::None, None);
                }
            }

            unsafe {
                gemm_packed_tile(
                    dw_row,
                    fpn_c,
                    scaled_pw,
                    (pan_addr as *mut f32).add(oy * w0 * c_head),
                    c_head,
                    w0,
                    epi_pw,
                );
            }
        }
    });
}

// ---------- Nearest 2x Upsample + Residual Add (FPN top-down) ----------

// ---------- Fused Dual-ConvTranspose 2x2 s2 (DB Head) ----------

/// Prepacked weights for the two back-to-back `ConvTranspose(2x2, stride=2, pad=0)` layers:
/// `x[C] -> ReLU(W1[C, 4*C] + b1) -> Sigmoid(W2[C, 4] + b2)` producing a `4x4` block in `prob`.
pub(crate) struct DualConvTranspose {
    pub c_head: usize,
    pub ct1_w: PackedB,     // [C_head, 4 * C_head]
    pub ct1_b4: AlignedBuf, // [4 * C_head]
    pub ct2_w: PackedB,     // [C_head, 4] (scalar/portable fallback)
    #[cfg(target_arch = "x86_64")]
    pub ct2_w_rm: AlignedBuf, // [4, C_head] row-major for fused AVX2 CT2 + Sigmoid + 4x4 scatter
    pub ct2_b4: [f32; 4],
}

impl DualConvTranspose {
    /// Build from ONNX `ConvTranspose` weights:
    /// - `w1`: `[C_in, C_out, 2, 2]` (`C_in == C_out == c_head`), `b1`: `[c_head]`
    /// - `w2`: `[C_in, 1, 2, 2]`, `b2`: scalar
    pub fn new(w1: &[f32], b1: &[f32], w2: &[f32], b2: f32, c_head: usize) -> Self {
        // W1 as [K = c_head, N = 4 * c_head] where col = (a * 2 + b) * c_head + oc
        let n1 = 4 * c_head;
        let mut mat1 = vec![0.0f32; c_head * n1];
        for ic in 0..c_head {
            for oc in 0..c_head {
                for a in 0..2 {
                    for b in 0..2 {
                        let src = ((ic * c_head + oc) * 2 + a) * 2 + b;
                        let col = (a * 2 + b) * c_head + oc;
                        mat1[ic * n1 + col] = w1[src];
                    }
                }
            }
        }
        let ct1_w = PackedB::from_matmul_kn(&mat1, c_head, n1, PanelWidth::auto_kn(c_head, n1));
        let mut ct1_b4 = AlignedBuf::zeroed(n1);
        for q in 0..4 {
            ct1_b4.as_mut_slice()[q * c_head..(q + 1) * c_head].copy_from_slice(b1);
        }

        // W2 as [K = c_head, N = 4] and row-major [4, c_head] where q = c * 2 + d
        let mut mat2 = vec![0.0f32; c_head * 4];
        #[cfg(target_arch = "x86_64")]
        let mut ct2_w_rm = AlignedBuf::zeroed(4 * c_head);
        for ic in 0..c_head {
            for c in 0..2 {
                for d in 0..2 {
                    let q = c * 2 + d;
                    let v = w2[(ic * 2 + c) * 2 + d];
                    mat2[ic * 4 + q] = v;
                    #[cfg(target_arch = "x86_64")]
                    {
                        ct2_w_rm.as_mut_slice()[q * c_head + ic] = v;
                    }
                }
            }
        }
        let ct2_w = PackedB::from_matmul_kn(&mat2, c_head, 4, PanelWidth::N16);
        DualConvTranspose {
            c_head,
            ct1_w,
            ct1_b4,
            ct2_w,
            #[cfg(target_arch = "x86_64")]
            ct2_w_rm,
            ct2_b4: [b2; 4],
        }
    }

    /// Run one `H/4` row `in_row[w4, c_head]` -> scatter `4` rows `[4*oy..4*oy+4, w4*4]` into `prob`.
    /// `mid_buf` needs `w4 * 4 * c_head`; `out4_buf` (`w4 * 16`) is used only on non-AVX2 fallback.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn run_row(
        &self,
        in_row: *const f32,
        w4: usize,
        oy: usize,
        prob_w: usize,
        prob: *mut f32,
        mid_buf: *mut f32,
        out4_buf: *mut f32,
    ) {
        let c = self.c_head;
        let n1 = 4 * c;
        // 1. [w4, c] @ [c, 4*c] + b1 + ReLU -> mid[w4 * 4, c]
        unsafe {
            gemm_packed_tile(
                in_row,
                c,
                &self.ct1_w,
                mid_buf,
                n1,
                w4,
                Epilogue::bias_act(Some(self.ct1_b4.as_slice()), Activation::Relu),
            );
        }
        let r0 = unsafe { prob.add((4 * oy) * prob_w) };
        let r1 = unsafe { prob.add((4 * oy + 1) * prob_w) };
        let r2 = unsafe { prob.add((4 * oy + 2) * prob_w) };
        let r3 = unsafe { prob.add((4 * oy + 3) * prob_w) };

        // 2+3. Fused AVX2 CT2 dot + vectorized avx2_sigmoid_ps + contiguous 32-byte stores
        //      (eliminates 2.88M scalar expf() calls/page & 75% wasted N16 columns!).
        #[cfg(target_arch = "x86_64")]
        if has_avx2_fma() && c.is_multiple_of(8) && c > 0 {
            unsafe {
                ct2_sigmoid_scatter_avx2(
                    mid_buf,
                    self.ct2_w_rm.as_ptr(),
                    self.ct2_b4[0],
                    c,
                    w4,
                    r0,
                    r1,
                    r2,
                    r3,
                );
            }
            return;
        }

        // Portable fallback: GEMM + 4x4 scatter
        unsafe {
            gemm_packed_tile(
                mid_buf,
                c,
                &self.ct2_w,
                out4_buf,
                4,
                w4 * 4,
                Epilogue::bias_act(Some(&self.ct2_b4), Activation::Sigmoid),
            );
            scatter_ct2_4x4(out4_buf, w4, r0, r1, r2, r3);
        }
    }

    /// Portable scalar oracle for `DualConvTranspose::run_row`.
    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn run_row_scalar(
        &self,
        in_row: *const f32,
        w4: usize,
        oy: usize,
        prob_w: usize,
        prob: *mut f32,
        mid_buf: *mut f32,
        out4_buf: *mut f32,
    ) {
        use crate::native::gemm::gemm_packed_tile_scalar;
        let c = self.c_head;
        let n1 = 4 * c;
        unsafe {
            gemm_packed_tile_scalar(
                in_row,
                c,
                &self.ct1_w,
                mid_buf,
                n1,
                w4,
                Epilogue::bias_act(Some(self.ct1_b4.as_slice()), Activation::Relu),
            );
            gemm_packed_tile_scalar(
                mid_buf,
                c,
                &self.ct2_w,
                out4_buf,
                4,
                w4 * 4,
                Epilogue::bias_act(Some(&self.ct2_b4), Activation::Sigmoid),
            );
            let r0 = prob.add((4 * oy) * prob_w);
            let r1 = prob.add((4 * oy + 1) * prob_w);
            let r2 = prob.add((4 * oy + 2) * prob_w);
            let r3 = prob.add((4 * oy + 3) * prob_w);
            scatter_ct2_4x4(out4_buf, w4, r0, r1, r2, r3);
        }
    }
}

#[allow(clippy::too_many_arguments)]
unsafe fn scatter_ct2_4x4(out4_buf: *const f32, w4: usize, r0: *mut f32, r1: *mut f32, r2: *mut f32, r3: *mut f32) {
    for ox in 0..w4 {
        let p = unsafe { out4_buf.add(ox * 16) };
        let x = 4 * ox;
        unsafe {
            *r0.add(x) = *p;
            *r0.add(x + 1) = *p.add(1);
            *r1.add(x) = *p.add(2);
            *r1.add(x + 1) = *p.add(3);

            *r0.add(x + 2) = *p.add(4);
            *r0.add(x + 3) = *p.add(5);
            *r1.add(x + 2) = *p.add(6);
            *r1.add(x + 3) = *p.add(7);

            *r2.add(x) = *p.add(8);
            *r2.add(x + 1) = *p.add(9);
            *r3.add(x) = *p.add(10);
            *r3.add(x + 1) = *p.add(11);

            *r2.add(x + 2) = *p.add(12);
            *r2.add(x + 3) = *p.add(13);
            *r3.add(x + 2) = *p.add(14);
            *r3.add(x + 3) = *p.add(15);
        }
    }
}

/// Pass 1 of fused `DualConvTranspose` CT2: compute raw `[4, 4*n_ox]` logits for a chunk of up to
/// 32 `ox` blocks into L1d-resident aligned buffers with ZERO YMM spills (isolated from sigmoid's
/// constants so all 16 YMMs serve the FMA dot loops!).
#[cfg(target_arch = "x86_64")]
#[inline(never)]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn ct2_dots_chunk_avx2(
    mid_buf: *const f32,
    w_rm: *const f32,
    c: usize,
    n_ox: usize,
    l0: *mut f32,
    l1: *mut f32,
    l2: *mut f32,
    l3: *mut f32,
) {
    use std::arch::x86_64::*;

    let w0p = w_rm;
    let w1p = unsafe { w_rm.add(c) };
    let w2p = unsafe { w_rm.add(2 * c) };
    let w3p = unsafe { w_rm.add(3 * c) };

    if c == 16 {
        // Pin all 8 weight vectors (4 outputs x 2 chunks of 8) in 8 YMMs across the entire chunk!
        let w0a = unsafe { _mm256_loadu_ps(w0p) };
        let w0b = unsafe { _mm256_loadu_ps(w0p.add(8)) };
        let w1a = unsafe { _mm256_loadu_ps(w1p) };
        let w1b = unsafe { _mm256_loadu_ps(w1p.add(8)) };
        let w2a = unsafe { _mm256_loadu_ps(w2p) };
        let w2b = unsafe { _mm256_loadu_ps(w2p.add(8)) };
        let w3a = unsafe { _mm256_loadu_ps(w3p) };
        let w3b = unsafe { _mm256_loadu_ps(w3p.add(8)) };

        let dot1 = |p: *const f32| -> __m128 {
            let xa = unsafe { _mm256_loadu_ps(p) };
            let xb = unsafe { _mm256_loadu_ps(p.add(8)) };
            let a0 = _mm256_fmadd_ps(xb, w0b, _mm256_mul_ps(xa, w0a));
            let a1 = _mm256_fmadd_ps(xb, w1b, _mm256_mul_ps(xa, w1a));
            let a2 = _mm256_fmadd_ps(xb, w2b, _mm256_mul_ps(xa, w2a));
            let a3 = _mm256_fmadd_ps(xb, w3b, _mm256_mul_ps(xa, w3a));
            let s = _mm256_hadd_ps(_mm256_hadd_ps(a0, a1), _mm256_hadd_ps(a2, a3));
            _mm_add_ps(_mm256_castps256_ps128(s), _mm256_extractf128_ps(s, 1))
        };

        for ox in 0..n_ox {
            let base = unsafe { mid_buf.add(ox * 64) };
            let x = 4 * ox;
            let va0 = dot1(base);
            let vb0 = dot1(unsafe { base.add(16) });
            let va1 = dot1(unsafe { base.add(32) });
            let vb1 = dot1(unsafe { base.add(48) });
            unsafe {
                _mm_storeu_ps(l0.add(x), _mm_movelh_ps(va0, vb0));
                _mm_storeu_ps(l1.add(x), _mm_movehl_ps(vb0, va0));
                _mm_storeu_ps(l2.add(x), _mm_movelh_ps(va1, vb1));
                _mm_storeu_ps(l3.add(x), _mm_movehl_ps(vb1, va1));
            }
        }
        return;
    }

    // General `c % 8 == 0` (including `c == 24` for `small_det`): 2 rows x 4 outputs = 14 YMMs, zero spills!
    let dot_pair = |p_a: *const f32, p_b: *const f32| -> (__m128, __m128) {
        let mut a0 = _mm256_setzero_ps();
        let mut a1 = _mm256_setzero_ps();
        let mut a2 = _mm256_setzero_ps();
        let mut a3 = _mm256_setzero_ps();
        let mut b0 = _mm256_setzero_ps();
        let mut b1 = _mm256_setzero_ps();
        let mut b2v = _mm256_setzero_ps();
        let mut b3 = _mm256_setzero_ps();

        let mut ch = 0usize;
        while ch < c {
            unsafe {
                let w0 = _mm256_loadu_ps(w0p.add(ch));
                let w1 = _mm256_loadu_ps(w1p.add(ch));
                let w2 = _mm256_loadu_ps(w2p.add(ch));
                let w3 = _mm256_loadu_ps(w3p.add(ch));
                let xa = _mm256_loadu_ps(p_a.add(ch));
                let xb = _mm256_loadu_ps(p_b.add(ch));
                a0 = _mm256_fmadd_ps(xa, w0, a0);
                b0 = _mm256_fmadd_ps(xb, w0, b0);
                a1 = _mm256_fmadd_ps(xa, w1, a1);
                b1 = _mm256_fmadd_ps(xb, w1, b1);
                a2 = _mm256_fmadd_ps(xa, w2, a2);
                b2v = _mm256_fmadd_ps(xb, w2, b2v);
                a3 = _mm256_fmadd_ps(xa, w3, a3);
                b3 = _mm256_fmadd_ps(xb, w3, b3);
            }
            ch += 8;
        }
        let sa = _mm256_hadd_ps(_mm256_hadd_ps(a0, a1), _mm256_hadd_ps(a2, a3));
        let va = _mm_add_ps(_mm256_castps256_ps128(sa), _mm256_extractf128_ps(sa, 1));
        let sb = _mm256_hadd_ps(_mm256_hadd_ps(b0, b1), _mm256_hadd_ps(b2v, b3));
        let vb = _mm_add_ps(_mm256_castps256_ps128(sb), _mm256_extractf128_ps(sb, 1));
        (_mm_movelh_ps(va, vb), _mm_movehl_ps(vb, va))
    };

    for ox in 0..n_ox {
        let base = unsafe { mid_buf.add(ox * 4 * c) };
        let x = 4 * ox;
        let (t0, b0) = dot_pair(base, unsafe { base.add(c) });
        let (t1, b1) = dot_pair(unsafe { base.add(2 * c) }, unsafe { base.add(3 * c) });
        unsafe {
            _mm_storeu_ps(l0.add(x), t0);
            _mm_storeu_ps(l1.add(x), b0);
            _mm_storeu_ps(l2.add(x), t1);
            _mm_storeu_ps(l3.add(x), b1);
        }
    }
}

/// Pass 2 of fused `DualConvTranspose` CT2: vectorized `avx2_sigmoid_ps(logit + b2)` across 4
/// contiguous L1d rows with 32-byte stores straight into `prob[4*oy..4*oy+4]`.
#[cfg(target_arch = "x86_64")]
#[inline(never)]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn ct2_sigmoid_store_4rows_avx2(
    l0: *const f32,
    l1: *const f32,
    l2: *const f32,
    l3: *const f32,
    b2: f32,
    n_px: usize, // multiple of 4
    r0: *mut f32,
    r1: *mut f32,
    r2: *mut f32,
    r3: *mut f32,
) {
    use crate::native::math::avx2_sigmoid_ps;
    use std::arch::x86_64::*;

    let vb2 = _mm256_set1_ps(b2);
    let n8 = n_px & !7;
    for &(src, dst) in &[(l0, r0), (l1, r1), (l2, r2), (l3, r3)] {
        let mut x = 0usize;
        while x < n8 {
            let v = unsafe { avx2_sigmoid_ps(_mm256_add_ps(_mm256_load_ps(src.add(x)), vb2)) };
            unsafe { _mm256_storeu_ps(dst.add(x), v) };
            x += 8;
        }
    }
    if n8 < n_px {
        let x = n8;
        let v01 = unsafe {
            let lo = _mm_load_ps(l0.add(x));
            let hi = _mm_load_ps(l1.add(x));
            avx2_sigmoid_ps(_mm256_add_ps(_mm256_insertf128_ps(_mm256_castps128_ps256(lo), hi, 1), vb2))
        };
        let v23 = unsafe {
            let lo = _mm_load_ps(l2.add(x));
            let hi = _mm_load_ps(l3.add(x));
            avx2_sigmoid_ps(_mm256_add_ps(_mm256_insertf128_ps(_mm256_castps128_ps256(lo), hi, 1), vb2))
        };
        unsafe {
            _mm_storeu_ps(r0.add(x), _mm256_castps256_ps128(v01));
            _mm_storeu_ps(r1.add(x), _mm256_extractf128_ps(v01, 1));
            _mm_storeu_ps(r2.add(x), _mm256_castps256_ps128(v23));
            _mm_storeu_ps(r3.add(x), _mm256_extractf128_ps(v23, 1));
        }
    }
}

/// Fused AVX2+FMA `CT2 ([w4*4, C] @ [C, 4] + b2) -> avx2_sigmoid_ps -> 4x4 scatter` directly into
/// `prob[4*oy..4*oy+4, 0..4*w4]` via a 2 KB L1d-resident staging tile (zero YMM spills!).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn ct2_sigmoid_scatter_avx2(
    mid_buf: *const f32,
    w_rm: *const f32,
    b2: f32,
    c: usize,
    w4: usize,
    r0: *mut f32,
    r1: *mut f32,
    r2: *mut f32,
    r3: *mut f32,
) {
    #[repr(C, align(32))]
    struct Ct2Chunk {
        r0: [f32; 128],
        r1: [f32; 128],
        r2: [f32; 128],
        r3: [f32; 128],
    }
    const CHUNK_W4: usize = 32;
    let mut tmp = std::mem::MaybeUninit::<Ct2Chunk>::uninit();
    let l0 = unsafe { std::ptr::addr_of_mut!((*tmp.as_mut_ptr()).r0) as *mut f32 };
    let l1 = unsafe { std::ptr::addr_of_mut!((*tmp.as_mut_ptr()).r1) as *mut f32 };
    let l2 = unsafe { std::ptr::addr_of_mut!((*tmp.as_mut_ptr()).r2) as *mut f32 };
    let l3 = unsafe { std::ptr::addr_of_mut!((*tmp.as_mut_ptr()).r3) as *mut f32 };

    let mut ox = 0usize;
    while ox < w4 {
        let n_ox = (w4 - ox).min(CHUNK_W4);
        let x = 4 * ox;
        unsafe {
            ct2_dots_chunk_avx2(mid_buf.add(ox * 4 * c), w_rm, c, n_ox, l0, l1, l2, l3);
            ct2_sigmoid_store_4rows_avx2(
                l0,
                l1,
                l2,
                l3,
                b2,
                n_ox * 4,
                r0.add(x),
                r1.add(x),
                r2.add(x),
                r3.add(x),
            );
        }
        ox += n_ox;
    }
}

// ---------- LayerNorm ----------

/// Exact LayerNorm over the last axis `d` for `rows` contiguous rows:
/// `out[r, i] = (inp[r, i] - mean) / sqrt(var + eps) * gamma[i] + beta[i]`.
pub(crate) fn layernorm_rows(
    inp: &[f32],
    rows: usize,
    d: usize,
    gamma: &[f32],
    beta: &[f32],
    eps: f32,
    out: &mut [f32],
) {
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        unsafe { layernorm_rows_avx2(inp, rows, d, gamma, beta, eps, out) };
        return;
    }
    layernorm_rows_scalar(inp, rows, d, gamma, beta, eps, out);
}

pub(crate) fn layernorm_rows_scalar(
    inp: &[f32],
    rows: usize,
    d: usize,
    gamma: &[f32],
    beta: &[f32],
    eps: f32,
    out: &mut [f32],
) {
    let inv_d = 1.0f32 / d as f32;
    for r in 0..rows {
        let src = &inp[r * d..(r + 1) * d];
        let dst = &mut out[r * d..(r + 1) * d];
        let mut sum = 0.0f32;
        for &v in src {
            sum += v;
        }
        let mean = sum * inv_d;
        let mut vsum = 0.0f32;
        for &v in src {
            let diff = v - mean;
            vsum += diff * diff;
        }
        let inv_std = 1.0 / (vsum * inv_d + eps).sqrt();
        for i in 0..d {
            dst[i] = (src[i] - mean) * inv_std * gamma[i] + beta[i];
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn layernorm_rows_avx2(
    inp: &[f32],
    rows: usize,
    d: usize,
    gamma: &[f32],
    beta: &[f32],
    eps: f32,
    out: &mut [f32],
) {
    use crate::native::math::hsum256_ps;
    use std::arch::x86_64::*;
    let inv_d = 1.0f32 / d as f32;
    let gp = gamma.as_ptr();
    let bp = beta.as_ptr();
    for r in 0..rows {
        let src = unsafe { inp.as_ptr().add(r * d) };
        let dst = unsafe { out.as_mut_ptr().add(r * d) };
        let mut vsum = _mm256_setzero_ps();
        let mut i = 0usize;
        while i + 8 <= d {
            vsum = _mm256_add_ps(vsum, unsafe { _mm256_loadu_ps(src.add(i)) });
            i += 8;
        }
        let mut sum = unsafe { hsum256_ps(vsum) };
        while i < d {
            sum += unsafe { *src.add(i) };
            i += 1;
        }
        let mean = sum * inv_d;
        let vmean = _mm256_set1_ps(mean);
        let mut vvar = _mm256_setzero_ps();
        i = 0;
        while i + 8 <= d {
            let diff = _mm256_sub_ps(unsafe { _mm256_loadu_ps(src.add(i)) }, vmean);
            vvar = _mm256_fmadd_ps(diff, diff, vvar);
            i += 8;
        }
        let mut var_sum = unsafe { hsum256_ps(vvar) };
        while i < d {
            let diff = unsafe { *src.add(i) } - mean;
            var_sum += diff * diff;
            i += 1;
        }
        let inv_std = 1.0 / (var_sum * inv_d + eps).sqrt();
        let vinv = _mm256_set1_ps(inv_std);
        i = 0;
        while i + 8 <= d {
            let diff = _mm256_sub_ps(unsafe { _mm256_loadu_ps(src.add(i)) }, vmean);
            let norm = _mm256_mul_ps(diff, vinv);
            let val = _mm256_fmadd_ps(norm, unsafe { _mm256_loadu_ps(gp.add(i)) }, unsafe { _mm256_loadu_ps(bp.add(i)) });
            unsafe { _mm256_storeu_ps(dst.add(i), val) };
            i += 8;
        }
        while i < d {
            unsafe {
                *dst.add(i) = (*src.add(i) - mean) * inv_std * *gp.add(i) + *bp.add(i);
            }
            i += 1;
        }
    }
}

// ---------- SVTR Multi-Head Attention ----------

/// Gather `Q*scale`, `K`, `V` for head `h` into contiguous padded `[T, d_pad]` inside
/// `scratch_buf` (`3 * t_len * d_pad + 4 * t_len` floats) and compute attention into `out_b`.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn svtr_mha_head_from_qkv(
    qkv_b: *const f32,
    t_len: usize,
    c: usize,
    h: usize,
    head_dim: usize,
    d_pad: usize,
    scale: f32,
    scratch_buf: *mut f32,
    out_b: *mut f32,
    use_avx2: bool,
) {
    let qh = scratch_buf;
    let kh = unsafe { scratch_buf.add(t_len * d_pad) };
    let vh = unsafe { scratch_buf.add(2 * t_len * d_pad) };
    let scores = unsafe { std::slice::from_raw_parts_mut(scratch_buf.add(3 * t_len * d_pad), 4 * t_len) };

    for t in 0..t_len {
        let tok = unsafe { qkv_b.add(t * 3 * c) };
        let q_src = unsafe { tok.add(h * head_dim) };
        let k_src = unsafe { tok.add(c + h * head_dim) };
        let v_src = unsafe { tok.add(2 * c + h * head_dim) };
        let q_dst = unsafe { qh.add(t * d_pad) };
        let k_dst = unsafe { kh.add(t * d_pad) };
        let v_dst = unsafe { vh.add(t * d_pad) };
        for i in 0..head_dim {
            unsafe {
                *q_dst.add(i) = *q_src.add(i) * scale;
                *k_dst.add(i) = *k_src.add(i);
                *v_dst.add(i) = *v_src.add(i);
            }
        }
        for i in head_dim..d_pad {
            unsafe {
                *q_dst.add(i) = 0.0;
                *k_dst.add(i) = 0.0;
                *v_dst.add(i) = 0.0;
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    if use_avx2 {
        unsafe {
            svtr_mha_head_avx2(qh, kh, vh, t_len, head_dim, d_pad, scores, out_b, c, h);
        }
        return;
    }
    let _ = use_avx2;
    unsafe {
        svtr_mha_head_scalar(qh, kh, vh, t_len, head_dim, d_pad, scores, out_b, c, h);
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn svtr_mha_head_scalar(
    qh: *const f32,
    kh: *const f32,
    vh: *const f32,
    t_len: usize,
    head_dim: usize,
    d_pad: usize,
    scores: &mut [f32],
    out_b: *mut f32,
    c: usize,
    h: usize,
) {
    for t1 in 0..t_len {
        let qp = unsafe { qh.add(t1 * d_pad) };
        for (t2, sc) in scores.iter_mut().enumerate().take(t_len) {
            let kp = unsafe { kh.add(t2 * d_pad) };
            let mut dot = 0.0f32;
            for i in 0..head_dim {
                dot += unsafe { *qp.add(i) * *kp.add(i) };
            }
            *sc = dot;
        }
        softmax_inplace(&mut scores[..t_len]);
        let dst = unsafe { out_b.add(t1 * c + h * head_dim) };
        for i in 0..head_dim {
            unsafe { *dst.add(i) = 0.0 };
        }
        for (t2, &w) in scores.iter().enumerate().take(t_len) {
            let vp = unsafe { vh.add(t2 * d_pad) };
            for i in 0..head_dim {
                unsafe { *dst.add(i) += w * *vp.add(i) };
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn svtr_mha_head_avx2(
    qh: *const f32,
    kh: *const f32,
    vh: *const f32,
    t_len: usize,
    head_dim: usize,
    d_pad: usize,
    scores: &mut [f32],
    out_b: *mut f32,
    c: usize,
    h: usize,
) {
    use crate::native::math::hsum256_ps;
    use std::arch::x86_64::*;

    // Fast path for d_pad == 16 (PP-OCRv6_small_rec has head_dim = 15 -> d_pad = 16 = 2 YMMs!).
    // 4-way blocked Q*K^T (4 keys reduced simultaneously via vhaddps -> 4.8x fewer hsum ops)
    // + 4-row blocked P*V (4 queries sharing each V load -> 4x less V traffic, 8 FMA chains!).
    if d_pad == 16 {
        let compute_row_scores = |q_ptr: *const f32, dst_scores: &mut [f32]| {
            let q0 = unsafe { _mm256_loadu_ps(q_ptr) };
            let q1 = unsafe { _mm256_loadu_ps(q_ptr.add(8)) };
            let sp = dst_scores.as_mut_ptr();
            let mut t2 = 0usize;
            while t2 + 4 <= t_len {
                unsafe {
                    let k0 = kh.add(t2 * 16);
                    let k1 = kh.add((t2 + 1) * 16);
                    let k2 = kh.add((t2 + 2) * 16);
                    let k3 = kh.add((t2 + 3) * 16);
                    let p0 = _mm256_fmadd_ps(q1, _mm256_loadu_ps(k0.add(8)), _mm256_mul_ps(q0, _mm256_loadu_ps(k0)));
                    let p1 = _mm256_fmadd_ps(q1, _mm256_loadu_ps(k1.add(8)), _mm256_mul_ps(q0, _mm256_loadu_ps(k1)));
                    let p2 = _mm256_fmadd_ps(q1, _mm256_loadu_ps(k2.add(8)), _mm256_mul_ps(q0, _mm256_loadu_ps(k2)));
                    let p3 = _mm256_fmadd_ps(q1, _mm256_loadu_ps(k3.add(8)), _mm256_mul_ps(q0, _mm256_loadu_ps(k3)));
                    let h01 = _mm256_hadd_ps(p0, p1);
                    let h23 = _mm256_hadd_ps(p2, p3);
                    let s0123 = _mm256_hadd_ps(h01, h23);
                    let sum4 = _mm_add_ps(_mm256_castps256_ps128(s0123), _mm256_extractf128_ps(s0123, 1));
                    _mm_storeu_ps(sp.add(t2), sum4);
                }
                t2 += 4;
            }
            while t2 < t_len {
                let kp = unsafe { kh.add(t2 * 16) };
                let p0 = _mm256_mul_ps(q0, unsafe { _mm256_loadu_ps(kp) });
                let p1 = _mm256_fmadd_ps(q1, unsafe { _mm256_loadu_ps(kp.add(8)) }, p0);
                dst_scores[t2] = unsafe { hsum256_ps(p1) };
                t2 += 1;
            }
            softmax_inplace(&mut dst_scores[..t_len]);
        };

        let mut t1 = 0usize;
        if scores.len() >= 4 * t_len {
            while t1 + 4 <= t_len {
                for dr in 0..4 {
                    compute_row_scores(
                        unsafe { qh.add((t1 + dr) * 16) },
                        &mut scores[dr * t_len..(dr + 1) * t_len],
                    );
                }
                let mut a0l = _mm256_setzero_ps();
                let mut a0h = _mm256_setzero_ps();
                let mut a1l = _mm256_setzero_ps();
                let mut a1h = _mm256_setzero_ps();
                let mut a2l = _mm256_setzero_ps();
                let mut a2h = _mm256_setzero_ps();
                let mut a3l = _mm256_setzero_ps();
                let mut a3h = _mm256_setzero_ps();
                let s0 = scores.as_ptr();
                let s1 = unsafe { s0.add(t_len) };
                let s2 = unsafe { s0.add(2 * t_len) };
                let s3 = unsafe { s0.add(3 * t_len) };
                for t2 in 0..t_len {
                    unsafe {
                        let vp = vh.add(t2 * 16);
                        let vl = _mm256_loadu_ps(vp);
                        let vh_v = _mm256_loadu_ps(vp.add(8));
                        let w0 = _mm256_broadcast_ss(&*s0.add(t2));
                        let w1 = _mm256_broadcast_ss(&*s1.add(t2));
                        let w2 = _mm256_broadcast_ss(&*s2.add(t2));
                        let w3 = _mm256_broadcast_ss(&*s3.add(t2));
                        a0l = _mm256_fmadd_ps(w0, vl, a0l);
                        a0h = _mm256_fmadd_ps(w0, vh_v, a0h);
                        a1l = _mm256_fmadd_ps(w1, vl, a1l);
                        a1h = _mm256_fmadd_ps(w1, vh_v, a1h);
                        a2l = _mm256_fmadd_ps(w2, vl, a2l);
                        a2h = _mm256_fmadd_ps(w2, vh_v, a2h);
                        a3l = _mm256_fmadd_ps(w3, vl, a3l);
                        a3h = _mm256_fmadd_ps(w3, vh_v, a3h);
                    }
                }
                let accs = [(a0l, a0h), (a1l, a1h), (a2l, a2h), (a3l, a3h)];
                let mut tmp = [0.0f32; 16];
                for (dr, &(al, ah)) in accs.iter().enumerate() {
                    unsafe {
                        _mm256_storeu_ps(tmp.as_mut_ptr(), al);
                        _mm256_storeu_ps(tmp.as_mut_ptr().add(8), ah);
                        std::ptr::copy_nonoverlapping(tmp.as_ptr(), out_b.add((t1 + dr) * c + h * head_dim), head_dim);
                    }
                }
                t1 += 4;
            }
        }
        while t1 < t_len {
            compute_row_scores(unsafe { qh.add(t1 * 16) }, &mut scores[..t_len]);
            let mut acc0 = _mm256_setzero_ps();
            let mut acc1 = _mm256_setzero_ps();
            for (t2, &w) in scores.iter().enumerate().take(t_len) {
                let vw = _mm256_set1_ps(w);
                let vp = unsafe { vh.add(t2 * 16) };
                acc0 = _mm256_fmadd_ps(vw, unsafe { _mm256_loadu_ps(vp) }, acc0);
                acc1 = _mm256_fmadd_ps(vw, unsafe { _mm256_loadu_ps(vp.add(8)) }, acc1);
            }
            let mut tmp = [0.0f32; 16];
            unsafe {
                _mm256_storeu_ps(tmp.as_mut_ptr(), acc0);
                _mm256_storeu_ps(tmp.as_mut_ptr().add(8), acc1);
                std::ptr::copy_nonoverlapping(tmp.as_ptr(), out_b.add(t1 * c + h * head_dim), head_dim);
            }
            t1 += 1;
        }
        return;
    }

    // General head_dim AVX2 path
    for t1 in 0..t_len {
        let qp = unsafe { qh.add(t1 * d_pad) };
        for (t2, sc) in scores.iter_mut().enumerate().take(t_len) {
            let kp = unsafe { kh.add(t2 * d_pad) };
            let mut acc = _mm256_setzero_ps();
            let mut i = 0;
            while i + 8 <= d_pad {
                acc = _mm256_fmadd_ps(unsafe { _mm256_loadu_ps(qp.add(i)) }, unsafe { _mm256_loadu_ps(kp.add(i)) }, acc);
                i += 8;
            }
            *sc = unsafe { hsum256_ps(acc) };
        }
        softmax_inplace(&mut scores[..t_len]);
        let dst = unsafe { out_b.add(t1 * c + h * head_dim) };
        for i in 0..head_dim {
            unsafe { *dst.add(i) = 0.0 };
        }
        for (t2, &w) in scores.iter().enumerate().take(t_len) {
            let vw = _mm256_set1_ps(w);
            let vp = unsafe { vh.add(t2 * d_pad) };
            let mut i = 0;
            while i + 8 <= head_dim {
                let d = _mm256_fmadd_ps(vw, unsafe { _mm256_loadu_ps(vp.add(i)) }, unsafe { _mm256_loadu_ps(dst.add(i)) });
                unsafe { _mm256_storeu_ps(dst.add(i), d) };
                i += 8;
            }
            while i < head_dim {
                unsafe { *dst.add(i) += w * *vp.add(i) };
                i += 1;
            }
        }
    }
}
