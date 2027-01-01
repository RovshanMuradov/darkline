//! Native NHWC pure-Rust fused SIMD + inline ASM inference engine for PP-OCRv6 models.
//! Unrecognized ONNX graphs transparently fall back to `rten`.

pub(crate) mod blocks;
pub(crate) mod conv;
pub(crate) mod det;
pub(crate) mod gemm;
pub(crate) mod math;
pub(crate) mod onnx;
pub(crate) mod pool;
pub(crate) mod rec;

#[cfg(test)]
mod checkasm;

pub(crate) use det::{try_load_det, NativeDetModel};
pub(crate) use pool::{physical_cores, DetArena, EnginePool, RecArena};
pub(crate) use rec::{try_load_rec, NativeRecModel};
