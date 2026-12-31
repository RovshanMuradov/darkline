//! PP-OCR (PaddleOCR) text detection and recognition, run with the pure-Rust
//! [rten](https://github.com/robertknight/rten) runtime. Works on every target.
//!
//! Models are the official ONNX exports from Hugging Face
//! (`PaddlePaddle/<model>_onnx`, Apache-2.0). A model directory holds
//! `inference.onnx` and `inference.yml` (thresholds and the character list).

use std::borrow::Cow;
use std::mem::MaybeUninit;
use std::ops::Range;
use std::path::Path;
#[cfg(not(target_arch = "wasm32"))]
use std::sync::atomic::{AtomicUsize, Ordering};
#[cfg(not(target_arch = "wasm32"))]
use std::sync::{Arc, Mutex};

#[cfg(not(target_arch = "wasm32"))]
use std::time::Instant;
#[cfg(target_arch = "wasm32")]
use web_time::Instant;

use rten::{Model, ModelOptions, NodeId, RunOptions, ThreadPool};
use rten_gemm::{BiasVector, GemmExecutor, GemmInputA, GemmInputB, GemmUninitOptions, PackedBMatrix};
use rten_onnx::onnx;
use rten_tensor::prelude::*;
use rten_tensor::{NdTensor, NdTensorView};

use crate::engine::{Engine, RawLine, RawWord};
use crate::image::{PixelRect, opaque_rgb};
use crate::types::{is_cjk, Point, Quad};
use crate::{CancelToken, ImageRef, OcrError, OcrOptions, OwnedImage, Quality};

fn model_err(e: impl std::fmt::Display) -> OcrError {
    OcrError::Model(e.to_string())
}

fn run_pool(run: &Option<RunOptions>) -> &ThreadPool {
    match run.as_ref().and_then(|r| r.thread_pool.as_deref()) {
        Some(pool) => pool,
        None => rten::thread_pool(),
    }
}

// ---------- inference.yml (only the parts we need) ----------

fn yaml_scalar(s: &str) -> String {
    let t = s.trim_end();
    if t.len() >= 2 && t.starts_with('\'') && t.ends_with('\'') {
        t[1..t.len() - 1].replace("''", "'")
    } else if t.len() >= 2 && t.starts_with('"') && t.ends_with('"') {
        let mut out = String::new();
        let mut it = t[1..t.len() - 1].chars();
        while let Some(c) = it.next() {
            if c != '\\' {
                out.push(c);
                continue;
            }
            match it.next() {
                Some('n') => out.push('\n'),
                Some('t') => out.push('\t'),
                Some('u') => {
                    let h: String = it.by_ref().take(4).collect();
                    if let Some(ch) = u32::from_str_radix(&h, 16).ok().and_then(char::from_u32) {
                        out.push(ch);
                    }
                }
                Some('x') => {
                    let h: String = it.by_ref().take(2).collect();
                    if let Some(ch) = u32::from_str_radix(&h, 16).ok().and_then(char::from_u32) {
                        out.push(ch);
                    }
                }
                Some(o) => out.push(o),
                None => {}
            }
        }
        out
    } else {
        t.to_string()
    }
}

fn yaml_value(yml: &str, key: &str) -> Option<String> {
    let pat = format!("{key}:");
    yml.lines().find_map(|l| l.trim_start().strip_prefix(&pat).map(|v| yaml_scalar(v.trim())))
}

fn yaml_char_dict(yml: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut lines = yml.lines();
    for l in lines.by_ref() {
        if l.trim_start().starts_with("character_dict:") {
            break;
        }
    }
    for l in lines {
        let t = l.trim_start();
        match t.strip_prefix("- ") {
            Some(v) => out.push(yaml_scalar(v)),
            None if t == "-" => out.push(String::new()),
            None => break,
        }
    }
    out
}

// ---------- models ----------

/// A DB text detection model.
pub struct Detector {
    model: Model,
    pub name: String,
    pub thresh: f32,
    pub box_thresh: f32,
    pub unclip_ratio: f32,
}

/// Externalized prepacked CTC classification head (`hidden @ W + b` + lazy exact softmax).
///
/// Running the `[T, K] @ [K, C]` projection in L2-resident timestep tiles with a prepacked
/// `PackedBMatrix` avoids allocating the full `[T, C]` logit and probability tensors (up to
/// ~15 MB each for 18k-class CJK/multilingual dictionaries) and only evaluates `exp()` on
/// emitted CTC characters rather than every timestep.
struct CtcHead {
    input_id: NodeId,
    hidden_id: NodeId,
    /// True when `hidden_id` outputs `[B, K, T]` (stepping back over a `[0, 2, 1]` Transpose
    /// that rten's `TransposeFusion` fuses into the terminal MatMul).
    transposed: bool,
    packed_w: PackedBMatrix<f32>,
    bias: Option<Vec<f32>>,
}

struct CtcHeadSpec {
    hidden_name: String,
    transposed: bool,
    weight: NdTensor<f32, 2>,
    bias: Option<Vec<f32>>,
}

fn attribute<'a>(node: &'a onnx::NodeProto, name: &str) -> Option<&'a onnx::AttributeProto> {
    node.attribute.iter().find(|a| a.name.as_deref() == Some(name))
}

fn onnx_tensor_f32(t: &onnx::TensorProto) -> Option<Vec<f32>> {
    if t.data_location == Some(onnx::DataLocation::EXTERNAL) {
        return None;
    }
    if t.data_type != Some(onnx::DataType::FLOAT) {
        return None;
    }
    let count = t.dims.iter().try_fold(1usize, |acc, &d| usize::try_from(d).ok().and_then(|v| acc.checked_mul(v)))?;
    if !t.float_data.is_empty() {
        return (t.float_data.len() == count).then(|| t.float_data.clone());
    }
    let raw = t.raw_data.as_ref()?.borrow();
    if raw.len() != count.checked_mul(4)? {
        return None;
    }
    Some(raw.as_chunks::<4>().0.iter().map(|&b| f32::from_le_bytes(b)).collect())
}

fn is_class_bias(dims: &[i64], expected: usize) -> bool {
    // Broadcasting aligns on the right. [C, 1] biases timesteps, and [1, 1, C]
    // can promote a rank-two projection to rank three. Leave both to the model.
    matches!(dims, [c] | [1, c] if *c == expected as i64)
}

/// Inspect the ONNX recognition graph tail for `(Transpose?) -> MatMul -> (Add?) -> Softmax`
/// and extract the hidden node name, weight `[K, C]` and optional bias `[C]`.
/// Returns `None` if the model uses a non-standard head, triggering automatic fallback.
fn extract_ctc_head_spec(onnx_bytes: &[u8], expected_classes: usize) -> Option<CtcHeadSpec> {
    let proto = onnx::ModelProto::parse_buf(onnx_bytes).ok()?;
    let graph = proto.graph.as_ref()?;
    if graph.output.len() != 1 {
        return None;
    }
    let out_name = graph.output[0].name.as_deref()?;
    let opset = proto
        .opset_import
        .iter()
        .find(|o| matches!(o.domain.as_deref(), None | Some("") | Some("ai.onnx")))
        .and_then(|o| o.version)
        .unwrap_or(0);

    // ONNX nodes are topologically ordered. Only a few lookups at the tail are needed.
    fn producer<'a>(graph: &'a onnx::GraphProto, name: &str) -> Option<&'a onnx::NodeProto> {
        graph.node.iter().rev().find(|node| node.output.iter().any(|out| out == name))
    }

    fn skip_identity<'a>(graph: &'a onnx::GraphProto, mut name: &'a str) -> &'a str {
        for _ in 0..8 {
            match producer(graph, name) {
                Some(n) if n.op_type.as_deref() == Some("Identity") && n.input.len() == 1 => {
                    name = n.input[0].as_str();
                }
                _ => break,
            }
        }
        name
    }

    let initializer = |name: &str| graph.initializer.iter().rev().find(|t| t.name.as_deref() == Some(name));
    let sm_node = producer(graph, skip_identity(graph, out_name))?;
    if sm_node.op_type.as_deref() != Some("Softmax") || sm_node.input.len() != 1 {
        return None;
    }
    let axis = attribute(sm_node, "axis").and_then(|a| a.i).unwrap_or(if opset >= 13 { -1 } else { 1 });
    if axis != 2 && axis != -1 {
        return None;
    }

    let tail = producer(graph, skip_identity(graph, &sm_node.input[0]))?;
    let (proj_node, bias) = if tail.op_type.as_deref() == Some("Add") {
        let [a, b] = tail.input.as_slice() else { return None };
        let (input, bias) = [(a, b), (b, a)].into_iter().find_map(|(input, name)| {
            let t = initializer(name)?;
            is_class_bias(&t.dims, expected_classes).then_some((input, t))
        })?;
        (producer(graph, skip_identity(graph, input))?, Some(onnx_tensor_f32(bias)?))
    } else {
        (tail, None)
    };

    // Gemm takes rank-two inputs. The tiled path needs [batch, time, channels].
    if proj_node.op_type.as_deref()? != "MatMul" || proj_node.input.len() != 2 {
        return None;
    }
    let wt = initializer(&proj_node.input[1])?;
    if wt.dims.len() != 2 || wt.dims[1] != expected_classes as i64 || wt.dims[0] <= 0 {
        return None;
    }
    let weight = NdTensor::from_data([wt.dims[0] as usize, expected_classes], onnx_tensor_f32(wt)?);
    let lhs_name = skip_identity(graph, &proj_node.input[0]);

    // rten's `TransposeFusion` fuses a preceding `Transpose([0, 2, 1])` into `FusedMatMul`
    // and removes the `Transpose` operator. Stepping back to its input gives a guaranteed live
    // `[B, K, T]` node and skips the transpose copy inside rten.
    let (hidden_name, transposed) = if let Some(t_node) = producer(graph, lhs_name)
        && t_node.op_type.as_deref() == Some("Transpose")
        && t_node.input.len() == 1
        && attribute(t_node, "perm").is_some_and(|a| a.ints == [0, 2, 1])
    {
        (skip_identity(graph, &t_node.input[0]).to_string(), true)
    } else {
        (lhs_name.to_string(), false)
    };

    Some(CtcHeadSpec { hidden_name, transposed, weight, bias })
}

/// A CTC text recognition model with its character list.
pub struct Recognizer {
    model: Model,
    ctc_head: Option<CtcHead>,
    pub name: String,
    /// Index 0 is the CTC blank; then the dictionary; then a space.
    chars: Vec<String>,
    /// Languages this model is for (BCP-47 primary tags); empty = the default model.
    pub languages: Vec<String>,
    /// Model reads right-to-left scripts in visual order (Arabic).
    rtl: bool,
}

/// PP-LCNet page orientation classifier (0/90/180/270).
pub struct Orientation {
    model: Model,
}

impl Detector {
    fn from_model(model: Model, yml: &str) -> Self {
        let f = |k: &str, d: f32| yaml_value(yml, k).and_then(|v| v.parse().ok()).unwrap_or(d);
        Detector {
            model,
            name: yaml_value(yml, "model_name").unwrap_or_else(|| "det".into()),
            thresh: f("thresh", 0.3),
            box_thresh: f("box_thresh", 0.6),
            unclip_ratio: f("unclip_ratio", 1.5),
        }
    }

    pub fn from_bytes(onnx: Vec<u8>, yml: &str) -> Result<Self, OcrError> {
        Ok(Self::from_model(Model::load(onnx).map_err(model_err)?, yml))
    }

    pub fn load(dir: &Path) -> Result<Self, OcrError> {
        let yml = std::fs::read_to_string(dir.join("inference.yml")).map_err(|e| OcrError::Model(format!("{}: {e}", dir.display())))?;
        let model = Model::load_file(dir.join("inference.onnx")).map_err(model_err)?;
        Ok(Self::from_model(model, &yml))
    }
}

impl Recognizer {
    pub fn from_bytes(onnx: Vec<u8>, yml: &str, languages: &[&str]) -> Result<Self, OcrError> {
        let dict = yaml_char_dict(yml);
        if dict.is_empty() {
            return Err(OcrError::Model("inference.yml has no character_dict".into()));
        }
        let name = yaml_value(yml, "model_name").unwrap_or_else(|| "rec".into());
        let mut chars = Vec::with_capacity(dict.len() + 2);
        chars.push(String::new());
        chars.extend(dict);
        chars.push(" ".into());
        let rtl = name.starts_with("arabic");

        let head_spec = extract_ctc_head_spec(&onnx, chars.len());
        let mut opts = ModelOptions::with_all_ops();
        opts.prepack_weights(true);
        let model = opts.load(onnx).map_err(model_err)?;

        let ctc_head = head_spec.and_then(|spec| {
            let input_id = *model.input_ids().first()?;
            let hidden_id = model.find_node(&spec.hidden_name)?;
            let packed_w = GemmExecutor::<f32>::new().prepack_b(spec.weight.view());
            Some(CtcHead {
                input_id,
                hidden_id,
                transposed: spec.transposed,
                packed_w,
                bias: spec.bias,
            })
        });

        Ok(Recognizer { model, ctc_head, name, chars, languages: languages.iter().map(|s| s.to_string()).collect(), rtl })
    }

    pub fn load(dir: &Path, languages: &[&str]) -> Result<Self, OcrError> {
        let (onnx, yml) = read_dir(dir)?;
        Self::from_bytes(onnx, &yml, languages)
    }
}

impl Orientation {
    pub fn from_bytes(onnx: Vec<u8>) -> Result<Self, OcrError> {
        Ok(Orientation { model: Model::load(onnx).map_err(model_err)? })
    }
    pub fn load(dir: &Path) -> Result<Self, OcrError> {
        Ok(Orientation { model: Model::load_file(dir.join("inference.onnx")).map_err(model_err)? })
    }
}

fn read_dir(dir: &Path) -> Result<(Vec<u8>, String), OcrError> {
    let onnx = std::fs::read(dir.join("inference.onnx")).map_err(|e| OcrError::Model(format!("{}: {e}", dir.display())))?;
    let yml = std::fs::read_to_string(dir.join("inference.yml")).map_err(|e| OcrError::Model(format!("{}: {e}", dir.display())))?;
    Ok((onnx, yml))
}

/// Tuning knobs.
#[derive(Clone, Debug)]
pub struct PaddleConfig {
    /// Longest side of the detection input for `Quality::Fast`.
    pub det_max_side_fast: u32,
    /// Longest side of the detection input for `Quality::Accurate`.
    pub det_max_side_accurate: u32,
    /// Maximum lines in flight. Each line now runs in its own batch to avoid padding.
    pub rec_batch: usize,
    /// Inference threads. `None` uses rten's default: every physical core (only on macOS just
    /// the performance ones). Set it lower to leave room for the UI while OCR runs in the background.
    pub threads: Option<usize>,
}

impl Default for PaddleConfig {
    fn default() -> Self {
        const THREAD_LIMIT: usize = 16;
        // Android: two. rten's default there is every core, a phone's little ones too, and its scans
        // read each page in the background as the next is taken: a page took 45-50% more CPU on 9
        // threads (the Pixel 8a's cores) than on 2, for an answer no one waits for (the owner's
        // Pixel 8a grew hot scanning; reading the words is most of a page's work).
        // Many-core hosts: cap the per-engine pool at 16 so background page OCR does not spawn
        // dozens of persistent inference threads and per-thread allocator arenas, and so dropping
        // an idle engine releases its pool.
        let threads = if cfg!(target_os = "android") {
            Some(2)
        } else if cfg!(target_arch = "wasm32") {
            None
        } else {
            std::thread::available_parallelism().ok().filter(|n| n.get() > THREAD_LIMIT).map(|_| THREAD_LIMIT)
        };
        // A line no longer shares a padded tensor with its neighbours. By default
        // let the inference thread budget determine the number of active lines.
        PaddleConfig { det_max_side_fast: 1280, det_max_side_accurate: 2048, rec_batch: THREAD_LIMIT, threads }
    }
}

#[cfg(not(target_arch = "wasm32"))]
#[derive(Default)]
struct PoolCache {
    /// Cached full-width pool when `config.threads` is set.
    full: Option<(usize, Arc<ThreadPool>)>,
    /// Cached 1-thread pools for line-parallel recognition (`B = 1`).
    rec_workers: Vec<Arc<ThreadPool>>,
    /// Cached band-parallel pool sets `(num_bands, threads_per_band)` (at most a few small
    /// configurations such as Accurate `k=4` and Fast `k=2`, preventing thread respawn churn).
    det_bands: Vec<(usize, usize, Vec<Arc<ThreadPool>>)>,
}

/// The PP-OCR engine: one detector, a default recogniser, optional
/// script-specific recognisers and an optional page orientation classifier.
pub struct PaddleEngine {
    det: Detector,
    rec: Recognizer,
    fast: Option<(Detector, Recognizer)>,
    extra: Vec<Recognizer>,
    ori: Option<Orientation>,
    pub config: PaddleConfig,
    #[cfg(not(target_arch = "wasm32"))]
    pools: Mutex<PoolCache>,
}

/// Default model directory names, best first.
pub const DEFAULT_DET: &[&str] = &["PP-OCRv6_small_det", "PP-OCRv5_mobile_det"];
pub const DEFAULT_REC: &[&str] = &["PP-OCRv6_small_rec", "PP-OCRv5_mobile_rec"];
/// Models used for `Quality::Fast` when present (Latin and Chinese only).
pub const FAST_DET: &str = "PP-OCRv6_tiny_det";
pub const FAST_REC: &str = "PP-OCRv6_tiny_rec";
pub const ARABIC_REC: &str = "arabic_PP-OCRv5_mobile_rec";
pub const ORIENTATION: &str = "PP-LCNet_x1_0_doc_ori";

/// Script-specific recognisers picked up by [`PaddleEngine::from_models_dir`]
/// when present, with the languages they read.
pub const EXTRA_RECS: &[(&str, &[&str])] = &[
    (ARABIC_REC, &["ar", "fa", "ur", "ug", "ps", "ku", "sd"]),
    ("korean_PP-OCRv5_mobile_rec", &["ko"]),
    ("eslav_PP-OCRv5_mobile_rec", &["ru", "uk", "be"]),
    ("cyrillic_PP-OCRv5_mobile_rec", &["sr", "bg", "mk", "kk", "ky", "mn", "tg", "tt", "ba", "cv"]),
    ("el_PP-OCRv5_mobile_rec", &["el"]),
    ("th_PP-OCRv5_mobile_rec", &["th"]),
    ("devanagari_PP-OCRv5_mobile_rec", &["hi", "mr", "ne", "sa"]),
    ("ta_PP-OCRv5_mobile_rec", &["ta"]),
    ("te_PP-OCRv5_mobile_rec", &["te"]),
];

/// Languages the default recogniser cannot read; they need an extra one.
const NEEDS_EXTRA: &[&str] = &[
    "ar", "fa", "ur", "ug", "ps", "ku", "sd", "ko", "ru", "uk", "be", "sr", "bg", "mk", "kk", "ky", "mn", "tg", "tt", "ba", "cv",
    "el", "th", "hi", "mr", "ne", "sa", "ta", "te", "he", "yi", "bn", "km", "lo", "my", "ka", "hy", "am", "si",
];

/// The fast (tiny) recogniser reads Latin script and Chinese only.
fn fast_rec_ok(langs: &[String]) -> bool {
    langs.iter().all(|l| {
        let p = l.split(['-', '_']).next().unwrap_or("").to_ascii_lowercase();
        !NEEDS_EXTRA.contains(&p.as_str()) && p != "ja"
    })
}

impl PaddleEngine {
    pub fn new(det: Detector, rec: Recognizer) -> Self {
        PaddleEngine {
            det,
            rec,
            fast: None,
            extra: Vec::new(),
            ori: None,
            config: PaddleConfig::default(),
            #[cfg(not(target_arch = "wasm32"))]
            pools: Mutex::new(PoolCache::default()),
        }
    }

    /// Load `<root>/<det>` and `<root>/<rec>`.
    pub fn load(root: &Path, det: &str, rec: &str) -> Result<Self, OcrError> {
        Ok(Self::new(Detector::load(&root.join(det))?, Recognizer::load(&root.join(rec), &[])?))
    }

    /// An engine from the models' bytes and YAML (the browser fetches them; no filesystem).
    pub fn from_model_bytes(det_onnx: Vec<u8>, det_yml: &str, rec_onnx: Vec<u8>, rec_yml: &str) -> Result<Self, OcrError> {
        Ok(Self::new(Detector::from_bytes(det_onnx, det_yml)?, Recognizer::from_bytes(rec_onnx, rec_yml, &[])?))
    }

    /// The default model set from a models directory: the first available of
    /// [`DEFAULT_DET`]/[`DEFAULT_REC`], plus Arabic and orientation if present.
    pub fn from_models_dir(root: &Path) -> Result<Self, OcrError> {
        let find = |names: &[&str]| names.iter().map(|n| root.join(n)).find(|p| p.join("inference.onnx").exists());
        let det = find(DEFAULT_DET).ok_or_else(|| OcrError::NoEngine(format!("no detection model in {}", root.display())))?;
        let rec = find(DEFAULT_REC).ok_or_else(|| OcrError::NoEngine(format!("no recognition model in {}", root.display())))?;
        let mut e = Self::new(Detector::load(&det)?, Recognizer::load(&rec, &[])?);
        for (name, langs) in EXTRA_RECS {
            if root.join(name).join("inference.onnx").exists() {
                e = e.with_recognizer(Recognizer::load(&root.join(name), langs)?);
            }
        }
        if root.join(FAST_DET).join("inference.onnx").exists() && root.join(FAST_REC).join("inference.onnx").exists() {
            e = e.with_fast(Detector::load(&root.join(FAST_DET))?, Recognizer::load(&root.join(FAST_REC), &[])?);
        }
        if root.join(ORIENTATION).join("inference.onnx").exists() {
            e = e.with_orientation(Orientation::load(&root.join(ORIENTATION))?);
        }
        Ok(e)
    }

    /// Use these models for `Quality::Fast`.
    pub fn with_fast(mut self, det: Detector, rec: Recognizer) -> Self {
        self.fast = Some((det, rec));
        self
    }

    /// Add a recogniser for specific languages (e.g. Arabic).
    pub fn with_recognizer(mut self, rec: Recognizer) -> Self {
        self.extra.push(rec);
        self
    }

    pub fn with_orientation(mut self, ori: Orientation) -> Self {
        self.ori = Some(ori);
        self
    }

    /// Add a recogniser for specific languages, in place (`with_recognizer` for a builder).
    pub fn push_recognizer(&mut self, rec: Recognizer) {
        self.extra.push(rec);
    }

    /// Use these models for `Quality::Fast`, in place.
    pub fn set_fast(&mut self, det: Detector, rec: Recognizer) {
        self.fast = Some((det, rec));
    }

    /// Add the page orientation classifier, in place.
    pub fn set_orientation(&mut self, ori: Orientation) {
        self.ori = Some(ori);
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn effective_threads(&self) -> usize {
        match self.config.threads {
            Some(n) => n.max(1),
            None => rten::thread_pool().run(rayon::current_num_threads).max(1),
        }
    }

    fn run_options(&self) -> Option<RunOptions> {
        #[cfg(target_arch = "wasm32")]
        {
            None
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            let n = self.config.threads?.max(1);
            let mut cache = self.pools.lock().unwrap();
            let pool = match &cache.full {
                Some((cached_n, p)) if *cached_n == n => p.clone(),
                _ => {
                    let p = Arc::new(ThreadPool::with_num_threads(n));
                    cache.full = Some((n, p.clone()));
                    p
                }
            };
            Some(RunOptions::default().with_thread_pool(Some(pool)))
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn rec_worker_pools(&self, count: usize) -> Vec<Arc<ThreadPool>> {
        let mut cache = self.pools.lock().unwrap();
        while cache.rec_workers.len() < count {
            cache.rec_workers.push(Arc::new(ThreadPool::with_num_threads(1)));
        }
        cache.rec_workers[..count].to_vec()
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn det_band_pools(&self, num_bands: usize, threads_per_band: usize) -> Vec<Arc<ThreadPool>> {
        let mut cache = self.pools.lock().unwrap();
        if let Some((_, _, pools)) = cache.det_bands.iter().find(|(k, t, _)| *k == num_bands && *t == threads_per_band) {
            return pools.clone();
        }
        if cache.det_bands.len() >= 3 {
            cache.det_bands.remove(0);
        }
        let pools: Vec<Arc<ThreadPool>> = (0..num_bands).map(|_| Arc::new(ThreadPool::with_num_threads(threads_per_band))).collect();
        cache.det_bands.push((num_bands, threads_per_band, pools.clone()));
        pools
    }

    fn pick_rec<'a>(&'a self, default: &'a Recognizer, langs: &[String]) -> &'a Recognizer {
        for l in langs {
            let primary = l.split(['-', '_']).next().unwrap_or("").to_ascii_lowercase();
            if let Some(r) = self.extra.iter().find(|r| r.languages.contains(&primary)) {
                return r;
            }
            if !primary.is_empty() {
                // First language decides; the default model covers the rest.
                break;
            }
        }
        default
    }

    /// The models this request uses: detector, recogniser (default or script-specific) and
    /// detection's longest side.
    fn resolve_models<'a>(&'a self, options: &OcrOptions) -> (&'a Detector, &'a Recognizer, u32) {
        let (det, rec, max_side) = match (&options.quality, &self.fast) {
            (Quality::Fast, Some((d, r))) if fast_rec_ok(&options.languages) => (d, r, self.config.det_max_side_fast),
            (Quality::Fast, Some((d, _))) => (d, &self.rec, self.config.det_max_side_fast),
            (Quality::Fast, None) => (&self.det, &self.rec, self.config.det_max_side_fast),
            (Quality::Accurate, _) => (&self.det, &self.rec, self.config.det_max_side_accurate),
        };
        (det, self.pick_rec(rec, &options.languages), options.detect_max_side.unwrap_or(max_side))
    }

    /// How the page content is rotated: (clockwise quarter turns, probability).
    /// Rotate the image by the opposite amount to make it upright.
    pub fn page_rotation(&self, image: ImageRef<'_>) -> Result<(u32, f32), OcrError> {
        let Some(ori) = &self.ori else { return Ok((0, 1.0)) };
        // resize_short 256, centre crop 224 (as PaddleX does).
        let (w, h) = (image.width() as f32, image.height() as f32);
        let s = 256.0 / w.min(h);
        let (rw, rh) = ((w * s).round().max(224.0) as u32, (h * s).round().max(224.0) as u32);
        let run = self.run_options();
        let rgb = run_pool(&run).run(|| image.resize_rgb(rw, rh));
        let (ox, oy) = ((rw - 224) / 2, (rh - 224) / 2);
        const MEAN: [f32; 3] = [0.485, 0.456, 0.406];
        const STD: [f32; 3] = [0.229, 0.224, 0.225];
        let mut data = vec![0f32; 3 * 224 * 224];
        for y in 0..224usize {
            for x in 0..224usize {
                let p = rgb[(y + oy as usize) * rw as usize + x + ox as usize];
                let bgr = [p[2], p[1], p[0]];
                for c in 0..3 {
                    data[c * 224 * 224 + y * 224 + x] = (bgr[c] as f32 / 255.0 - MEAN[c]) / STD[c];
                }
            }
        }
        let input = NdTensor::from_data([1, 3, 224, 224], data);
        let out = ori.model.run_one(input.into(), run).map_err(model_err)?;
        let out: NdTensor<f32, 2> = out.try_into().map_err(|_| OcrError::Model("orientation output".into()))?;
        let probs: Vec<f32> = out.iter().copied().collect();
        let (best, p) = probs.iter().enumerate().fold((0, f32::MIN), |a, (i, &p)| if p > a.1 { (i, p) } else { a });
        // Label k means the content is rotated k*90 degrees clockwise.
        Ok(((best as u32) % 4, p))
    }
}

impl Engine for PaddleEngine {
    fn id(&self) -> &str {
        "paddle"
    }

    fn name(&self) -> String {
        format!("paddle:{}+{}", self.det.name, self.rec.name)
    }

    fn name_for(&self, options: &OcrOptions) -> String {
        let (det, rec, _) = self.resolve_models(options);
        format!("paddle:{}+{}", det.name, rec.name)
    }

    fn supports(&self, languages: &[String]) -> bool {
        // The default model reads Latin-script languages, Chinese and
        // Japanese; extra recognisers add other scripts.
        languages.iter().all(|l| {
            let p = l.split(['-', '_']).next().unwrap_or("").to_ascii_lowercase();
            !NEEDS_EXTRA.contains(&p.as_str()) || self.extra.iter().any(|r| r.languages.contains(&p))
        })
    }

    fn recognize(&self, image: ImageRef<'_>, options: &OcrOptions, cancel: &CancelToken) -> Result<Vec<RawLine>, OcrError> {
        let t0 = Instant::now();
        let detected = self.detect_page(image, options, cancel)?;
        let t1 = Instant::now();
        let lines = self.recognize_detected(image, &detected, options, cancel)?;
        if std::env::var_os("READER_OCR_TRACE").is_some() {
            eprintln!("paddle: det {:?} ({} boxes), rec {:?}", t1 - t0, detected.box_count(), t1.elapsed());
        }
        Ok(lines)
    }
}

/// One page's detection, ready for recognition: the line boxes and scores, plus the quarter
/// turns applied to the image and the models that detected them.
pub struct DetectedPage {
    rotated: Option<OwnedImage>,
    boxes: Vec<(Strip, f32)>,
    turns: u32,
    orig_size: (u32, u32),
    engine_name: String,
}

impl DetectedPage {
    pub fn box_count(&self) -> usize {
        self.boxes.len()
    }

    pub fn is_empty(&self) -> bool {
        self.boxes.is_empty()
    }

    pub fn engine_name(&self) -> &str {
        &self.engine_name
    }
}

impl PaddleEngine {
    /// Detect the text lines of `image` (and, when asked, settle its uprightness).
    pub fn detect_page(&self, image: ImageRef<'_>, options: &OcrOptions, cancel: &CancelToken) -> Result<DetectedPage, OcrError> {
        let (det, rec, max_side) = self.resolve_models(options);

        // The classifier finds sideways pages well but confuses upright and
        // upside-down for scripts it was not trained on (Arabic). Use it for
        // 90/270 and to decide whether to check; settle 0 vs 180 by reading
        // a sample of lines both ways.
        let mut turns = 0;
        let mut verify = false;
        if options.detect_orientation && self.ori.is_some() {
            let (k, p) = self.page_rotation(image)?;
            if std::env::var_os("READER_OCR_TRACE").is_some() {
                eprintln!("paddle: orientation {} deg (p={p:.2})", k * 90);
            }
            if k != 0 && p > 0.6 {
                verify = true;
                if k % 2 == 1 {
                    turns = (4 - k) % 4;
                }
            }
        }
        let rotated: Option<OwnedImage> = (turns != 0).then(|| image.to_owned().rotate(turns));
        let img = rotated.as_ref().map(|o| o.as_ref()).unwrap_or(image);

        cancel.check()?;
        let mut boxes = self.detect_page_boxes(det, img, max_side, cancel)?;
        if verify && !boxes.is_empty() {
            let mut idx: Vec<usize> = (0..boxes.len()).collect();
            idx.sort_by(|&a, &b| boxes[b].0.length().partial_cmp(&boxes[a].0.length()).unwrap());
            idx.truncate(8);
            let sample: Vec<(Strip, f32)> = idx.iter().map(|&i| boxes[i].clone()).collect();
            let flipped: Vec<(Strip, f32)> = sample.iter().map(|(s, sc)| (s.flipped(), *sc)).collect();
            let conf = |ls: Vec<RawLine>| ls.iter().map(|l| l.confidence).sum::<f32>() / sample.len() as f32;
            let a = conf(self.read_lines_engine(rec, img, &sample, cancel)?);
            let b = conf(self.read_lines_engine(rec, img, &flipped, cancel)?);
            if std::env::var_os("READER_OCR_TRACE").is_some() {
                eprintln!("paddle: upright confidence {a:.2}, flipped {b:.2}");
            }
            if b > a + 0.05 {
                boxes = boxes.into_iter().map(|(s, sc)| (s.flipped(), sc)).collect();
            }
        }
        Ok(DetectedPage {
            rotated,
            boxes,
            turns,
            orig_size: (image.width(), image.height()),
            engine_name: self.name_for(options),
        })
    }

    /// Recognise the lines [`PaddleEngine::detect_page`] found.
    pub fn recognize_detected(&self, image: ImageRef<'_>, detected: &DetectedPage, options: &OcrOptions, cancel: &CancelToken) -> Result<Vec<RawLine>, OcrError> {
        let (_, rec, _) = self.resolve_models(options);
        let img = detected.rotated.as_ref().map(|o| o.as_ref()).unwrap_or(image);
        cancel.check()?;
        let mut lines = self.read_lines_engine(rec, img, &detected.boxes, cancel)?;
        if detected.turns != 0 {
            let (w, h) = (detected.orig_size.0 as f32, detected.orig_size.1 as f32);
            let back = |p: Point| match detected.turns {
                1 => Point::new(p.y, h - p.x),
                2 => Point::new(w - p.x, h - p.y),
                _ => Point::new(w - p.y, p.x),
            };
            for l in &mut lines {
                l.quad = l.quad.map(back);
                for wd in &mut l.words {
                    wd.quad = wd.quad.map(back);
                }
            }
        }
        Ok(lines)
    }

    fn detect_page_boxes(&self, det: &Detector, img: ImageRef<'_>, max_side: u32, cancel: &CancelToken) -> Result<Vec<(Strip, f32)>, OcrError> {
        let run = self.run_options();
        let scale = det_scale(img.width(), img.height(), max_side);
        let pool = run_pool(&run);
        let ink = pool.run(|| PageInkMap::analyze(img));
        let roi = detection_area(ink.as_ref(), img, scale);
        #[cfg(not(target_arch = "wasm32"))]
        {
            let n_threads = self.effective_threads();
            let (roi_nw, roi_nh) = det_dims(roi.width, roi.height, scale);

            // Band-parallel det breaks rten's single-threaded B=1 bottleneck on large Accurate-mode
            // pages by splitting along verified zero-ink full-width horizontal (or full-height
            // vertical) gutters so no text line is ever cut.
            if n_threads >= 4
                && roi_nw * roi_nh >= 700_000
                && let Some(ink_map) = &ink
                && let Some(bands) = pool.run(|| ink_map.plan_det_bands(img, roi, scale))
            {
                let k = bands.len();
                let threads_per_band = n_threads / k;
                if std::env::var_os("READER_OCR_TRACE").is_some() {
                    eprintln!("paddle: det band-parallel k={k} ({threads_per_band} threads/band), roi={}x{} ({roi_nw}x{roi_nh})", roi.width, roi.height);
                }
                let pools = self.det_band_pools(k, threads_per_band);
                let results: Vec<Result<Vec<(Strip, f32)>, OcrError>> = std::thread::scope(|scope| {
                    let handles: Vec<_> = bands
                        .into_iter()
                        .zip(pools)
                        .map(|(band, pool)| {
                            scope.spawn(move || {
                                let run_opt = Some(RunOptions::default().with_thread_pool(Some(pool)));
                                detect_area(det, img, band, scale, run_opt, cancel)
                            })
                        })
                        .collect();
                    handles.into_iter().map(|h| h.join().expect("det band thread panicked")).collect()
                });
                let mut all = Vec::new();
                for res in results {
                    all.extend(res?);
                }
                // Bands are disjoint. Even within one band, adjacent slanted lines
                // can have almost identical axis-aligned bounds.
                return Ok(all);
            }
        }
        detect_area(det, img, roi, scale, run, cancel)
    }

    fn read_lines_engine(&self, rec: &Recognizer, img: ImageRef<'_>, boxes: &[(Strip, f32)], cancel: &CancelToken) -> Result<Vec<RawLine>, OcrError> {
        if boxes.is_empty() {
            return Ok(Vec::new());
        }
        #[cfg(target_arch = "wasm32")]
        {
            read_lines_seq(rec, img, boxes, None, cancel)
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            let n_workers = self.effective_threads().min(self.config.rec_batch).min(boxes.len()).max(1);
            let pools = self.rec_worker_pools(n_workers);
            if n_workers == 1 {
                let run_opt = Some(RunOptions::default().with_thread_pool(Some(pools[0].clone())));
                return read_lines_seq(rec, img, boxes, run_opt, cancel);
            }
            read_lines_parallel(rec, img, boxes, &pools, cancel)
        }
    }
}

// ---------- detection ----------

/// A detected text line as a ribbon of cross-sections ("ribs", top point to
/// bottom point) in writing order. Straight lines have two ribs; curled
/// lines in photos of book pages have more, and are straightened for
/// recognition so word boxes follow the curve.
#[derive(Clone, Debug)]
pub struct Strip {
    ribs: Vec<(Point, Point)>,
    cum: Vec<f32>,
    len: f32,
}

impl Strip {
    pub fn new(ribs: Vec<(Point, Point)>) -> Strip {
        let mids: Vec<Point> = ribs.iter().map(|(a, b)| a.lerp(*b, 0.5)).collect();
        let mut cum = vec![0f32];
        for w in mids.windows(2) {
            cum.push(cum.last().unwrap() + w[0].dist(w[1]));
        }
        let len = *cum.last().unwrap();
        if len > 0.0 {
            for c in &mut cum {
                *c /= len;
            }
        } else {
            let n = (cum.len() - 1).max(1) as f32;
            cum = (0..cum.len()).map(|i| i as f32 / n).collect();
        }
        Strip { ribs, cum, len }
    }

    pub fn from_quad(q: Quad) -> Strip {
        Strip::new(vec![(q.0[0], q.0[3]), (q.0[1], q.0[2])])
    }

    pub fn length(&self) -> f32 {
        self.len
    }

    pub fn thickness(&self) -> f32 {
        self.ribs.iter().map(|(a, b)| a.dist(*b)).sum::<f32>() / self.ribs.len() as f32
    }

    /// Point at fraction `s` along the line and `t` from top to bottom.
    pub fn at(&self, s: f32, t: f32) -> Point {
        let n = self.ribs.len();
        let mut i = 0;
        while i + 2 < n && s > self.cum[i + 1] {
            i += 1;
        }
        let span = (self.cum[i + 1] - self.cum[i]).max(1e-6);
        let f = (s - self.cum[i]) / span;
        let top = self.ribs[i].0.lerp(self.ribs[i + 1].0, f);
        let bot = self.ribs[i].1.lerp(self.ribs[i + 1].1, f);
        top.lerp(bot, t)
    }

    pub fn sub(&self, s0: f32, s1: f32) -> Quad {
        Quad([self.at(s0, 0.0), self.at(s1, 0.0), self.at(s1, 1.0), self.at(s0, 1.0)])
    }

    /// The chord quad from the first rib to the last.
    pub fn quad(&self) -> Quad {
        self.sub(0.0, 1.0)
    }

    /// The same line read upside down (the page turned 180 degrees).
    pub fn flipped(&self) -> Strip {
        Strip::new(self.ribs.iter().rev().map(|(a, b)| (*b, *a)).collect())
    }

    pub fn map(&self, f: impl Fn(Point) -> Point) -> Strip {
        Strip::new(self.ribs.iter().map(|(a, b)| (f(*a), f(*b))).collect())
    }
}

/// Ribbon for a curved region: the band's centre and thickness in slices
/// along the line, expanded by the unclip distance `d`.
fn curved_strip(r: &Region, along: (f32, f32), len: f32, band: f32, d: f32, w: usize) -> Option<Strip> {
    let across = (-along.1, along.0);
    let n = ((len / (6.0 * band)).ceil() as usize).clamp(3, 24);
    let mut lo = vec![f32::MAX; n];
    let mut hi = vec![f32::MIN; n];
    for &i in &r.pixels {
        let (x, y) = ((i % w) as f32 + 0.5 - r.c.0, (i / w) as f32 + 0.5 - r.c.1);
        let a = x * along.0 + y * along.1;
        let b = x * across.0 + y * across.1;
        let k = (((a + len / 2.0) / len * n as f32) as usize).min(n - 1);
        lo[k] = lo[k].min(b);
        hi[k] = hi[k].max(b);
    }
    if lo.contains(&f32::MAX) {
        return None;
    }
    // Smooth centre and half-thickness over neighbouring slices.
    let cen: Vec<f32> = (0..n).map(|k| (lo[k] + hi[k]) / 2.0).collect();
    let half: Vec<f32> = (0..n).map(|k| (hi[k] - lo[k]) / 2.0).collect();
    let sm = |v: &[f32], k: usize| {
        let (a, b) = (k.saturating_sub(1), (k + 2).min(n));
        v[a..b].iter().sum::<f32>() / (b - a) as f32
    };
    let mut ribs = Vec::with_capacity(n + 2);
    let pt = |a: f32, b: f32| Point::new(r.c.0 + along.0 * a + across.0 * b, r.c.1 + along.1 * a + across.1 * b);
    let slice = len / n as f32;
    let mut push = |a: f32, c: f32, h: f32| ribs.push((pt(a, c - h - d), pt(a, c + h + d)));
    push(-len / 2.0 - d, sm(&cen, 0), sm(&half, 0));
    for k in 0..n {
        push(-len / 2.0 + (k as f32 + 0.5) * slice, sm(&cen, k), sm(&half, k));
    }
    push(len / 2.0 + d, sm(&cen, n - 1), sm(&half, n - 1));
    Some(Strip::new(ribs))
}

#[inline]
fn det_scale(w: u32, h: u32, max_side: u32) -> f32 {
    let long = w.max(h) as f32;
    let mut scale = (max_side as f32 / long).min(2.0);
    if long * scale < 736.0 {
        scale = (736.0 / long).min(2.0);
    }
    scale
}

#[inline]
fn det_dims(w: u32, h: u32, scale: f32) -> (usize, usize) {
    let nw = (((w as f32 * scale) / 32.0).round() as usize).max(1) * 32;
    let nh = (((h as f32 * scale) / 32.0).round() as usize).max(1) * 32;
    (nw, nh)
}

#[inline]
fn is_ink(pixel: [u8; 3], paper: [u8; 3]) -> bool {
    // The detector read text just 5 levels darker than white. Keep the whole
    // background interval narrower than that, even on a noisy page.
    pixel[0].abs_diff(paper[0]).max(pixel[1].abs_diff(paper[1])).max(pixel[2].abs_diff(paper[2])) > 2
}

/// Horizontal ink spans in source pixels. An empty span means a blank row.
struct PageInkMap {
    rows: Vec<Range<u32>>,
    #[cfg(not(target_arch = "wasm32"))]
    bg: [u8; 3],
}

impl PageInkMap {
    fn analyze(img: ImageRef<'_>) -> Option<Self> {
        use rayon::prelude::*;
        let (w, h) = (img.width(), img.height());
        if w < 64 || h < 64 {
            return None;
        }
        // Estimate the paper color on a roughly 64x64 grid.
        let sx = w / 64;
        let sy = h / 64;
        let mut samples = Vec::with_capacity(4225);
        let mut hist = [0u32; 32];
        for y in (sy / 2..h).step_by(sy as usize) {
            for x in (sx / 2..w).step_by(sx as usize) {
                let rgb = img.rgb(x, y);
                let luma = ((rgb[0] as u32 * 77 + rgb[1] as u32 * 150 + rgb[2] as u32 * 29) >> 8) as usize;
                hist[luma >> 3] += 1;
                samples.push((rgb, luma >> 3));
            }
        }
        let best_bin = hist.iter().enumerate().max_by_key(|&(_, &c)| c).map(|(i, _)| i)?;
        let (mut sr, mut sg, mut sb, mut sc) = (0u64, 0u64, 0u64, 0u64);
        for &(rgb, bin) in &samples {
            if bin.abs_diff(best_bin) <= 1 {
                sr += rgb[0] as u64;
                sg += rgb[1] as u64;
                sb += rgb[2] as u64;
                sc += 1;
            }
        }
        let bg = [(sr / sc) as u8, (sg / sc) as u8, (sb / sc) as u8];
        // Keep the full image when less than 40% looks like uniform paper.
        let bg_count = samples.iter().filter(|&&(rgb, _)| !is_ink(rgb, bg)).count();
        if bg_count * 10 < samples.len() * 4 {
            return None;
        }

        // These extrema decide which pixels never reach the detector. A stride
        // of two can skip a whole thin glyph in the page or a band's margin.
        let rows = (0..h).into_par_iter().map(|y| {
            let pixels = img.row(y).as_chunks::<4>().0;
            let ink = |px: &[u8; 4]| is_ink(opaque_rgb(px), bg);
            let Some(left) = pixels.iter().position(ink) else { return 0..0 };
            let right = pixels.iter().rposition(ink).unwrap();
            left as u32..right as u32 + 1
        }).collect();
        Some(Self {
            rows,
            #[cfg(not(target_arch = "wasm32"))]
            bg,
        })
    }

    fn crop_rows(&self, area: PixelRect, scale: f32) -> Option<PixelRect> {
        let rows = &self.rows[area.y as usize..(area.y + area.height) as usize];
        let top = rows.iter().position(|row| !row.is_empty())? as u32;
        let bottom = rows.iter().rposition(|row| !row.is_empty())? as u32 + 1;
        let x = expand_span(ink_extent(rows)?, area.x..area.x + area.width, scale);
        let y = expand_span(area.y + top..area.y + bottom, area.y..area.y + area.height, scale);
        Some(PixelRect { x: x.start, y: y.start, width: x.end - x.start, height: y.end - y.start })
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn plan_det_bands(&self, img: ImageRef<'_>, roi: PixelRect, scale: f32) -> Option<Vec<PixelRect>> {
        let (nw, nh) = det_dims(roi.width, roi.height, scale);
        let max_bands = match nh {
            1536.. => 4,
            1280.. => 3,
            768.. => 2,
            _ => 1,
        };
        if max_bands >= 2 {
            let top = self.rows.iter().position(|r| !r.is_empty())? as u32;
            let bottom = self.rows.iter().rposition(|r| !r.is_empty())? as u32 + 1;
            let min_gap = 6.max((img.height() as f32 * 0.003).ceil() as u32);
            let gaps = gutters(&self.rows[top as usize..bottom as usize], top, min_gap);
            for k in (2..=max_bands).rev() {
                if let Some(bands) = self.horizontal_bands(roi, scale, top..bottom, &gaps, k) {
                    return Some(bands);
                }
            }
        }
        if nw < 768 {
            return None;
        }
        self.vertical_bands(img, roi, scale)
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn horizontal_bands(&self, roi: PixelRect, scale: f32, ink: Range<u32>, gaps: &[Range<u32>], k: u32) -> Option<Vec<PixelRect>> {
        let span = ink.end - ink.start;
        let window = (span / (2 * k)).min(span / 5).max(32);
        let end = roi.y + roi.height;
        // The detector rounds to multiples of 32. Leave room for 384 pixels per remaining band.
        let min_height = (369.0 / scale).ceil() as u32;
        let mut start = roi.y;
        let mut bands = Vec::with_capacity(k as usize);
        for j in 1..=k {
            let cut = if j == k {
                end
            } else {
                let target = ink.start + j * span / k;
                // Prefer a wide gutter near the equal-work split, breaking ties in page order.
                gaps.iter().filter_map(|gap| {
                    let mid = gap.start.midpoint(gap.end);
                    let dist = mid.abs_diff(target);
                    if gap.start <= start || dist > window || det_dims(roi.width, mid - start, scale).1 < 384
                        || end - mid < (k - j) * min_height {
                        return None;
                    }
                    let bonus = 0.08 * ((gap.end - gap.start).min(48) as f32 / 48.0);
                    Some((dist as f32 / span as f32 - bonus, mid))
                }).min_by(|a, b| a.0.total_cmp(&b.0))?.1
            };
            let band = self.crop_rows(PixelRect { y: start, height: cut - start, ..roi }, scale)?;
            if det_dims(roi.width, band.height, scale).1 < 256 {
                return None;
            }
            bands.push(band);
            start = cut;
        }
        Some(bands)
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn vertical_bands(&self, img: ImageRef<'_>, roi: PixelRect, scale: f32) -> Option<Vec<PixelRect>> {
        use rayon::prelude::*;
        // Staggered lines can leave no horizontal gutter on a two-column page.
        let right = roi.x + roi.width;
        let bottom = roi.y + roi.height;
        let empty = || vec![0..0; roi.width as usize];
        let columns = (roi.y..bottom).into_par_iter().fold(empty, |mut spans, y| {
            let row = &img.row(y)[roi.x as usize * 4..right as usize * 4];
            for (span, px) in spans.iter_mut().zip(row.as_chunks::<4>().0) {
                if is_ink(opaque_rgb(px), self.bg) {
                    *span = union_span(span.clone(), y..y + 1);
                }
            }
            spans
        }).reduce_with(|mut a, b| {
            for (span, other) in a.iter_mut().zip(b) {
                *span = union_span(span.clone(), other);
            }
            a
        })?;

        let min_gap = 12.max((img.width() as f32 * 0.008).ceil() as u32);
        let center = roi.x + roi.width / 2;
        let middle = roi.x + roi.width * 35 / 100..=roi.x + roi.width * 65 / 100;
        let wide = |w| det_dims(w, roi.height, scale).0 >= 384;
        let (_, gap) = gutters(&columns, roi.x, min_gap).into_iter().filter_map(|gap| {
            let mid = gap.start.midpoint(gap.end);
            if !middle.contains(&mid) || !wide(mid - roi.x) || !wide(right - mid) {
                return None;
            }
            let bonus = 0.2 * ((gap.end - gap.start).min(64) as f32 / 64.0);
            Some((mid.abs_diff(center) as f32 / roi.width as f32 - bonus, gap))
        }).min_by(|a, b| a.0.total_cmp(&b.0))?;
        let mid = gap.start.midpoint(gap.end);
        let pad = ((gap.end - gap.start) / 2).min(32);
        let left_end = if wide(gap.start + pad - roi.x) { gap.start + pad } else { mid };
        let right_start = if wide(right - (gap.end - pad)) { gap.end - pad } else { mid };
        let band = |x: Range<u32>| {
            let slice = &columns[(x.start - roi.x) as usize..(x.end - roi.x) as usize];
            let y = ink_extent(slice).map_or(roi.y..bottom, |ink| expand_span(ink, roi.y..bottom, scale));
            PixelRect { x: x.start, width: x.end - x.start, y: y.start, height: y.end - y.start }
        };
        Some(vec![band(roi.x..left_end), band(right_start..right)])
    }
}

fn union_span(a: Range<u32>, b: Range<u32>) -> Range<u32> {
    if a.is_empty() { b } else if b.is_empty() { a } else { a.start.min(b.start)..a.end.max(b.end) }
}

fn ink_extent(spans: &[Range<u32>]) -> Option<Range<u32>> {
    spans.iter().filter(|s| !s.is_empty()).cloned().reduce(union_span)
}

#[cfg(not(target_arch = "wasm32"))]
fn gutters(spans: &[Range<u32>], offset: u32, minimum: u32) -> Vec<Range<u32>> {
    let mut pos = offset;
    spans.chunk_by(|a, b| a.is_empty() == b.is_empty()).filter_map(|run| {
        let start = pos;
        pos += run.len() as u32;
        (run[0].is_empty() && pos - start >= minimum).then_some(start..pos)
    }).collect()
}

fn expand_span(ink: Range<u32>, limits: Range<u32>, scale: f32) -> Range<u32> {
    let pad = ((48.0 / scale).ceil() as u32).max(32);
    let start = ink.start.saturating_sub(pad).max(limits.start);
    let end = ink.end.saturating_add(pad).min(limits.end);
    let len = (end - start).max((256.0 / scale).ceil() as u32).min(limits.end - limits.start);
    let start = start.saturating_sub((len - (end - start)) / 2).clamp(limits.start, limits.end - len);
    start..start + len
}

fn detection_area(ink: Option<&PageInkMap>, img: ImageRef<'_>, scale: f32) -> PixelRect {
    let full = PixelRect { x: 0, y: 0, width: img.width(), height: img.height() };
    let pixels = |area: PixelRect| {
        let (w, h) = det_dims(area.width, area.height, scale);
        w as u64 * h as u64
    };
    ink.and_then(|m| m.crop_rows(full, scale)).filter(|&roi| pixels(roi) * 100 < pixels(full) * 92).unwrap_or(full)
}

fn detect_area(det: &Detector, img: ImageRef<'_>, roi: PixelRect, scale: f32, run: Option<RunOptions>, cancel: &CancelToken) -> Result<Vec<(Strip, f32)>, OcrError> {
    cancel.check()?;
    let (nw, nh) = det_dims(roi.width, roi.height, scale);
    let data = run_pool(&run).run(|| img.crop(roi).resize_bgr_chw(nw, nh));
    cancel.check()?;
    let input = NdTensor::from_data([1, 3, nh, nw], data);
    let out = det.model.run_one(input.into(), run).map_err(model_err)?;
    let prob: NdTensor<f32, 4> = out.try_into().map_err(|_| OcrError::Model("detection output".into()))?;
    let ox = roi.x as f32;
    let oy = roi.y as f32;
    let sx = roi.width as f32 / nw as f32;
    let sy = roi.height as f32 / nh as f32;
    Ok(db_postprocess(&prob.into_data(), nw, nh, det.thresh, det.box_thresh, det.unclip_ratio)
        .into_iter()
        .map(|(q, s)| (q.map(|p| Point::new(ox + p.x * sx, oy + p.y * sy)), s))
        .collect())
}

/// Run text detection; returns line quads (text frame) and scores in image pixels.
pub fn detect(det: &Detector, img: ImageRef<'_>, max_side: u32, run: Option<RunOptions>) -> Result<Vec<(Strip, f32)>, OcrError> {
    let scale = det_scale(img.width(), img.height(), max_side);
    let ink = run_pool(&run).run(|| PageInkMap::analyze(img));
    let roi = detection_area(ink.as_ref(), img, scale);
    detect_area(det, img, roi, scale, run, &CancelToken::new())
}

fn cross(o: (f32, f32), a: (f32, f32), b: (f32, f32)) -> f32 {
    (a.0 - o.0) * (b.1 - o.1) - (a.1 - o.1) * (b.0 - o.0)
}

fn convex_hull(mut pts: Vec<(f32, f32)>) -> Vec<(f32, f32)> {
    pts.sort_by(|a, b| a.partial_cmp(b).unwrap());
    pts.dedup();
    if pts.len() < 3 {
        return pts;
    }
    let mut lower: Vec<(f32, f32)> = Vec::new();
    for &p in &pts {
        while lower.len() >= 2 && cross(lower[lower.len() - 2], lower[lower.len() - 1], p) <= 0.0 {
            lower.pop();
        }
        lower.push(p);
    }
    let mut upper: Vec<(f32, f32)> = Vec::new();
    for &p in pts.iter().rev() {
        while upper.len() >= 2 && cross(upper[upper.len() - 2], upper[upper.len() - 1], p) <= 0.0 {
            upper.pop();
        }
        upper.push(p);
    }
    lower.pop();
    upper.pop();
    lower.extend(upper);
    lower
}

/// Minimum-area rectangle: (centre, unit axis u, extent along u, extent along u⊥).
fn min_area_rect(hull: &[(f32, f32)]) -> ((f32, f32), (f32, f32), f32, f32) {
    let mut best = (f32::MAX, (0.0, 0.0), (1.0, 0.0), 0.0, 0.0);
    let n = hull.len();
    for i in 0..n {
        let a = hull[i];
        let b = hull[(i + 1) % n];
        let (dx, dy) = (b.0 - a.0, b.1 - a.1);
        let l = (dx * dx + dy * dy).sqrt();
        if l < 1e-6 {
            continue;
        }
        let u = (dx / l, dy / l);
        let v = (-u.1, u.0);
        let (mut u0, mut u1, mut v0, mut v1) = (f32::MAX, f32::MIN, f32::MAX, f32::MIN);
        for p in hull {
            let pu = p.0 * u.0 + p.1 * u.1;
            let pv = p.0 * v.0 + p.1 * v.1;
            u0 = u0.min(pu);
            u1 = u1.max(pu);
            v0 = v0.min(pv);
            v1 = v1.max(pv);
        }
        let area = (u1 - u0) * (v1 - v0);
        if area < best.0 {
            let cu = (u0 + u1) / 2.0;
            let cv = (v0 + v1) / 2.0;
            let c = (cu * u.0 + cv * v.0, cu * u.1 + cv * v.1);
            best = (area, c, u, u1 - u0, v1 - v0);
        }
    }
    (best.1, best.2, best.3, best.4)
}

/// Build a text-frame quad from a rectangle. Long boxes that stand upright
/// (1.5x taller than wide) are treated as vertical text running downwards.
fn rect_to_quad(c: (f32, f32), u: (f32, f32), eu: f32, ev: f32) -> Quad {
    let v = (-u.1, u.0);
    // Pick the more horizontal axis as "across" candidate.
    let (mut hx, mut hlen, mut vx, mut vlen) = if u.0.abs() >= v.0.abs() { (u, eu, v, ev) } else { (v, ev, u, eu) };
    if hx.0 < 0.0 {
        hx = (-hx.0, -hx.1);
    }
    if vx.1 < 0.0 {
        vx = (-vx.0, -vx.1);
    }
    let (dir, len, thick) = if vlen >= 1.5 * hlen { (vx, vlen, hlen) } else { (hx, hlen, vlen) };
    let _ = (&mut hlen, &mut vlen);
    let perp = (-dir.1, dir.0);
    let p = |a: f32, b: f32| Point::new(c.0 + dir.0 * a + perp.0 * b, c.1 + dir.1 * a + perp.1 * b);
    Quad([p(-len / 2.0, -thick / 2.0), p(len / 2.0, -thick / 2.0), p(len / 2.0, thick / 2.0), p(-len / 2.0, thick / 2.0)])
}

/// A connected text region of the probability map with its min-area rect.
struct Region {
    pixels: Vec<usize>,
    c: (f32, f32),
    u: (f32, f32),
    eu: f32,
    ev: f32,
}

impl Region {
    /// (length, thickness) of the rect.
    fn dims(&self) -> (f32, f32) {
        (self.eu.max(self.ev), self.eu.min(self.ev))
    }
}

fn region_from_pixels(pixels: Vec<usize>, prob: &[f32], w: usize, h: usize, thresh: f32, inside: &dyn Fn(usize) -> bool) -> Option<Region> {
    if pixels.len() < 4 {
        return None;
    }
    let mut pts = Vec::new();
    for &i in &pixels {
        let (x, y) = (i % w, i / w);
        let edge = x == 0 || y == 0 || x + 1 == w || y + 1 == h
            || prob[i - 1] <= thresh || prob[i + 1] <= thresh || prob[i - w] <= thresh || prob[i + w] <= thresh
            || !inside(i - 1) || !inside(i + 1) || !inside(i - w) || !inside(i + w);
        if edge {
            let (fx, fy) = (x as f32, y as f32);
            pts.extend([(fx, fy), (fx + 1.0, fy), (fx, fy + 1.0), (fx + 1.0, fy + 1.0)]);
        }
    }
    let hull = convex_hull(pts);
    if hull.len() < 3 {
        return None;
    }
    let (c, u, eu, ev) = min_area_rect(&hull);
    Some(Region { pixels, c, u, eu, ev })
}

/// Split a region that holds several text lines touching somewhere (blurred
/// photos, tight leading). Cut it into slices along the line direction; in
/// each slice the lines show up as separate runs across it. Pixels are then
/// assigned to the nearest run, tracked from slice to slice.
fn split_region(r: Region, prob: &[f32], w: usize, h: usize, thresh: f32) -> Vec<Region> {
    let (len, th) = r.dims();
    if r.pixels.len() < 50 || th < 6.0 {
        return vec![r];
    }
    let along = if r.eu >= r.ev { r.u } else { (-r.u.1, r.u.0) };
    let across = (-along.1, along.0);
    let ab = |i: usize| {
        let (x, y) = ((i % w) as f32 + 0.5 - r.c.0, (i / w) as f32 + 0.5 - r.c.1);
        (x * along.0 + y * along.1, x * across.0 + y * across.1)
    };
    let n = ((len / 24.0).ceil() as usize).clamp(1, 96);
    let half = th / 2.0 + 2.0;
    let bins = (2.0 * half).ceil() as usize + 1;
    let slice_of = |a: f32| (((a + len / 2.0) / len * n as f32).max(0.0) as usize).min(n - 1);
    let mut hist = vec![0u32; n * bins];
    for &i in &r.pixels {
        let (a, b) = ab(i);
        let bi = ((b + half).max(0.0) as usize).min(bins - 1);
        hist[slice_of(a) * bins + bi] += 1;
    }
    // Runs per slice (gaps of 2+ empty bins separate them).
    let runs: Vec<Vec<f32>> = (0..n)
        .map(|s| {
            let row = &hist[s * bins..(s + 1) * bins];
            let mut out: Vec<(usize, usize)> = Vec::new();
            for (bi, &c) in row.iter().enumerate() {
                if c == 0 {
                    continue;
                }
                match out.last_mut() {
                    Some(run) if bi <= run.1 + 2 => run.1 = bi,
                    _ => out.push((bi, bi)),
                }
            }
            out.iter().map(|(a, b)| (*a + *b) as f32 / 2.0 - half).collect()
        })
        .collect();
    let mut counts: Vec<usize> = runs.iter().map(|v| v.len()).filter(|&c| c > 0).collect();
    counts.sort();
    let m = counts.get(counts.len() / 2).copied().unwrap_or(1);
    if m < 2 {
        return vec![r];
    }
    // Run centres for every slice: slices with m runs keep theirs, the rest
    // borrow from the nearest slice that has m.
    let good: Vec<usize> = (0..n).filter(|&s| runs[s].len() == m).collect();
    if good.is_empty() {
        return vec![r];
    }
    let centres: Vec<&Vec<f32>> = (0..n)
        .map(|s| {
            let g = good.iter().min_by_key(|&&g| (g as i64 - s as i64).abs()).unwrap();
            &runs[*g]
        })
        .collect();
    let mut groups: Vec<Vec<usize>> = vec![Vec::new(); m];
    let mut label = std::collections::HashMap::with_capacity(r.pixels.len());
    for &i in &r.pixels {
        let (a, b) = ab(i);
        let cs = centres[slice_of(a)];
        let g = (0..m).min_by(|&x, &y| (cs[x] - b).abs().partial_cmp(&(cs[y] - b).abs()).unwrap()).unwrap();
        groups[g].push(i);
        label.insert(i, g);
    }
    let mut out = Vec::new();
    for (gi, g) in groups.into_iter().enumerate() {
        let inside = |i: usize| label.get(&i) == Some(&gi);
        if let Some(sub) = region_from_pixels(g, prob, w, h, thresh, &inside) {
            out.push(sub);
        }
    }
    out
}

fn db_postprocess(prob: &[f32], w: usize, h: usize, thresh: f32, box_thresh: f32, unclip: f32) -> Vec<(Strip, f32)> {
    let mut seen = vec![false; w * h];
    let mut regions = Vec::new();
    let mut stack = Vec::new();
    let mut pixels = Vec::new();
    for start in 0..w * h {
        if seen[start] || prob[start] <= thresh {
            continue;
        }
        seen[start] = true;
        stack.clear();
        pixels.clear();
        stack.push(start);
        while let Some(i) = stack.pop() {
            pixels.push(i);
            let (x, y) = (i % w, i / w);
            for (dx, dy) in [(-1i32, -1i32), (0, -1), (1, -1), (-1, 0), (1, 0), (-1, 1), (0, 1), (1, 1)] {
                let nx = x as i32 + dx;
                let ny = y as i32 + dy;
                if nx < 0 || ny < 0 || nx >= w as i32 || ny >= h as i32 {
                    continue;
                }
                let j = ny as usize * w + nx as usize;
                if !seen[j] && prob[j] > thresh {
                    seen[j] = true;
                    stack.push(j);
                }
            }
        }
        if let Some(r) = region_from_pixels(std::mem::take(&mut pixels), prob, w, h, thresh, &|_| true) {
            regions.push(r);
        }
    }
    let regions: Vec<Region> = regions.into_iter().flat_map(|r| split_region(r, prob, w, h, thresh)).collect();
    let mut out = Vec::new();
    for r in regions {
        let Region { c, u, eu, ev, .. } = r;
        if eu.min(ev) < 2.0 {
            continue;
        }
        // Score: mean probability inside the rectangle.
        let q0 = rect_to_quad(c, u, eu, ev);
        let b = q0.bounds();
        let (x0, y0) = (b.x.max(0.0) as usize, b.y.max(0.0) as usize);
        let (x1, y1) = ((b.right().ceil() as usize).min(w), (b.bottom().ceil() as usize).min(h));
        let (mut sum, mut n) = (0f32, 0u32);
        for y in y0..y1 {
            for x in x0..x1 {
                if q0.contains(Point::new(x as f32 + 0.5, y as f32 + 0.5)) {
                    sum += prob[y * w + x];
                    n += 1;
                }
            }
        }
        let mut score = if n > 0 { sum / n as f32 } else { 0.0 };
        // A long region much thicker than its pixel band is a curved line.
        // Its rectangle is mostly background, so score its own pixels.
        let (len, th) = r.dims();
        let band = r.pixels.len() as f32 / len.max(1.0);
        let horizontal = (q0.0[1].x - q0.0[0].x).abs() >= (q0.0[1].y - q0.0[0].y).abs();
        let curved = horizontal && len > 10.0 * band && th > 1.3 * band + 2.0;
        if curved {
            score = r.pixels.iter().map(|&i| prob[i]).sum::<f32>() / r.pixels.len() as f32;
        }
        if score < box_thresh {
            continue;
        }
        if curved {
            let d = len * band * unclip / (2.0 * (len + band));
            let along = {
                let (dx, dy) = (q0.0[1].x - q0.0[0].x, q0.0[1].y - q0.0[0].y);
                let l = (dx * dx + dy * dy).sqrt().max(1e-6);
                (dx / l, dy / l)
            };
            if let Some(s) = curved_strip(&r, along, len, band, d, w) {
                out.push((s, score));
                continue;
            }
        }
        let d = eu * ev * unclip / (2.0 * (eu + ev));
        let (eu, ev) = (eu + 2.0 * d, ev + 2.0 * d);
        if eu.min(ev) < 5.0 {
            continue;
        }
        out.push((Strip::from_quad(rect_to_quad(c, u, eu, ev)), score));
    }
    out
}

// ---------- recognition ----------

const REC_H: usize = 48;
/// Timestep tile height for externalized CTC head GEMM (`lcm(4, 6, 8) = 24`: no M-tile tails on
/// AVX2, AVX-512, NEON or WASM SIMD128, and `24 * 18710 * 4 = 1.8 MB` stays cache-resident).
const CTC_TILE_T: usize = 24;

#[inline]
fn strip_rec_width(q: &Strip) -> usize {
    ((REC_H as f32 * q.length() / q.thickness().max(1.0)).round() as usize).clamp(16, 4000)
}

/// Conservatively trim empty leading/trailing horizontal whitespace from a straight 2-rib strip
/// before recognition while preserving generous padding on both ends.
fn trim_strip_horizontal<'a>(img: ImageRef<'_>, strip: &'a Strip) -> Cow<'a, Strip> {
    if strip.ribs.len() != 2 {
        return Cow::Borrowed(strip);
    }
    let len = strip.length();
    let thick = strip.thickness();
    if len <= 2.5 * thick || thick < 8.0 {
        return Cow::Borrowed(strip);
    }
    let (tl, bl) = strip.ribs[0];
    let (tr, br) = strip.ribs[1];
    let ns = (len * 0.5).round().clamp(32.0, 512.0) as usize;
    const NT: usize = 9;
    let max_x = img.width().saturating_sub(1);
    let max_y = img.height().saturating_sub(1);

    let mut col_min = [255u8; 512];
    let mut col_max = [0u8; 512];
    let mut g_min = 255u8;
    let mut g_max = 0u8;

    for ti in 0..NT {
        let t = 0.05 + 0.90 * (ti as f32 / (NT - 1) as f32);
        let p0 = tl.lerp(bl, t);
        let p1 = tr.lerp(br, t);
        let dx = (p1.x - p0.x) / ns as f32;
        let dy = (p1.y - p0.y) / ns as f32;
        let mut px = p0.x + 0.5 * dx;
        let mut py = p0.y + 0.5 * dy;
        for c in 0..ns {
            let ix = (px as i32).clamp(0, max_x as i32) as u32;
            let iy = (py as i32).clamp(0, max_y as i32) as u32;
            let rgb = img.rgb(ix, iy);
            let luma = ((rgb[0] as u32 * 77 + rgb[1] as u32 * 150 + rgb[2] as u32 * 29) >> 8) as u8;
            col_min[c] = col_min[c].min(luma);
            col_max[c] = col_max[c].max(luma);
            g_min = g_min.min(luma);
            g_max = g_max.max(luma);
            px += dx;
            py += dy;
        }
    }

    let span = g_max.saturating_sub(g_min);
    if span < 35 {
        return Cow::Borrowed(strip);
    }
    let mid_luma = ((g_min as u16 + g_max as u16) / 2) as u8;
    let mut light_cols = 0usize;
    for c in 0..ns {
        if ((col_min[c] as u16 + col_max[c] as u16) / 2) as u8 >= mid_luma {
            light_cols += 1;
        }
    }
    let dark_on_light = light_cols * 2 >= ns;
    let delta = ((span as f32 * 0.12).clamp(12.0, 30.0)) as u8;

    let (cols, thr) = if dark_on_light {
        let bg = *col_max[..ns].select_nth_unstable(ns * 85 / 100).1;
        (&col_min[..ns], bg.saturating_sub(delta))
    } else {
        let bg = *col_min[..ns].select_nth_unstable(ns * 15 / 100).1;
        (&col_max[..ns], bg.saturating_add(delta))
    };
    let ink = |&v: &u8| if dark_on_light { v < thr } else { v > thr };
    let Some(first_c) = cols.iter().position(ink) else { return Cow::Borrowed(strip) };
    let last_c = cols.iter().rposition(ink).unwrap();

    let pad_s = (0.45 * thick / len).max(6.0 / len);
    let s0 = (first_c as f32 / ns as f32 - pad_s).clamp(0.0, 1.0);
    let s1 = ((last_c + 1) as f32 / ns as f32 + pad_s).clamp(0.0, 1.0);
    if (s1 - s0) >= 0.90 || (s1 - s0) * len < thick {
        return Cow::Borrowed(strip);
    }
    // Samples can miss thin punctuation and faint ink. Only discard uniform
    // margins, including the pixels touched by bilinear interpolation.
    for (a, b) in [(0.0, s0), (s1, 1.0)] {
        if a == b {
            continue;
        }
        let r = strip.sub(a, b).bounds();
        let x0 = ((r.x - 0.5) as u32).min(max_x);
        let y0 = ((r.y - 0.5) as u32).min(max_y);
        let x1 = ((r.right() + 0.5).ceil() as u32).min(img.width());
        let y1 = ((r.bottom() + 0.5).ceil() as u32).min(img.height());
        let paper = img.rgb(x0, y0);
        if (y0..y1).any(|y| (x0..x1).any(|x| img.rgb(x, y) != paper)) {
            return Cow::Borrowed(strip);
        }
    }
    Cow::Owned(Strip::from_quad(strip.sub(s0, s1)))
}

/// Crop a single text strip into a normalized BGR `[3, REC_H, bw]` buffer.
/// Uses linear scanline stepping for straight 2-rib strips (avoiding per-pixel rib searches).
fn crop_strip_to_chw(img: ImageRef<'_>, q: &Strip, wi: usize, bw: usize) -> Vec<f32> {
    let plane = REC_H * bw;
    let mut data = vec![0f32; 3 * plane];
    let (b_plane, rest) = data.split_at_mut(plane);
    let (g_plane, r_plane) = rest.split_at_mut(plane);
    let k = ((q.thickness() / REC_H as f32).ceil() as usize).clamp(1, 4);
    const INV_127_5: f32 = 1.0 / 127.5;

    if q.ribs.len() == 2 {
        let (tl, bl) = q.ribs[0];
        let (tr, br) = q.ribs[1];
        if k == 1 {
            let inv_w = 1.0 / wi as f32;
            for v in 0..REC_H {
                let t = (v as f32 + 0.5) / REC_H as f32;
                let p0 = tl.lerp(bl, t);
                let p1 = tr.lerp(br, t);
                let dx = (p1.x - p0.x) * inv_w;
                let dy = (p1.y - p0.y) * inv_w;
                let mut px = p0.x + 0.5 * dx;
                let mut py = p0.y + 0.5 * dy;
                let row_off = v * bw;
                let b_row = &mut b_plane[row_off..row_off + wi];
                let g_row = &mut g_plane[row_off..row_off + wi];
                let r_row = &mut r_plane[row_off..row_off + wi];
                for u in 0..wi {
                    let s = img.sample(px, py);
                    b_row[u] = s[2] * INV_127_5 - 1.0;
                    g_row[u] = s[1] * INV_127_5 - 1.0;
                    r_row[u] = s[0] * INV_127_5 - 1.0;
                    px += dx;
                    py += dy;
                }
            }
        } else {
            let samples_x = (wi * k) as f32;
            let inv_sx = 1.0 / samples_x;
            let scale = INV_127_5 / (k * k) as f32;
            for v in 0..REC_H {
                let row_off = v * bw;
                let b_row = &mut b_plane[row_off..row_off + wi];
                let g_row = &mut g_plane[row_off..row_off + wi];
                let r_row = &mut r_plane[row_off..row_off + wi];
                for sy in 0..k {
                    let t = (v as f32 + (sy as f32 + 0.5) / k as f32) / REC_H as f32;
                    let p0 = tl.lerp(bl, t);
                    let p1 = tr.lerp(br, t);
                    let dx = (p1.x - p0.x) * inv_sx;
                    let dy = (p1.y - p0.y) * inv_sx;
                    let mut px = p0.x + 0.5 * dx;
                    let mut py = p0.y + 0.5 * dy;
                    for u in 0..wi {
                        let (mut sr, mut sg, mut sb) = (0f32, 0f32, 0f32);
                        for _ in 0..k {
                            let s = img.sample(px, py);
                            sr += s[0];
                            sg += s[1];
                            sb += s[2];
                            px += dx;
                            py += dy;
                        }
                        r_row[u] += sr;
                        g_row[u] += sg;
                        b_row[u] += sb;
                    }
                }
                for u in 0..wi {
                    b_row[u] = b_row[u] * scale - 1.0;
                    g_row[u] = g_row[u] * scale - 1.0;
                    r_row[u] = r_row[u] * scale - 1.0;
                }
            }
        }
    } else {
        let scale = INV_127_5 / (k * k) as f32;
        for v in 0..REC_H {
            let row_off = v * bw;
            for u in 0..wi {
                let mut acc = [0f32; 3];
                for sy in 0..k {
                    for sx in 0..k {
                        let s = (u as f32 + (sx as f32 + 0.5) / k as f32) / wi as f32;
                        let t = (v as f32 + (sy as f32 + 0.5) / k as f32) / REC_H as f32;
                        let p = q.at(s, t);
                        let px = img.sample(p.x, p.y);
                        acc[0] += px[0];
                        acc[1] += px[1];
                        acc[2] += px[2];
                    }
                }
                b_plane[row_off + u] = acc[2] * scale - 1.0;
                g_plane[row_off + u] = acc[1] * scale - 1.0;
                r_plane[row_off + u] = acc[0] * scale - 1.0;
            }
        }
    }
    data
}

#[inline]
fn argmax_f32(row: &[f32]) -> (usize, f32) {
    let mut best_i = 0usize;
    let mut best_v = f32::MIN;
    let (chunks, rem) = row.as_chunks::<16>();
    let mut base = 0usize;
    for chunk in chunks {
        let mut cmax = chunk[0];
        for &v in &chunk[1..] {
            if v > cmax {
                cmax = v;
            }
        }
        if cmax > best_v {
            for (k, &v) in chunk.iter().enumerate() {
                if v > best_v {
                    best_v = v;
                    best_i = base + k;
                }
            }
        }
        base += 16;
    }
    for (k, &v) in rem.iter().enumerate() {
        if v > best_v {
            best_v = v;
            best_i = base + k;
        }
    }
    (best_i, best_v)
}

#[inline]
fn lazy_exact_softmax_max(row: &[f32], max_v: f32) -> f32 {
    if !max_v.is_finite() {
        return 0.0;
    }
    let mut sum = 0.0f32;
    for &v in row {
        let d = v - max_v;
        if d > -88.0 {
            sum += d.exp();
        }
    }
    if sum > 0.0 { 1.0 / sum } else { 0.0 }
}

/// Per-worker reusable scratch for tiled CTC head GEMM.
#[derive(Default)]
struct RecScratch {
    a_buf: Vec<MaybeUninit<f32>>,
    logits: Vec<MaybeUninit<f32>>,
}

/// Run recognition on a single line (`B = 1`), using the externalized prepacked CTC head when
/// available and falling back to full model execution otherwise.
fn read_one_line(
    rec: &Recognizer,
    img: ImageRef<'_>,
    strip: &Strip,
    wi: usize,
    run_opt: Option<RunOptions>,
    gemm: &GemmExecutor<f32>,
    scratch: &mut RecScratch,
) -> Result<Option<RawLine>, OcrError> {
    let bw = wi.max(64).div_ceil(8) * 8;
    let data = crop_strip_to_chw(img, strip, wi, bw);
    let input = NdTensor::from_data([1, 3, REC_H, bw], data);

    if let Some(head) = &rec.ctc_head {
        let [out] = rec.model.run_n(vec![(head.input_id, input.into())], [head.hidden_id], run_opt).map_err(model_err)?;
        let hidden: NdTensor<f32, 3> = out.try_into().map_err(|_| OcrError::Model("recognition hidden output".into()))?;
        let view = if head.transposed { hidden.permuted([0, 2, 1]) } else { hidden.view() };
        let [batch, tlen, k] = view.shape();
        if batch != 1 || k != head.packed_w.rows() {
            return Err(OcrError::Model(format!("{}: unexpected hidden shape {:?}", rec.name, hidden.shape())));
        }
        let data = view.data().unwrap_or_else(|| {
            scratch.a_buf.resize(view.len(), MaybeUninit::uninit());
            view.copy_into_slice(&mut scratch.a_buf)
        });
        let a = NdTensorView::from_data([tlen, k], data);
        let clen = head.packed_w.cols();
        let step = bw as f32 / tlen.max(1) as f32 / wi as f32;
        scratch.logits.resize(CTC_TILE_T.min(tlen) * clen, MaybeUninit::uninit());
        let mut chars = Vec::new();
        let mut prev = 0;
        for start in (0..tlen).step_by(CTC_TILE_T) {
            let end = (start + CTC_TILE_T).min(tlen);
            let logits = gemm.gemm_uninit(
                &mut scratch.logits[..(end - start) * clen],
                GemmInputA::Unpacked(a.slice((start..end, ..))),
                GemmInputB::Packed(&head.packed_w),
                GemmUninitOptions { bias: head.bias.as_deref().map(BiasVector::Row), ..Default::default() },
            ).map_err(model_err)?;
            for (i, row) in logits.chunks_exact(clen).enumerate() {
                let (c, max_v) = argmax_f32(row);
                if c != 0 && c != prev {
                    chars.push((c, ((start + i) as f32 + 0.5) * step, lazy_exact_softmax_max(row, max_v)));
                }
                prev = c;
            }
        }
        return Ok(decode_chars(rec, chars, clen, strip));
    }

    let out = rec.model.run_one(input.into(), run_opt).map_err(model_err)?;
    let out: NdTensor<f32, 3> = out.try_into().map_err(|_| OcrError::Model("recognition output".into()))?;
    let [_, tlen, clen] = out.shape();
    if clen != rec.chars.len() {
        return Err(OcrError::Model(format!("{}: {} classes but {} characters", rec.name, clen, rec.chars.len())));
    }
    let step = bw as f32 / tlen.max(1) as f32 / wi as f32;
    Ok(decode_line(rec, &out.into_data(), tlen, clen, step, strip))
}

struct LineInput<'a> {
    index: usize,
    strip: Cow<'a, Strip>,
    width: usize,
}

fn prepare_lines<'a>(img: ImageRef<'_>, boxes: &'a [(Strip, f32)]) -> Vec<LineInput<'a>> {
    let mut lines: Vec<_> = boxes.iter().enumerate().map(|(index, (q, _))| {
        let strip = trim_strip_horizontal(img, q);
        LineInput { index, width: strip_rec_width(&strip), strip }
    }).collect();
    // Start long lines first so short lines fill the tail without stragglers.
    lines.sort_by_key(|l| std::cmp::Reverse(l.width));
    lines
}

#[cfg(not(target_arch = "wasm32"))]
type WorkerLines = Result<Vec<(usize, Option<RawLine>)>, OcrError>;

#[cfg(not(target_arch = "wasm32"))]
fn read_lines_parallel(rec: &Recognizer, img: ImageRef<'_>, boxes: &[(Strip, f32)], pools: &[Arc<ThreadPool>], cancel: &CancelToken) -> Result<Vec<RawLine>, OcrError> {
    let lines = prepare_lines(img, boxes);
    let next = AtomicUsize::new(0);
    let per_worker: Vec<WorkerLines> = std::thread::scope(|scope| {
        let handles: Vec<_> = pools
            .iter()
            .map(|pool| {
                let lines = &lines;
                let next = &next;
                scope.spawn(move || {
                    // Run the entire worker loop inside its dedicated 1-thread rten pool so
                    // cropping, rten inference, BufferPool recycling, and GEMM scratch all live
                    // on the same OS thread (zero cross-thread allocator arena churn).
                    let run_opt = Some(RunOptions::default().with_thread_pool(Some(pool.clone())));
                    pool.run(move || {
                        let gemm = GemmExecutor::<f32>::new();
                        let mut scratch = RecScratch::default();
                        let mut local = Vec::new();
                        loop {
                            cancel.check()?;
                            let idx = next.fetch_add(1, Ordering::Relaxed);
                            let Some(input) = lines.get(idx) else { break };
                            let line = read_one_line(rec, img, &input.strip, input.width, run_opt.clone(), &gemm, &mut scratch)?;
                            local.push((input.index, line));
                        }
                        Ok(local)
                    })
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().expect("rec worker thread panicked")).collect()
    });
    let mut results: Vec<Option<RawLine>> = (0..boxes.len()).map(|_| None).collect();
    for worker_res in per_worker {
        for (i, line) in worker_res? {
            results[i] = line;
        }
    }
    Ok(results.into_iter().flatten().collect())
}

fn read_lines_seq(
    rec: &Recognizer,
    img: ImageRef<'_>,
    boxes: &[(Strip, f32)],
    run: Option<RunOptions>,
    cancel: &CancelToken,
) -> Result<Vec<RawLine>, OcrError> {
    run_pool(&run).run(|| {
        let gemm = GemmExecutor::<f32>::new();
        let mut scratch = RecScratch::default();
        let mut results: Vec<Option<RawLine>> = (0..boxes.len()).map(|_| None).collect();
        for input in prepare_lines(img, boxes) {
            cancel.check()?;
            results[input.index] = read_one_line(rec, img, &input.strip, input.width, run.clone(), &gemm, &mut scratch)?;
        }
        Ok(results.into_iter().flatten().collect())
    })
}

/// Recognise each detected line, with at most `batch.max(1)` lines in flight.
pub fn read_lines(rec: &Recognizer, img: ImageRef<'_>, boxes: &[(Strip, f32)], batch: usize, run: Option<RunOptions>, cancel: &CancelToken) -> Result<Vec<RawLine>, OcrError> {
    if boxes.is_empty() {
        return Ok(Vec::new());
    }
    #[cfg(not(target_arch = "wasm32"))]
    if run.is_none() && boxes.len() > 1 {
        let n = rten::thread_pool().run(rayon::current_num_threads).min(batch).min(boxes.len()).max(1);
        if n > 1 {
            let pools: Vec<Arc<ThreadPool>> = (0..n).map(|_| Arc::new(ThreadPool::with_num_threads(1))).collect();
            return read_lines_parallel(rec, img, boxes, &pools, cancel);
        }
    }
    #[cfg(target_arch = "wasm32")]
    let _ = batch; // One line at a time in the browser worker.
    read_lines_seq(rec, img, boxes, run, cancel)
}

/// Greedy CTC decode into words with positions along the line.
fn decode_line(rec: &Recognizer, probs: &[f32], tlen: usize, clen: usize, step: f32, strip: &Strip) -> Option<RawLine> {
    // (class, centre fraction along the line, prob)
    let mut chars: Vec<(usize, f32, f32)> = Vec::new();
    let mut prev = 0usize;
    for t in 0..tlen {
        let row = &probs[t * clen..(t + 1) * clen];
        let (c, p) = argmax_f32(row);
        if c != 0 && c != prev {
            chars.push((c, (t as f32 + 0.5) * step, p));
        }
        prev = c;
    }
    decode_chars(rec, chars, clen, strip)
}

fn decode_chars(rec: &Recognizer, chars: Vec<(usize, f32, f32)>, clen: usize, strip: &Strip) -> Option<RawLine> {
    let quad = strip.quad();
    let space = clen - 1;
    // Typical character pitch along the line, for word extents.
    let mut gaps: Vec<f32> = chars.windows(2).filter(|w| w[0].0 != space && w[1].0 != space).map(|w| w[1].1 - w[0].1).collect();
    gaps.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let pitch = gaps.get(gaps.len() / 2).copied().unwrap_or(0.6 * quad.thickness() / quad.length().max(1.0));
    let half = 0.5 * pitch;

    let mut words: Vec<RawWord> = Vec::new();
    let mut cur: Vec<(usize, f32, f32)> = Vec::new();
    let flush = |cur: &mut Vec<(usize, f32, f32)>, words: &mut Vec<RawWord>| {
        if cur.is_empty() {
            return;
        }
        let text: String = cur.iter().map(|c| rec.chars[c.0].as_str()).collect();
        let conf = cur.iter().map(|c| c.2).sum::<f32>() / cur.len() as f32;
        let s0 = (cur[0].1 - half).clamp(0.0, 1.0);
        let s1 = (cur[cur.len() - 1].1 + half).clamp(0.0, 1.0);
        words.push(RawWord { text, quad: strip.sub(s0, s1), confidence: conf });
        cur.clear();
    };
    for &ch in &chars {
        if ch.0 == space {
            flush(&mut cur, &mut words);
            continue;
        }
        let is_c = rec.chars[ch.0].chars().next().is_some_and(is_cjk);
        if is_c {
            flush(&mut cur, &mut words);
            cur.push(ch);
            flush(&mut cur, &mut words);
        } else {
            cur.push(ch);
        }
    }
    flush(&mut cur, &mut words);
    if words.is_empty() {
        return None;
    }
    if rec.rtl {
        for w in &mut words {
            w.text = rtl_logical(&w.text);
        }
        words.reverse();
    }
    let n: usize = chars.len();
    let conf = chars.iter().map(|c| c.2).sum::<f32>() / n.max(1) as f32;
    Some(RawLine { quad, confidence: conf, words })
}

/// Visual-order Arabic to logical order, keeping Latin/digit runs intact
/// (PaddleOCR's `pred_reverse`).
fn rtl_logical(s: &str) -> String {
    let keep = |c: char| c.is_ascii_alphanumeric() || " :*./%+-".contains(c);
    let mut parts: Vec<String> = Vec::new();
    let mut run = String::new();
    for c in s.chars() {
        if keep(c) {
            run.push(c);
        } else {
            if !run.is_empty() {
                parts.push(std::mem::take(&mut run));
            }
            parts.push(c.to_string());
        }
    }
    if !run.is_empty() {
        parts.push(run);
    }
    parts.reverse();
    parts.concat()
}
