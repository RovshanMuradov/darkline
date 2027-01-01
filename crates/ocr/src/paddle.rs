//! PP-OCR (PaddleOCR) text detection and recognition. Known v6 graphs run natively;
//! [rten](https://github.com/robertknight/rten) handles other graphs and explicit RunOptions.
//!
//! Models are the official ONNX exports from Hugging Face
//! (`PaddlePaddle/<model>_onnx`, Apache-2.0). A model directory holds
//! `inference.onnx` and `inference.yml` (thresholds and the character list).

use std::path::Path;
use std::sync::{Arc, LazyLock, Mutex, OnceLock};

#[cfg(not(target_arch = "wasm32"))]
use std::time::Instant;
#[cfg(target_arch = "wasm32")]
use web_time::Instant;

use rten::{Model, RunOptions, ThreadPool};
use rten_tensor::prelude::*;
use rten_tensor::NdTensor;

use crate::engine::{Engine, RawLine, RawWord};
pub use crate::geom::Strip;
use crate::image::{flood_component_8, IMAGENET_BGR_LUT};
use crate::native::{DetArena, DetSize, EnginePool, NativeDetModel, NativeRecModel, RecArena, RecBatchPlan};
use crate::simd_img::{rec_supersample_k, REC_H};
use crate::types::{is_cjk, Point, Quad};
use crate::{CancelToken, ImageRef, OcrError, OcrOptions, OwnedImage, Quality};

fn model_err(e: impl std::fmt::Display) -> OcrError {
    OcrError::Model(e.to_string())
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

type LoadModel = Box<dyn FnOnce() -> Result<Model, OcrError> + Send + Sync + std::panic::RefUnwindSafe + std::panic::UnwindSafe>;
type StandaloneModel = LazyLock<Result<Model, OcrError>, LoadModel>;

/// Backend for standalone `Detector` / `Recognizer` (retains a lazy `rten` loader for explicit `RunOptions`).
enum StandaloneBackend<N> {
    Native(Box<N>, Box<StandaloneModel>),
    Rten(Box<Model>),
}

/// Backend owned by `PaddleEngine` (raw ONNX bytes are never retained once native loading succeeds).
enum EngineBackend<N> {
    Native(Box<N>),
    Rten(Box<Model>),
}

#[inline(never)]
fn trace_loaded(name: &str, kind: &str) {
    if std::env::var_os("READER_OCR_TRACE").is_some() { eprintln!("paddle: {name} loaded in {kind}"); }
}

#[inline(never)]
fn lazy_rten_model(name: &str, onnx: Vec<u8>) -> Box<StandaloneModel> {
    trace_loaded(name, "native");
    // Only rten interprets explicit RunOptions (e.g. its private pool); PaddleEngine owns its pools.
    let load: LoadModel = Box::new(move || Model::load(onnx).map_err(model_err));
    Box::new(LazyLock::new(load))
}

#[inline(never)]
fn load_rten_model(name: &str, onnx: Vec<u8>) -> Result<Box<Model>, OcrError> {
    trace_loaded(name, "rten");
    Ok(Box::new(Model::load(onnx).map_err(model_err)?))
}

impl<N> StandaloneBackend<N> {
    fn load(name: &str, onnx: Vec<u8>, native: Option<N>) -> Result<Self, OcrError> {
        match native {
            Some(m) => Ok(Self::Native(Box::new(m), lazy_rten_model(name, onnx))),
            None => Ok(Self::Rten(load_rten_model(name, onnx)?)),
        }
    }

    fn into_engine(self) -> EngineBackend<N> {
        match self {
            Self::Native(m, _lazy) => EngineBackend::Native(m),
            Self::Rten(m) => EngineBackend::Rten(m),
        }
    }

    #[cold] #[inline(never)]
    fn rten(&self) -> Result<&Model, OcrError> {
        match self {
            Self::Rten(m) => Ok(m),
            Self::Native(_, lazy) => LazyLock::force(lazy).as_ref().map_err(Clone::clone),
        }
    }
}

impl<N> EngineBackend<N> {
    fn load(name: &str, onnx: Vec<u8>, native: Option<N>) -> Result<Self, OcrError> {
        match native {
            Some(m) => { trace_loaded(name, "native"); Ok(Self::Native(Box::new(m))) }
            None => Ok(Self::Rten(load_rten_model(name, onnx)?)),
        }
    }
}

#[derive(Clone, Copy)]
struct DetParams {
    thresh: f32,
    box_thresh: f32,
    unclip_ratio: f32,
}

fn parse_det_meta(yml: &str) -> (String, DetParams) {
    let name = yaml_value(yml, "model_name").unwrap_or_else(|| "det".into());
    let f = |k: &str, d: f32| yaml_value(yml, k).and_then(|v| v.parse().ok()).unwrap_or(d);
    (name, DetParams { thresh: f("thresh", 0.3), box_thresh: f("box_thresh", 0.6), unclip_ratio: f("unclip_ratio", 1.5) })
}

struct RecMeta {
    name: String,
    /// Index 0 is the CTC blank; then the dictionary; then a space.
    chars: Vec<String>,
    /// Languages this model is for (BCP-47 primary tags); empty = the default model.
    languages: Vec<String>,
    /// Model reads right-to-left scripts in visual order (Arabic).
    rtl: bool,
}

#[derive(Clone, Copy)]
struct RecMetaRef<'a> {
    name: &'a str,
    chars: &'a [String],
    rtl: bool,
}

impl RecMeta {
    fn as_ref(&self) -> RecMetaRef<'_> {
        RecMetaRef { name: &self.name, chars: &self.chars, rtl: self.rtl }
    }
}

fn parse_rec_meta(yml: &str, languages: &[&str]) -> Result<RecMeta, OcrError> {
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
    Ok(RecMeta { name, chars, languages: languages.iter().map(|s| s.to_string()).collect(), rtl })
}

/// A DB text detection model.
pub struct Detector {
    backend: StandaloneBackend<NativeDetModel>,
    pub name: String,
    pub thresh: f32,
    pub box_thresh: f32,
    pub unclip_ratio: f32,
}

struct EngineDetector {
    backend: EngineBackend<NativeDetModel>,
    name: String,
    params: DetParams,
}

/// A CTC text recognition model with its character list.
pub struct Recognizer {
    backend: StandaloneBackend<NativeRecModel>,
    pub name: String,
    chars: Vec<String>,
    /// Languages this model is for (BCP-47 primary tags); empty = the default model.
    pub languages: Vec<String>,
    rtl: bool,
}

struct EngineRecognizer {
    backend: EngineBackend<NativeRecModel>,
    meta: RecMeta,
}

/// PP-LCNet page orientation classifier (0/90/180/270).
pub struct Orientation {
    model: Model,
}

impl Detector {
    pub fn from_bytes(onnx: Vec<u8>, yml: &str) -> Result<Self, OcrError> {
        let (name, params) = parse_det_meta(yml);
        let native = crate::native::try_load_det(&onnx);
        let backend = StandaloneBackend::load(&name, onnx, native)?;
        Ok(Detector { backend, name, thresh: params.thresh, box_thresh: params.box_thresh, unclip_ratio: params.unclip_ratio })
    }

    pub fn load(dir: &Path) -> Result<Self, OcrError> {
        let (onnx, yml) = read_dir(dir)?;
        Self::from_bytes(onnx, &yml)
    }

    fn params(&self) -> DetParams {
        DetParams { thresh: self.thresh, box_thresh: self.box_thresh, unclip_ratio: self.unclip_ratio }
    }

    fn into_engine(self) -> EngineDetector {
        let params = self.params();
        EngineDetector { backend: self.backend.into_engine(), name: self.name, params }
    }
}

impl EngineDetector {
    fn from_bytes(onnx: Vec<u8>, yml: &str) -> Result<Self, OcrError> {
        let (name, params) = parse_det_meta(yml);
        let native = crate::native::try_load_det(&onnx);
        let backend = EngineBackend::load(&name, onnx, native)?;
        Ok(Self { backend, name, params })
    }

    fn load(dir: &Path) -> Result<Self, OcrError> {
        let (onnx, yml) = read_dir(dir)?;
        Self::from_bytes(onnx, &yml)
    }
}

impl Recognizer {
    pub fn from_bytes(onnx: Vec<u8>, yml: &str, languages: &[&str]) -> Result<Self, OcrError> {
        let meta = parse_rec_meta(yml, languages)?;
        let native = crate::native::try_load_rec(&onnx).filter(|m| m.num_classes() == meta.chars.len());
        let backend = StandaloneBackend::load(&meta.name, onnx, native)?;
        Ok(Recognizer { backend, name: meta.name, chars: meta.chars, languages: meta.languages, rtl: meta.rtl })
    }

    pub fn load(dir: &Path, languages: &[&str]) -> Result<Self, OcrError> {
        let (onnx, yml) = read_dir(dir)?;
        Self::from_bytes(onnx, &yml, languages)
    }

    fn meta_ref(&self) -> RecMetaRef<'_> {
        RecMetaRef { name: &self.name, chars: &self.chars, rtl: self.rtl }
    }

    fn into_engine(self) -> EngineRecognizer {
        EngineRecognizer {
            backend: self.backend.into_engine(),
            meta: RecMeta { name: self.name, chars: self.chars, languages: self.languages, rtl: self.rtl },
        }
    }
}

impl EngineRecognizer {
    fn from_bytes(onnx: Vec<u8>, yml: &str, languages: &[&str]) -> Result<Self, OcrError> {
        let meta = parse_rec_meta(yml, languages)?;
        let native = crate::native::try_load_rec(&onnx).filter(|m| m.num_classes() == meta.chars.len());
        let backend = EngineBackend::load(&meta.name, onnx, native)?;
        Ok(Self { backend, meta })
    }

    fn load(dir: &Path, languages: &[&str]) -> Result<Self, OcrError> {
        let (onnx, yml) = read_dir(dir)?;
        Self::from_bytes(onnx, &yml, languages)
    }
}

impl Orientation {
    pub fn from_bytes(onnx: Vec<u8>) -> Result<Self, OcrError> {
        Ok(Orientation { model: Model::load(onnx).map_err(model_err)? })
    }
    pub fn load(dir: &Path) -> Result<Self, OcrError> {
        Self::from_bytes(std::fs::read(dir.join("inference.onnx")).map_err(model_err)?)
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
    /// Lines per recognition batch.
    pub rec_batch: usize,
    /// Inference threads. `None` selects the backend's default. Set it lower before the first
    /// request to leave room for the UI while OCR runs in the background.
    pub threads: Option<usize>,
}

impl Default for PaddleConfig {
    fn default() -> Self {
        PaddleConfig { det_max_side_fast: 1280, det_max_side_accurate: 2048, rec_batch: 6, threads: None }
    }
}

/// Platform default thread cap for `rten` when `PaddleConfig::threads` is `None`.
fn rten_default_threads() -> Option<usize> {
    // Android: two. rten's default there is every core, a phone's little ones too, and its scans
    // read each page in the background as the next is taken: a page took 45-50% more CPU on 9
    // threads (the Pixel 8a's cores) than on 2, for an answer no one waits for (the owner's
    // Pixel 8a grew hot scanning; reading the words is most of a page's work).
    // Many-core hosts: cap the per-engine pool at 16 so background page OCR does not spawn
    // dozens of persistent inference threads and per-thread allocator arenas, and so dropping
    // an idle engine releases its pool.
    if cfg!(target_os = "android") {
        Some(2)
    } else if cfg!(target_arch = "wasm32") {
        None
    } else {
        std::thread::available_parallelism().ok().map(|n| n.get()).filter(|&n| n > 16).map(|_| 16)
    }
}

#[derive(Default)]
struct DetWorkspace {
    arena: DetArena,
    active: Vec<u8>,
}

impl DetWorkspace {
    fn trim_outliers(&mut self) {
        self.arena.trim_outliers();
        if self.active.capacity() > 4_194_304 { self.active = Vec::new(); }
    }
}

/// The PP-OCR engine: one detector, a default recogniser, optional
/// script-specific recognisers and an optional page orientation classifier.
pub struct PaddleEngine {
    det: EngineDetector,
    rec: EngineRecognizer,
    fast: Option<(EngineDetector, EngineRecognizer)>,
    extra: Vec<EngineRecognizer>,
    ori: Option<Orientation>,
    pub config: PaddleConfig,
    pool: OnceLock<Option<Arc<ThreadPool>>>,
    native_pool: OnceLock<Arc<EnginePool>>,
    det_workspace: Mutex<DetWorkspace>,
    rec_arenas: Mutex<Vec<RecArena>>,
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
    fn from_parts(det: EngineDetector, rec: EngineRecognizer) -> Self {
        PaddleEngine {
            det, rec, fast: None, extra: Vec::new(), ori: None, config: PaddleConfig::default(),
            pool: OnceLock::new(), native_pool: OnceLock::new(),
            det_workspace: Mutex::default(), rec_arenas: Mutex::default(),
        }
    }

    pub fn new(det: Detector, rec: Recognizer) -> Self {
        Self::from_parts(det.into_engine(), rec.into_engine())
    }

    /// Load `<root>/<det>` and `<root>/<rec>`.
    pub fn load(root: &Path, det: &str, rec: &str) -> Result<Self, OcrError> {
        Ok(Self::from_parts(EngineDetector::load(&root.join(det))?, EngineRecognizer::load(&root.join(rec), &[])?))
    }

    /// An engine from the models' bytes and YAML (the browser fetches them; no filesystem).
    pub fn from_model_bytes(det_onnx: Vec<u8>, det_yml: &str, rec_onnx: Vec<u8>, rec_yml: &str) -> Result<Self, OcrError> {
        Ok(Self::from_parts(EngineDetector::from_bytes(det_onnx, det_yml)?, EngineRecognizer::from_bytes(rec_onnx, rec_yml, &[])?))
    }

    /// The default model set from a models directory: the first available of
    /// [`DEFAULT_DET`]/[`DEFAULT_REC`], plus Arabic and orientation if present.
    pub fn from_models_dir(root: &Path) -> Result<Self, OcrError> {
        let find = |names: &[&str]| names.iter().map(|n| root.join(n)).find(|p| p.join("inference.onnx").exists());
        let det = find(DEFAULT_DET).ok_or_else(|| OcrError::NoEngine(format!("no detection model in {}", root.display())))?;
        let rec = find(DEFAULT_REC).ok_or_else(|| OcrError::NoEngine(format!("no recognition model in {}", root.display())))?;
        let mut e = Self::from_parts(EngineDetector::load(&det)?, EngineRecognizer::load(&rec, &[])?);
        for (name, langs) in EXTRA_RECS {
            if root.join(name).join("inference.onnx").exists() {
                e.extra.push(EngineRecognizer::load(&root.join(name), langs)?);
            }
        }
        if root.join(FAST_DET).join("inference.onnx").exists() && root.join(FAST_REC).join("inference.onnx").exists() {
            e.fast = Some((EngineDetector::load(&root.join(FAST_DET))?, EngineRecognizer::load(&root.join(FAST_REC), &[])?));
        }
        if root.join(ORIENTATION).join("inference.onnx").exists() {
            e.ori = Some(Orientation::load(&root.join(ORIENTATION))?);
        }
        Ok(e)
    }

    /// Use these models for `Quality::Fast`.
    pub fn with_fast(mut self, det: Detector, rec: Recognizer) -> Self {
        self.set_fast(det, rec);
        self
    }

    /// Add a recogniser for specific languages (e.g. Arabic).
    pub fn with_recognizer(mut self, rec: Recognizer) -> Self {
        self.push_recognizer(rec);
        self
    }

    pub fn with_orientation(mut self, ori: Orientation) -> Self {
        self.ori = Some(ori);
        self
    }

    /// Add a recogniser for specific languages, in place (`with_recognizer` for a builder).
    pub fn push_recognizer(&mut self, rec: Recognizer) {
        self.extra.push(rec.into_engine());
    }

    /// Use these models for `Quality::Fast`, in place.
    pub fn set_fast(&mut self, det: Detector, rec: Recognizer) {
        self.fast = Some((det.into_engine(), rec.into_engine()));
    }

    /// Add the page orientation classifier, in place.
    pub fn set_orientation(&mut self, ori: Orientation) {
        self.ori = Some(ori);
    }

    fn run_options(&self) -> Option<RunOptions> {
        let pool = self.pool.get_or_init(|| self.config.threads.or_else(rten_default_threads).map(|n| Arc::new(ThreadPool::with_num_threads(n.max(1)))));
        pool.as_ref().map(|p| RunOptions::default().with_thread_pool(Some(p.clone())))
    }

    fn native_pool(&self) -> &EnginePool {
        self.native_pool.get_or_init(|| {
            let n = self.config.threads.unwrap_or_else(crate::native::physical_cores);
            Arc::new(EnginePool::new(n.max(1)))
        }).as_ref()
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn active_native_pool(&self) -> Option<&EnginePool> {
        self.native_pool.get().map(Arc::as_ref)
    }

    fn pick_rec<'a>(&'a self, default: &'a EngineRecognizer, langs: &[String]) -> &'a EngineRecognizer {
        for l in langs {
            let primary = l.split(['-', '_']).next().unwrap_or("").to_ascii_lowercase();
            if let Some(r) = self.extra.iter().find(|r| r.meta.languages.contains(&primary)) {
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
    fn resolve_models<'a>(&'a self, options: &OcrOptions) -> (&'a EngineDetector, &'a EngineRecognizer, u32) {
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
        let rgb = image.resize_rgb(rw, rh);
        let (ox, oy) = ((rw - 224) / 2, (rh - 224) / 2);
        let mut data = vec![0f32; 3 * 224 * 224];
        for y in 0..224usize {
            for x in 0..224usize {
                let p = rgb[(y + oy as usize) * rw as usize + x + ox as usize];
                let bgr = [p[2] as usize, p[1] as usize, p[0] as usize];
                for c in 0..3 {
                    data[c * 224 * 224 + y * 224 + x] = IMAGENET_BGR_LUT[c][bgr[c]];
                }
            }
        }
        let input = NdTensor::from_data([1, 3, 224, 224], data);
        let out = ori.model.run_one(input.view().into(), self.run_options()).map_err(model_err)?;
        let out: NdTensor<f32, 2> = out.try_into().map_err(|_| OcrError::Model("orientation output".into()))?;
        let probs: Vec<f32> = out.iter().copied().collect();
        let (best, p) = probs.iter().enumerate().fold((0, f32::MIN), |a, (i, &p)| if p > a.1 { (i, p) } else { a });
        // Label k means the content is rotated k*90 degrees clockwise.
        Ok(((best as u32) % 4, p))
    }
}

impl Engine for PaddleEngine {
    fn id(&self) -> &str { "paddle" }
    fn name(&self) -> String { format!("paddle:{}+{}", self.det.name, self.rec.meta.name) }

    fn name_for(&self, options: &OcrOptions) -> String {
        let (det, rec, _) = self.resolve_models(options);
        format!("paddle:{}+{}", det.name, rec.meta.name)
    }

    fn supports(&self, languages: &[String]) -> bool {
        // The default model reads Latin-script languages, Chinese and
        // Japanese; extra recognisers add other scripts.
        languages.iter().all(|l| {
            let p = l.split(['-', '_']).next().unwrap_or("").to_ascii_lowercase();
            !NEEDS_EXTRA.contains(&p.as_str()) || self.extra.iter().any(|r| r.meta.languages.contains(&p))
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

    fn as_any(&self) -> Option<&dyn std::any::Any> {
        Some(self)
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
    pub fn box_count(&self) -> usize { self.boxes.len() }
    pub fn is_empty(&self) -> bool { self.boxes.is_empty() }
    pub fn engine_name(&self) -> &str { &self.engine_name }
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
        let (size, sx, sy) = DetSize::for_image(img, max_side)?;
        let regions = match &det.backend {
            EngineBackend::Native(native) => {
                let mut ws_guard = self.det_workspace.lock().unwrap_or_else(|e| e.into_inner());
                cancel.check()?;
                let pool = self.native_pool();
                let ws = &mut *ws_guard;
                let prob = native.run(pool, img, size, &mut ws.arena);
                if cancel.is_cancelled() {
                    ws.trim_outliers();
                    return Err(OcrError::Cancelled);
                }
                let res = db_postprocess_with_buf(prob, size, det.params, Some(pool), &mut ws.active);
                ws.trim_outliers();
                res
            }
            EngineBackend::Rten(model) => detect_rten(det.params, model, img, size, self.run_options())?,
        };
        let mut boxes: Vec<(Strip, f32)> = regions.into_iter().map(|(q, s)| (q.map(|p| Point::new(p.x * sx, p.y * sy)), s)).collect();
        if verify && !boxes.is_empty() {
            let mut idx: Vec<usize> = (0..boxes.len()).collect();
            idx.sort_by(|&a, &b| boxes[b].0.length().partial_cmp(&boxes[a].0.length()).unwrap());
            idx.truncate(8);
            let sample: Vec<(Strip, f32)> = idx.iter().map(|&i| boxes[i].clone()).collect();
            let flipped: Vec<(Strip, f32)> = sample.iter().map(|(s, sc)| (s.flipped(), *sc)).collect();
            let conf = |ls: Vec<RawLine>| ls.iter().map(|l| l.confidence).sum::<f32>() / sample.len() as f32;
            let a = conf(self.read_lines_internal(rec, img, &sample, cancel)?);
            let b = conf(self.read_lines_internal(rec, img, &flipped, cancel)?);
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

    fn read_lines_internal(&self, rec: &EngineRecognizer, img: ImageRef<'_>, boxes: &[(Strip, f32)], cancel: &CancelToken) -> Result<Vec<RawLine>, OcrError> {
        if boxes.is_empty() { return Ok(Vec::new()); }
        match &rec.backend {
            EngineBackend::Native(native) => {
                let mut arena = self.rec_arenas.lock().unwrap_or_else(|e| e.into_inner()).pop().unwrap_or_default();
                let res = read_lines_native(rec.meta.as_ref(), native, img, boxes, self.config.rec_batch, self.native_pool(), &mut arena, cancel);
                arena.trim_outliers();
                let mut guard = self.rec_arenas.lock().unwrap_or_else(|e| e.into_inner());
                if guard.len() < 2 { guard.push(arena); }
                res
            }
            EngineBackend::Rten(model) => read_lines_rten(rec.meta.as_ref(), model, img, boxes, self.config.rec_batch, self.run_options(), cancel),
        }
    }

    /// Recognise the lines [`PaddleEngine::detect_page`] found.
    pub fn recognize_detected(&self, image: ImageRef<'_>, detected: &DetectedPage, options: &OcrOptions, cancel: &CancelToken) -> Result<Vec<RawLine>, OcrError> {
        let (_, rec, _) = self.resolve_models(options);
        let img = detected.rotated.as_ref().map(|o| o.as_ref()).unwrap_or(image);
        cancel.check()?;
        let mut lines = self.read_lines_internal(rec, img, &detected.boxes, cancel)?;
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
}

// ---------- detection ----------

/// Ribbon for a curved region: the band's centre and thickness in slices
/// along the line, expanded by the unclip distance `d`.
#[inline(never)]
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

#[cold]
#[inline(never)]
fn detect_rten(params: DetParams, model: &Model, img: ImageRef<'_>, size: DetSize, run: Option<RunOptions>) -> Result<Vec<(Strip, f32)>, OcrError> {
    let (nw, nh) = (size.w(), size.h());
    let rgb = img.resize_rgb(nw as u32, nh as u32);
    let plane = nw * nh;
    let mut data = vec![0f32; 3 * plane];
    for (i, p) in rgb.iter().enumerate() {
        let bgr = [p[2] as usize, p[1] as usize, p[0] as usize];
        for c in 0..3 {
            data[c * plane + i] = IMAGENET_BGR_LUT[c][bgr[c]];
        }
    }
    let input = NdTensor::from_data([1, 3, nh, nw], data);
    let out = model.run_one(input.view().into(), run).map_err(model_err)?;
    let prob: NdTensor<f32, 4> = out.try_into().map_err(|_| OcrError::Model("detection output".into()))?;
    if prob.shape() != [1, 1, nh, nw] {
        return Err(OcrError::Model(format!("expected detection output [1, 1, {nh}, {nw}], got {:?}", prob.shape())));
    }
    let data: std::borrow::Cow<'_, [f32]> = match prob.data() {
        Some(slice) => std::borrow::Cow::Borrowed(slice),
        None => std::borrow::Cow::Owned(prob.iter().copied().collect()),
    };
    Ok(db_postprocess_with_buf(&data, size, params, None, &mut Vec::new()))
}

/// Run text detection; returns line quads (text frame) and scores in image pixels.
pub fn detect(det: &Detector, img: ImageRef<'_>, max_side: u32, run: Option<RunOptions>) -> Result<Vec<(Strip, f32)>, OcrError> {
    let (size, sx, sy) = DetSize::for_image(img, max_side)?;
    let params = det.params();
    let regions = match &det.backend {
        StandaloneBackend::Native(native, _) if run.is_none() => {
            let pool = EnginePool::new(crate::native::physical_cores());
            let mut ws = DetWorkspace::default();
            let prob = native.run(&pool, img, size, &mut ws.arena);
            db_postprocess_with_buf(prob, size, params, Some(&pool), &mut ws.active)
        }
        backend => detect_rten(params, backend.rten()?, img, size, run)?,
    };
    Ok(regions.into_iter().map(|(q, s)| (q.map(|p| Point::new(p.x * sx, p.y * sy)), s)).collect())
}

fn cross(o: (f32, f32), a: (f32, f32), b: (f32, f32)) -> f32 {
    (a.0 - o.0) * (b.1 - o.1) - (a.1 - o.1) * (b.0 - o.0)
}

pub(crate) fn convex_hull(pts: &mut Vec<(f32, f32)>) -> Vec<(f32, f32)> {
    pts.sort_by(|a, b| a.partial_cmp(b).unwrap());
    pts.dedup();
    if pts.len() < 3 {
        return pts.clone();
    }
    let mut lower: Vec<(f32, f32)> = Vec::new();
    for &p in pts.iter() {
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
pub(crate) struct Region {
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

/// Compute convex hull and min-area rect directly from per-row `[x_min(y), x_max(y)]` extremes
/// (mathematically identical to pushing all 4 corners of every edge pixel, with ~20x fewer points).
#[inline(never)]
fn region_from_row_ext(pixels: Vec<usize>, row_ext: &mut [(u32, u32)], y_min: usize, y_max: usize, pts: &mut Vec<(f32, f32)>) -> Option<Region> {
    pts.clear();
    let keep = pixels.len() >= 4;
    for (dy, slot) in row_ext[y_min..=y_max].iter_mut().enumerate() {
        let (lo, hi) = std::mem::replace(slot, (u32::MAX, 0));
        if keep && lo <= hi {
            let (y, x0, x1) = ((y_min + dy) as f32, lo as f32, (hi + 1) as f32);
            pts.extend([(x0, y), (x1, y), (x0, y + 1.0), (x1, y + 1.0)]);
        }
    }
    let hull = keep.then(|| convex_hull(pts)).filter(|h| h.len() >= 3)?;
    let (c, u, eu, ev) = min_area_rect(&hull);
    Some(Region { pixels, c, u, eu, ev })
}

pub(crate) fn region_from_pixels_fast(pixels: Vec<usize>, w: usize, row_ext: &mut [(u32, u32)], pts: &mut Vec<(f32, f32)>) -> Option<Region> {
    if pixels.len() < 4 { return None; }
    let (mut y_min, mut y_max) = (usize::MAX, 0usize);
    for &i in &pixels {
        let (x, y) = ((i % w) as u32, i / w);
        (y_min, y_max) = (y_min.min(y), y_max.max(y));
        let slot = &mut row_ext[y];
        (slot.0, slot.1) = (slot.0.min(x), slot.1.max(x));
    }
    region_from_row_ext(pixels, row_ext, y_min, y_max, pts)
}

/// Split a region that holds several text lines touching somewhere (blurred
/// photos, tight leading). Cut it into slices along the line direction; in
/// each slice the lines show up as separate runs across it. Pixels are then
/// assigned to the nearest run, tracked from slice to slice.
#[inline(never)]
fn split_region(r: Region, w: usize, row_ext: &mut [(u32, u32)], pts: &mut Vec<(f32, f32)>) -> Vec<Region> {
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
    for &i in &r.pixels {
        let (a, b) = ab(i);
        let cs = centres[slice_of(a)];
        let g = (0..m).min_by(|&x, &y| (cs[x] - b).abs().partial_cmp(&(cs[y] - b).abs()).unwrap()).unwrap();
        groups[g].push(i);
    }
    let mut out = Vec::new();
    for g in groups {
        if let Some(sub) = region_from_pixels_fast(g, w, row_ext, pts) {
            out.push(sub);
        }
    }
    out
}

/// Exact scalar oracle for mean probability inside a convex quad `q0`.
#[inline(never)]
pub(crate) fn quad_mean_score_scalar(prob: &[f32], w: usize, h: usize, q0: &Quad) -> (f32, u32) {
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
    (if n > 0 { sum / n as f32 } else { 0.0 }, n)
}

struct QuadEdges { lo: [(f64, f64, f64); 4], n_lo: usize, hi: [(f64, f64, f64); 4], n_hi: usize }

#[inline(never)]
fn classify_quad_edges(p: &[Point; 4], sign: f64, tol: f64, y0: &mut usize, y1: &mut usize) -> QuadEdges {
    let (mut lo, mut hi, mut n_lo, mut n_hi) = ([(0.0, 0.0, 0.0); 4], [(0.0, 0.0, 0.0); 4], 0, 0);
    for i in 0..4 {
        let (a, bp) = (p[i], p[(i + 1) & 3]);
        let (ax, ay, dx, dy) = (a.x as f64, a.y as f64, (bp.x - a.x) as f64 * sign, (bp.y - a.y) as f64 * sign);
        if dy.abs() < 1e-6 {
            if dx > 0.0 { let yb = (ay - tol / dx - 0.5).floor(); if yb > *y0 as f64 { *y0 = (yb as usize).min(*y1); } }
            else if dx < 0.0 { let yb = (ay - tol / dx - 0.5).ceil() + 1.0; if yb < *y1 as f64 { *y1 = (yb.max(0.0) as usize).max(*y0); } }
        } else if dy > 0.0 { hi[n_hi] = (ax, ay, dx / dy); n_hi += 1; } else { lo[n_lo] = (ax, ay, dx / dy); n_lo += 1; }
    }
    QuadEdges { lo, n_lo, hi, n_hi }
}

/// Analytical scanline mean probability inside a convex quad `q0`: pre-classifies the 4 edge
/// half-planes, solves `[rx_lo, rx_hi)`, refines endpoints against `q0.contains`, and sums in order.
#[inline(never)]
pub(crate) fn quad_mean_score(prob: &[f32], w: usize, h: usize, q0: &Quad) -> (f32, u32) {
    let b = q0.bounds();
    let (x0, mut y0) = (b.x.max(0.0) as usize, b.y.max(0.0) as usize);
    let (x1, mut y1) = ((b.right().ceil() as usize).min(w), (b.bottom().ceil() as usize).min(h));
    if x0 >= x1 || y0 >= y1 { return (0.0, 0); }
    let p = &q0.0;
    let area2 = (p[2].x - p[0].x) as f64 * (p[3].y - p[1].y) as f64 - (p[2].y - p[0].y) as f64 * (p[3].x - p[1].x) as f64;
    if area2.abs() < 1e-9 { return quad_mean_score_scalar(prob, w, h, q0); }
    let tol = 1e-6 * (b.width as f64).max((x1 - x0) as f64) + 1e-3;
    let QuadEdges { lo, n_lo, hi, n_hi } = classify_quad_edges(p, area2.signum(), tol, &mut y0, &mut y1);
    let (mut sum, mut n) = (0.0f32, 0u32);
    for y in y0..y1 {
        let py_f = y as f32 + 0.5;
        let (py, mut f_lo, mut f_hi) = (py_f as f64, x0 as f64, x1 as f64);
        for &(ax, ay, m) in &lo[..n_lo] { f_lo = f_lo.max(ax + (py - ay) * m); }
        for &(ax, ay, m) in &hi[..n_hi] { f_hi = f_hi.min(ax + (py - ay) * m); }
        if f_lo > f_hi + 1.0 { continue; }
        let has = |x: usize| q0.contains(Point::new(x as f32 + 0.5, py_f));
        let mut rx_hi = ((f_hi - 0.5).ceil().max(x0 as f64) as usize + 1).min(x1);
        let mut rx_lo = ((f_lo - 0.5).floor().max(x0 as f64) as usize).min(rx_hi);
        while rx_lo > x0 && has(rx_lo - 1) { rx_lo -= 1; }
        while rx_lo < rx_hi && !has(rx_lo) { rx_lo += 1; }
        while rx_hi < x1 && has(rx_hi) { rx_hi += 1; }
        while rx_hi > rx_lo && !has(rx_hi - 1) { rx_hi -= 1; }
        for &v in &prob[y * w + rx_lo..y * w + rx_hi] { sum += v; }
        n += (rx_hi - rx_lo) as u32;
    }
    (if n > 0 { sum / n as f32 } else { 0.0 }, n)
}

#[inline(never)]
fn db_postprocess_with_buf(prob: &[f32], size: DetSize, params: DetParams, pool: Option<&EnginePool>, active: &mut Vec<u8>) -> Vec<(Strip, f32)> {
    let (w, h) = (size.w(), size.h());
    let n = w * h;
    assert_eq!(prob.len(), n);
    active.resize(n, 0);
    let par_pool = pool.filter(|p| p.num_threads() > 1 && n >= 65_536);
    let chunk = par_pool.map_or(n, |p| (n.div_ceil(p.num_threads() * 2).div_ceil(64) * 64).max(16_384));
    let act_addr = active.as_mut_ptr() as usize;
    crate::native::par_or_single(par_pool, n.div_ceil(chunk), |_tid, ci| {
        let (start, len) = (ci * chunk, (n - ci * chunk).min(chunk));
        let dst = unsafe { std::slice::from_raw_parts_mut((act_addr as *mut u8).add(start), len) };
        crate::simd_img::gt_mask_f32(&prob[start..start + len], params.thresh, dst);
    });
    let (mut row_ext, mut regions, mut stack, mut pixels, mut pts, mut cursor) = (vec![(u32::MAX, 0u32); h], Vec::new(), Vec::new(), Vec::new(), Vec::new(), 0usize);
    loop {
        let start = crate::simd_img::find_next_nonzero_u8(active, cursor);
        if start >= n { break; }
        cursor = start + 1;
        let (mut y_min, mut y_max) = (usize::MAX, 0usize);
        flood_component_8(active, w, h, start, &mut stack, |x, y, i| {
            pixels.push(i);
            (y_min, y_max) = (y_min.min(y), y_max.max(y));
            let slot = &mut row_ext[y];
            (slot.0, slot.1) = (slot.0.min(x as u32), slot.1.max(x as u32));
        });
        if let Some(r) = region_from_row_ext(std::mem::take(&mut pixels), &mut row_ext, y_min, y_max, &mut pts) {
            regions.push(r);
        }
    }
    let mut split = Vec::with_capacity(regions.len());
    for r in regions { split.extend(split_region(r, w, &mut row_ext, &mut pts)); }
    let mut out = Vec::new();
    for r in split {
        let Region { c, u, eu, ev, .. } = r;
        if eu.min(ev) < 2.0 {
            continue;
        }
        let q0 = rect_to_quad(c, u, eu, ev);
        // A long region much thicker than its pixel band is a curved line.
        // Its rectangle is mostly background, so score its own pixels.
        let (len, th) = r.dims();
        let band = r.pixels.len() as f32 / len.max(1.0);
        let horizontal = (q0.0[1].x - q0.0[0].x).abs() >= (q0.0[1].y - q0.0[0].y).abs();
        let curved = horizontal && len > 10.0 * band && th > 1.3 * band + 2.0;
        let score = if curved {
            r.pixels.iter().map(|&i| prob[i]).sum::<f32>() / r.pixels.len() as f32
        } else {
            quad_mean_score(prob, w, h, &q0).0
        };
        if score < params.box_thresh {
            continue;
        }
        if curved {
            let d = len * band * params.unclip_ratio / (2.0 * (len + band));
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
        let d = eu * ev * params.unclip_ratio / (2.0 * (eu + ev));
        let (eu, ev) = (eu + 2.0 * d, ev + 2.0 * d);
        if eu.min(ev) < 5.0 {
            continue;
        }
        out.push((Strip::from_quad(rect_to_quad(c, u, eu, ev)), score));
    }
    out
}

// ---------- recognition ----------

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn read_lines_native(meta: RecMetaRef<'_>, native: &NativeRecModel, img: ImageRef<'_>, boxes: &[(Strip, f32)], batch: usize, pool: &EnginePool, arena: &mut RecArena, cancel: &CancelToken) -> Result<Vec<RawLine>, OcrError> {
    if boxes.is_empty() { return Ok(Vec::new()); }
    cancel.check()?;
    let plan = RecBatchPlan::new(boxes, batch);
    let page = native.recognize_page(pool, img, &plan, arena, cancel)?;
    let mut out = Vec::with_capacity(plan.len());
    for (i, line) in plan.lines().iter().enumerate() {
        let (tlen, tokens) = page.line_tokens(i);
        let step = line.padded_width() as f32 / tlen as f32 / line.width() as f32;
        if let Some(decoded) = decode_line_from(meta, tokens, meta.chars.len(), step, line.strip) { out.push(decoded); }
    }
    Ok(out)
}

fn read_lines_rten(meta: RecMetaRef<'_>, model: &Model, img: ImageRef<'_>, boxes: &[(Strip, f32)], batch: usize, run: Option<RunOptions>, cancel: &CancelToken) -> Result<Vec<RawLine>, OcrError> {
    use rayon::prelude::*;
    let plan = RecBatchPlan::new(boxes, batch);
    let chunks = plan.chunk_slices();
    // Batches run concurrently; each model run is itself multi-threaded, and
    // overlapping them keeps all cores busy.
    let decoded: Vec<Vec<(usize, Option<RawLine>)>> = chunks
        .par_iter()
        .map(|chunk| read_chunk(meta, model, img, &plan, chunk, run.clone(), cancel))
        .collect::<Result<_, _>>()?;
    let mut results: Vec<Option<RawLine>> = (0..boxes.len()).map(|_| None).collect();
    for (i, l) in decoded.into_iter().flatten() {
        results[i] = l;
    }
    Ok(results.into_iter().flatten().collect())
}

/// Recognise each detected line.
pub fn read_lines(rec: &Recognizer, img: ImageRef<'_>, boxes: &[(Strip, f32)], batch: usize, run: Option<RunOptions>, cancel: &CancelToken) -> Result<Vec<RawLine>, OcrError> {
    if boxes.is_empty() {
        return Ok(Vec::new());
    }
    cancel.check()?;
    let meta = rec.meta_ref();
    if let StandaloneBackend::Native(native, _) = &rec.backend && run.is_none() {
        let pool = EnginePool::new(crate::native::physical_cores());
        let mut arena = RecArena::default();
        return read_lines_native(meta, native, img, boxes, batch, &pool, &mut arena, cancel);
    }
    read_lines_rten(meta, rec.backend.rten()?, img, boxes, batch, run, cancel)
}

fn read_chunk(meta: RecMetaRef<'_>, model: &Model, img: ImageRef<'_>, plan: &RecBatchPlan<'_>, chunk: &[usize], run: Option<RunOptions>, cancel: &CancelToken) -> Result<Vec<(usize, Option<RawLine>)>, OcrError> {
    use rayon::prelude::*;
    let mut results = Vec::with_capacity(chunk.len());
    {
        cancel.check()?;
        let lines = plan.lines();
        let bw = lines[*chunk.last().unwrap()].padded_width();
        let item = 3 * REC_H * bw;
        let mut data = vec![0f32; chunk.len() * item];
        data.par_chunks_mut(item).zip(chunk.par_iter()).for_each(|(buf, &i)| {
            let line = &lines[i];
            let (q, wi) = (line.strip, line.width());
            let k = rec_supersample_k(q.thickness());
            let plane = REC_H * bw;
            for v in 0..REC_H {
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
                    let n = (k * k) as f32;
                    let bgr = [acc[2] / n, acc[1] / n, acc[0] / n];
                    for c in 0..3 {
                        buf[c * plane + v * bw + u] = (bgr[c] / 255.0 - 0.5) / 0.5;
                    }
                }
            }
        });
        let input = NdTensor::from_data([chunk.len(), 3, REC_H, bw], data);
        let out = model.run_one(input.view().into(), run).map_err(model_err)?;
        let out: NdTensor<f32, 3> = out.try_into().map_err(|_| OcrError::Model("recognition output".into()))?;
        let [rows, tlen, clen] = out.shape();
        if rows != chunk.len() || tlen == 0 {
            return Err(OcrError::Model(format!("invalid recognition output {:?}", out.shape())));
        }
        if clen != meta.chars.len() {
            return Err(OcrError::Model(format!("{}: {} classes but {} characters", meta.name, clen, meta.chars.len())));
        }
        let flat: std::borrow::Cow<'_, [f32]> = match out.data() {
            Some(slice) => std::borrow::Cow::Borrowed(slice),
            None => std::borrow::Cow::Owned(out.iter().copied().collect()),
        };
        for (bi, &i) in chunk.iter().enumerate() {
            let line = &lines[i];
            let probs = &flat[bi * tlen * clen..(bi + 1) * tlen * clen];
            let step = bw as f32 / tlen as f32 / line.width() as f32;
            let tokens = probs.chunks_exact(clen).map(|row| {
                row.iter().enumerate().fold((0, f32::MIN), |a, (k, &p)| if p > a.1 { (k, p) } else { a })
            });
            results.push((i, decode_line_from(meta, tokens, clen, step, line.strip)));
        }
    }
    Ok(results)
}

/// Greedy CTC decode from per-timestep `(class, prob)` tokens into words along the line.
fn decode_line_from(meta: RecMetaRef<'_>, tokens: impl Iterator<Item = (usize, f32)>, clen: usize, step: f32, strip: &Strip) -> Option<RawLine> {
    let mut chars: Vec<(usize, f32, f32)> = Vec::new();
    let mut prev = 0usize;
    for (t, (c, p)) in tokens.enumerate() {
        if c != 0 && c != prev {
            chars.push((c, (t as f32 + 0.5) * step, p));
        }
        prev = c;
    }
    finish_decoded_chars(meta, chars, clen, strip)
}

#[inline(never)]
fn finish_decoded_chars(meta: RecMetaRef<'_>, chars: Vec<(usize, f32, f32)>, clen: usize, strip: &Strip) -> Option<RawLine> {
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
        let text: String = cur.iter().map(|c| meta.chars[c.0].as_str()).collect();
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
        let is_c = meta.chars[ch.0].chars().next().is_some_and(is_cjk);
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
    if meta.rtl {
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
