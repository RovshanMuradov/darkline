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

enum Backend<N> {
    Native(Box<N>, Option<Box<StandaloneModel>>),
    Rten(Box<Model>),
}

impl<N> Backend<N> {
    fn load(name: &str, onnx: Vec<u8>, native: Option<N>) -> Result<Self, OcrError> {
        if std::env::var_os("READER_OCR_TRACE").is_some() {
            let backend = if native.is_some() { "native" } else { "rten" };
            eprintln!("paddle: {name} loaded in {backend}");
        }
        if let Some(model) = native {
            // Only rten can interpret an explicit RunOptions (including its private thread pool).
            // Standalone callers can supply one on any call. PaddleEngine owns its pools instead.
            let load: LoadModel = Box::new(move || Model::load(onnx).map_err(model_err));
            Ok(Self::Native(Box::new(model), Some(Box::new(LazyLock::new(load)))))
        } else {
            Ok(Self::Rten(Box::new(Model::load(onnx).map_err(model_err)?)))
        }
    }

    fn attach(&mut self) {
        if let Self::Native(_, standalone) = self {
            *standalone = None;
        }
    }

    fn rten(&self) -> Result<&Model, OcrError> {
        match self {
            Self::Rten(model) => Ok(model),
            Self::Native(_, Some(lazy)) => LazyLock::force(lazy).as_ref().map_err(Clone::clone),
            Self::Native(_, None) => unreachable!("engine-owned native models use their own pool"),
        }
    }
}

/// A DB text detection model.
pub struct Detector {
    backend: Backend<crate::native::NativeDetModel>,
    pub name: String,
    pub thresh: f32,
    pub box_thresh: f32,
    pub unclip_ratio: f32,
}

/// A CTC text recognition model with its character list.
pub struct Recognizer {
    backend: Backend<crate::native::NativeRecModel>,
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
    pub fn from_bytes(onnx: Vec<u8>, yml: &str) -> Result<Self, OcrError> {
        let name = yaml_value(yml, "model_name").unwrap_or_else(|| "det".into());
        let native = crate::native::try_load_det(&onnx);
        let backend = Backend::load(&name, onnx, native)?;
        let f = |k: &str, d: f32| yaml_value(yml, k).and_then(|v| v.parse().ok()).unwrap_or(d);
        Ok(Detector {
            backend,
            name,
            thresh: f("thresh", 0.3),
            box_thresh: f("box_thresh", 0.6),
            unclip_ratio: f("unclip_ratio", 1.5),
        })
    }

    pub fn load(dir: &Path) -> Result<Self, OcrError> {
        let (onnx, yml) = read_dir(dir)?;
        Self::from_bytes(onnx, &yml)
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
        let native = crate::native::try_load_rec(&onnx).filter(|m| m.num_classes() == chars.len());
        let backend = Backend::load(&name, onnx, native)?;
        let rtl = name.starts_with("arabic");
        Ok(Recognizer { backend, name, chars, languages: languages.iter().map(|s| s.to_string()).collect(), rtl })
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
            std::thread::available_parallelism().ok().map(|n| n.get()).filter(|&n| n > 16).map(|_| 16)
        };
        PaddleConfig { det_max_side_fast: 1280, det_max_side_accurate: 2048, rec_batch: 6, threads }
    }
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
    pool: OnceLock<Option<Arc<ThreadPool>>>,
    native_pool: OnceLock<Arc<crate::native::EnginePool>>,
    det_arena: Mutex<crate::native::DetArena>,
    rec_arenas: Mutex<Vec<crate::native::RecArena>>,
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
    pub fn new(mut det: Detector, mut rec: Recognizer) -> Self {
        det.backend.attach();
        rec.backend.attach();
        PaddleEngine {
            det,
            rec,
            fast: None,
            extra: Vec::new(),
            ori: None,
            config: PaddleConfig::default(),
            pool: OnceLock::new(),
            native_pool: OnceLock::new(),
            det_arena: Mutex::new(crate::native::DetArena::default()),
            rec_arenas: Mutex::new(Vec::new()),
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
    pub fn push_recognizer(&mut self, mut rec: Recognizer) {
        rec.backend.attach();
        self.extra.push(rec);
    }

    /// Use these models for `Quality::Fast`, in place.
    pub fn set_fast(&mut self, mut det: Detector, mut rec: Recognizer) {
        det.backend.attach();
        rec.backend.attach();
        self.fast = Some((det, rec));
    }

    /// Add the page orientation classifier, in place.
    pub fn set_orientation(&mut self, ori: Orientation) {
        self.ori = Some(ori);
    }

    fn run_options(&self) -> Option<RunOptions> {
        let pool = self.pool.get_or_init(|| self.config.threads.map(|n| Arc::new(ThreadPool::with_num_threads(n.max(1)))));
        pool.as_ref().map(|p| RunOptions::default().with_thread_pool(Some(p.clone())))
    }

    fn native_pool(&self) -> &crate::native::EnginePool {
        let arc = self.native_pool.get_or_init(|| {
            let n = self.config.threads.unwrap_or_else(crate::native::physical_cores);
            Arc::new(crate::native::EnginePool::new(n.max(1)))
        });
        #[cfg(not(target_arch = "wasm32"))]
        crate::native::pool::register_active_pool(arc);
        arc.as_ref()
    }

    fn checkout_rec_arena(&self) -> crate::native::RecArena {
        self.rec_arenas
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .pop()
            .unwrap_or_default()
    }

    fn return_rec_arena(&self, mut arena: crate::native::RecArena) {
        arena.trim_outliers();
        let mut guard = self.rec_arenas.lock().unwrap_or_else(|e| e.into_inner());
        if guard.len() < 2 {
            guard.push(arena);
        }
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
        let rgb = image.resize_rgb(rw, rh);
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
        let out = ori.model.run_one(input.view().into(), self.run_options()).map_err(model_err)?;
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
        let mut boxes = detect_page_lines(det, img, max_side, Some(self), None)?;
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

    fn read_lines_internal(&self, rec: &Recognizer, img: ImageRef<'_>, boxes: &[(Strip, f32)], cancel: &CancelToken) -> Result<Vec<RawLine>, OcrError> {
        match &rec.backend {
            Backend::Native(native, _) => {
                let mut arena = self.checkout_rec_arena();
                let res = read_lines_native(rec, native, img, boxes, self.config.rec_batch, self.native_pool(), &mut arena, cancel);
                self.return_rec_arena(arena);
                res
            }
            Backend::Rten(_) => read_lines(rec, img, boxes, self.config.rec_batch, self.run_options(), cancel),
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

    /// Fast-path accessor for straight 2-rib strips (`(top_left, bot_left, top_right, bot_right)`).
    #[inline]
    pub(crate) fn two_ribs(&self) -> Option<(Point, Point, Point, Point)> {
        if self.ribs.len() == 2 && (self.cum[1] - self.cum[0]) >= 0.999_999 {
            Some((self.ribs[0].0, self.ribs[0].1, self.ribs[1].0, self.ribs[1].1))
        } else {
            None
        }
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

fn det_input_size(img: ImageRef<'_>, max_side: u32) -> Result<(usize, usize, f32, f32), OcrError> {
    let (w, h) = (img.width() as f32, img.height() as f32);
    let long = w.max(h);
    let mut scale = (max_side as f32 / long).min(2.0);
    if long * scale < 736.0 {
        scale = (736.0 / long).min(2.0);
    }
    let nw = (((w * scale) / 32.0).round() as usize).max(1).saturating_mul(32);
    let nh = (((h * scale) / 32.0).round() as usize).max(1).saturating_mul(32);
    // The largest spatial tensor has up to 512 channels at quarter resolution.
    let max_pixels = isize::MAX as usize / size_of::<f32>() / (crate::native::blocks::GAP_CHANNELS / 16);
    if nw > max_pixels / nh || nw > u32::MAX as usize || nh > u32::MAX as usize {
        return Err(OcrError::InvalidImage("detection input too large".into()));
    }
    Ok((nw, nh, w / nw as f32, h / nh as f32))
}

fn detect_page_lines(
    det: &Detector,
    img: ImageRef<'_>,
    max_side: u32,
    engine: Option<&PaddleEngine>,
    run: Option<RunOptions>,
) -> Result<Vec<(Strip, f32)>, OcrError> {
    let (nw, nh, sx, sy) = det_input_size(img, max_side)?;
    let regions = match &det.backend {
        Backend::Native(native, _) if run.is_none() => {
            let local;
            let (pool, arena_lock) = if let Some(engine) = engine {
                (engine.native_pool(), &engine.det_arena)
            } else {
                local = (crate::native::EnginePool::new(crate::native::physical_cores()), Mutex::default());
                (&local.0, &local.1)
            };
            let mut arena = arena_lock.lock().unwrap_or_else(|e| e.into_inner());
            let mut active = std::mem::take(&mut arena.active);
            let mut row_ext = std::mem::take(&mut arena.row_ext);
            let prob = native.run(pool, img, nh, nw, &mut arena);
            let res = db_postprocess_with_buf(
                prob,
                nw,
                nh,
                det.thresh,
                det.box_thresh,
                det.unclip_ratio,
                Some(pool),
                &mut active,
                &mut row_ext,
            );
            arena.active = active;
            arena.row_ext = row_ext;
            arena.trim_outliers();
            res
        }
        backend => detect_rten(det, backend.rten()?, img, nw, nh, run.or_else(|| engine.and_then(PaddleEngine::run_options)))?,
    };
    Ok(regions.into_iter().map(|(q, s)| (q.map(|p| Point::new(p.x * sx, p.y * sy)), s)).collect())
}

fn detect_rten(
    det: &Detector,
    model: &Model,
    img: ImageRef<'_>,
    nw: usize,
    nh: usize,
    run: Option<RunOptions>,
) -> Result<Vec<(Strip, f32)>, OcrError> {
    let rgb = img.resize_rgb(nw as u32, nh as u32);
    const MEAN: [f32; 3] = [0.485, 0.456, 0.406];
    const STD: [f32; 3] = [0.229, 0.224, 0.225];
    let plane = nw * nh;
    let mut data = vec![0f32; 3 * plane];
    for (i, p) in rgb.iter().enumerate() {
        let bgr = [p[2], p[1], p[0]];
        for c in 0..3 {
            data[c * plane + i] = (bgr[c] as f32 / 255.0 - MEAN[c]) / STD[c];
        }
    }
    let input = NdTensor::from_data([1, 3, nh, nw], data);
    let out = model.run_one(input.view().into(), run).map_err(model_err)?;
    let prob: NdTensor<f32, 4> = out.try_into().map_err(|_| OcrError::Model("detection output".into()))?;
    if prob.shape() != [1, 1, nh, nw] {
        return Err(OcrError::Model(format!("expected detection output [1, 1, {nh}, {nw}], got {:?}", prob.shape())));
    }
    let contiguous;
    let data = if let Some(slice) = prob.data() {
        slice
    } else {
        contiguous = prob.iter().copied().collect::<Vec<_>>();
        &contiguous
    };
    Ok(db_postprocess(data, nw, nh, det.thresh, det.box_thresh, det.unclip_ratio))
}

/// Run text detection; returns line quads (text frame) and scores in image pixels.
pub fn detect(det: &Detector, img: ImageRef<'_>, max_side: u32, run: Option<RunOptions>) -> Result<Vec<(Strip, f32)>, OcrError> {
    detect_page_lines(det, img, max_side, None, run)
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

/// Compute the exact convex hull and minimum-area rectangle of a pixel set directly from
/// per-row `[x_min(y), x_max(y)]` extremes. Because every horizontal line `Y = k` of the
/// unit-pixel union achieves its min and max `x` at the row extremes of `k` or `k - 1`,
/// the resulting convex hull is mathematically bit-for-bit identical to pushing all 4 corners
/// of every edge pixel, with ~20x fewer points and zero neighbor checks or divisions.
fn region_from_row_ext(
    pixels: Vec<usize>,
    row_ext: &mut [(u32, u32)],
    y_min: usize,
    y_max: usize,
    pts: &mut Vec<(f32, f32)>,
) -> Option<Region> {
    if pixels.len() < 4 {
        for slot in &mut row_ext[y_min..=y_max] {
            *slot = (u32::MAX, 0);
        }
        return None;
    }
    pts.clear();
    for (dy, slot) in row_ext[y_min..=y_max].iter_mut().enumerate() {
        let (lo, hi) = *slot;
        if lo <= hi {
            *slot = (u32::MAX, 0);
            let y = (y_min + dy) as f32;
            let x0 = lo as f32;
            let x1 = (hi + 1) as f32;
            pts.push((x0, y));
            pts.push((x1, y));
            pts.push((x0, y + 1.0));
            pts.push((x1, y + 1.0));
        }
    }
    let hull = convex_hull(pts);
    if hull.len() < 3 {
        return None;
    }
    let (c, u, eu, ev) = min_area_rect(&hull);
    Some(Region { pixels, c, u, eu, ev })
}

pub(crate) fn region_from_pixels_fast(pixels: Vec<usize>, w: usize, row_ext: &mut [(u32, u32)], pts: &mut Vec<(f32, f32)>) -> Option<Region> {
    if pixels.len() < 4 {
        return None;
    }
    let mut y_min = usize::MAX;
    let mut y_max = 0usize;
    for &i in &pixels {
        let x = (i % w) as u32;
        let y = i / w;
        if y < y_min {
            y_min = y;
        }
        if y > y_max {
            y_max = y;
        }
        let slot = &mut row_ext[y];
        if x < slot.0 {
            slot.0 = x;
        }
        if x > slot.1 {
            slot.1 = x;
        }
    }
    region_from_row_ext(pixels, row_ext, y_min, y_max, pts)
}

/// Split a region that holds several text lines touching somewhere (blurred
/// photos, tight leading). Cut it into slices along the line direction; in
/// each slice the lines show up as separate runs across it. Pixels are then
/// assigned to the nearest run, tracked from slice to slice.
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
#[cfg(test)]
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

/// Analytical scanline mean probability inside a convex quad `q0`: solves the 4 edge half-planes
/// per row `y` for the contiguous interval `[rx_lo, rx_hi)`, refines both endpoints against
/// `q0.contains`, and sums pixels in the original order. Reassociating even one row can
/// move a score across the box threshold.
pub(crate) fn quad_mean_score(prob: &[f32], w: usize, h: usize, q0: &Quad) -> (f32, u32) {
    let b = q0.bounds();
    let (x0, y0) = (b.x.max(0.0) as usize, b.y.max(0.0) as usize);
    let (x1, y1) = ((b.right().ceil() as usize).min(w), (b.bottom().ceil() as usize).min(h));
    if x0 >= x1 || y0 >= y1 {
        return (0.0, 0);
    }

    // Determine quad winding from its centroid so all 4 interior half-planes satisfy
    // `dx * (py - ay) - dy * (px - ax) >= 0`.
    let center = q0.center();
    let mut wind = 0.0f64;
    for i in 0..4 {
        let a = q0.0[i];
        let bp = q0.0[(i + 1) % 4];
        let c = (bp.x - a.x) as f64 * (center.y - a.y) as f64 - (bp.y - a.y) as f64 * (center.x - a.x) as f64;
        if c.abs() > wind.abs() {
            wind = c;
        }
    }
    if wind.abs() < 1e-9 {
        // Degenerate zero-area quad: fall back to exact pixel check.
        let (mut sum, mut n) = (0f32, 0u32);
        for y in y0..y1 {
            let py = y as f32 + 0.5;
            let row_off = y * w;
            for x in x0..x1 {
                if q0.contains(Point::new(x as f32 + 0.5, py)) {
                    sum += prob[row_off + x];
                    n += 1;
                }
            }
        }
        return (if n > 0 { sum / n as f32 } else { 0.0 }, n);
    }
    let sign = if wind > 0.0 { 1.0f64 } else { -1.0f64 };
    let mut edges = [(0.0f64, 0.0f64, 0.0f64, 0.0f64); 4];
    for (i, e) in edges.iter_mut().enumerate() {
        let a = q0.0[i];
        let bp = q0.0[(i + 1) % 4];
        *e = (a.x as f64, a.y as f64, (bp.x - a.x) as f64 * sign, (bp.y - a.y) as f64 * sign);
    }

    let x0_f = x0 as f64;
    let x1_f = x1 as f64;
    let span_f = (x1 - x0) as f64;
    let mut sum = 0.0f32;
    let mut n = 0u32;

    for y in y0..y1 {
        let py_f = y as f32 + 0.5;
        let py = py_f as f64;
        let mut f_lo = x0_f;
        let mut f_hi = x1_f;
        let mut empty = false;

        for &(ax, ay, dx, dy) in &edges {
            let lhs_y = dx * (py - ay);
            if dy.abs() < 1e-6 {
                let tol = 1e-6 * span_f + 1e-3;
                if lhs_y < -tol {
                    empty = true;
                    break;
                }
            } else {
                let x_edge = ax + lhs_y / dy;
                if dy > 0.0 {
                    if x_edge < f_hi {
                        f_hi = x_edge;
                    }
                } else if x_edge > f_lo {
                    f_lo = x_edge;
                }
            }
        }
        if empty || f_lo > f_hi + 1.0 {
            continue;
        }

        // Convert continuous `[f_lo, f_hi]` to integer column candidates padded by 1 px and
        // refine both endpoints against `q0.contains` so the included pixel set is 100% identical.
        let mut rx_lo = ((f_lo - 0.5).ceil() as isize - 1).clamp(x0 as isize, x1 as isize) as usize;
        let mut rx_hi = ((f_hi - 0.5).floor() as isize + 2).clamp(x0 as isize, x1 as isize) as usize;
        if rx_lo > rx_hi {
            rx_lo = rx_hi;
        }
        while rx_lo > x0 && q0.contains(Point::new((rx_lo - 1) as f32 + 0.5, py_f)) {
            rx_lo -= 1;
        }
        while rx_lo < rx_hi && !q0.contains(Point::new(rx_lo as f32 + 0.5, py_f)) {
            rx_lo += 1;
        }
        while rx_hi < x1 && q0.contains(Point::new(rx_hi as f32 + 0.5, py_f)) {
            rx_hi += 1;
        }
        while rx_hi > rx_lo && !q0.contains(Point::new((rx_hi - 1) as f32 + 0.5, py_f)) {
            rx_hi -= 1;
        }
        if rx_lo < rx_hi {
            let row_off = y * w;
            for &p in &prob[row_off + rx_lo..row_off + rx_hi] {
                sum += p;
            }
            n += (rx_hi - rx_lo) as u32;
        }
    }

    (if n > 0 { sum / n as f32 } else { 0.0 }, n)
}

/// Fill `active[i] = 0xFF` where `prob[i] > thresh` else `0x00` (AVX2 + scalar oracle).
pub(crate) fn threshold_mask_u8(prob: &[f32], thresh: f32, active: &mut [u8]) {
    assert_eq!(prob.len(), active.len());
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") {
        unsafe { threshold_mask_u8_avx2(prob, thresh, active) };
        return;
    }
    threshold_mask_u8_scalar(prob, thresh, active);
}

pub(crate) fn threshold_mask_u8_scalar(prob: &[f32], thresh: f32, active: &mut [u8]) {
    for (d, &p) in active.iter_mut().zip(prob.iter()) {
        *d = if p > thresh { 0xFF } else { 0 };
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn threshold_mask_u8_avx2(prob: &[f32], thresh: f32, active: &mut [u8]) {
    use std::arch::x86_64::*;
    let n = prob.len();
    let pp = prob.as_ptr();
    let ap = active.as_mut_ptr();
    let vt = _mm256_set1_ps(thresh);
    let mut i = 0usize;
    while i + 16 <= n {
        let c0 = _mm256_castps_si256(_mm256_cmp_ps(unsafe { _mm256_loadu_ps(pp.add(i)) }, vt, _CMP_GT_OQ));
        let c1 = _mm256_castps_si256(_mm256_cmp_ps(unsafe { _mm256_loadu_ps(pp.add(i + 8)) }, vt, _CMP_GT_OQ));
        let p0 = _mm_packs_epi32(_mm256_castsi256_si128(c0), _mm256_extracti128_si256(c0, 1));
        let p1 = _mm_packs_epi32(_mm256_castsi256_si128(c1), _mm256_extracti128_si256(c1, 1));
        let b16 = _mm_packs_epi16(p0, p1);
        unsafe { _mm_storeu_si128(ap.add(i) as *mut __m128i, b16) };
        i += 16;
    }
    while i < n {
        unsafe { *ap.add(i) = if *pp.add(i) > thresh { 0xFF } else { 0 } };
        i += 1;
    }
}

/// Find next index `>= start` where `active[i] != 0` (values are `0x00` or `0xFF`), 32 bytes/step AVX2.
#[inline]
pub(crate) fn next_active_u8(active: &[u8], start: usize) -> Option<usize> {
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") {
        return unsafe { next_active_u8_avx2(active, start) };
    }
    next_active_u8_scalar(active, start)
}

pub(crate) fn next_active_u8_scalar(active: &[u8], mut i: usize) -> Option<usize> {
    let n = active.len();
    while i < n {
        if active[i] != 0 {
            return Some(i);
        }
        i += 1;
    }
    None
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn next_active_u8_avx2(active: &[u8], mut i: usize) -> Option<usize> {
    use std::arch::x86_64::*;
    let n = active.len();
    let ap = active.as_ptr();
    while i + 32 <= n {
        let m = _mm256_movemask_epi8(unsafe { _mm256_loadu_si256(ap.add(i) as *const __m256i) }) as u32;
        if m != 0 {
            return Some(i + m.trailing_zeros() as usize);
        }
        i += 32;
    }
    next_active_u8_scalar(active, i)
}

pub(crate) fn db_postprocess(prob: &[f32], w: usize, h: usize, thresh: f32, box_thresh: f32, unclip: f32) -> Vec<(Strip, f32)> {
    let mut active = Vec::new();
    let mut row_ext = Vec::new();
    db_postprocess_with_buf(prob, w, h, thresh, box_thresh, unclip, None, &mut active, &mut row_ext)
}

#[allow(clippy::too_many_arguments)]
fn db_postprocess_with_buf(
    prob: &[f32],
    w: usize,
    h: usize,
    thresh: f32,
    box_thresh: f32,
    unclip: f32,
    pool: Option<&crate::native::EnginePool>,
    active: &mut Vec<u8>,
    row_ext: &mut Vec<(u32, u32)>,
) -> Vec<(Strip, f32)> {
    let n = w * h;
    assert_eq!(prob.len(), n);
    active.resize(n, 0);
    if let Some(p) = pool
        && p.num_threads() > 1
        && n >= 65536
    {
        let nt = p.num_threads();
        let chunk = (n.div_ceil(nt * 2).div_ceil(64) * 64).max(16384);
        let n_chunks = n.div_ceil(chunk);
        let act_addr = active.as_mut_ptr() as usize;
        p.par_for(n_chunks, |_tid, ci| {
            let start = ci * chunk;
            let len = (n - start).min(chunk);
            let ps = &prob[start..start + len];
            let as_ = unsafe { std::slice::from_raw_parts_mut((act_addr as *mut u8).add(start), len) };
            threshold_mask_u8(ps, thresh, as_);
        });
    } else {
        threshold_mask_u8(prob, thresh, active);
    }
    if row_ext.len() < h {
        row_ext.resize(h, (u32::MAX, 0u32));
    }
    let mut regions = Vec::new();
    let mut stack: Vec<(u32, u32)> = Vec::new();
    let mut pixels = Vec::new();
    let mut pts: Vec<(f32, f32)> = Vec::new();
    let mut cursor = 0usize;
    let act_ptr = active.as_mut_ptr();
    while let Some(start) = next_active_u8(active, cursor) {
        cursor = start + 1;
        unsafe { *act_ptr.add(start) = 0 };
        let sx = (start % w) as u32;
        let sy = (start / w) as u32;
        stack.push((sx, sy));
        let mut y_min = sy as usize;
        let mut y_max = sy as usize;
        while let Some((xu, yu)) = stack.pop() {
            let x = xu as usize;
            let y = yu as usize;
            let i = y * w + x;
            pixels.push(i);
            if y < y_min {
                y_min = y;
            }
            if y > y_max {
                y_max = y;
            }
            let slot = &mut row_ext[y];
            if xu < slot.0 {
                slot.0 = xu;
            }
            if xu > slot.1 {
                slot.1 = xu;
            }
            if x > 0 && x + 1 < w && y > 0 && y + 1 < h {
                // Interior fast path: 8 direct neighbor checks with zero bounds clamps.
                unsafe {
                    let row_up = i - w;
                    let row_dn = i + w;
                    if *act_ptr.add(row_up - 1) != 0 { *act_ptr.add(row_up - 1) = 0; stack.push((xu - 1, yu - 1)); }
                    if *act_ptr.add(row_up) != 0 { *act_ptr.add(row_up) = 0; stack.push((xu, yu - 1)); }
                    if *act_ptr.add(row_up + 1) != 0 { *act_ptr.add(row_up + 1) = 0; stack.push((xu + 1, yu - 1)); }
                    if *act_ptr.add(i - 1) != 0 { *act_ptr.add(i - 1) = 0; stack.push((xu - 1, yu)); }
                    if *act_ptr.add(i + 1) != 0 { *act_ptr.add(i + 1) = 0; stack.push((xu + 1, yu)); }
                    if *act_ptr.add(row_dn - 1) != 0 { *act_ptr.add(row_dn - 1) = 0; stack.push((xu - 1, yu + 1)); }
                    if *act_ptr.add(row_dn) != 0 { *act_ptr.add(row_dn) = 0; stack.push((xu, yu + 1)); }
                    if *act_ptr.add(row_dn + 1) != 0 { *act_ptr.add(row_dn + 1) = 0; stack.push((xu + 1, yu + 1)); }
                }
            } else {
                let y_lo = y.saturating_sub(1);
                let y_hi = (y + 1).min(h - 1);
                let x_lo = x.saturating_sub(1);
                let x_hi = (x + 1).min(w - 1);
                for ny in y_lo..=y_hi {
                    let row_off = ny * w;
                    let nyu = ny as u32;
                    for nx in x_lo..=x_hi {
                        let j = row_off + nx;
                        if unsafe { *act_ptr.add(j) } != 0 {
                            unsafe { *act_ptr.add(j) = 0 };
                            stack.push((nx as u32, nyu));
                        }
                    }
                }
            }
        }
        if let Some(r) = region_from_row_ext(std::mem::take(&mut pixels), row_ext, y_min, y_max, &mut pts) {
            regions.push(r);
        }
    }
    let mut split_regions = Vec::with_capacity(regions.len());
    for r in regions {
        split_regions.extend(split_region(r, w, row_ext, &mut pts));
    }
    let mut out = Vec::new();
    for r in split_regions {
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
/// Maximum padded pixel columns (`chunk.len() * bw`) in one recognition batch, bounding peak
/// input and CTC output tensor memory on wide/dense pages while still batching normal lines.
const MAX_REC_BATCH_WIDTH: usize = 4096;

fn line_widths(boxes: &[(Strip, f32)]) -> (Vec<usize>, Vec<usize>) {
    let widths: Vec<usize> = boxes
        .iter()
        .map(|(q, _)| ((REC_H as f32 * q.length() / q.thickness().max(1.0)).round() as usize).clamp(16, 4000))
        .collect();
    let mut order: Vec<usize> = (0..boxes.len()).collect();
    order.sort_by_key(|&i| widths[i]);
    (widths, order)
}

fn padded_width(width: usize) -> usize {
    width.max(64).next_multiple_of(8)
}

/// Partition width-sorted line indices into batches bounded by both line count and padded width.
fn batch_by_width<'a>(order: &'a [usize], widths: &[usize], max_batch: usize) -> Vec<&'a [usize]> {
    let max_batch = max_batch.max(1);
    let mut chunks = Vec::new();
    let mut start = 0;
    while start < order.len() {
        let mut end = start + 1;
        while end < order.len() && end - start < max_batch {
            let bw = padded_width(widths[order[end]]);
            if (end - start + 1) * bw > MAX_REC_BATCH_WIDTH {
                break;
            }
            end += 1;
        }
        chunks.push(&order[start..end]);
        start = end;
    }
    chunks
}

#[allow(clippy::too_many_arguments)]
fn read_lines_native(
    rec: &Recognizer,
    native: &crate::native::NativeRecModel,
    img: ImageRef<'_>,
    boxes: &[(Strip, f32)],
    batch: usize,
    pool: &crate::native::EnginePool,
    arena: &mut crate::native::RecArena,
    cancel: &CancelToken,
) -> Result<Vec<RawLine>, OcrError> {
    if boxes.is_empty() {
        return Ok(Vec::new());
    }
    cancel.check()?;
    let (widths, order) = line_widths(boxes);
    // Both models must see the same padding because it contributes to ReduceMean.
    let mut line_bws = vec![0; boxes.len()];
    for chunk in batch_by_width(&order, &widths, batch) {
        let bw = padded_width(widths[*chunk.last().unwrap()]);
        for &i in chunk {
            line_bws[i] = bw;
        }
    }

    let page = native.recognize_page(pool, img, boxes, &widths, &line_bws, arena, cancel)?;

    let mut out = Vec::with_capacity(boxes.len());
    for (i, ends) in page.offsets.windows(2).enumerate() {
        let range = ends[0]..ends[1];
        let step = line_bws[i] as f32 / range.len() as f32 / widths[i] as f32;
        if let Some(line) = decode_line_tokens(rec, &page.classes[range.clone()], &page.probs[range], step, &boxes[i].0) {
            out.push(line);
        }
    }
    Ok(out)
}

/// Recognise each detected line.
pub fn read_lines(rec: &Recognizer, img: ImageRef<'_>, boxes: &[(Strip, f32)], batch: usize, run: Option<RunOptions>, cancel: &CancelToken) -> Result<Vec<RawLine>, OcrError> {
    if let Backend::Native(native, _) = &rec.backend && run.is_none() {
        let pool = crate::native::EnginePool::new(crate::native::physical_cores());
        let mut arena = crate::native::RecArena::default();
        return read_lines_native(rec, native, img, boxes, batch, &pool, &mut arena, cancel);
    }
    use rayon::prelude::*;
    let (widths, order) = line_widths(boxes);
    let chunks = batch_by_width(&order, &widths, batch);
    // Batches run concurrently; each model run is itself multi-threaded, and
    // overlapping them keeps all cores busy.
    let decoded: Vec<Vec<(usize, Option<RawLine>)>> = chunks
        .par_iter()
        .map(|chunk| read_chunk(rec, img, boxes, &widths, chunk, run.clone(), cancel))
        .collect::<Result<_, _>>()?;
    let mut results: Vec<Option<RawLine>> = (0..boxes.len()).map(|_| None).collect();
    for (i, l) in decoded.into_iter().flatten() {
        results[i] = l;
    }
    Ok(results.into_iter().flatten().collect())
}

fn read_chunk(rec: &Recognizer, img: ImageRef<'_>, boxes: &[(Strip, f32)], widths: &[usize], chunk: &[usize], run: Option<RunOptions>, cancel: &CancelToken) -> Result<Vec<(usize, Option<RawLine>)>, OcrError> {
    let model = rec.backend.rten()?;
    use rayon::prelude::*;
    let mut results = Vec::with_capacity(chunk.len());
    {
        cancel.check()?;
        let bw = padded_width(widths[*chunk.last().unwrap()]);
        let item = 3 * REC_H * bw;
        let mut data = vec![0f32; chunk.len() * item];
        data.par_chunks_mut(item).zip(chunk.par_iter()).for_each(|(buf, &i)| {
            let q = &boxes[i].0;
            let wi = widths[i];
            let k = ((q.thickness() / REC_H as f32).ceil() as usize).clamp(1, 4);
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
        if clen != rec.chars.len() {
            return Err(OcrError::Model(format!("{}: {} classes but {} characters", rec.name, clen, rec.chars.len())));
        }
        let flat: std::borrow::Cow<'_, [f32]> = match out.data() {
            Some(slice) => std::borrow::Cow::Borrowed(slice),
            None => std::borrow::Cow::Owned(out.iter().copied().collect()),
        };
        for (bi, &i) in chunk.iter().enumerate() {
            let probs = &flat[bi * tlen * clen..(bi + 1) * tlen * clen];
            let step = bw as f32 / tlen as f32 / widths[i] as f32;
            results.push((i, decode_line(rec, probs, tlen, clen, step, &boxes[i].0)));
        }
    }
    Ok(results)
}

/// Greedy CTC decode from pre-computed per-timestep `(class, prob)` (native path).
fn decode_line_tokens(rec: &Recognizer, classes: &[u32], probs: &[f32], step: f32, strip: &Strip) -> Option<RawLine> {
    let mut chars: Vec<(usize, f32, f32)> = Vec::new();
    let mut prev = 0usize;
    for (t, (&c, &p)) in classes.iter().zip(probs.iter()).enumerate() {
        let c = c as usize;
        if c != 0 && c != prev {
            chars.push((c, (t as f32 + 0.5) * step, p));
        }
        prev = c;
    }
    finish_decoded_chars(rec, chars, rec.chars.len(), strip)
}

/// Greedy CTC decode into words with positions along the line.
fn decode_line(rec: &Recognizer, probs: &[f32], tlen: usize, clen: usize, step: f32, strip: &Strip) -> Option<RawLine> {
    // (class, centre fraction along the line, prob)
    let mut chars: Vec<(usize, f32, f32)> = Vec::new();
    let mut prev = 0usize;
    for t in 0..tlen {
        let row = &probs[t * clen..(t + 1) * clen];
        let (c, p) = row.iter().enumerate().fold((0, f32::MIN), |a, (i, &p)| if p > a.1 { (i, p) } else { a });
        if c != 0 && c != prev {
            chars.push((c, (t as f32 + 0.5) * step, p));
        }
        prev = c;
    }
    finish_decoded_chars(rec, chars, clen, strip)
}

fn finish_decoded_chars(rec: &Recognizer, chars: Vec<(usize, f32, f32)>, clen: usize, strip: &Strip) -> Option<RawLine> {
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
