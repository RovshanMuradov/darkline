//! Unified physical-core thread pool, 64-byte aligned buffers, and reusable inference arenas.
//!
//! One `EnginePool` lives on `PaddleEngine` so detection, recognition, and pre/post-processing
//! share a single physical-core pool with zero rayon oversubscription and zero per-call thread
//! churn. On `wasm32`, `EnginePool` runs synchronously on the calling thread.

use std::alloc::{self, Layout};
use std::ptr::NonNull;

#[cfg(not(target_arch = "wasm32"))]
use std::cell::{Cell, RefCell};
#[cfg(not(target_arch = "wasm32"))]
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicUsize, Ordering};
#[cfg(not(target_arch = "wasm32"))]
use std::sync::{Arc, Condvar, Mutex, Weak};
#[cfg(not(target_arch = "wasm32"))]
use std::thread::JoinHandle;

// ---------- 64-byte aligned f32 buffer ----------

/// Owned contiguous `f32` buffer guaranteed to be 64-byte aligned (cache-line & AVX2 aligned).
pub(crate) struct AlignedBuf {
    ptr: NonNull<f32>,
    len: usize,
    cap: usize,
}

unsafe impl Send for AlignedBuf {}
unsafe impl Sync for AlignedBuf {}

impl Default for AlignedBuf {
    fn default() -> Self {
        Self::new()
    }
}

impl AlignedBuf {
    pub fn new() -> Self {
        AlignedBuf { ptr: NonNull::dangling(), len: 0, cap: 0 }
    }

    pub fn zeroed(len: usize) -> Self {
        let mut b = Self::new();
        b.ensure_len(len);
        b
    }

    pub fn from_slice(src: &[f32]) -> Self {
        let mut b = Self::zeroed(src.len());
        b.as_mut_slice().copy_from_slice(src);
        b
    }

    fn layout_for(cap: usize) -> Layout {
        // Round allocation size to a multiple of 64 bytes so tail loads/prefetches stay in-page.
        let bytes = cap.checked_mul(4).expect("AlignedBuf size overflow");
        Layout::from_size_align(bytes.max(64), 64).expect("AlignedBuf layout").pad_to_align()
    }

    fn grow_to(&mut self, new_cap: usize) {
        // Exact capacity (rounded to 16 floats = 64B cache line) avoids 2x power-of-two RSS bloat
        // on large 30-60 MB detector tensors while still amortizing reuse across pages.
        let new_layout = Self::layout_for(new_cap);
        let alloc_cap = new_layout.size() / size_of::<f32>();
        let raw = unsafe { alloc::alloc_zeroed(new_layout) as *mut f32 };
        let new_ptr = NonNull::new(raw).unwrap_or_else(|| alloc::handle_alloc_error(new_layout));
        if self.cap > 0 {
            if self.len > 0 {
                unsafe {
                    std::ptr::copy_nonoverlapping(self.ptr.as_ptr(), new_ptr.as_ptr(), self.len);
                }
            }
            let old_layout = Self::layout_for(self.cap);
            unsafe { alloc::dealloc(self.ptr.as_ptr() as *mut u8, old_layout) };
        }
        self.ptr = new_ptr;
        self.cap = alloc_cap;
    }

    /// Ensure length is `len`, growing capacity if needed without zeroing existing capacity.
    /// Newly allocated capacity is always zero-initialized so all elements are valid `f32`.
    pub fn ensure_len(&mut self, len: usize) {
        if len > self.cap {
            self.grow_to(len);
        }
        self.len = len;
    }

    /// Release memory if capacity exceeds `max_floats` (trims outlier-page RSS spikes).
    pub fn shrink_if_gt(&mut self, max_floats: usize) {
        if self.cap > max_floats {
            *self = Self::new();
        }
    }

    #[inline]
    pub fn as_ptr(&self) -> *const f32 {
        self.ptr.as_ptr()
    }

    #[inline]
    pub fn as_mut_ptr(&mut self) -> *mut f32 {
        self.ptr.as_ptr()
    }

    #[inline]
    pub fn as_slice(&self) -> &[f32] {
        if self.len == 0 {
            &[]
        } else {
            unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
        }
    }

    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [f32] {
        if self.len == 0 {
            &mut []
        } else {
            unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) }
        }
    }
}

impl Drop for AlignedBuf {
    fn drop(&mut self) {
        if self.cap > 0 {
            let layout = Self::layout_for(self.cap);
            unsafe { alloc::dealloc(self.ptr.as_ptr() as *mut u8, layout) };
        }
    }
}

// ---------- Physical core count ----------

/// Detect physical CPU core count (avoiding SMT thread oversubscription on Zen 3 / x86).
pub(crate) fn physical_cores() -> usize {
    #[cfg(target_arch = "wasm32")]
    {
        1
    }
    #[cfg(target_os = "android")]
    {
        2
    }
    #[cfg(all(target_os = "linux", not(target_os = "android")))]
    {
        if let Some(n) = linux_physical_cores() {
            return n.clamp(1, 16);
        }
        std::thread::available_parallelism().map(|n| n.get().clamp(1, 16)).unwrap_or(1)
    }
    #[cfg(all(not(target_arch = "wasm32"), not(target_os = "linux"), not(target_os = "android")))]
    {
        std::thread::available_parallelism().map(|n| n.get().clamp(1, 16)).unwrap_or(1)
    }
}

#[cfg(all(target_os = "linux", not(target_os = "android")))]
fn linux_physical_cores() -> Option<usize> {
    let mut cores = std::collections::HashSet::new();
    let entries = std::fs::read_dir("/sys/devices/system/cpu").ok()?;
    for e in entries.flatten() {
        let name = e.file_name();
        let Some(s) = name.to_str() else { continue };
        if !s.starts_with("cpu") || !s[3..].bytes().all(|b| b.is_ascii_digit()) {
            continue;
        }
        let topo = e.path().join("topology");
        let pkg = std::fs::read_to_string(topo.join("physical_package_id")).ok()?.trim().parse::<u32>().ok()?;
        let cid = std::fs::read_to_string(topo.join("core_id")).ok()?.trim().parse::<u32>().ok()?;
        cores.insert((pkg, cid));
    }
    (!cores.is_empty()).then_some(cores.len())
}

// ---------- EnginePool (Lock-Free Dekker Fast Path) ----------

#[cfg(not(target_arch = "wasm32"))]
thread_local! {
    static IN_POOL: Cell<bool> = const { Cell::new(false) };
    static CURRENT: RefCell<Option<Binding>> = const { RefCell::new(None) };
    static PREVIOUS: Cell<Option<Binding>> = const { Cell::new(None) };
}

// Reuse a pool for preprocessing only if this caller last ran the very same engine.
// An unrelated OCR job can have a different thread cap, even on the same thread.
#[cfg(not(target_arch = "wasm32"))]
struct Binding {
    engine: Weak<dyn crate::Engine>,
    pool: Weak<EnginePool>,
}

#[cfg(not(target_arch = "wasm32"))]
pub(crate) struct Scope(Option<Binding>);

#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn enter(engine: &Arc<dyn crate::Engine>) -> Scope {
    let engine = Arc::downgrade(engine);
    let binding = PREVIOUS.take().filter(|b| b.engine.ptr_eq(&engine))
        .unwrap_or(Binding { engine, pool: Weak::new() });
    Scope(CURRENT.replace(Some(binding)))
}

#[cfg(not(target_arch = "wasm32"))]
impl Drop for Scope {
    fn drop(&mut self) {
        PREVIOUS.set(CURRENT.replace(self.0.take()));
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn register_active_pool(pool: &Arc<EnginePool>) {
    CURRENT.with_borrow_mut(|current| {
        if let Some(binding) = current {
            binding.pool = Arc::downgrade(pool);
        }
    });
}

#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn active_pool() -> Option<Arc<EnginePool>> {
    CURRENT.with_borrow(|current| current.as_ref()?.pool.upgrade())
}

#[cfg(not(target_arch = "wasm32"))]
struct Job {
    func: fn(*const (), usize, usize),
    data: *const (),
    next_task: AtomicUsize,
    num_tasks: usize,
    active_workers: AtomicUsize,
    panic: Mutex<Option<Box<dyn std::any::Any + Send>>>,
}

#[cfg(not(target_arch = "wasm32"))]
struct SharedPool {
    epoch: AtomicUsize,
    parked: AtomicUsize,
    job: AtomicPtr<Job>,
    shutdown: AtomicBool,
    wake_lock: Mutex<()>,
    wake_cv: Condvar,
}

#[cfg(not(target_arch = "wasm32"))]
pub(crate) struct EnginePool {
    shared: Arc<SharedPool>,
    dispatch_lock: Mutex<()>,
    workers: Vec<JoinHandle<()>>,
}

#[cfg(not(target_arch = "wasm32"))]
impl EnginePool {
    pub fn new(threads: usize) -> Self {
        let shared = Arc::new(SharedPool {
            epoch: AtomicUsize::new(0),
            parked: AtomicUsize::new(0),
            job: AtomicPtr::new(std::ptr::null_mut()),
            shutdown: AtomicBool::new(false),
            wake_lock: Mutex::new(()),
            wake_cv: Condvar::new(),
        });
        let mut workers = Vec::new();
        for tid in 1..threads.min(64) {
            let s = shared.clone();
            let Ok(worker) = std::thread::Builder::new().spawn(move || worker_loop(tid, &s)) else {
                break;
            };
            workers.push(worker);
        }
        EnginePool { shared, dispatch_lock: Mutex::new(()), workers }
    }

    #[inline]
    pub fn num_threads(&self) -> usize {
        self.workers.len() + 1
    }

    fn dispatch_locked<F>(&self, guard: std::sync::MutexGuard<'_, ()>, num_tasks: usize, f: F)
    where
        F: Fn(usize, usize) + Sync,
    {
        // Each participant makes one final claim past the end, including on cancellation.
        if num_tasks > usize::MAX - self.num_threads() {
            drop(guard);
            for i in 0..num_tasks {
                f(0, i);
            }
            return;
        }
        let prev = IN_POOL.with(|c| c.replace(true));

        fn trampoline<F: Fn(usize, usize) + Sync>(data: *const (), tid: usize, task: usize) {
            let f = unsafe { &*(data as *const F) };
            f(tid, task);
        }

        let worker_count = self.workers.len();
        let job = Job {
            func: trampoline::<F>,
            data: (&f as *const F) as *const (),
            next_task: AtomicUsize::new(0),
            num_tasks,
            active_workers: AtomicUsize::new(worker_count),
            panic: Mutex::new(None),
        };

        self.shared.job.store(std::ptr::from_ref(&job).cast_mut(), Ordering::Release);
        self.shared.epoch.fetch_add(1, Ordering::SeqCst);
        // Lock-free Dekker fast path: skip mutex/futex completely when all workers are spinning!
        if self.shared.parked.load(Ordering::SeqCst) > 0 {
            let _guard = self.shared.wake_lock.lock().unwrap_or_else(|e| e.into_inner());
            self.shared.wake_cv.notify_all();
        }

        // Calling thread acts as tid = 0.
        run_tasks(0, &job);

        // Wait for all worker threads to exit this job before `job` / `f` drop.
        while job.active_workers.load(Ordering::Acquire) != 0 {
            std::hint::spin_loop();
        }
        self.shared.job.store(std::ptr::null_mut(), Ordering::Release);
        IN_POOL.with(|c| c.set(prev));
        drop(guard);
        if let Some(payload) = job.panic.into_inner().unwrap_or_else(|e| e.into_inner()) {
            std::panic::resume_unwind(payload);
        }
    }

    /// Execute `f(tid, task_idx)` for `task_idx in 0..num_tasks` across the pool.
    /// `tid` is guaranteed to be unique per concurrently running thread in `0..num_threads()`.
    pub fn par_for<F>(&self, num_tasks: usize, f: F)
    where
        F: Fn(usize, usize) + Sync,
    {
        if num_tasks == 0 {
            return;
        }
        if self.num_threads() == 1 || num_tasks == 1 || IN_POOL.with(|c| c.get()) {
            for i in 0..num_tasks {
                f(0, i);
            }
            return;
        }
        let guard = self.dispatch_lock.lock().unwrap_or_else(|e| e.into_inner());
        self.dispatch_locked(guard, num_tasks, f);
    }

    /// Non-blocking parallel dispatch for lightweight pre/post work (`to_gray`, `marks`, `refine`):
    /// uses the pool when idle, or falls back immediately to the calling thread when another worker
    /// already owns the pool (preventing lock stalls under multi-worker concurrency).
    pub fn try_par_for<F>(&self, num_tasks: usize, f: F)
    where
        F: Fn(usize, usize) + Sync,
    {
        if num_tasks == 0 {
            return;
        }
        if self.num_threads() == 1 || num_tasks == 1 || IN_POOL.with(|c| c.get()) {
            for i in 0..num_tasks {
                f(0, i);
            }
            return;
        }
        match self.dispatch_lock.try_lock() {
            Ok(guard) => self.dispatch_locked(guard, num_tasks, f),
            Err(_) => {
                for i in 0..num_tasks {
                    f(0, i);
                }
            }
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn run_tasks(tid: usize, job: &Job) {
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| loop {
        let task = job.next_task.fetch_add(1, Ordering::Relaxed);
        if task >= job.num_tasks {
            break;
        }
        (job.func)(job.data, tid, task);
    }));
    if let Err(payload) = result {
        job.next_task.store(job.num_tasks, Ordering::Relaxed);
        let mut first = job.panic.lock().unwrap_or_else(|e| e.into_inner());
        if first.is_none() {
            *first = Some(payload);
        } else {
            // A second payload's destructor could panic before this participant joins.
            std::mem::forget(payload);
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn worker_loop(tid: usize, shared: &SharedPool) {
    IN_POOL.with(|c| c.set(true));
    let mut seen_epoch = 0usize;
    loop {
        // Spin briefly (~40 us) so consecutive layers wake in ~0.2 us with zero syscalls.
        let mut cur = shared.epoch.load(Ordering::Acquire);
        if cur == seen_epoch {
            for _ in 0..4000 {
                std::hint::spin_loop();
                cur = shared.epoch.load(Ordering::Acquire);
                if cur != seen_epoch || shared.shutdown.load(Ordering::Acquire) {
                    break;
                }
            }
        }
        if cur == seen_epoch {
            if shared.shutdown.load(Ordering::Acquire) {
                break;
            }
            shared.parked.fetch_add(1, Ordering::SeqCst);
            cur = shared.epoch.load(Ordering::SeqCst);
            if cur == seen_epoch && !shared.shutdown.load(Ordering::SeqCst) {
                let mut guard = shared.wake_lock.lock().unwrap_or_else(|e| e.into_inner());
                while shared.epoch.load(Ordering::SeqCst) == seen_epoch && !shared.shutdown.load(Ordering::SeqCst) {
                    guard = shared.wake_cv.wait(guard).unwrap_or_else(|e| e.into_inner());
                }
                cur = shared.epoch.load(Ordering::SeqCst);
            }
            shared.parked.fetch_sub(1, Ordering::SeqCst);
            if cur == seen_epoch && shared.shutdown.load(Ordering::Acquire) {
                break;
            }
        }
        seen_epoch = cur;
        let ptr = shared.job.load(Ordering::Acquire);
        if !ptr.is_null() {
            let job = unsafe { &*ptr };
            run_tasks(tid, job);
            job.active_workers.fetch_sub(1, Ordering::Release);
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl Drop for EnginePool {
    fn drop(&mut self) {
        self.shared.shutdown.store(true, Ordering::SeqCst);
        {
            let _g = self.shared.wake_lock.lock().unwrap_or_else(|e| e.into_inner());
            self.shared.wake_cv.notify_all();
        }
        for h in self.workers.drain(..) {
            let _ = h.join();
        }
    }
}

#[cfg(target_arch = "wasm32")]
pub(crate) struct EnginePool;

#[cfg(target_arch = "wasm32")]
impl EnginePool {
    pub fn new(_threads: usize) -> Self {
        EnginePool
    }
    #[inline]
    pub fn num_threads(&self) -> usize {
        1
    }
    #[inline]
    pub fn par_for<F>(&self, num_tasks: usize, f: F)
    where
        F: Fn(usize, usize) + Sync,
    {
        for i in 0..num_tasks {
            f(0, i);
        }
    }
}

impl EnginePool {
    /// Lend each task its worker's scratch for the duration of the call.
    pub fn par_for_with(&self, scratch: &mut [ThreadScratch], tasks: usize, f: impl Fn(&mut ThreadScratch, usize) + Sync) {
        assert!(scratch.len() >= self.num_threads());
        let slots = scratch.as_mut_ptr() as usize;
        self.par_for(tasks, |tid, task| {
            // par_for gives each participant an exclusive tid and joins before the slice can move.
            let slot = unsafe { &mut *(slots as *mut ThreadScratch).add(tid) };
            f(slot, task);
        });
    }
}

// ---------- Reusable inference arenas ----------

/// Per-thread scratch space for L2-resident tiled stem, FFN, DB head, and CTC execution.
#[derive(Default)]
pub(crate) struct ThreadScratch {
    pub buf_a: AlignedBuf,
    pub buf_b: AlignedBuf,
    pub buf_c: AlignedBuf,
    pub buf_d: AlignedBuf,
    pub gap: Vec<f32>,
    pub row_sum: Vec<[u32; 4]>,
}

impl ThreadScratch {
    pub fn trim(&mut self, max_cap: usize) {
        self.buf_a.shrink_if_gt(max_cap);
        self.buf_b.shrink_if_gt(max_cap);
        self.buf_c.shrink_if_gt(max_cap);
        self.buf_d.shrink_if_gt(max_cap);
        if self.row_sum.capacity() > 8192 {
            self.row_sum = Vec::new();
        }
    }
}

/// Reusable workspace for one detector invocation (1-slot Mutex on `PaddleEngine`).
///
/// Lifetime-aliased buffers eliminate `rgb`, `pan5..pan2`, and `prob` allocations completely:
/// - `p5..p3` hold backbone taps, then receive `pan5..pan3` once each level's lateral finishes
/// - `a` holds ping-pong scratch, then receives `pan2`
/// - `p2` holds Stage 0 tap, then receives final `prob[h * w]` from DB Head!
#[derive(Default)]
pub(crate) struct DetArena {
    pub a: AlignedBuf,
    pub b: AlignedBuf,
    pub p2: AlignedBuf,
    pub p3: AlignedBuf,
    pub p4: AlignedBuf,
    pub p5: AlignedBuf,
    pub scaled_lat: crate::native::gemm::PackedB,
    pub scaled_pw: crate::native::gemm::PackedB,
    pub active: Vec<u8>,
    pub row_ext: Vec<(u32, u32)>,
    pub scratch: Vec<ThreadScratch>,
}

impl DetArena {
    pub fn ensure_scratch(&mut self, n: usize) {
        if self.scratch.len() < n {
            self.scratch.resize_with(n, ThreadScratch::default);
        }
    }

    /// Release oversized capacities after abnormally large pages while keeping standard
    /// `2048x1600` working buffers hot across consecutive pages (note: Stage 0 block 0 uses SE
    /// so `arena.b` legitimately holds Stage 0 `mid` up to `44 MiB` — never thrash it!).
    pub fn trim_outliers(&mut self) {
        const MAX_SCRATCH_FLOATS: usize = 524_288; // 2 MiB per scratch buf
        const MAX_STAGE0_FLOATS: usize = 11_000_000; // 44 MiB (fits 2048x1600=39.3 MiB, trims 2048x2048=50.3 MiB)
        const MAX_STAGE1_FLOATS: usize = 5_500_000; // 22 MiB
        const MAX_STAGE2_FLOATS: usize = 2_750_000; // 11 MiB
        const MAX_STAGE3_FLOATS: usize = 1_375_000; // 5.5 MiB
        self.a.shrink_if_gt(MAX_STAGE0_FLOATS);
        self.b.shrink_if_gt(MAX_STAGE0_FLOATS);
        self.p2.shrink_if_gt(MAX_STAGE0_FLOATS);
        self.p3.shrink_if_gt(MAX_STAGE1_FLOATS);
        self.p4.shrink_if_gt(MAX_STAGE2_FLOATS);
        self.p5.shrink_if_gt(MAX_STAGE3_FLOATS);
        for s in &mut self.scratch {
            s.trim(MAX_SCRATCH_FLOATS);
        }
    }
}

/// Per-thread reusable 3-buffer line workspace for recognition backbone + neck execution.
/// Eliminates separate `inp/d/e` buffers by reusing dead buffers across crop -> stem -> backbone -> neck.
#[derive(Default)]
pub(crate) struct LineBufs {
    pub a: AlignedBuf,
    pub b: AlignedBuf,
    pub c: AlignedBuf,
}

impl LineBufs {
    pub fn trim_outliers(&mut self, max_floats: usize) {
        self.a.shrink_if_gt(max_floats);
        self.b.shrink_if_gt(max_floats);
        self.c.shrink_if_gt(max_floats);
    }
}

/// Reusable workspace for one recognition invocation.
#[derive(Default)]
pub(crate) struct RecArena {
    pub hidden_page: AlignedBuf,
    pub scratch: Vec<ThreadScratch>,
    pub line_bufs: Vec<LineBufs>,
}

impl RecArena {
    pub fn ensure_scratch(&mut self, n: usize) {
        if self.scratch.len() < n {
            self.scratch.resize_with(n, ThreadScratch::default);
        }
        if self.line_bufs.len() < n {
            self.line_bufs.resize_with(n, LineBufs::default);
        }
    }

    /// Release outlier allocations (> 4 MiB line / > 2 MiB scratch) when returning arena to pool.
    pub fn trim_outliers(&mut self) {
        const MAX_LINE_FLOATS: usize = 1_048_576; // 4 MiB
        const MAX_SCRATCH_FLOATS: usize = 524_288; // 2 MiB
        self.hidden_page.shrink_if_gt(MAX_LINE_FLOATS);
        for s in &mut self.scratch {
            s.trim(MAX_SCRATCH_FLOATS);
        }
        for lb in &mut self.line_bufs {
            lb.trim_outliers(MAX_LINE_FLOATS);
        }
    }
}
