//! Unified physical-core thread pool, 64-byte aligned buffers, and reusable inference arenas.
//! On `wasm32`, `EnginePool` runs synchronously on the calling thread.

use std::alloc::{self, Layout};
use std::ptr::NonNull;

// ---------- 64-byte aligned f32 buffer ----------

/// Owned 64-byte-aligned `f32` buffer using `alloc_zeroed` so large fresh tensors stay demand-paged.
pub(crate) struct AlignedBuf { ptr: NonNull<f32>, len: usize, cap: usize }
unsafe impl Send for AlignedBuf {}
unsafe impl Sync for AlignedBuf {}
impl Default for AlignedBuf { fn default() -> Self { Self::new() } }

impl AlignedBuf {
    pub fn new() -> Self { Self { ptr: NonNull::dangling(), len: 0, cap: 0 } }
    #[inline(never)] pub fn zeroed(len: usize) -> Self { let mut b = Self::new(); b.ensure_len(len); b }
    #[inline(never)] pub fn from_slice(src: &[f32]) -> Self { let mut b = Self::zeroed(src.len()); b.as_mut_slice().copy_from_slice(src); b }
    #[inline(never)] pub fn from_opt_slice(src: Option<&[f32]>, n: usize) -> Self { src.map_or_else(|| Self::zeroed(n), Self::from_slice) }
    #[inline] pub fn ensure_len(&mut self, len: usize) { if len > self.cap { self.grow(len); } self.len = len; }
    #[cold] #[inline(never)]
    fn grow(&mut self, len: usize) {
        // Round allocation to 64 B so tail loads stay in-page without 2x RSS bloat.
        let bytes = len.checked_mul(size_of::<f32>()).expect("AlignedBuf size overflow");
        let layout = Layout::from_size_align(bytes.max(64), 64).expect("AlignedBuf layout").pad_to_align();
        let ptr = NonNull::new(unsafe { alloc::alloc_zeroed(layout) as *mut f32 }).unwrap_or_else(|| alloc::handle_alloc_error(layout));
        if self.cap > 0 {
            if self.len > 0 { unsafe { std::ptr::copy_nonoverlapping(self.ptr.as_ptr(), ptr.as_ptr(), self.len) }; }
            unsafe { alloc::dealloc(self.ptr.as_ptr() as *mut u8, Layout::from_size_align_unchecked(self.cap * size_of::<f32>(), 64)) };
        }
        (self.ptr, self.cap) = (ptr, layout.size() / size_of::<f32>());
    }
    #[inline(never)] pub fn shrink_if_gt(&mut self, max_floats: usize) { if self.cap > max_floats { *self = Self::new(); } }
    #[inline] pub fn as_ptr(&self) -> *const f32 { self.ptr.as_ptr() }
    #[inline] pub fn as_mut_ptr(&mut self) -> *mut f32 { self.ptr.as_ptr() }
    #[inline] pub fn as_slice(&self) -> &[f32] { unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.len) } }
    #[inline] pub fn as_mut_slice(&mut self) -> &mut [f32] { unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) } }
}

impl Drop for AlignedBuf {
    #[inline(never)]
    fn drop(&mut self) {
        // SAFETY: `cap` was allocated by `grow` with `pad_to_align` at 64-byte alignment.
        if self.cap > 0 { unsafe { alloc::dealloc(self.ptr.as_ptr() as *mut u8, Layout::from_size_align_unchecked(self.cap * size_of::<f32>(), 64)) }; }
    }
}

// ---------- Physical core count ----------

#[inline(never)]
pub(crate) fn physical_cores() -> usize {
    #[cfg(target_arch = "wasm32")] { 1 }
    #[cfg(target_os = "android")] { 2 }
    #[cfg(all(not(target_arch = "wasm32"), not(target_os = "android")))]
    {
        #[cfg(target_os = "linux")]
        if let Some(n) = linux_physical_cores() { return n.clamp(1, 16); }
        std::thread::available_parallelism().map_or(1, |n| n.get().clamp(1, 16))
    }
}

#[cfg(all(target_os = "linux", not(target_os = "android")))]
fn linux_physical_cores() -> Option<usize> {
    let mut cores = Vec::new();
    for e in std::fs::read_dir("/sys/devices/system/cpu").ok()?.flatten() {
        if e.file_name().to_str().and_then(|s| s.strip_prefix("cpu")).is_none_or(|n| n.is_empty() || !n.bytes().all(|b| b.is_ascii_digit())) { continue; }
        let id = |f| std::fs::read_to_string(e.path().join("topology").join(f)).ok()?.trim().parse::<u32>().ok();
        let pair = (id("physical_package_id")?, id("core_id")?);
        if !cores.contains(&pair) { cores.push(pair); }
    }
    (!cores.is_empty()).then_some(cores.len())
}

// ---------- EnginePool (Lock-Free Dekker Fast Path) ----------

#[cfg(not(target_arch = "wasm32"))]
mod imp {
    use std::cell::{Cell, RefCell};
    use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicUsize, Ordering};
    use std::sync::{Arc, Condvar, LockResult, Mutex, Weak};
    use std::thread::JoinHandle;

    thread_local! {
        static IN_POOL: Cell<bool> = const { Cell::new(false) };
        static CURRENT: RefCell<Option<Binding>> = const { RefCell::new(None) };
        static PREVIOUS: Cell<Option<Binding>> = const { Cell::new(None) };
    }
    #[inline] fn unpoison<T>(r: LockResult<T>) -> T { r.unwrap_or_else(|e| e.into_inner()) }

    // Reuse a pool for preprocessing only if this caller last ran the very same engine.
    struct Binding { engine: Weak<dyn crate::Engine>, pool: Weak<EnginePool> }
    pub(crate) struct Scope(Option<Binding>);
    impl Drop for Scope { fn drop(&mut self) { PREVIOUS.set(CURRENT.replace(self.0.take())); } }

    #[inline(never)]
    pub(crate) fn enter(engine: &Arc<dyn crate::Engine>) -> Scope {
        let engine = Arc::downgrade(engine);
        let b = PREVIOUS.take().filter(|b| b.engine.ptr_eq(&engine)).unwrap_or(Binding { engine, pool: Weak::new() });
        Scope(CURRENT.replace(Some(b)))
    }
    #[inline(never)] pub(crate) fn register_active_pool(pool: &Arc<EnginePool>) { CURRENT.with_borrow_mut(|c| { if let Some(b) = c { b.pool = Arc::downgrade(pool); } }); }
    #[inline(never)] pub(crate) fn active_pool() -> Option<Arc<EnginePool>> { CURRENT.with_borrow(|c| c.as_ref()?.pool.upgrade()) }

    struct Job { func: fn(*const (), *mut super::ThreadScratch, usize, usize), data: *const (), scratch: *mut super::ThreadScratch, next_task: AtomicUsize, num_tasks: usize, active_workers: AtomicUsize, panic: Mutex<Option<Box<dyn std::any::Any + Send>>> }
    #[derive(Default)]
    struct SharedPool { epoch: AtomicUsize, parked: AtomicUsize, job: AtomicPtr<Job>, shutdown: AtomicBool, wake_lock: Mutex<()>, wake_cv: Condvar }
    pub(crate) struct EnginePool { shared: Arc<SharedPool>, dispatch_lock: Mutex<()>, workers: Vec<JoinHandle<()>> }

    impl EnginePool {
        #[inline(never)]
        pub fn new(threads: usize) -> Self {
            let (shared, mut workers) = (Arc::new(SharedPool::default()), Vec::new());
            for tid in 1..threads.min(64) {
                let s = shared.clone();
                let Ok(w) = std::thread::Builder::new().spawn(move || worker_loop(tid, &s)) else { break };
                workers.push(w);
            }
            Self { shared, dispatch_lock: Mutex::new(()), workers }
        }
        #[inline] pub fn num_threads(&self) -> usize { self.workers.len() + 1 }
    }

    // Type-erased core avoids monomorphizing mutex/condvar/spin/panic/fallback loops per closure.
    #[inline(never)]
    pub(super) fn par_dispatch(pool: Option<&EnginePool>, scratch: Option<&mut [super::ThreadScratch]>, tasks: usize, blocking: bool, func: fn(*const (), *mut super::ThreadScratch, usize, usize), data: *const ()) {
        let sc = match scratch {
            Some(s) => { assert!(s.len() >= pool.map_or(usize::from(tasks > 0), EnginePool::num_threads)); s.as_mut_ptr() }
            None => std::ptr::null_mut(),
        };
        // Each participant makes one final claim past the end, including on cancellation.
        if let Some(p) = pool
            && tasks > 1 && p.num_threads() > 1 && tasks <= usize::MAX - p.num_threads() && !IN_POOL.with(Cell::get)
            && let Some(guard) = if blocking { Some(unpoison(p.dispatch_lock.lock())) } else { p.dispatch_lock.try_lock().ok() }
        {
            let prev = IN_POOL.with(|c| c.replace(true));
            let job = Job { func, data, scratch: sc, next_task: AtomicUsize::new(0), num_tasks: tasks, active_workers: AtomicUsize::new(p.workers.len()), panic: Mutex::new(None) };
            p.shared.job.store(std::ptr::from_ref(&job).cast_mut(), Ordering::Release);
            p.shared.epoch.fetch_add(1, Ordering::SeqCst);
            // Lock-free Dekker fast path: skip mutex/futex when all workers are spinning.
            if p.shared.parked.load(Ordering::SeqCst) > 0 { let _g = unpoison(p.shared.wake_lock.lock()); p.shared.wake_cv.notify_all(); }
            run_tasks(0, &job);
            while job.active_workers.load(Ordering::Acquire) != 0 { std::hint::spin_loop(); }
            p.shared.job.store(std::ptr::null_mut(), Ordering::Release);
            IN_POOL.with(|c| c.set(prev));
            drop(guard);
            if let Some(payload) = unpoison(job.panic.into_inner()) { std::panic::resume_unwind(payload); }
            return;
        }
        for i in 0..tasks { func(data, sc, 0, i); }
    }

    fn run_tasks(tid: usize, job: &Job) {
        if let Err(payload) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| loop {
            let task = job.next_task.fetch_add(1, Ordering::Relaxed);
            if task >= job.num_tasks { break; }
            (job.func)(job.data, job.scratch, tid, task);
        })) {
            job.next_task.store(job.num_tasks, Ordering::Relaxed);
            let mut first = unpoison(job.panic.lock());
            if first.is_none() { *first = Some(payload); } else { std::mem::forget(payload); }
        }
    }

    fn worker_loop(tid: usize, shared: &SharedPool) {
        IN_POOL.with(|c| c.set(true));
        let mut seen = 0usize;
        loop {
            // Spin ~40 us so consecutive layers wake in ~0.2 us with zero syscalls.
            let mut cur = shared.epoch.load(Ordering::Acquire);
            for _ in 0..4000 { if cur != seen { break; } std::hint::spin_loop(); cur = shared.epoch.load(Ordering::Acquire); }
            if cur == seen {
                shared.parked.fetch_add(1, Ordering::SeqCst);
                cur = shared.epoch.load(Ordering::SeqCst);
                if cur == seen {
                    let mut g = unpoison(shared.wake_lock.lock());
                    while { cur = shared.epoch.load(Ordering::SeqCst); cur == seen } { g = unpoison(shared.wake_cv.wait(g)); }
                }
                shared.parked.fetch_sub(1, Ordering::SeqCst);
            }
            seen = cur;
            if shared.shutdown.load(Ordering::Acquire) { break; }
            let ptr = shared.job.load(Ordering::Acquire);
            if !ptr.is_null() { run_tasks(tid, unsafe { &*ptr }); unsafe { &*ptr }.active_workers.fetch_sub(1, Ordering::Release); }
        }
    }

    impl Drop for EnginePool {
        #[inline(never)]
        fn drop(&mut self) {
            self.shared.shutdown.store(true, Ordering::Release);
            self.shared.epoch.fetch_add(1, Ordering::SeqCst);
            { let _g = unpoison(self.shared.wake_lock.lock()); self.shared.wake_cv.notify_all(); }
            for h in self.workers.drain(..) { let _ = h.join(); }
        }
    }
}

#[cfg(not(target_arch = "wasm32"))] pub(crate) use imp::*;
#[cfg(target_arch = "wasm32")] pub(crate) struct EnginePool;
#[cfg(target_arch = "wasm32")] impl EnginePool { pub fn new(_: usize) -> Self { Self } #[inline] pub fn num_threads(&self) -> usize { 1 } }
#[cfg(target_arch = "wasm32")] #[inline(never)]
fn par_dispatch(_: Option<&EnginePool>, scratch: Option<&mut [ThreadScratch]>, tasks: usize, _: bool, func: fn(*const (), *mut ThreadScratch, usize, usize), data: *const ()) {
    let sc = scratch.map_or(std::ptr::null_mut(), |s| { assert!(s.len() >= usize::from(tasks > 0)); s.as_mut_ptr() });
    for i in 0..tasks { func(data, sc, 0, i); }
}

#[inline]
fn dispatch_fn<F: Fn(usize, usize) + Sync>(pool: Option<&EnginePool>, tasks: usize, blocking: bool, f: F) {
    fn call<F: Fn(usize, usize) + Sync>(d: *const (), _: *mut ThreadScratch, tid: usize, t: usize) { unsafe { (&*(d as *const F))(tid, t) }; }
    par_dispatch(pool, None, tasks, blocking, call::<F>, std::ptr::from_ref(&f).cast());
}

impl EnginePool {
    #[inline] pub fn par_for<F: Fn(usize, usize) + Sync>(&self, tasks: usize, f: F) { dispatch_fn(Some(self), tasks, true, f); }
    #[cfg(not(target_arch = "wasm32"))]
    #[inline] pub fn try_par_for<F: Fn(usize, usize) + Sync>(&self, tasks: usize, f: F) { dispatch_fn(Some(self), tasks, false, f); }
    #[inline] pub fn par_for_with<F: Fn(&mut ThreadScratch, usize) + Sync>(&self, scratch: &mut [ThreadScratch], tasks: usize, f: F) { par_or_single_with(Some(self), scratch, tasks, f); }
}

#[inline] pub(crate) fn par_or_single<F: Fn(usize, usize) + Sync>(pool: Option<&EnginePool>, tasks: usize, f: F) { dispatch_fn(pool, tasks, true, f); }
#[inline]
pub(crate) fn par_or_single_with<F: Fn(&mut ThreadScratch, usize) + Sync>(pool: Option<&EnginePool>, scratch: &mut [ThreadScratch], tasks: usize, f: F) {
    fn call<F: Fn(&mut ThreadScratch, usize) + Sync>(d: *const (), sc: *mut ThreadScratch, tid: usize, t: usize) { unsafe { (&*(d as *const F))(&mut *sc.add(tid), t) }; }
    par_dispatch(pool, Some(scratch), tasks, true, call::<F>, std::ptr::from_ref(&f).cast());
}

// ---------- Reusable inference arenas ----------

fn ensure_vec<T: Default>(v: &mut Vec<T>, n: usize) { if v.len() < n { v.resize_with(n, T::default); } }

#[derive(Default)]
pub(crate) struct ThreadScratch { pub buf_a: AlignedBuf, pub buf_b: AlignedBuf, pub buf_c: AlignedBuf, pub buf_d: AlignedBuf, pub gap: Vec<f32>, pub row_sum: Vec<[u32; 4]> }
impl ThreadScratch {
    #[inline(never)]
    pub fn trim(&mut self, max_cap: usize) {
        for b in [&mut self.buf_a, &mut self.buf_b, &mut self.buf_c, &mut self.buf_d] { b.shrink_if_gt(max_cap); }
        if self.row_sum.capacity() > 8192 { self.row_sum = Vec::new(); }
    }
}

/// Reusable workspace for one detector invocation (`p[3..1]` = taps/pan5..3, `a` = scratch/pan2, `p[0]` = tap0/prob).
#[derive(Default)]
pub(crate) struct DetArena {
    pub a: AlignedBuf, pub b: AlignedBuf, pub p: [AlignedBuf; 4],
    pub scaled_lat: crate::native::gemm::PackedB, pub scaled_pw: crate::native::gemm::PackedB,
    pub active: Vec<u8>, pub scratch: Vec<ThreadScratch>,
}
impl DetArena {
    pub fn ensure_scratch(&mut self, n: usize) { ensure_vec(&mut self.scratch, n); }
    #[inline(never)]
    pub fn trim_outliers(&mut self) {
        const MAX_STAGE: [usize; 4] = [11_000_000, 5_500_000, 2_750_000, 1_375_000];
        self.a.shrink_if_gt(MAX_STAGE[0]); self.b.shrink_if_gt(MAX_STAGE[0]);
        for (buf, max_f) in self.p.iter_mut().zip(MAX_STAGE) { buf.shrink_if_gt(max_f); }
        for s in &mut self.scratch { s.trim(524_288); }
    }
}

#[derive(Default)] pub(crate) struct LineBufs { pub a: AlignedBuf, pub b: AlignedBuf, pub c: AlignedBuf }

#[derive(Default)] pub(crate) struct RecArena { pub hidden_page: AlignedBuf, pub scratch: Vec<ThreadScratch>, pub line_bufs: Vec<LineBufs> }
impl RecArena {
    pub fn ensure_scratch(&mut self, n: usize) { ensure_vec(&mut self.scratch, n); ensure_vec(&mut self.line_bufs, n); }
    #[inline(never)]
    pub fn trim_outliers(&mut self) {
        const MAX_LINE: usize = 1_048_576; // 4 MiB
        self.hidden_page.shrink_if_gt(MAX_LINE);
        for s in &mut self.scratch { s.trim(524_288); }
        for lb in &mut self.line_bufs { for b in [&mut lb.a, &mut lb.b, &mut lb.c] { b.shrink_if_gt(MAX_LINE); } }
    }
}
