//! Unified physical-core thread pool, 64-byte aligned buffers, and reusable per-thread scratch.
//! On `wasm32`, `EnginePool` runs synchronously on the calling thread.

use std::alloc::{self, Layout};
use std::ptr::NonNull;

// ---------- 64-byte aligned f32 buffer ----------

/// Owned 64-byte-aligned `f32` buffer using `alloc_zeroed` so large fresh tensors stay demand-paged.
pub(super) struct AlignedBuf { ptr: NonNull<f32>, len: usize, cap: usize }
unsafe impl Send for AlignedBuf {}
unsafe impl Sync for AlignedBuf {}
impl Default for AlignedBuf { fn default() -> Self { Self::new() } }

impl AlignedBuf {
    pub fn new() -> Self { Self { ptr: NonNull::dangling(), len: 0, cap: 0 } }
    #[inline(never)] pub fn zeroed(len: usize) -> Self { let mut b = Self::new(); b.ensure_len(len); b }
    #[inline(never)] pub fn from_slice(src: &[f32]) -> Self { let mut b = Self::new(); b.acquire(src.len()).copy_from_slice(src); b }
    #[inline(never)] pub fn from_opt_slice(src: Option<&[f32]>, n: usize) -> Self { src.map_or_else(|| Self::zeroed(n), Self::from_slice) }

    /// Ensure capacity for `len` floats and set active length (contents are not preserved on growth).
    #[inline] pub fn ensure_len(&mut self, len: usize) { if len > self.cap { self.grow(len); } self.len = len; }
    /// Ensure capacity for `len` floats and return the active mutable slice.
    #[inline] pub fn acquire(&mut self, len: usize) -> &mut [f32] { self.ensure_len(len); self.as_mut_slice() }

    #[cold] #[inline(never)]
    fn grow(&mut self, len: usize) {
        // Round allocation to 64 B so tail loads stay in-page without 2x RSS bloat.
        let bytes = len.checked_mul(size_of::<f32>()).expect("AlignedBuf size overflow");
        let layout = Layout::from_size_align(bytes.max(64), 64).expect("AlignedBuf layout").pad_to_align();
        let ptr = NonNull::new(unsafe { alloc::alloc_zeroed(layout) as *mut f32 }).unwrap_or_else(|| alloc::handle_alloc_error(layout));
        if self.cap > 0 {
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
    // Cap mobile big.LITTLE SoCs at 2 threads to avoid E-core stragglers and thermal throttling.
    #[cfg(any(target_os = "android", target_os = "ios"))] { 2 }
    #[cfg(not(any(target_arch = "wasm32", target_os = "android", target_os = "ios")))]
    {
        let avail = std::thread::available_parallelism().map_or(1, std::num::NonZeroUsize::get);
        #[cfg(target_os = "linux")]
        if let Some(n) = linux_physical_cores() { return n.min(avail).clamp(1, 16); }
        #[cfg(target_os = "macos")]
        if let Some(n) = macos_physical_cores() { return n.min(avail).clamp(1, 16); }
        #[cfg(windows)]
        if let Some(n) = windows_physical_cores() { return n.min(avail).clamp(1, 16); }
        avail.clamp(1, 16)
    }
}

#[cfg(all(target_os = "linux", not(target_os = "android")))]
fn linux_physical_cores() -> Option<usize> {
    let mut cores = Vec::new();
    for e in std::fs::read_dir("/sys/devices/system/cpu").ok()?.flatten() {
        if e.file_name().to_str().and_then(|s| s.strip_prefix("cpu")).is_none_or(|n| n.is_empty() || !n.bytes().all(|b| b.is_ascii_digit())) { continue; }
        let id = |f| std::fs::read_to_string(e.path().join("topology").join(f)).ok()?.trim().parse::<u32>().ok();
        // Offline CPUs omit `topology/{physical_package_id,core_id}`; skip them instead of aborting.
        let (Some(pkg), Some(core)) = (id("physical_package_id"), id("core_id")) else { continue; };
        let pair = (pkg, core);
        if !cores.contains(&pair) { cores.push(pair); }
    }
    (!cores.is_empty()).then_some(cores.len())
}

#[cfg(target_os = "macos")]
fn macos_physical_cores() -> Option<usize> {
    use std::ffi::{c_char, c_int, c_void};
    unsafe extern "C" {
        fn sysctlbyname(name: *const c_char, oldp: *mut c_void, oldlenp: *mut usize, newp: *mut c_void, newlen: usize) -> c_int;
    }
    let (mut count, mut size): (c_int, usize) = (0, size_of::<c_int>());
    // SAFETY: `c"hw.physicalcpu"` is NUL-terminated; `count` has `size` writable bytes.
    let rc = unsafe { sysctlbyname(c"hw.physicalcpu".as_ptr(), std::ptr::from_mut(&mut count).cast(), &mut size, std::ptr::null_mut(), 0) };
    (rc == 0 && size == size_of::<c_int>() && count > 0).then_some(count as usize)
}

#[cfg(windows)]
fn windows_physical_cores() -> Option<usize> {
    const RELATION_PROCESSOR_CORE: u32 = 0;
    const ERROR_INSUFFICIENT_BUFFER: u32 = 122;
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetLogicalProcessorInformationEx(relationship: u32, buffer: *mut u8, returned_length: *mut u32) -> i32;
        fn GetLastError() -> u32;
    }
    let mut len: u32 = 0;
    // SAFETY: null buffer with `len = 0` queries the required byte length.
    if unsafe { GetLogicalProcessorInformationEx(RELATION_PROCESSOR_CORE, std::ptr::null_mut(), &mut len) } != 0
        || unsafe { GetLastError() } != ERROR_INSUFFICIENT_BUFFER
        || len == 0
        || len > 16 * 1024 * 1024
    {
        return None;
    }
    let mut buf = vec![0u64; (len as usize).div_ceil(size_of::<u64>())];
    let mut out_len = (buf.len() * size_of::<u64>()) as u32;
    // SAFETY: `buf` is 8-byte aligned and writable for `out_len` bytes.
    if unsafe { GetLogicalProcessorInformationEx(RELATION_PROCESSOR_CORE, buf.as_mut_ptr().cast(), &mut out_len) } == 0 {
        return None;
    }
    let byte_len = (out_len as usize).min(buf.len() * size_of::<u64>());
    // SAFETY: `buf` is initialized `u64` memory of at least `byte_len` bytes.
    let bytes = unsafe { std::slice::from_raw_parts(buf.as_ptr().cast::<u8>(), byte_len) };
    let (mut off, mut cores) = (0usize, 0usize);
    while off + 8 <= bytes.len() {
        let rel = u32::from_ne_bytes(bytes[off..off + 4].try_into().ok()?);
        let sz = u32::from_ne_bytes(bytes[off + 4..off + 8].try_into().ok()?) as usize;
        if sz < 8 || sz > bytes.len() - off { return None; }
        if rel == RELATION_PROCESSOR_CORE { cores += 1; }
        off += sz;
    }
    (cores > 0).then_some(cores)
}

// ---------- EnginePool (Lock-Free Dekker Fast Path) ----------

#[cfg(not(target_arch = "wasm32"))]
mod imp {
    use std::cell::Cell;
    use std::sync::atomic::{fence, AtomicBool, AtomicPtr, AtomicUsize, Ordering};
    use std::sync::{Arc, Condvar, LockResult, Mutex};
    use std::thread::JoinHandle;

    /// ~40 us spin window so consecutive CNN layers wake/complete in ~0.2 us with zero syscalls,
    /// while stragglers or idle gaps park cleanly on condvars instead of burning CPU.
    const SPIN_ITERS: usize = 4000;

    thread_local! {
        static IN_POOL: Cell<bool> = const { Cell::new(false) };
    }
    #[inline] fn unpoison<T>(r: LockResult<T>) -> T { r.unwrap_or_else(|e| e.into_inner()) }

    struct Job {
        func: fn(*const (), *mut u8, usize, usize),
        data: *const (),
        scratch: *mut u8,
        next_task: AtomicUsize,
        num_tasks: usize,
        panic: Mutex<Option<Box<dyn std::any::Any + Send>>>,
    }

    #[repr(align(64))]
    #[derive(Default)]
    struct WorkerSlot {
        epoch: AtomicUsize,
        parked: AtomicBool,
        wake_lock: Mutex<()>,
        wake_cv: Condvar,
    }

    struct SharedPool {
        slots: Box<[WorkerSlot]>,
        /// Lives on the heap-allocated `SharedPool` (outliving every worker) so the final worker's
        /// `SeqCst` decrement never holds a live reference into the caller's stack-allocated `Job`.
        active_workers: AtomicUsize,
        t0_parked: AtomicBool,
        done_lock: Mutex<()>,
        done_cv: Condvar,
        job: AtomicPtr<Job>,
        shutdown: AtomicBool,
    }

    pub(crate) struct EnginePool {
        shared: Arc<SharedPool>,
        dispatch_lock: Mutex<()>,
        workers: Vec<JoinHandle<()>>,
    }

    impl EnginePool {
        #[inline(never)]
        pub fn new(threads: usize) -> Self {
            let max_workers = threads.clamp(1, 64) - 1;
            let slots: Box<[WorkerSlot]> = (0..max_workers).map(|_| WorkerSlot::default()).collect();
            let shared = Arc::new(SharedPool {
                slots,
                active_workers: AtomicUsize::new(0),
                t0_parked: AtomicBool::new(false),
                done_lock: Mutex::new(()),
                done_cv: Condvar::new(),
                job: AtomicPtr::new(std::ptr::null_mut()),
                shutdown: AtomicBool::new(false),
            });
            let mut workers = Vec::with_capacity(max_workers);
            for slot_idx in 0..max_workers {
                let s = shared.clone();
                let Ok(w) = std::thread::Builder::new().spawn(move || worker_loop(slot_idx, &s)) else { break };
                workers.push(w);
            }
            Self { shared, dispatch_lock: Mutex::new(()), workers }
        }
        #[inline] pub fn num_threads(&self) -> usize { self.workers.len() + 1 }
    }

    // Type-erased core avoids monomorphizing mutex/condvar/spin/panic/fallback loops per closure.
    #[inline(never)]
    pub(super) fn par_dispatch(
        pool: Option<&EnginePool>, scratch: *mut u8, scratch_len: usize, tasks: usize, blocking: bool,
        func: fn(*const (), *mut u8, usize, usize), data: *const (),
    ) {
        if !scratch.is_null() { assert!(scratch_len >= pool.map_or(usize::from(tasks > 0), EnginePool::num_threads)); }
        // Each participant makes one final claim past the end, including on cancellation.
        if let Some(p) = pool
            && tasks > 1 && p.num_threads() > 1 && tasks <= usize::MAX - p.num_threads() && !IN_POOL.with(Cell::get)
            && let Some(guard) = if blocking { Some(unpoison(p.dispatch_lock.lock())) } else { p.dispatch_lock.try_lock().ok() }
        {
            let prev = IN_POOL.with(|c| c.replace(true));
            let n_wake = (tasks - 1).min(p.workers.len());
            let job = Job { func, data, scratch, next_task: AtomicUsize::new(0), num_tasks: tasks, panic: Mutex::new(None) };
            p.shared.active_workers.store(n_wake, Ordering::Relaxed);
            p.shared.job.store(std::ptr::from_ref(&job).cast_mut(), Ordering::Release);
            // Wake only workers `0..n_wake`; idle workers stay parked with zero syscalls.
            let active_slots = &p.shared.slots[..n_wake];
            for slot in active_slots {
                let next = slot.epoch.load(Ordering::Relaxed).wrapping_add(1);
                slot.epoch.store(next, Ordering::Release);
            }
            // Dekker fence paired with `worker_loop`: skips mutex/futex for every spinning worker.
            fence(Ordering::SeqCst);
            for slot in active_slots {
                if slot.parked.load(Ordering::Relaxed) {
                    let _g = unpoison(slot.wake_lock.lock());
                    slot.wake_cv.notify_one();
                }
            }
            run_tasks(0, &job);
            if p.shared.active_workers.load(Ordering::Acquire) != 0 {
                for _ in 0..SPIN_ITERS {
                    if p.shared.active_workers.load(Ordering::Acquire) == 0 { break; }
                    std::hint::spin_loop();
                }
                if p.shared.active_workers.load(Ordering::Acquire) != 0 {
                    // Dekker sleep paired with final worker's `active_workers.fetch_sub(1, SeqCst)`.
                    p.shared.t0_parked.store(true, Ordering::SeqCst);
                    if p.shared.active_workers.load(Ordering::SeqCst) != 0 {
                        let mut g = unpoison(p.shared.done_lock.lock());
                        while p.shared.active_workers.load(Ordering::Acquire) != 0 {
                            g = unpoison(p.shared.done_cv.wait(g));
                        }
                    }
                    p.shared.t0_parked.store(false, Ordering::Relaxed);
                }
            }
            p.shared.job.store(std::ptr::null_mut(), Ordering::Release);
            IN_POOL.with(|c| c.set(prev));
            drop(guard);
            if let Some(payload) = unpoison(job.panic.into_inner()) { std::panic::resume_unwind(payload); }
            return;
        }
        for i in 0..tasks { func(data, scratch, 0, i); }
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

    fn worker_loop(slot_idx: usize, shared: &SharedPool) {
        IN_POOL.with(|c| c.set(true));
        let (tid, slot, mut seen) = (slot_idx + 1, &shared.slots[slot_idx], 0usize);
        loop {
            let mut cur = slot.epoch.load(Ordering::Acquire);
            for _ in 0..SPIN_ITERS {
                if cur != seen { break; }
                std::hint::spin_loop();
                cur = slot.epoch.load(Ordering::Acquire);
            }
            if cur == seen {
                slot.parked.store(true, Ordering::Relaxed);
                fence(Ordering::SeqCst);
                cur = slot.epoch.load(Ordering::Acquire);
                if cur == seen {
                    let mut g = unpoison(slot.wake_lock.lock());
                    while { cur = slot.epoch.load(Ordering::Acquire); cur == seen } {
                        g = unpoison(slot.wake_cv.wait(g));
                    }
                }
                slot.parked.store(false, Ordering::Relaxed);
            }
            seen = cur;
            if shared.shutdown.load(Ordering::Acquire) { break; }
            let ptr = shared.job.load(Ordering::Acquire);
            if !ptr.is_null() {
                run_tasks(tid, unsafe { &*ptr });
                // `&Job` is dead before signaling completion on heap-owned `shared.active_workers`.
                if shared.active_workers.fetch_sub(1, Ordering::SeqCst) == 1 && shared.t0_parked.load(Ordering::SeqCst) {
                    let _g = unpoison(shared.done_lock.lock());
                    shared.done_cv.notify_one();
                }
            }
        }
    }

    impl Drop for EnginePool {
        #[inline(never)]
        fn drop(&mut self) {
            self.shared.shutdown.store(true, Ordering::Release);
            let slots = &self.shared.slots[..self.workers.len()];
            for slot in slots {
                let next = slot.epoch.load(Ordering::Relaxed).wrapping_add(1);
                slot.epoch.store(next, Ordering::Release);
            }
            fence(Ordering::SeqCst);
            for slot in slots {
                let _g = unpoison(slot.wake_lock.lock());
                slot.wake_cv.notify_one();
            }
            for h in self.workers.drain(..) { let _ = h.join(); }
        }
    }
}

#[cfg(not(target_arch = "wasm32"))] pub(crate) use imp::EnginePool;
#[cfg(not(target_arch = "wasm32"))] use imp::par_dispatch;
#[cfg(target_arch = "wasm32")] pub(crate) struct EnginePool;
#[cfg(target_arch = "wasm32")] impl EnginePool { pub fn new(_: usize) -> Self { Self } #[inline] pub fn num_threads(&self) -> usize { 1 } }
#[cfg(target_arch = "wasm32")] #[inline(never)]
fn par_dispatch(_: Option<&EnginePool>, scratch: *mut u8, scratch_len: usize, tasks: usize, _: bool, func: fn(*const (), *mut u8, usize, usize), data: *const ()) {
    if !scratch.is_null() { assert!(scratch_len >= usize::from(tasks > 0)); }
    for i in 0..tasks { func(data, scratch, 0, i); }
}

#[inline]
fn dispatch_fn<F: Fn(usize, usize) + Sync>(pool: Option<&EnginePool>, tasks: usize, blocking: bool, f: F) {
    fn call<F: Fn(usize, usize) + Sync>(d: *const (), _: *mut u8, tid: usize, t: usize) { unsafe { (&*(d as *const F))(tid, t) }; }
    par_dispatch(pool, std::ptr::null_mut(), 0, tasks, blocking, call::<F>, std::ptr::from_ref(&f).cast());
}

#[inline]
fn dispatch_with<S: Send, F: Fn(&mut S, usize) + Sync>(pool: Option<&EnginePool>, scratch: &mut [S], tasks: usize, blocking: bool, f: F) {
    fn call<S, F: Fn(&mut S, usize) + Sync>(d: *const (), sc: *mut u8, tid: usize, t: usize) {
        unsafe { (&*(d as *const F))(&mut *(sc as *mut S).add(tid), t) };
    }
    par_dispatch(pool, scratch.as_mut_ptr().cast(), scratch.len(), tasks, blocking, call::<S, F>, std::ptr::from_ref(&f).cast());
}

impl EnginePool {
    #[inline] pub fn par_for<F: Fn(usize, usize) + Sync>(&self, tasks: usize, f: F) { dispatch_fn(Some(self), tasks, true, f); }
    #[cfg(not(target_arch = "wasm32"))]
    #[inline] pub fn try_par_for<F: Fn(usize, usize) + Sync>(&self, tasks: usize, f: F) { dispatch_fn(Some(self), tasks, false, f); }
    #[inline] pub fn par_for_with<S: Send, F: Fn(&mut S, usize) + Sync>(&self, scratch: &mut [S], tasks: usize, f: F) { dispatch_with(Some(self), scratch, tasks, true, f); }
    #[cfg(not(target_arch = "wasm32"))]
    #[inline] pub fn try_par_for_with<S: Send, F: Fn(&mut S, usize) + Sync>(&self, scratch: &mut [S], tasks: usize, f: F) { dispatch_with(Some(self), scratch, tasks, false, f); }
}

#[inline] pub(crate) fn par_or_single<F: Fn(usize, usize) + Sync>(pool: Option<&EnginePool>, tasks: usize, f: F) { dispatch_fn(pool, tasks, true, f); }
#[inline] pub(super) fn par_or_single_with<S: Send, F: Fn(&mut S, usize) + Sync>(pool: Option<&EnginePool>, scratch: &mut [S], tasks: usize, f: F) { dispatch_with(pool, scratch, tasks, true, f); }

// ---------- Shared Per-Thread Scratch ----------

pub(super) fn ensure_vec<T: Default>(v: &mut Vec<T>, n: usize) { if v.len() < n { v.resize_with(n, T::default); } }

#[derive(Default)]
pub(super) struct ThreadScratch {
    pub buf_a: AlignedBuf, pub buf_b: AlignedBuf, pub buf_c: AlignedBuf, pub buf_d: AlignedBuf,
    pub gap: Vec<f32>, pub row_sum: Vec<[u32; 4]>,
}

impl ThreadScratch {
    #[inline(never)]
    pub fn trim(&mut self, max_cap: usize) {
        for b in [&mut self.buf_a, &mut self.buf_b, &mut self.buf_c, &mut self.buf_d] { b.shrink_if_gt(max_cap); }
        if self.row_sum.capacity() > 8192 { self.row_sum = Vec::new(); }
    }
}
