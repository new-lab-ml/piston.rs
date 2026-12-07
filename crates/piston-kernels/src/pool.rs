use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};

const SPIN_LIMIT: usize = 150_000;

struct PoolShared {
    num_threads: usize,
    epoch: AtomicU64,
    done_count: AtomicUsize,
    sleeping: AtomicUsize,
    shutdown: AtomicBool,
    job_fn: AtomicPtr<()>,
    job_ctx: AtomicPtr<()>,
    sleep_lock: Mutex<()>,
    sleep_cv: Condvar,
}

impl PoolShared {
    fn new(num_threads: usize) -> Self {
        Self {
            num_threads,
            epoch: AtomicU64::new(0),
            done_count: AtomicUsize::new(0),
            sleeping: AtomicUsize::new(0),
            shutdown: AtomicBool::new(false),
            job_fn: AtomicPtr::new(std::ptr::null_mut()),
            job_ctx: AtomicPtr::new(std::ptr::null_mut()),
            sleep_lock: Mutex::new(()),
            sleep_cv: Condvar::new(),
        }
    }
}

struct DoneGuard<'a>(&'a AtomicUsize);

impl Drop for DoneGuard<'_> {
    fn drop(&mut self) {
        self.0.fetch_add(1, Ordering::Release);
    }
}

/// Low-latency persistent worker pool using atomic epoch spin-wait during active
/// inference and condvar parking when idle.
pub struct SpinPool {
    shared: Arc<PoolShared>,
    dispatch_lock: Mutex<()>,
}

impl SpinPool {
    fn new(num_threads: usize) -> Self {
        let num_threads = num_threads.max(1);
        let shared = Arc::new(PoolShared::new(num_threads));

        for worker_id in 1..num_threads {
            let s = Arc::clone(&shared);
            let _ = std::thread::Builder::new()
                .name(format!("piston-spin-{worker_id}"))
                .spawn(move || worker_loop(s, worker_id));
        }

        Self {
            shared,
            dispatch_lock: Mutex::new(()),
        }
    }

    /// Executes `f(worker_id, num_threads)` across all `num_threads` (including the caller).
    pub fn execute<F>(&self, f: F)
    where
        F: Fn(usize, usize) + Sync,
    {
        let n = self.shared.num_threads;
        if n <= 1 {
            f(0, 1);
            return;
        }

        unsafe fn trampoline<F: Fn(usize, usize) + Sync>(
            ctx: *const (),
            worker_id: usize,
            num_threads: usize,
        ) {
            // SAFETY: `ctx` points to the live stack-allocated `F` for the duration of `execute`,
            // because `execute` waits for all workers via `done_count` before returning.
            let func = unsafe { &*(ctx as *const F) };
            func(worker_id, num_threads);
        }

        let _guard = self.dispatch_lock.lock().unwrap_or_else(|e| e.into_inner());
        let fn_ptr = trampoline::<F> as *const () as *mut ();
        let ctx_ptr = (&f as *const F) as *mut ();

        self.shared.done_count.store(0, Ordering::Release);
        self.shared.job_fn.store(fn_ptr, Ordering::Release);
        self.shared.job_ctx.store(ctx_ptr, Ordering::Release);
        self.shared.epoch.fetch_add(1, Ordering::SeqCst);

        if self.shared.sleeping.load(Ordering::SeqCst) > 0 {
            let _lk = self
                .shared
                .sleep_lock
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            self.shared.sleep_cv.notify_all();
        }

        // Execute chunk 0 on the caller thread.
        f(0, n);

        // Wait for all background workers to finish.
        while self.shared.done_count.load(Ordering::Acquire) < n - 1 {
            std::hint::spin_loop();
        }
        self.shared
            .job_ctx
            .store(std::ptr::null_mut(), Ordering::Relaxed);
    }
}

impl Drop for SpinPool {
    fn drop(&mut self) {
        self.shared.shutdown.store(true, Ordering::Release);
        let _lk = self
            .shared
            .sleep_lock
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        self.shared.sleep_cv.notify_all();
    }
}

fn worker_loop(shared: Arc<PoolShared>, worker_id: usize) {
    let mut seen_epoch = 0u64;
    loop {
        let mut spins = 0usize;
        loop {
            if shared.shutdown.load(Ordering::Acquire) {
                return;
            }
            let cur = shared.epoch.load(Ordering::Acquire);
            if cur != seen_epoch {
                seen_epoch = cur;
                break;
            }
            if spins < SPIN_LIMIT {
                spins += 1;
                std::hint::spin_loop();
            } else {
                let mut lk = shared.sleep_lock.lock().unwrap_or_else(|e| e.into_inner());
                shared.sleeping.fetch_add(1, Ordering::SeqCst);
                while !shared.shutdown.load(Ordering::Acquire)
                    && shared.epoch.load(Ordering::SeqCst) == seen_epoch
                {
                    lk = shared.sleep_cv.wait(lk).unwrap_or_else(|e| e.into_inner());
                }
                shared.sleeping.fetch_sub(1, Ordering::SeqCst);
                if shared.shutdown.load(Ordering::Acquire) {
                    return;
                }
                seen_epoch = shared.epoch.load(Ordering::Acquire);
                break;
            }
        }

        let fn_raw = shared.job_fn.load(Ordering::Acquire);
        let ctx_raw = shared.job_ctx.load(Ordering::Acquire);
        if !fn_raw.is_null() && !ctx_raw.is_null() {
            let _done = DoneGuard(&shared.done_count);
            // SAFETY: `fn_raw` is a valid `unsafe fn(*const (), usize, usize)` pointing to
            // `trampoline::<F>` and `ctx_raw` points to `F` while `execute` waits for `_done`.
            unsafe {
                let f: unsafe fn(*const (), usize, usize) = std::mem::transmute(fn_raw);
                f(ctx_raw as *const (), worker_id, shared.num_threads);
            }
        }
    }
}

/// Returns a cached [`SpinPool`] for `threads` workers without per-call locking for `1..=64`.
pub fn get_spin_pool(threads: usize) -> &'static SpinPool {
    let threads = threads.max(1);
    if threads <= 64 {
        #[allow(clippy::declare_interior_mutable_const)]
        const EMPTY: OnceLock<&'static SpinPool> = OnceLock::new();
        static FAST: [OnceLock<&'static SpinPool>; 64] = [EMPTY; 64];
        let cell = &FAST[threads - 1];
        if let Some(&pool) = cell.get() {
            return pool;
        }
        let leaked: &'static SpinPool = Box::leak(Box::new(SpinPool::new(threads)));
        let _ = cell.set(leaked);
        return cell.get().copied().unwrap_or(leaked);
    }

    static MAP: OnceLock<Mutex<HashMap<usize, &'static SpinPool>>> = OnceLock::new();
    let map = MAP.get_or_init(|| Mutex::new(HashMap::new()));
    let mut guard = map.lock().unwrap_or_else(|e| e.into_inner());
    guard
        .entry(threads)
        .or_insert_with(|| Box::leak(Box::new(SpinPool::new(threads))))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spin_pool_executes_disjoint_writes_correctly() {
        let pool = get_spin_pool(4);
        let mut buf = [0usize; 64];
        let ptr = buf.as_mut_ptr() as usize;
        pool.execute(|worker_id, num_workers| {
            let chunk = 64usize.div_ceil(num_workers);
            let start = worker_id * chunk;
            let end = (start + chunk).min(64);
            for i in start..end {
                // SAFETY: `start..end` is disjoint per `worker_id` and within `buf`.
                unsafe {
                    *(ptr as *mut usize).add(i) = i * 3 + 1;
                }
            }
        });
        for (i, &v) in buf.iter().enumerate() {
            assert_eq!(v, i * 3 + 1);
        }
    }
}
