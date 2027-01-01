//! The worker threads of a call: a rayon pool (the caller's, in `Limits::pool`, or the crate's
//! lazy shared one) that `Budget::join`, `Budget::par_rows` and `Budget::par_workers` hand work
//! to. The workers are started once, not per call and not per stage, so a call pays microseconds
//! to hand a task over. Without the `rayon` feature there is no pool and every call runs on its
//! own thread.

use crate::Error;
use std::any::Any;
use std::sync::{Arc, OnceLock};

#[cfg(feature = "rayon")]
use rayon::ThreadPool as Pool;
#[cfg(not(feature = "rayon"))]
use serial::Pool;

/// The most threads a call made on this thread can use: 1 without the `rayon` feature, and 1 on a
/// rayon worker of any pool. A worker that waits for a scope runs other jobs of its own pool, so
/// the caller's next call would start on this stack, under any lock or borrow it holds.
pub(crate) fn max_threads() -> usize {
    #[cfg(feature = "rayon")]
    if rayon::current_thread_index().is_none() {
        return usize::MAX;
    }
    1
}

/// Stands in for rayon's pool: no value of it exists, so none of its methods can run.
#[cfg(not(feature = "rayon"))]
mod serial {
    #[derive(Debug)]
    pub enum Pool {}

    pub enum Scope {}

    impl Pool {
        pub fn current_num_threads(&self) -> usize {
            match *self {}
        }

        pub fn in_place_scope<R>(&self, _: impl FnOnce(&Scope) -> R) -> R {
            match *self {}
        }
    }

    impl Scope {
        pub fn spawn(&self, _: impl FnOnce(&Scope)) {
            match *self {}
        }
    }
}

/// Worker threads that decodes and encodes share. Create one, keep it, and pass it in
/// [`Limits::pool`](crate::Limits::pool): each call then runs its parallel stages on these
/// threads instead of the crate's shared pool. A call without one and with `max_threads` above 1
/// uses the shared pool, built on first use with `available_parallelism` threads and never more;
/// a caller's pool always wins. `Limits::max_threads` still caps the threads one call uses, the
/// calling thread included. A call made on a rayon worker (of any pool) runs on that thread alone
/// and uses no pool, as with `max_threads` 1. Clones share the threads, which stop when the last clone drops.
#[derive(Clone, Debug)]
pub struct ThreadPool(pub(crate) Arc<Pool>);

impl ThreadPool {
    /// A pool of `threads` workers (at least 1), started now.
    ///
    /// # Errors
    /// `Error::OutOfMemory` if the operating system will not start the threads;
    /// `Error::Unsupported`, always, without the `rayon` feature.
    pub fn new(threads: usize) -> Result<ThreadPool, Error> {
        #[cfg(feature = "rayon")]
        {
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads.max(1))
                .thread_name(|i| format!("webp-worker-{i}"))
                .build()
                .map(|p| ThreadPool(Arc::new(p)))
                .map_err(|_| Error::OutOfMemory)
        }
        #[cfg(not(feature = "rayon"))]
        {
            let _ = threads;
            Err(Error::Unsupported("built without the rayon feature"))
        }
    }

    /// How many worker threads the pool has.
    pub fn threads(&self) -> usize {
        self.0.current_num_threads()
    }
}

/// Two handles are equal if they are clones of the same pool.
impl PartialEq for ThreadPool {
    fn eq(&self, other: &ThreadPool) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

impl Eq for ThreadPool {}

/// The crate's shared pool, built on first use by a call with `max_threads` above 1 and no caller
/// pool. `None` if the build failed; such a call then runs on its own thread, serially, and so
/// does every later call in the process that has no pool of its own (the failure is kept).
static SHARED: OnceLock<Option<ThreadPool>> = OnceLock::new();

/// Whether the shared pool has been built yet (for the tests: `max_threads` 1, and a caller's
/// pool, never build it).
#[doc(hidden)]
pub fn shared_pool_started() -> bool {
    SHARED.get().is_some()
}

/// The pool one call runs on: the caller's, else (with `max_threads` above 1) the shared one.
/// `None` runs the call on its own thread.
pub(crate) fn pool_for(pool: &Option<ThreadPool>, max_threads: usize) -> Option<ThreadPool> {
    if max_threads <= 1 {
        return None;
    }
    if let Some(p) = pool {
        return Some(p.clone());
    }
    SHARED
        .get_or_init(|| {
            ThreadPool::new(std::thread::available_parallelism().map_or(1, |n| n.get())).ok()
        })
        .clone()
}

/// The error for a panic caught on a pool thread: a bug, not a bad input.
pub(crate) fn panic_error(p: Box<dyn Any + Send>) -> Error {
    let msg = if let Some(s) = p.downcast_ref::<&str>() {
        (*s).to_string()
    } else if let Some(s) = p.downcast_ref::<String>() {
        s.clone()
    } else {
        "panic".to_string()
    };
    Error::Internal(msg)
}

/// `f`, with a panic returned as `Error::Internal`.
pub(crate) fn guard<T>(f: impl FnOnce() -> Result<T, Error>) -> Result<T, Error> {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(f))
        .unwrap_or_else(|p| Err(panic_error(p)))
}
