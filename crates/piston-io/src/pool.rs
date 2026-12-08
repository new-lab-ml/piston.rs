use std::ops::{Deref, DerefMut};
use std::sync::{Arc, Mutex};

use crate::aligned::AlignedBuf;
use crate::error::IoError;

/// Telemetry snapshot for [`BufferPool`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct BufferPoolStats {
    pub max_bytes: u64,
    pub pooled_bytes: u64,
    pub free_buffers: usize,
    pub allocations: u64,
    pub reuses: u64,
}

struct PoolInner {
    max_bytes: u64,
    pooled_bytes: u64,
    allocations: u64,
    reuses: u64,
    free: Vec<AlignedBuf>,
}

/// Managed pool of 4096-byte aligned buffers for Direct I/O without per-read heap allocations.
pub struct BufferPool {
    inner: Mutex<PoolInner>,
}

impl BufferPool {
    /// Creates a new buffer pool that retains up to `max_bytes` of free aligned buffers.
    pub fn new(max_bytes: u64) -> Arc<Self> {
        Arc::new(Self {
            inner: Mutex::new(PoolInner {
                max_bytes,
                pooled_bytes: 0,
                allocations: 0,
                reuses: 0,
                free: Vec::new(),
            }),
        })
    }

    /// Acquires an aligned buffer of at least `min_bytes`, reusing a pooled buffer if available.
    pub fn acquire(self: &Arc<Self>, min_bytes: usize) -> Result<PooledBuf, IoError> {
        let reused = {
            let mut inner = self.inner.lock().expect("buffer pool mutex poisoned");
            // Best-fit search among pooled buffers to minimize wasted capacity.
            let best_idx = inner
                .free
                .iter()
                .enumerate()
                .filter(|(_, b)| b.capacity() >= min_bytes)
                .min_by_key(|(_, b)| b.capacity())
                .map(|(idx, _)| idx);

            if let Some(idx) = best_idx {
                let buf = inner.free.swap_remove(idx);
                inner.pooled_bytes = inner.pooled_bytes.saturating_sub(buf.capacity() as u64);
                inner.reuses = inner.reuses.saturating_add(1);
                Some(buf)
            } else {
                inner.allocations = inner.allocations.saturating_add(1);
                None
            }
        };

        let mut buf = match reused {
            Some(b) => b,
            None => AlignedBuf::with_capacity(min_bytes)?,
        };
        buf.resize(min_bytes)?;
        Ok(PooledBuf {
            buf: Some(buf),
            pool: Arc::clone(self),
        })
    }

    fn release(&self, buf: AlignedBuf) {
        let cap = buf.capacity() as u64;
        let mut inner = self.inner.lock().expect("buffer pool mutex poisoned");
        if inner.pooled_bytes.saturating_add(cap) <= inner.max_bytes {
            inner.pooled_bytes = inner.pooled_bytes.saturating_add(cap);
            inner.free.push(buf);
        }
        // Otherwise drop `buf` immediately to respect `max_bytes`.
    }

    pub fn stats(&self) -> BufferPoolStats {
        let inner = self.inner.lock().expect("buffer pool mutex poisoned");
        BufferPoolStats {
            max_bytes: inner.max_bytes,
            pooled_bytes: inner.pooled_bytes,
            free_buffers: inner.free.len(),
            allocations: inner.allocations,
            reuses: inner.reuses,
        }
    }
}

/// RAII handle to an [`AlignedBuf`] that automatically returns to its [`BufferPool`] on drop.
pub struct PooledBuf {
    buf: Option<AlignedBuf>,
    pool: Arc<BufferPool>,
}

impl PooledBuf {
    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        self.buf
            .as_ref()
            .expect("PooledBuf accessed after drop")
            .as_slice()
    }

    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        self.buf
            .as_mut()
            .expect("PooledBuf accessed after drop")
            .as_mut_slice()
    }
}

impl Deref for PooledBuf {
    type Target = [u8];

    #[inline]
    fn deref(&self) -> &Self::Target {
        self.as_slice()
    }
}

impl DerefMut for PooledBuf {
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.as_mut_slice()
    }
}

impl Drop for PooledBuf {
    fn drop(&mut self) {
        if let Some(buf) = self.buf.take() {
            self.pool.release(buf);
        }
    }
}
