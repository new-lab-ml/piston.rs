use std::alloc::{Layout, alloc, dealloc};
use std::ptr::NonNull;

use crate::error::IoError;

/// Alignment required for `O_DIRECT` / `FILE_FLAG_NO_BUFFERING` sector-aligned I/O.
pub const DIRECT_IO_ALIGN: usize = 4096;

/// Rounds `value` up to the nearest multiple of `align` (must be power of two).
#[inline]
pub const fn align_up_usize(value: usize, align: usize) -> usize {
    let mask = align - 1;
    (value + mask) & !mask
}

/// Heap-allocated byte buffer aligned to [`DIRECT_IO_ALIGN`] (4096 bytes) for zero-copy Direct I/O.
pub struct AlignedBuf {
    ptr: NonNull<u8>,
    len: usize,
    cap: usize,
}

// SAFETY: `AlignedBuf` owns its heap allocation exclusively, just like `Vec<u8>`.
unsafe impl Send for AlignedBuf {}
// SAFETY: Shared references only allow reading `&[u8]` without interior mutability.
unsafe impl Sync for AlignedBuf {}

impl AlignedBuf {
    /// Allocates an aligned buffer with capacity rounded up to a multiple of [`DIRECT_IO_ALIGN`].
    pub fn with_capacity(min_cap: usize) -> Result<Self, IoError> {
        let cap = align_up_usize(min_cap.max(DIRECT_IO_ALIGN), DIRECT_IO_ALIGN);
        let layout = Layout::from_size_align(cap, DIRECT_IO_ALIGN).map_err(|_| {
            IoError::AllocationFailed {
                bytes: cap,
                align: DIRECT_IO_ALIGN,
            }
        })?;
        // SAFETY: `layout.size() > 0` and `DIRECT_IO_ALIGN` is a non-zero power of two.
        let raw = unsafe { alloc(layout) };
        let ptr = NonNull::new(raw).ok_or(IoError::AllocationFailed {
            bytes: cap,
            align: DIRECT_IO_ALIGN,
        })?;
        Ok(Self { ptr, len: 0, cap })
    }

    /// Resizes the active length without reallocating when `new_len <= capacity()`.
    pub fn resize(&mut self, new_len: usize) -> Result<(), IoError> {
        if new_len > self.cap {
            let new_buf = Self::with_capacity(new_len)?;
            *self = new_buf;
        }
        self.len = new_len;
        Ok(())
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub fn capacity(&self) -> usize {
        self.cap
    }

    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        // SAFETY: `self.ptr` is valid for `self.cap >= self.len` bytes for the lifetime of `&self`.
        // Callers only read bytes that were written by I/O or `as_mut_slice()`.
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
    }

    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        // SAFETY: `self.ptr` is exclusively owned by `&mut self` and valid for `self.len <= self.cap` bytes.
        unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) }
    }

    #[inline]
    pub fn as_mut_ptr(&mut self) -> *mut u8 {
        self.ptr.as_ptr()
    }
}

impl Drop for AlignedBuf {
    fn drop(&mut self) {
        if self.cap > 0 {
            // SAFETY: `self.ptr` was allocated with the exact same `cap` and `DIRECT_IO_ALIGN`.
            unsafe {
                let layout = Layout::from_size_align_unchecked(self.cap, DIRECT_IO_ALIGN);
                dealloc(self.ptr.as_ptr(), layout);
            }
        }
    }
}
