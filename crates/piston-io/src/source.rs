use std::fs::File;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use piston_gguf::{GgufFile, TensorInfo};

use crate::error::IoError;

/// Exact byte range inside a GGUF file (whole tensor or a single MoE expert slice).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TensorRegion {
    /// Absolute byte offset from the start of the GGUF file.
    pub file_offset: u64,
    /// Byte length of the region.
    pub len: usize,
}

impl TensorRegion {
    /// Builds a region covering an entire tensor.
    pub fn whole_tensor(tensor_data_offset: u64, tensor: &TensorInfo) -> Result<Self, IoError> {
        let total = tensor.byte_size.ok_or_else(|| IoError::UnknownTensorSize {
            name: tensor.name.clone(),
        })?;
        let file_offset = tensor_data_offset
            .checked_add(tensor.offset)
            .ok_or_else(|| IoError::SliceOutOfBounds {
                name: tensor.name.clone(),
                offset: tensor.offset,
                end: u64::MAX,
                total,
            })?;
        let len = usize::try_from(total).map_err(|_| IoError::SliceOutOfBounds {
            name: tensor.name.clone(),
            offset: 0,
            end: total,
            total,
        })?;
        Ok(Self { file_offset, len })
    }

    /// Builds a region covering a single expert slice (`0..expert_count`) inside a stacked MoE tensor.
    pub fn moe_expert(
        tensor_data_offset: u64,
        tensor: &TensorInfo,
        expert_idx: usize,
        expert_count: usize,
    ) -> Result<Self, IoError> {
        let total = tensor.byte_size.ok_or_else(|| IoError::UnknownTensorSize {
            name: tensor.name.clone(),
        })?;
        let count = expert_count.max(1) as u64;
        let idx = expert_idx as u64;
        if idx >= count || !total.is_multiple_of(count) {
            return Err(IoError::SliceOutOfBounds {
                name: tensor.name.clone(),
                offset: idx,
                end: idx.saturating_add(1),
                total: count,
            });
        }
        let slice_len = total / count;
        let rel_offset = slice_len
            .checked_mul(idx)
            .ok_or_else(|| IoError::SliceOutOfBounds {
                name: tensor.name.clone(),
                offset: idx,
                end: idx + 1,
                total: count,
            })?;
        let file_offset = tensor_data_offset
            .checked_add(tensor.offset)
            .and_then(|o| o.checked_add(rel_offset))
            .ok_or_else(|| IoError::SliceOutOfBounds {
                name: tensor.name.clone(),
                offset: rel_offset,
                end: u64::MAX,
                total,
            })?;
        let len = usize::try_from(slice_len).map_err(|_| IoError::SliceOutOfBounds {
            name: tensor.name.clone(),
            offset: rel_offset,
            end: rel_offset + slice_len,
            total,
        })?;
        Ok(Self { file_offset, len })
    }
}

/// Thread-safe source for reading tensor regions into caller-provided buffers.
pub trait WeightSource: Send + Sync {
    /// Reads `region` into `dst` (must have `dst.len() == region.len`).
    fn read_region_into(&self, region: TensorRegion, dst: &mut [u8]) -> Result<(), IoError>;

    /// Allocates a buffer and reads `region` into it.
    fn read_region(&self, region: TensorRegion) -> Result<Vec<u8>, IoError> {
        let mut buf = vec![0u8; region.len];
        self.read_region_into(region, &mut buf)?;
        Ok(buf)
    }

    /// Total bytes read through this source so far.
    fn bytes_read(&self) -> u64;
}

/// Positional disk reader (`pread` / `read_exact_at` on Unix) for streaming cold weights.
pub struct DiskWeightSource {
    file: File,
    bytes_read: AtomicU64,
}

impl DiskWeightSource {
    pub fn open(path: impl AsRef<Path>) -> Result<Self, IoError> {
        let file = File::open(path)?;
        Ok(Self {
            file,
            bytes_read: AtomicU64::new(0),
        })
    }
}

impl WeightSource for DiskWeightSource {
    fn read_region_into(&self, region: TensorRegion, dst: &mut [u8]) -> Result<(), IoError> {
        if dst.len() != region.len {
            return Err(IoError::BufferSizeMismatch {
                expected: region.len,
                actual: dst.len(),
            });
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::FileExt;
            self.file.read_exact_at(dst, region.file_offset)?;
        }
        #[cfg(not(unix))]
        {
            use std::io::{Read, Seek, SeekFrom};
            let mut file = self.file.try_clone()?;
            file.seek(SeekFrom::Start(region.file_offset))?;
            file.read_exact(dst)?;
        }
        self.bytes_read
            .fetch_add(region.len as u64, Ordering::Relaxed);
        Ok(())
    }

    fn bytes_read(&self) -> u64 {
        self.bytes_read.load(Ordering::Relaxed)
    }
}

/// In-memory / mmap-backed weight source wrapping a parsed [`GgufFile`].
pub struct MmapWeightSource {
    gguf: Arc<GgufFile>,
    bytes_read: AtomicU64,
}

impl MmapWeightSource {
    pub fn new(gguf: Arc<GgufFile>) -> Self {
        Self {
            gguf,
            bytes_read: AtomicU64::new(0),
        }
    }

    pub fn gguf(&self) -> &GgufFile {
        &self.gguf
    }
}

impl WeightSource for MmapWeightSource {
    fn read_region_into(&self, region: TensorRegion, dst: &mut [u8]) -> Result<(), IoError> {
        if dst.len() != region.len {
            return Err(IoError::BufferSizeMismatch {
                expected: region.len,
                actual: dst.len(),
            });
        }
        let raw = self.gguf.raw_bytes();
        let start = usize::try_from(region.file_offset).map_err(|_| IoError::SliceOutOfBounds {
            name: "<region>".into(),
            offset: region.file_offset,
            end: u64::MAX,
            total: raw.len() as u64,
        })?;
        let end = start
            .checked_add(region.len)
            .ok_or_else(|| IoError::SliceOutOfBounds {
                name: "<region>".into(),
                offset: region.file_offset,
                end: u64::MAX,
                total: raw.len() as u64,
            })?;
        let slice = raw
            .get(start..end)
            .ok_or_else(|| IoError::SliceOutOfBounds {
                name: "<region>".into(),
                offset: region.file_offset,
                end: end as u64,
                total: raw.len() as u64,
            })?;
        dst.copy_from_slice(slice);
        self.bytes_read
            .fetch_add(region.len as u64, Ordering::Relaxed);
        Ok(())
    }

    fn bytes_read(&self) -> u64 {
        self.bytes_read.load(Ordering::Relaxed)
    }
}
