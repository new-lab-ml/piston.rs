use std::fs::{File, OpenOptions};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use piston_gguf::TensorInfo;

use crate::aligned::{DIRECT_IO_ALIGN, align_up_usize};
use crate::error::IoError;
use crate::pool::BufferPool;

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

    /// Reads multiple `(region, dst)` pairs, allowing batched submission (e.g. `io_uring`).
    fn read_batch_into(&self, requests: &mut [(TensorRegion, &mut [u8])]) -> Result<(), IoError> {
        for (region, dst) in requests.iter_mut() {
            self.read_region_into(*region, dst)?;
        }
        Ok(())
    }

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

/// Managed Direct I/O weight source (`O_DIRECT` + `io_uring` on Linux, `F_NOCACHE` on macOS,
/// `FILE_FLAG_NO_BUFFERING` on Windows) backed by a pre-allocated [`BufferPool`].
///
/// Bypasses the OS page cache so streaming models larger than RAM never trigger OS eviction
/// of pinned shared layers or the KV cache.
pub struct DirectWeightSource {
    file: File,
    file_len: u64,
    direct_io: bool,
    pool: Arc<BufferPool>,
    #[cfg(target_os = "linux")]
    ring: Option<Mutex<io_uring::IoUring>>,
    bytes_read: AtomicU64,
}

impl DirectWeightSource {
    /// Opens `path` for Direct I/O using `pool` for sector-aligned staging buffers.
    pub fn open(path: impl AsRef<Path>, pool: Arc<BufferPool>) -> Result<Self, IoError> {
        let path_ref = path.as_ref();
        let (file, direct_io) = open_direct_file(path_ref)?;
        let file_len = file.metadata()?.len();

        #[cfg(target_os = "linux")]
        let ring = io_uring::IoUring::new(64).ok().map(Mutex::new);

        Ok(Self {
            file,
            file_len,
            direct_io,
            pool,
            #[cfg(target_os = "linux")]
            ring,
            bytes_read: AtomicU64::new(0),
        })
    }

    /// Returns `true` if OS page-cache bypass (`O_DIRECT` / `F_NOCACHE` / `NO_BUFFERING`) is active.
    pub fn is_direct_io(&self) -> bool {
        self.direct_io
    }

    /// Returns `true` if Linux `io_uring` submission is active.
    pub fn is_io_uring(&self) -> bool {
        #[cfg(target_os = "linux")]
        {
            self.ring.is_some()
        }
        #[cfg(not(target_os = "linux"))]
        {
            false
        }
    }

    pub fn buffer_pool(&self) -> &Arc<BufferPool> {
        &self.pool
    }

    fn validate_region(&self, region: TensorRegion, dst_len: usize) -> Result<(), IoError> {
        if dst_len != region.len {
            return Err(IoError::BufferSizeMismatch {
                expected: region.len,
                actual: dst_len,
            });
        }
        let end = region
            .file_offset
            .checked_add(region.len as u64)
            .ok_or_else(|| IoError::SliceOutOfBounds {
                name: "<region>".into(),
                offset: region.file_offset,
                end: u64::MAX,
                total: self.file_len,
            })?;
        if end > self.file_len {
            return Err(IoError::SliceOutOfBounds {
                name: "<region>".into(),
                offset: region.file_offset,
                end,
                total: self.file_len,
            });
        }
        Ok(())
    }

    fn read_aligned_pread(
        &self,
        aligned_start: u64,
        buf: &mut [u8],
        needed_end: usize,
    ) -> Result<(), IoError> {
        let mut filled = 0usize;
        while filled < needed_end {
            let off = aligned_start + filled as u64;
            let n = pread_some(&self.file, &mut buf[filled..], off)?;
            if n == 0 {
                return Err(IoError::Io(std::io::Error::new(
                    std::io::ErrorKind::UnexpectedEof,
                    "unexpected EOF during aligned read",
                )));
            }
            filled += n;
        }
        Ok(())
    }
}

impl WeightSource for DirectWeightSource {
    fn read_region_into(&self, region: TensorRegion, dst: &mut [u8]) -> Result<(), IoError> {
        self.validate_region(region, dst.len())?;
        if region.len == 0 {
            return Ok(());
        }

        let align_mask = (DIRECT_IO_ALIGN as u64) - 1;
        let aligned_start = region.file_offset & !align_mask;
        let head_skip = (region.file_offset - aligned_start) as usize;
        let needed_end = head_skip + region.len;
        let aligned_len = align_up_usize(needed_end, DIRECT_IO_ALIGN);

        let mut staging = self.pool.acquire(aligned_len)?;

        #[cfg(target_os = "linux")]
        if let Some(ring_mutex) = &self.ring {
            let mut filled = 0usize;
            let mut use_pread_fallback = false;
            while filled < needed_end {
                let off = aligned_start + filled as u64;
                let remaining = aligned_len - filled;
                let chunk = remaining.min(u32::MAX as usize) as u32;
                let res = {
                    let mut ring = ring_mutex.lock().expect("io_uring mutex poisoned");
                    use std::os::unix::io::AsRawFd;
                    // SAFETY: `staging` remains alive and exclusively borrowed for the duration of
                    // `submit_and_wait(1)`, and `filled + chunk <= staging.len()`.
                    let ptr = unsafe { staging.as_mut_slice().as_mut_ptr().add(filled) };
                    let sqe = io_uring::opcode::Read::new(
                        io_uring::types::Fd(self.file.as_raw_fd()),
                        ptr,
                        chunk,
                    )
                    .offset(off)
                    .build()
                    .user_data(1);
                    // SAFETY: The SQE references `self.file` and `staging` which outlive the call.
                    unsafe {
                        if ring.submission().push(&sqe).is_err() {
                            use_pread_fallback = true;
                            break;
                        }
                    }
                    ring.submit_and_wait(1)?;
                    ring.completion()
                        .next()
                        .map(|cqe| cqe.result())
                        .unwrap_or(-libc::EIO)
                };
                if res > 0 {
                    filled += res as usize;
                } else if res == 0 {
                    return Err(IoError::Io(std::io::Error::new(
                        std::io::ErrorKind::UnexpectedEof,
                        "unexpected EOF during io_uring read",
                    )));
                } else if -res == libc::EINTR {
                    continue;
                } else if -res == libc::EINVAL {
                    use_pread_fallback = true;
                    break;
                } else {
                    return Err(IoError::Io(std::io::Error::from_raw_os_error(-res)));
                }
            }
            if use_pread_fallback {
                self.read_aligned_pread(aligned_start, staging.as_mut_slice(), needed_end)?;
            }
        } else {
            self.read_aligned_pread(aligned_start, staging.as_mut_slice(), needed_end)?;
        }

        #[cfg(not(target_os = "linux"))]
        {
            self.read_aligned_pread(aligned_start, staging.as_mut_slice(), needed_end)?;
        }

        dst.copy_from_slice(&staging.as_slice()[head_skip..needed_end]);
        self.bytes_read
            .fetch_add(region.len as u64, Ordering::Relaxed);
        Ok(())
    }

    fn read_batch_into(&self, requests: &mut [(TensorRegion, &mut [u8])]) -> Result<(), IoError> {
        #[cfg(target_os = "linux")]
        if let Some(ring_mutex) = &self.ring
            && requests.len() > 1
        {
            let align_mask = (DIRECT_IO_ALIGN as u64) - 1;
            for chunk_reqs in requests.chunks_mut(64) {
                let mut stagings = Vec::with_capacity(chunk_reqs.len());
                let mut metas = Vec::with_capacity(chunk_reqs.len());
                for (region, dst) in chunk_reqs.iter() {
                    self.validate_region(*region, dst.len())?;
                    if region.len == 0 {
                        continue;
                    }
                    let aligned_start = region.file_offset & !align_mask;
                    let head_skip = (region.file_offset - aligned_start) as usize;
                    let needed_end = head_skip + region.len;
                    let aligned_len = align_up_usize(needed_end, DIRECT_IO_ALIGN);
                    let buf = self.pool.acquire(aligned_len)?;
                    stagings.push(buf);
                    metas.push((
                        aligned_start,
                        head_skip,
                        needed_end,
                        aligned_len,
                        region.len,
                    ));
                }

                if stagings.is_empty() {
                    continue;
                }

                let results = {
                    let mut ring = ring_mutex.lock().expect("io_uring mutex poisoned");
                    use std::os::unix::io::AsRawFd;
                    let fd = io_uring::types::Fd(self.file.as_raw_fd());
                    for (idx, (buf, (aligned_start, _, _, aligned_len, _))) in
                        stagings.iter_mut().zip(metas.iter()).enumerate()
                    {
                        let read_len = (*aligned_len).min(u32::MAX as usize) as u32;
                        let sqe = io_uring::opcode::Read::new(
                            fd,
                            buf.as_mut_slice().as_mut_ptr(),
                            read_len,
                        )
                        .offset(*aligned_start)
                        .build()
                        .user_data(idx as u64);
                        // SAFETY: All `stagings` buffers remain alive and unmoved until CQEs are drained below.
                        unsafe {
                            ring.submission().push(&sqe).map_err(|_| {
                                IoError::Io(std::io::Error::other("io_uring SQ full"))
                            })?;
                        }
                    }
                    ring.submit_and_wait(stagings.len())?;
                    let mut res = vec![0i32; stagings.len()];
                    for cqe in ring.completion() {
                        let idx = cqe.user_data() as usize;
                        if idx < res.len() {
                            res[idx] = cqe.result();
                        }
                    }
                    res
                };

                let mut active_idx = 0usize;
                for (region, dst) in chunk_reqs.iter_mut() {
                    if region.len == 0 {
                        continue;
                    }
                    let (aligned_start, head_skip, needed_end, _, len) = metas[active_idx];
                    let cqe_res = results[active_idx];
                    let staging = &mut stagings[active_idx];
                    active_idx += 1;

                    if cqe_res < 0 || (cqe_res as usize) < needed_end {
                        // Complete short read or EINVAL fallback via pread.
                        self.read_aligned_pread(aligned_start, staging.as_mut_slice(), needed_end)?;
                    }
                    dst.copy_from_slice(&staging.as_slice()[head_skip..needed_end]);
                    self.bytes_read.fetch_add(len as u64, Ordering::Relaxed);
                }
            }
            return Ok(());
        }

        for (region, dst) in requests.iter_mut() {
            self.read_region_into(*region, dst)?;
        }
        Ok(())
    }

    fn bytes_read(&self) -> u64 {
        self.bytes_read.load(Ordering::Relaxed)
    }
}

fn open_direct_file(path: &Path) -> Result<(File, bool), IoError> {
    #[cfg(target_os = "linux")]
    {
        use std::os::unix::fs::OpenOptionsExt;
        match OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_DIRECT)
            .open(path)
        {
            Ok(f) => return Ok((f, true)),
            Err(e)
                if matches!(
                    e.raw_os_error(),
                    Some(libc::EINVAL) | Some(libc::EOPNOTSUPP)
                ) => {}
            Err(e) => return Err(IoError::Io(e)),
        }
    }

    #[cfg(target_os = "macos")]
    {
        use std::os::unix::io::AsRawFd;
        let f = File::open(path)?;
        // SAFETY: `f.as_raw_fd()` is an open file descriptor and `F_NOCACHE` takes an integer flag.
        let rc = unsafe { libc::fcntl(f.as_raw_fd(), libc::F_NOCACHE, 1) };
        return Ok((f, rc == 0));
    }

    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        const FILE_FLAG_NO_BUFFERING: u32 = 0x2000_0000;
        if let Ok(f) = OpenOptions::new()
            .read(true)
            .custom_flags(FILE_FLAG_NO_BUFFERING)
            .open(path)
        {
            return Ok((f, true));
        }
    }

    Ok((File::open(path)?, false))
}

fn pread_some(file: &File, dst: &mut [u8], offset: u64) -> Result<usize, IoError> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::FileExt;
        Ok(file.read_at(dst, offset)?)
    }
    #[cfg(not(unix))]
    {
        use std::io::{Read, Seek, SeekFrom};
        let mut f = file.try_clone()?;
        f.seek(SeekFrom::Start(offset))?;
        Ok(f.read(dst)?)
    }
}
