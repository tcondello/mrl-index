//! Stage-2 file metadata, I/O advice, and io_uring support.

use super::*;

#[cfg(target_os = "linux")]
pub(super) const IOURING_RING_DEPTH: u32 = 512;
#[cfg(target_os = "linux")]
pub(super) const IOURING_WAVE_SIZE: usize = 256;

#[cfg(target_os = "linux")]
pub(super) struct IoUringWorker {
    pub(super) ring: io_uring::IoUring,
    pub(super) bufs: Vec<u8>,
    pub(super) in_flight: usize,
}

#[cfg(target_os = "linux")]
thread_local! {
    static STAGE2_IOURING_WORKER: std::cell::RefCell<Option<IoUringWorker>> =
        const { std::cell::RefCell::new(None) };
}

#[cfg(target_os = "linux")]
pub(super) fn iouring_with_worker<R>(
    f: impl FnOnce(&mut IoUringWorker) -> std::io::Result<R>,
) -> std::io::Result<R> {
    STAGE2_IOURING_WORKER.with(|cell| {
        let mut slot = cell.borrow_mut();
        if slot.is_none() {
            let ring = io_uring::IoUring::new(IOURING_RING_DEPTH)?;
            *slot = Some(IoUringWorker {
                ring,
                bufs: Vec::new(),
                in_flight: 0,
            });
        }
        let res = f(slot.as_mut().unwrap());
        if res.is_err() {
            if let Some(w) = slot.as_ref() {
                if w.in_flight > 0 {
                    // Tear down the ring first (`ring` is declared before `bufs` in
                    // `IoUringWorker`, so dropping closes the io_uring fd before freeing `bufs`)
                    // and unpoison the thread-local slot for future queries.
                    *slot = None;
                }
            }
        }
        res
    })
}

/// Reap exactly `n_wave` CQEs from `worker.ring`, retrying on `EINTR`/`EAGAIN`/`EBUSY` and
/// keeping `worker.in_flight` synchronized. Must complete before accessing `worker.bufs`.
#[cfg(target_os = "linux")]
pub(super) fn reap_all_cqes(
    worker: &mut IoUringWorker,
    n_wave: usize,
    mut on_cqe: impl FnMut(usize, i32),
) -> std::io::Result<()> {
    let mut done = 0usize;
    while done < n_wave {
        match worker.ring.submit_and_wait(n_wave - done) {
            Ok(_) => {}
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e)
                if e.kind() == std::io::ErrorKind::WouldBlock
                    || matches!(e.raw_os_error(), Some(11 | 16)) =>
            {
                std::thread::yield_now();
                continue;
            }
            Err(e) => return Err(e),
        }
        let mut cq = worker.ring.completion();
        for cqe in &mut cq {
            let slot = cqe.user_data() as usize;
            let res = cqe.result();
            worker.in_flight = worker.in_flight.saturating_sub(1);
            done += 1;
            on_cqe(slot, res);
        }
    }
    Ok(())
}

/// Handle for an in-flight non-blocking `io_uring` Stage-2 read wave (`!Send`).
#[cfg(target_os = "linux")]
pub(crate) struct IoUringWave<'a> {
    pub(super) store: &'a Stage2Store,
    pub(super) items: Vec<(usize, f32)>,
    pub(super) bpv: usize,
    pub(super) remaining: usize,
    pub(super) _not_send: std::marker::PhantomData<*mut ()>,
}

#[cfg(target_os = "linux")]
impl Drop for IoUringWave<'_> {
    fn drop(&mut self) {
        if self.remaining > 0 {
            let need = self.remaining;
            let _ = iouring_with_worker(|worker| {
                reap_all_cqes(worker, need, |_, _| {
                    self.remaining = self.remaining.saturating_sub(1);
                })
            });
        }
    }
}

pub(super) fn read_meta_from_file(file: &File, file_bytes: u64) -> std::io::Result<Stage2Meta> {
    use std::io::Read;
    if file_bytes < STAGE2_HEADER_BYTES as u64 {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "stage2 file too small",
        ));
    }
    let mut header = [0u8; STAGE2_HEADER_BYTES];
    // Re-open style: seek not needed if we read from start — but File may be at 0.
    let mut f = file.try_clone()?;
    f.seek(std::io::SeekFrom::Start(0))?;
    f.read_exact(&mut header)?;
    let magic = u32::from_le_bytes(header[0..4].try_into().unwrap());
    if magic != STAGE2_MAGIC {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("bad stage2 magic {magic:#x}"),
        ));
    }
    let version = u32::from_le_bytes(header[4..8].try_into().unwrap());
    if version != STAGE2_VERSION && version != STAGE2_VERSION_LEGACY && version != STAGE2_VERSION_V3
    {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("unsupported stage2 version {version}"),
        ));
    }
    let n_u64 = u64::from_le_bytes(header[8..16].try_into().unwrap());
    let n = usize::try_from(n_u64).map_err(|_| {
        std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("stage2 n {n_u64} exceeds usize"),
        )
    })?;
    let dims = u32::from_le_bytes(header[16..20].try_into().unwrap()) as usize;
    if dims == 0 || dims > crate::rotation::MAX_ROTATION_DIMS {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!(
                "stage2 dims {dims} out of allowed bounds [1, {}]",
                crate::rotation::MAX_ROTATION_DIMS
            ),
        ));
    }
    let bits_u = u32::from_le_bytes(header[20..24].try_into().unwrap()) as u8;
    let bits = Stage2Bits::from_u8(bits_u).ok_or_else(|| {
        std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("bad stage2 bits {bits_u}"),
        )
    })?;
    let bytes_per_vec = u32::from_le_bytes(header[24..28].try_into().unwrap()) as usize;
    let quant_mode = if version >= STAGE2_VERSION {
        let qm = u32::from_le_bytes(header[28..32].try_into().unwrap());
        Stage2QuantMode::from_u32(qm)
            .unwrap_or_else(|| Stage2QuantMode::from_legacy_header(bits, dims, bytes_per_vec))
    } else {
        Stage2QuantMode::from_legacy_header(bits, dims, bytes_per_vec)
    };
    let stage2_dims = if version >= STAGE2_VERSION {
        let sd = u32::from_le_bytes(header[32..36].try_into().unwrap()) as usize;
        if sd > 0 {
            sd
        } else {
            dims
        }
    } else {
        dims
    };
    if stage2_dims == 0 || stage2_dims > dims {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("stage2 stage2_dims {stage2_dims} out of bounds [1, {dims}]"),
        ));
    }
    let raw_expected_bpv = quant_mode.bytes_per_vec(dims, bits);
    let (data_offset, expected_bpv) = if version == STAGE2_VERSION_V3 {
        let off = u32::from_le_bytes(header[36..40].try_into().unwrap()) as usize;
        if off < STAGE2_V3_HEADER_BYTES || !off.is_multiple_of(4096) {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("bad stage2 v3 data_offset {off} (must be >= 4096 and 4 KiB-aligned)"),
            ));
        }
        (off, stage2_v3_aligned_stride(raw_expected_bpv))
    } else {
        (STAGE2_HEADER_BYTES, raw_expected_bpv)
    };
    if bytes_per_vec != expected_bpv {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!(
                "stage2 bytes_per_vec {bytes_per_vec} != expected {expected_bpv} for {quant_mode:?}"
            ),
        ));
    }
    let expected = (data_offset as u64)
        .checked_add(n_u64.checked_mul(bytes_per_vec as u64).ok_or_else(|| {
            std::io::Error::new(std::io::ErrorKind::InvalidData, "stage2 byte size overflow")
        })?)
        .ok_or_else(|| {
            std::io::Error::new(std::io::ErrorKind::InvalidData, "stage2 file size overflow")
        })?;
    if file_bytes < expected {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("stage2 size {file_bytes} < expected {expected} (n={n} bpv={bytes_per_vec})"),
        ));
    }
    Ok(Stage2Meta {
        n,
        dims,
        stage2_dims,
        bits,
        quant_mode,
        bytes_per_vec,
        data_offset,
        version,
        ordering: "corpus_row".into(),
    })
}

pub(super) fn prefault_mmap(mmap: &Mmap) -> std::io::Result<()> {
    #[cfg(unix)]
    let _ = mmap.advise(Advice::WillNeed);
    // Force first-touch so cold query path does not pay page faults.
    let mut acc = 0u64;
    const STRIDE: usize = 4096;
    let bytes: &[u8] = mmap;
    let mut off = 0usize;
    while off < bytes.len() {
        acc = acc.wrapping_add(bytes[off] as u64);
        off += STRIDE;
    }
    if !bytes.is_empty() {
        acc = acc.wrapping_add(*bytes.last().unwrap() as u64);
    }
    std::hint::black_box(acc);
    #[cfg(unix)]
    let _ = mmap.advise(Advice::Random);
    Ok(())
}

#[cfg(target_os = "linux")]
pub(super) fn fadvise_dontneed(file: &File) -> std::io::Result<()> {
    use std::os::unix::io::AsRawFd;
    // POSIX_FADV_DONTNEED = 4 on Linux.
    const POSIX_FADV_DONTNEED: i32 = 4;
    // SAFETY: `file` owns the open file descriptor for the duration of this call.
    // `posix_fadvise` takes only scalar arguments and does not access Rust memory; offset 0 and
    // length 0 advise the whole file.
    let rc = unsafe { libc_posix_fadvise(file.as_raw_fd(), 0, 0, POSIX_FADV_DONTNEED) };
    if rc != 0 {
        return Err(std::io::Error::from_raw_os_error(rc));
    }
    Ok(())
}

#[cfg(all(unix, not(target_os = "linux")))]
pub(super) fn fadvise_dontneed(_file: &File) -> std::io::Result<()> {
    // macOS / BSD do not export posix_fadvise(2).
    Ok(())
}

#[cfg(not(unix))]
pub(super) fn fadvise_dontneed(_file: &File) -> std::io::Result<()> {
    Err(std::io::Error::new(
        std::io::ErrorKind::Unsupported,
        "dropping Stage-2 pages from the page cache is only supported on Unix",
    ))
}

#[cfg(target_os = "linux")]
pub(super) unsafe fn libc_posix_fadvise(fd: i32, offset: i64, len: i64, advice: i32) -> i32 {
    // Avoid adding a libc crate dep: declare the symbol we need.
    extern "C" {
        fn posix_fadvise(
            fd: std::os::raw::c_int,
            offset: std::os::raw::c_long,
            len: std::os::raw::c_long,
            advice: std::os::raw::c_int,
        ) -> std::os::raw::c_int;
    }
    posix_fadvise(fd, offset as _, len as _, advice)
}
