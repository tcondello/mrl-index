//! Cross-platform OS page-cache bypass helpers (`F_NOCACHE` on macOS, page-aligned
//! `fdatasync` + `POSIX_FADV_DONTNEED` on Linux).
//!
//! Inspired by HorizonKV's NVMe L4 cache-bypass layer: prevents streaming builds and cold
//! Stage-2 scans from polluting unified memory / OS page cache and evicting hot `PaxBlock64`
//! or `ivf.json` pages on memory-constrained machines.

use std::fs::File;
use std::io;

/// Standard OS page alignment used for `posix_fadvise` eviction boundaries (4 KiB).
pub const PAGE_ALIGN_BYTES: u64 = 4096;

/// Enable OS page-cache bypass on an open file descriptor where supported (`F_NOCACHE` on macOS).
///
/// On Linux this is a no-op because Linux uses explicit per-range [`drop_page_cache`] calls
/// via `posix_fadvise(POSIX_FADV_DONTNEED)`.
pub fn enable_nocache(file: &File) -> io::Result<()> {
    #[cfg(target_os = "macos")]
    {
        use std::os::unix::io::AsRawFd;
        const F_NOCACHE: i32 = 48;
        extern "C" {
            fn fcntl(fd: i32, cmd: i32, ...) -> i32;
        }
        let rc = unsafe { fcntl(file.as_raw_fd(), F_NOCACHE, 1i32) };
        if rc == -1 {
            return Err(io::Error::last_os_error());
        }
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = file;
    }
    Ok(())
}

/// Evict clean pages in `[offset, offset + len)` from the OS page cache (`len == 0` evicts to EOF).
///
/// When `sync_first` is `true`, calls `file.sync_data()` first so dirty writeback pages become
/// clean and are actually dropped by `POSIX_FADV_DONTNEED` on Linux. Byte ranges are aligned
/// outward to 4 KiB page boundaries.
///
/// On non-Linux platforms, `sync_first` still flushes data if requested, and eviction is a no-op
/// (macOS callers should enable [`enable_nocache`] on open FDs instead).
pub fn drop_page_cache(file: &File, offset: u64, len: u64, sync_first: bool) -> io::Result<()> {
    if sync_first {
        file.sync_data()?;
    }
    #[cfg(target_os = "linux")]
    {
        use std::os::unix::io::AsRawFd;
        const POSIX_FADV_DONTNEED: i32 = 4;
        extern "C" {
            fn posix_fadvise(fd: i32, offset: i64, len: i64, advice: i32) -> i32;
        }
        let (aligned_off, aligned_len) = align_evict_range(offset, len);
        let rc = unsafe {
            posix_fadvise(
                file.as_raw_fd(),
                aligned_off as i64,
                aligned_len as i64,
                POSIX_FADV_DONTNEED,
            )
        };
        if rc != 0 {
            return Err(io::Error::from_raw_os_error(rc));
        }
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (offset, len);
    }
    Ok(())
}

/// Align `[offset, offset + len)` outward to 4 KiB page boundaries (`len == 0` means to EOF).
#[inline]
pub fn align_evict_range(offset: u64, len: u64) -> (u64, u64) {
    if offset == 0 && len == 0 {
        return (0, 0);
    }
    let aligned_off = (offset / PAGE_ALIGN_BYTES) * PAGE_ALIGN_BYTES;
    if len == 0 {
        return (aligned_off, 0);
    }
    let end = offset.saturating_add(len);
    let aligned_end = end.div_ceil(PAGE_ALIGN_BYTES) * PAGE_ALIGN_BYTES;
    (aligned_off, aligned_end.saturating_sub(aligned_off))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn align_evict_range_rounds_outward_to_4kib() {
        assert_eq!(align_evict_range(0, 0), (0, 0));
        assert_eq!(align_evict_range(100, 0), (0, 0));
        assert_eq!(align_evict_range(5000, 0), (4096, 0));
        assert_eq!(align_evict_range(100, 200), (0, 4096));
        assert_eq!(align_evict_range(4096, 4096), (4096, 4096));
        assert_eq!(align_evict_range(4095, 2), (0, 8192));
    }

    #[test]
    fn enable_nocache_and_drop_page_cache_succeed_on_temp_file() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("cold_pages.bin");
        let mut f = File::create(&path).unwrap();
        f.write_all(&vec![0xABu8; 16 * 1024]).unwrap();
        enable_nocache(&f).unwrap();
        drop_page_cache(&f, 0, 0, true).unwrap();
        drop_page_cache(&f, 4096, 4096, false).unwrap();
    }
}
