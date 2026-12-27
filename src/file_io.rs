//! Positional file I/O shared by Stage-2 and passage storage.
//!
//! Unix uses native `pread`, which does not change the file cursor. Windows uses
//! `seek_read`, which reads at an explicit offset and is safe for concurrent reads.
//! Other platforms serialize seek-and-read operations.

#[cfg(unix)]
pub(crate) use std::os::unix::fs::FileExt;

#[cfg(any(not(unix), test))]
mod fallback {
    #[cfg(not(unix))]
    use std::fs::File;
    use std::io;

    pub(crate) trait PositionalFileExt {
        fn read_at(&self, buf: &mut [u8], offset: u64) -> io::Result<usize>;

        fn read_exact_at(&self, buf: &mut [u8], offset: u64) -> io::Result<()> {
            read_exact_with(buf, offset, |chunk, pos| self.read_at(chunk, pos))
        }
    }

    fn read_exact_with(
        mut buf: &mut [u8],
        mut offset: u64,
        mut read: impl FnMut(&mut [u8], u64) -> io::Result<usize>,
    ) -> io::Result<()> {
        while !buf.is_empty() {
            match read(buf, offset) {
                Ok(0) => {
                    return Err(io::Error::new(
                        io::ErrorKind::UnexpectedEof,
                        "failed to fill whole buffer",
                    ));
                }
                Ok(n) => {
                    buf = &mut buf[n..];
                    offset = offset.checked_add(n as u64).ok_or_else(|| {
                        io::Error::new(io::ErrorKind::InvalidInput, "file offset overflow")
                    })?;
                }
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(e),
            }
        }
        Ok(())
    }

    #[cfg(windows)]
    impl PositionalFileExt for File {
        #[inline]
        fn read_at(&self, buf: &mut [u8], offset: u64) -> io::Result<usize> {
            std::os::windows::fs::FileExt::seek_read(self, buf, offset)
        }
    }

    // Compiled in tests on every platform so the generic fallback is exercised on Linux too.
    #[cfg(any(not(any(unix, windows)), test))]
    pub(crate) mod locked {
        use std::fs::File;
        use std::io::{self, Read, Seek, SeekFrom};

        static CURSOR_LOCK: parking_lot::Mutex<()> = parking_lot::Mutex::new(());

        pub(crate) fn read_at(file: &File, buf: &mut [u8], offset: u64) -> io::Result<usize> {
            let _guard = CURSOR_LOCK.lock();
            let mut file = file;
            file.seek(SeekFrom::Start(offset))?;
            file.read(buf)
        }

        #[cfg(test)]
        pub(crate) struct LockedFile<'a>(pub(crate) &'a File);

        #[cfg(test)]
        impl super::PositionalFileExt for LockedFile<'_> {
            fn read_at(&self, buf: &mut [u8], offset: u64) -> io::Result<usize> {
                read_at(self.0, buf, offset)
            }
        }
    }

    #[cfg(not(any(unix, windows)))]
    impl PositionalFileExt for File {
        fn read_at(&self, buf: &mut [u8], offset: u64) -> io::Result<usize> {
            locked::read_at(self, buf, offset)
        }
    }

    #[cfg(test)]
    mod tests {
        use super::super::FileExt;
        use super::locked::LockedFile;
        use super::*;
        use std::io::Write;

        #[test]
        fn concurrent_positional_reads_return_requested_bytes() {
            let mut file = tempfile::tempfile().unwrap();
            let data: Vec<u8> = (0..4096).map(|i| (i % 251) as u8).collect();
            file.write_all(&data).unwrap();
            let file = &file;
            std::thread::scope(|scope| {
                for t in 0..8 {
                    let data = &data;
                    scope.spawn(move || {
                        for i in 0..100 {
                            let start = (t * 397 + i * 31) % 4000;
                            let mut buf = [0u8; 64];
                            LockedFile(file)
                                .read_exact_at(&mut buf, start as u64)
                                .unwrap();
                            assert_eq!(&buf[..], &data[start..start + 64]);

                            let mut actual = [0u8; 64];
                            FileExt::read_exact_at(file, &mut actual, start as u64).unwrap();
                            assert_eq!(actual, buf);
                        }
                    });
                }
            });

            let mut buf = [0u8; 8];
            assert_eq!(LockedFile(file).read_at(&mut buf, 4092).unwrap(), 4);
            assert_eq!(LockedFile(file).read_at(&mut buf, 4096).unwrap(), 0);
            assert_eq!(
                LockedFile(file)
                    .read_exact_at(&mut buf, 4092)
                    .unwrap_err()
                    .kind(),
                io::ErrorKind::UnexpectedEof
            );
            LockedFile(file).read_exact_at(&mut [], u64::MAX).unwrap();
        }

        #[test]
        fn exact_reads_retry_partial_and_interrupted_reads() {
            let mut calls = 0;
            let mut buf = [0u8; 5];
            read_exact_with(&mut buf, 10, |chunk, pos| {
                calls += 1;
                match calls {
                    1 => Err(io::Error::from(io::ErrorKind::Interrupted)),
                    _ => {
                        let n = chunk.len().min(2);
                        for (i, b) in chunk[..n].iter_mut().enumerate() {
                            *b = (pos - 10) as u8 + i as u8;
                        }
                        Ok(n)
                    }
                }
            })
            .unwrap();
            assert_eq!(buf, [0, 1, 2, 3, 4]);
            assert_eq!(calls, 4);

            let err = read_exact_with(&mut buf, 0, |_, _| {
                Err(io::Error::from(io::ErrorKind::PermissionDenied))
            })
            .unwrap_err();
            assert_eq!(err.kind(), io::ErrorKind::PermissionDenied);
        }

    }
}

#[cfg(not(unix))]
pub(crate) use fallback::PositionalFileExt as FileExt;
