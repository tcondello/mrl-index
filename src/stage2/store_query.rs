//! Score and rerank rows from a Stage-2 store.

use super::*;

impl Stage2Store {
    #[inline]
    pub(super) fn score_bytes(&self, query: &[f32], bytes: &[u8], prefix_ip: f32) -> f32 {
        debug_assert!(query.len() >= self.meta.dims);
        let q_full = &query[..self.meta.dims];
        let q_eff = if self.meta.quant_mode.residual_encoding() {
            &q_full[MRL_PREFIX_DIMS..]
        } else {
            q_full
        };
        let qsum: f32 = q_eff.iter().copied().sum();
        self.score_bytes_with_qsum(q_eff, qsum, bytes, prefix_ip)
    }

    #[inline]
    pub(super) fn score_bytes_with_qsum(
        &self,
        q_eff: &[f32],
        qsum: f32,
        bytes: &[u8],
        prefix_ip: f32,
    ) -> f32 {
        match (self.meta.quant_mode, self.meta.bits) {
            (Stage2QuantMode::Full4Bit, Stage2Bits::Bit8) => {
                let min_val = f16::from_le_bytes([bytes[0], bytes[1]]).to_f32();
                let scale = f16::from_le_bytes([bytes[2], bytes[3]]).to_f32();
                score_bit8_with_qsum(q_eff, &bytes[4..], min_val, scale, qsum)
            }
            (Stage2QuantMode::Full4Bit, Stage2Bits::Bit4) => {
                let scale = f16::from_le_bytes([bytes[0], bytes[1]]).to_f32();
                score_bit4_with_qsum(
                    q_eff,
                    &bytes[2..],
                    scale,
                    Stage2Bits::Bit4.half_levels(),
                    qsum,
                )
            }
            (Stage2QuantMode::Full4Bit, Stage2Bits::Bit2) => {
                let scale = f16::from_le_bytes([bytes[0], bytes[1]]).to_f32();
                score_bit2_with_qsum(
                    q_eff,
                    &bytes[2..],
                    scale,
                    Stage2Bits::Bit2.half_levels(),
                    qsum,
                )
            }
            (Stage2QuantMode::Residual4Bit, Stage2Bits::Bit8)
            | (Stage2QuantMode::Residual2Bit, Stage2Bits::Bit8) => {
                let min_val = f16::from_le_bytes([bytes[0], bytes[1]]).to_f32();
                let scale = f16::from_le_bytes([bytes[2], bytes[3]]).to_f32();
                prefix_ip + score_bit8_with_qsum(q_eff, &bytes[4..], min_val, scale, qsum)
            }
            (Stage2QuantMode::Residual4Bit, _) => {
                let scale = f16::from_le_bytes([bytes[0], bytes[1]]).to_f32();
                prefix_ip
                    + score_bit4_with_qsum(
                        q_eff,
                        &bytes[2..],
                        scale,
                        Stage2Bits::Bit4.half_levels(),
                        qsum,
                    )
            }
            (Stage2QuantMode::Residual2Bit, _) => {
                let scale = f16::from_le_bytes([bytes[0], bytes[1]]).to_f32();
                prefix_ip
                    + score_bit2_with_qsum(
                        q_eff,
                        &bytes[2..],
                        scale,
                        Stage2Bits::Bit2.half_levels(),
                        qsum,
                    )
            }
        }
    }

    #[inline]
    pub(super) fn row_offset(&self, row: usize) -> u64 {
        (self.meta.data_offset + row * self.meta.bytes_per_vec) as u64
    }

    /// Asymmetric IP: fp32 query × quantized corpus row.
    /// Accepts `query.len() >= self.meta.dims` (auto-slices `&query[..self.meta.dims]`).
    #[inline]
    pub fn score_one(&self, query: &[f32], row: usize) -> std::io::Result<f32> {
        debug_assert!(query.len() >= self.meta.dims);
        debug_assert!(row < self.meta.n);
        match &self.backing {
            Stage2Backing::Mmap(mmap) => {
                let start = self.meta.data_offset + row * self.meta.bytes_per_vec;
                Ok(self.score_bytes(query, &mmap[start..start + self.meta.bytes_per_vec], 0.0))
            }
            Stage2Backing::File(file) => {
                use crate::file_io::FileExt;
                let mut buf = vec![0u8; self.meta.bytes_per_vec];
                file.read_exact_at(&mut buf, self.row_offset(row))?;
                Ok(self.score_bytes(query, &buf, 0.0))
            }
        }
    }

    /// Append `n` new corpus-row codes (must continue from `meta.n`).
    pub fn append_rows<'a, F>(&mut self, rows: F, n: usize, bits: Stage2Bits) -> std::io::Result<()>
    where
        F: Fn(usize) -> &'a [f32],
    {
        if bits != self.meta.bits {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "stage2 append bits mismatch",
            ));
        }
        let dims = self.meta.dims;
        let quant_mode = self.meta.quant_mode;
        let bpv = self.meta.bytes_per_vec;
        let raw_bpv = quant_mode.bytes_per_vec(dims, bits);
        let data_offset = self.meta.data_offset as u64;
        let mode = self.io_mode;
        let start_off = data_offset + (self.meta.n as u64) * (bpv as u64);
        let new_n = self.meta.n + n;
        let new_end = data_offset + (new_n as u64) * (bpv as u64);
        // Seek explicitly to `data_offset + meta.n * bpv` (never `O_APPEND`) so orphaned trailing
        // bytes from an interrupted prior append are overwritten instead of shifting row offsets.
        let mut file = OpenOptions::new().read(true).write(true).open(&self.path)?;
        file.seek(std::io::SeekFrom::Start(start_off))?;
        let mut buf = vec![0u8; bpv];
        for i in 0..n {
            buf[raw_bpv..].fill(0);
            encode_row(
                &rows(i)[..dims],
                quant_mode,
                bits,
                dims,
                &mut buf[..raw_bpv],
            );
            file.write_all(&buf)?;
        }
        file.set_len(new_end)?;
        file.sync_all()?;
        // Rewrite header n only after payload bytes are durable on disk.
        file.seek(std::io::SeekFrom::Start(8))?;
        file.write_all(&(new_n as u64).to_le_bytes())?;
        file.sync_all()?;
        drop(file);
        // Remap with the same resolved mode (not Auto).
        *self = Self::open_with_mode(&self.path, mode, u64::MAX)?;
        Ok(())
    }

    /// Score `ids` and keep the top-`k` by approx IP (desc).
    ///
    /// For residual quant modes use [`Self::rerank_top_k_with_prefix`] so
    /// Stage-1 prefix IP is included in the score.
    pub fn rerank_top_k(
        &self,
        query: &[f32],
        ids: &[usize],
        k: usize,
    ) -> std::io::Result<Vec<(usize, f32)>> {
        let pairs: Vec<(usize, f32)> = ids.iter().copied().map(|id| (id, 0.0)).collect();
        self.rerank_top_k_with_prefix(query, &pairs, k)
    }

    /// Residual-aware rerank: `prefix_ips` come from Pax scan (dims `0..64`).
    pub fn rerank_top_k_with_prefix(
        &self,
        query: &[f32],
        pairs: &[(usize, f32)],
        k: usize,
    ) -> std::io::Result<Vec<(usize, f32)>> {
        debug_assert!(query.len() >= self.meta.dims);
        let k = k.min(pairs.len()).max(1);
        let q_full = &query[..self.meta.dims];
        let q_eff = if self.meta.quant_mode.residual_encoding() {
            &q_full[MRL_PREFIX_DIMS..]
        } else {
            q_full
        };
        let qsum: f32 = q_eff.iter().copied().sum();
        let bpv = self.meta.bytes_per_vec;
        let data_offset = self.meta.data_offset;
        let n = self.meta.n;
        let mode = self.meta.quant_mode;
        let bits = self.meta.bits;

        let mut scored = match &self.backing {
            Stage2Backing::Mmap(mmap) => {
                score_mmap_monomorphic(mmap, pairs, n, data_offset, bpv, q_eff, qsum, mode, bits)
            }
            Stage2Backing::File(file) => {
                let mut order: Vec<(usize, f32)> =
                    pairs.iter().copied().filter(|&(id, _)| id < n).collect();
                order.sort_unstable_by_key(|&(id, _)| id);
                #[cfg(target_os = "linux")]
                if self.io_mode == Stage2IoMode::IoUring {
                    if let Ok(mut scored) = self.score_sorted_iouring(file, query, &order, bpv) {
                        if scored.len() > k {
                            scored.select_nth_unstable_by(k, |a, b| b.1.total_cmp(&a.1));
                            scored.truncate(k);
                        }
                        scored.sort_by(|a, b| b.1.total_cmp(&a.1));
                        return Ok(scored);
                    }
                }
                score_pread_monomorphic(file, &order, data_offset, bpv, q_eff, qsum, mode, bits)?
            }
        };
        if scored.len() > k {
            scored.select_nth_unstable_by(k, |a, b| b.1.total_cmp(&a.1));
            scored.truncate(k);
        }
        scored.sort_by(|a, b| b.1.total_cmp(&a.1));
        Ok(scored)
    }

    /// Score a pre-sorted slice of `(id, prefix_ip)` using batched `io_uring` reads on Linux.
    #[cfg(target_os = "linux")]
    pub(super) fn score_sorted_iouring(
        &self,
        file: &File,
        query: &[f32],
        order: &[(usize, f32)],
        bpv: usize,
    ) -> std::io::Result<Vec<(usize, f32)>> {
        use std::os::unix::fs::FileExt;
        use std::os::unix::io::AsRawFd;

        if order.is_empty() {
            return Ok(Vec::new());
        }
        let fd = io_uring::types::Fd(file.as_raw_fd());
        let mut out = Vec::with_capacity(order.len());

        iouring_with_worker(|worker| {
            if worker.in_flight > 0 {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::WouldBlock,
                    "io_uring worker already has an in-flight wave on this thread",
                ));
            }
            const WAVE: usize = IOURING_WAVE_SIZE;
            let mut results = [0i32; WAVE];
            for wave in order.chunks(WAVE) {
                let n_wave = wave.len();
                let need = n_wave * bpv;
                if worker.bufs.len() < need {
                    worker.bufs.resize(need, 0u8);
                }
                let base_ptr = worker.bufs.as_mut_ptr();
                {
                    let mut sq = worker.ring.submission();
                    for (slot, &(id, _)) in wave.iter().enumerate() {
                        // SAFETY: `worker.bufs` was resized to at least `n_wave * bpv` bytes,
                        // and `slot < n_wave`, so `slot * bpv` is within the buffer or, for a
                        // zero-length read, at most its end. The buffer is not resized after
                        // `base_ptr` is taken until the wave completes.
                        let ptr = unsafe { base_ptr.add(slot * bpv) };
                        let off = self.row_offset(id);
                        let sqe = io_uring::opcode::Read::new(fd, ptr, bpv as u32)
                            .offset(off)
                            .build()
                            .user_data(slot as u64);
                        // SAFETY: Each read targets a disjoint `bpv`-byte slot within
                        // `worker.bufs`, and `bpv` is at most 16384 bytes plus padding as
                        // validated by `read_meta_from_file`, so it fits in `u32`. The buffer is
                        // neither resized nor accessed until `reap_all_cqes` collects every
                        // completion, and `file` remains open throughout this call. On an error
                        // with outstanding reads, `iouring_with_worker` drops the ring before
                        // freeing the buffer.
                        unsafe {
                            sq.push(&sqe)
                                .expect("io_uring submission queue has capacity >= WAVE");
                        }
                    }
                }
                worker.in_flight += n_wave;
                // Reap ALL CQEs before touching `worker.bufs` so no kernel DMA aliases Rust refs.
                reap_all_cqes(worker, n_wave, |slot, res| {
                    results[slot] = res;
                })?;
                for (slot, &(id, prefix_ip)) in wave.iter().enumerate() {
                    let slice = &mut worker.bufs[slot * bpv..(slot + 1) * bpv];
                    if results[slot] != bpv as i32 {
                        file.read_exact_at(slice, self.row_offset(id))?;
                    }
                    out.push((id, self.score_bytes(query, slice, prefix_ip)));
                }
            }
            Ok(out)
        })
    }

    /// Submit a non-blocking `io_uring` wave of up to `IOURING_WAVE_SIZE` candidate reads
    /// for Stage-1 / Stage-2 lookahead overlap (Step B).
    #[cfg(target_os = "linux")]
    pub(crate) fn iouring_submit_wave(
        &self,
        ids_sorted: &[(usize, f32)],
    ) -> std::io::Result<Option<IoUringWave<'_>>> {
        use std::os::unix::io::AsRawFd;

        if self.io_mode != Stage2IoMode::IoUring || ids_sorted.is_empty() {
            return Ok(None);
        }
        let file = match &self.backing {
            Stage2Backing::File(f) => f,
            Stage2Backing::Mmap(_) => return Ok(None),
        };
        let n_s2 = self.meta.n;
        let bpv = self.meta.bytes_per_vec;
        let items: Vec<(usize, f32)> = ids_sorted
            .iter()
            .copied()
            .filter(|&(id, _)| id < n_s2)
            .take(IOURING_WAVE_SIZE)
            .collect();
        if items.is_empty() {
            return Ok(None);
        }
        let n_wave = items.len();
        let fd = io_uring::types::Fd(file.as_raw_fd());
        iouring_with_worker(|worker| {
            if worker.in_flight > 0 {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::WouldBlock,
                    "io_uring worker already has an in-flight wave on this thread",
                ));
            }
            let need = n_wave * bpv;
            if worker.bufs.len() < need {
                worker.bufs.resize(need, 0u8);
            }
            let base_ptr = worker.bufs.as_mut_ptr();
            {
                let mut sq = worker.ring.submission();
                for (slot, &(id, _)) in items.iter().enumerate() {
                    // SAFETY: `worker.bufs` was resized to at least `n_wave * bpv` bytes, and
                    // `slot < n_wave`, so `slot * bpv` is within the buffer or, for a
                    // zero-length read, at most its end. The buffer is not resized while this
                    // wave is in flight.
                    let ptr = unsafe { base_ptr.add(slot * bpv) };
                    let off = self.row_offset(id);
                    let sqe = io_uring::opcode::Read::new(fd, ptr, bpv as u32)
                        .offset(off)
                        .build()
                        .user_data(slot as u64);
                    // SAFETY: Each read targets a disjoint `bpv`-byte slot within `worker.bufs`,
                    // and the validated `bpv` fits in `u32`. `IoUringWave<'_>` borrows `&self`
                    // (keeping `fd` alive), is `!Send`, and `worker.in_flight > 0` blocks any
                    // other use of `worker.bufs` until `iouring_finish_wave` or
                    // `IoUringWave::drop` reaps all completions. If reaping or submission fails,
                    // `iouring_with_worker` drops the ring before freeing the buffer.
                    unsafe {
                        sq.push(&sqe)
                            .expect("io_uring submission queue has capacity >= IOURING_WAVE_SIZE");
                    }
                }
            }
            worker.in_flight += n_wave;
            // Non-blocking submit: kick off NVMe I/O while caller scans Wave-2 clusters.
            loop {
                match worker.ring.submit() {
                    Ok(_) => break,
                    Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                    Err(e) => {
                        // Leave `worker.in_flight > 0` so `iouring_with_worker` closes and
                        // discards this ring instead of hanging on unsubmitted SQEs or poisoning.
                        return Err(e);
                    }
                }
            }
            Ok(Some(IoUringWave {
                store: self,
                items,
                bpv,
                remaining: n_wave,
                _not_send: std::marker::PhantomData,
            }))
        })
    }

    /// Reap an in-flight [`IoUringWave`] submitted via [`Self::iouring_submit_wave`] and score it.
    #[cfg(target_os = "linux")]
    pub(crate) fn iouring_finish_wave(
        &self,
        query: &[f32],
        mut wave: IoUringWave<'_>,
    ) -> std::io::Result<Vec<(usize, f32)>> {
        use std::os::unix::fs::FileExt;

        debug_assert!(std::ptr::eq(self, wave.store));
        let file = match &wave.store.backing {
            Stage2Backing::File(f) => f,
            Stage2Backing::Mmap(_) => {
                wave.remaining = 0;
                return Ok(Vec::new());
            }
        };
        let n_wave = wave.remaining;
        let bpv = wave.bpv;
        let mut out = Vec::with_capacity(n_wave);
        let mut results = vec![0i32; n_wave];

        iouring_with_worker(|worker| {
            // Reap ALL CQEs before touching `worker.bufs` so no kernel DMA aliases Rust refs.
            let reap_res = reap_all_cqes(worker, n_wave, |slot, r| {
                results[slot] = r;
                wave.remaining = wave.remaining.saturating_sub(1);
            });
            reap_res?;
            for (slot, &(id, prefix_ip)) in wave.items.iter().enumerate() {
                let slice = &mut worker.bufs[slot * bpv..(slot + 1) * bpv];
                if results[slot] != bpv as i32 {
                    file.read_exact_at(slice, wave.store.row_offset(id))?;
                }
                out.push((id, wave.store.score_bytes(query, slice, prefix_ip)));
            }
            Ok(out)
        })
    }

    /// Score arbitrary pairs (without truncating to `k`) using the active Stage-2 backend.
    pub fn score_pairs_all(
        &self,
        query: &[f32],
        pairs: &[(usize, f32)],
    ) -> std::io::Result<Vec<(usize, f32)>> {
        if pairs.is_empty() {
            return Ok(Vec::new());
        }
        self.rerank_top_k_with_prefix(query, pairs, pairs.len())
    }
}
