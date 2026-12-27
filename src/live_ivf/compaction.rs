//! Build, compact, and persist the live IVF index.

use super::*;

impl LiveIvfIndex {
    /// Fit IVF on all live rows (main + delta) and replace the slab.
    pub fn build_ivf(&mut self, nlist: usize, seed: u64) -> Result<(), LiveIvfError> {
        if !(16..=16_384).contains(&nlist) {
            return Err(LiveIvfError::InvalidInput(format!(
                "build_ivf nlist {nlist} out of range"
            )));
        }
        // Reconstruct fp32 rows from delta (always available) + require delta-only
        // bootstrap OR that all live rows are already in delta after a full reload.
        let (ids, embs, ts_vec, src_vec) = self.delta.live_rows_with_meta();
        if self.ivf.nlist > 0 && !self.blocks.is_empty() {
            return Err(LiveIvfError::InvalidState(
                "build_ivf on non-empty IVF requires a fp32 corpus reload; use compact_delta for delta-only promotion".into(),
            ));
        }
        if ids.is_empty() {
            return Err(LiveIvfError::InvalidState("build_ivf: no live rows".into()));
        }
        let n = ids.len();
        let d = self.dims;
        let encoder = crate::encoder::EdenPrefixEncoder::new(d, self.eden.clone());
        let (blocks, ivf) = crate::ivf::encode_ivf_packed_with_meta_and_opts(
            &encoder,
            |i| &embs[i * d..(i + 1) * d],
            n,
            nlist,
            d,
            seed,
            Some(&ts_vec),
            Some(&src_vec),
            source::DOC,
            crate::ivf::FitEmeansOpts::from_engine(&self.config),
        );
        // Remap row_perm to corpus ids (encode_ivf_packed uses 0..n indices).
        let mut remapped = ivf;
        for slot in remapped.row_perm.iter_mut() {
            if *slot != u32::MAX {
                *slot = ids[*slot as usize] as u32;
            }
        }
        let max_id = ids.iter().copied().max().unwrap_or(0);
        remapped.next_id = self.next_id.max(max_id + 1);

        // Build Stage-2 aligned by dense corpus-id ordinal (0..=max_id) BEFORE committing
        // main slab or clearing `delta.wal`, so any failure leaves the WAL intact.
        let new_stage2 = if self.config.stage2_rerank {
            let bits = Stage2Bits::from_u8(self.config.stage2_bits).ok_or_else(|| {
                LiveIvfError::InvalidConfig(format!("bad stage2 bits {}", self.config.stage2_bits))
            })?;
            let total_slots = max_id as usize + 1;
            let mut id_to_idx: HashMap<usize, usize> = HashMap::with_capacity(n);
            for (idx, &id) in ids.iter().enumerate() {
                id_to_idx.insert(id as usize, idx);
            }
            let zero = vec![0.0f32; d];
            let path = self.dir.join("stage2.bin");
            let s2_dims = self.config.resolve_stage2_dims(&self.rotation);
            let store = Stage2Store::build_from_f32_with_dims(
                &path,
                |slot| match id_to_idx.get(&slot) {
                    Some(&idx) => &embs[idx * d..(idx + 1) * d],
                    None => &zero,
                },
                total_slots,
                d,
                Some(s2_dims),
                self.config.stage2_quant_mode,
                bits,
            )?;
            Some(store)
        } else {
            None
        };

        let mut new_meta = self
            .delta_meta
            .as_ref()
            .map(|dm| dm.remap_by_row_perm(&remapped.row_perm))
            .filter(|m| !m.is_empty());
        let change = match new_meta.as_mut() {
            Some(m) => crate::commit::MetadataChange::Write(m),
            None => crate::commit::MetadataChange::Keep,
        };
        // Persist main slab and metadata atomically BEFORE clearing delta WAL for crash safety.
        crate::ivf::save_ivf_with_metadata(&self.dir, &blocks, &remapped, change)?;
        self.blocks = BlockSlab::from(blocks);
        self.main_generation = self.main_generation.wrapping_add(1);
        self.ivf = remapped;
        self.stage2 = new_stage2;
        self.delta_meta = None;
        if let Some(m) = new_meta {
            self.ivf_meta = Some(m);
        }
        self.id_to_packed = None;
        self.delta.clear_atomic()?;
        let _ = std::fs::remove_file(self.dir.join("delta").join("delta_metadata.bin"));
        Ok(())
    }

    /// Whether `id` is currently live (not tombstoned) in either the delta buffer or main IVF slab.
    pub fn is_live_id(&self, id: u64) -> bool {
        if self.delta.contains_live_id(id) {
            return true;
        }
        if let Ok(id_u32) = u32::try_from(id) {
            if id_u32 != u32::MAX && self.ivf.row_perm.contains(&id_u32) {
                return true;
            }
        }
        false
    }

    /// Promote delta into main IVF clusters (+ Stage-2 append).
    ///
    /// Rollback-safe: persists `blocks.bin`, `ivf.bin`, and `metadata.bin` together before swapping onto `self`,
    /// deduplicates any delta IDs already committed to `row_perm` (on compaction retry), and
    /// returns an explicit error if any uncompacted delta ID precedes `stage2.meta().n`.
    pub fn compact_delta(&mut self) -> Result<CompactStats, LiveIvfError> {
        let t0 = Instant::now();
        if self.ivf.nlist == 0 {
            let nlist = self
                .config
                .ivf_nlist
                .filter(|&n| n >= 16)
                .unwrap_or_else(|| ((self.live_count() as f64).sqrt() as usize).clamp(16, 4096));
            self.build_ivf(nlist, 1)?;
            return Ok(CompactStats {
                n_compacted: self.ivf.row_perm.iter().filter(|&&r| r != u32::MAX).count(),
                secs: t0.elapsed().as_secs_f64(),
            });
        }
        let (raw_ids, raw_embs, raw_ts, raw_src) = self.delta.live_rows_with_meta();
        let d = self.dims;
        // Filter out any delta IDs already committed in `row_perm` (idempotent compaction retry).
        let existing_main: HashSet<u64> = self
            .ivf
            .row_perm
            .iter()
            .copied()
            .filter(|&r| r != u32::MAX)
            .map(|r| r as u64)
            .collect();
        let mut ids = Vec::with_capacity(raw_ids.len());
        let mut embs = Vec::with_capacity(raw_embs.len());
        let mut ts_vec = Vec::with_capacity(raw_ts.len());
        let mut src_vec = Vec::with_capacity(raw_src.len());
        for (i, &id) in raw_ids.iter().enumerate() {
            if existing_main.contains(&id) {
                continue;
            }
            ids.push(id);
            embs.extend_from_slice(&raw_embs[i * d..(i + 1) * d]);
            ts_vec.push(raw_ts[i]);
            src_vec.push(raw_src[i]);
        }
        if ids.is_empty() {
            // Persist any main-slab tombstones and updated `next_id` before clearing WAL.
            if !self.delta.external_tombstones().is_empty() || self.ivf.next_id < self.next_id {
                let mut next_ivf = self.ivf.clone();
                next_ivf.next_id = next_ivf.next_id.max(self.next_id);
                let change = match self.ivf_meta.as_mut() {
                    Some(m) => crate::commit::MetadataChange::Write(m),
                    None => crate::commit::MetadataChange::Keep,
                };
                crate::ivf::save_ivf_with_metadata(&self.dir, &self.blocks, &next_ivf, change)?;
                self.ivf = next_ivf;
                self.main_generation = self.main_generation.wrapping_add(1);
            }
            self.delta.clear_atomic()?;
            return Ok(CompactStats {
                n_compacted: 0,
                secs: 0.0,
            });
        }
        let n = ids.len();
        let nlist = self.ivf.nlist;

        let mut assigns = vec![0u16; n];
        let mut i = 0;
        while i < n {
            let bsz = (n - i).min(ASSIGN_BATCH);
            let batch = &embs[i * d..(i + bsz) * d];
            let a = assign_centroids_auto_batch(
                batch,
                bsz,
                d,
                &self.ivf.centroids,
                &self.ivf.centroids_mrl,
                nlist,
                self.ivf.omeans.as_ref(),
                self.config.omeans_probe_cells.max(1),
            );
            assigns[i..i + bsz].copy_from_slice(&a);
            i += bsz;
        }

        // Strict Stage-2 ordinal check & append FIRST (using the on-disk store's own `bits`)
        // before mutating `self.blocks`/`self.ivf` or clearing `delta.wal`.
        if self.config.stage2_rerank {
            if let Some(s2) = self.stage2.as_mut() {
                let bits = s2.meta().bits;
                let expected_start = s2.meta().n as u64;
                if let Some(&bad_id) = ids.iter().find(|&&id| id < expected_start) {
                    return Err(LiveIvfError::CorruptData(format!(
                        "compact_delta: uncompacted delta id {bad_id} < stage2.meta().n ({expected_start}); rebuild stage2.bin to restore ordinal alignment"
                    )));
                }
                let max_id = ids.iter().copied().max().unwrap();
                let n_append = (max_id - expected_start) as usize + 1;
                let mut off_to_idx: HashMap<usize, usize> = HashMap::with_capacity(n);
                for (idx, &id) in ids.iter().enumerate() {
                    off_to_idx.insert((id - expected_start) as usize, idx);
                }
                let zero = vec![0.0f32; d];
                s2.append_rows(
                    |off| match off_to_idx.get(&off) {
                        Some(&idx) => &embs[idx * d..(idx + 1) * d],
                        None => &zero,
                    },
                    n_append,
                    bits,
                )?;
            }
        }

        // Build new blocks + repacked IVF into locals and persist to disk BEFORE swapping onto
        // `self`, so a failed `save_ivf_index` leaves in-memory state consistent with disk.
        let mut buckets: Vec<Vec<usize>> = vec![Vec::new(); nlist];
        for (j, &c) in assigns.iter().enumerate() {
            buckets[c as usize].push(j);
        }
        let mut added_blocks: Vec<PaxBlock64> = Vec::new();
        let mut staged_ivf = self.ivf.clone();
        for (c, bucket) in buckets.iter().enumerate() {
            if bucket.is_empty() {
                continue;
            }
            for chunk in bucket.chunks(VECTORS_PER_BLOCK) {
                let mut refs: Vec<&[f32]> = Vec::with_capacity(chunk.len());
                let mut ts = Vec::with_capacity(chunk.len());
                let mut src = Vec::with_capacity(chunk.len());
                let mut slot_rows = [u32::MAX; VECTORS_PER_BLOCK];
                for (s, &ji) in chunk.iter().enumerate() {
                    refs.push(&embs[ji * d..(ji + 1) * d]);
                    ts.push(ts_vec[ji]);
                    src.push(src_vec[ji]);
                    slot_rows[s] = ids[ji] as u32;
                }
                let mut block = encode_block_with_fit(&refs, &ts, &src, d, Some(&self.eden));
                block.header.coarse_cluster_id = c as u16;
                block.recompute_crc();
                added_blocks.push(block);
                staged_ivf.row_perm.extend_from_slice(&slot_rows);
            }
        }
        let staged_blocks = BlockSlab::from(Self::gather_repacked(
            &self.blocks,
            &added_blocks,
            &mut staged_ivf,
        ));
        staged_ivf.next_id = staged_ivf.next_id.max(self.next_id);

        // Persist the staged slab and remapped metadata together before swapping,
        // so a failed save leaves in-memory state consistent with the previous disk image.
        self.persist_compacted(&staged_blocks, &staged_ivf, None)?;
        self.blocks = self.mapped_or(staged_blocks);
        self.main_generation = self.main_generation.wrapping_add(1);
        self.ivf = staged_ivf;
        self.id_to_packed = None;
        self.delta.clear_atomic()?;
        let _ = std::fs::remove_file(self.dir.join("delta").join("delta_metadata.bin"));
        Ok(CompactStats {
            n_compacted: n,
            secs: t0.elapsed().as_secs_f64(),
        })
    }

    /// Commit a compacted slab together with metadata remapped to its physical slots,
    /// then update in-memory metadata. `delta_ids` restricts which delta metadata is merged;
    /// `None` merges all delta metadata.
    pub(super) fn persist_compacted(
        &mut self,
        blocks: &[PaxBlock64],
        next_ivf: &IvfIndex,
        delta_ids: Option<&HashSet<u64>>,
    ) -> Result<(), LiveIvfError> {
        use crate::commit::MetadataChange;
        if self.ivf_meta.is_none() && self.delta_meta.is_none() {
            crate::ivf::save_ivf_index(&self.dir, blocks, next_ivf)?;
            return Ok(());
        }
        let mut merged = merge_compaction_metadata(
            self.ivf_meta.as_ref(),
            self.delta_meta.as_ref(),
            &self.ivf.row_perm,
            &next_ivf.row_perm,
            delta_ids,
        );
        let change = if merged.is_empty() {
            MetadataChange::Remove
        } else {
            MetadataChange::Write(&mut merged)
        };
        crate::ivf::save_ivf_with_metadata(&self.dir, blocks, next_ivf, change)?;
        self.ivf_meta = if merged.is_empty() {
            None
        } else {
            Some(merged)
        };
        if delta_ids.is_none() {
            self.delta_meta = None;
        }
        Ok(())
    }

    /// Build the next slab in cluster order with a single copy of each block.
    /// `next_ivf.row_perm` must contain the rows of `base` followed by the rows of `added`.
    pub(super) fn gather_repacked(
        base: &[PaxBlock64],
        added: &[PaxBlock64],
        next_ivf: &mut IvfIndex,
    ) -> Vec<PaxBlock64> {
        let nlist = next_ivf.nlist;
        let get = |i: usize| -> &PaxBlock64 {
            if i < base.len() {
                &base[i]
            } else {
                &added[i - base.len()]
            }
        };
        let total = base.len() + added.len();
        let mut counts = vec![0usize; nlist];
        for i in 0..total {
            let c = get(i).header.coarse_cluster_id as usize;
            if c < nlist {
                counts[c] += 1;
            }
        }
        let mut offsets = Vec::with_capacity(nlist + 1);
        let mut acc = 0usize;
        offsets.push(0);
        for &c in &counts {
            acc += c;
            offsets.push(acc);
        }
        let mut order = vec![0usize; acc];
        let mut cursor = offsets[..nlist].to_vec();
        for i in 0..total {
            let c = get(i).header.coarse_cluster_id as usize;
            if c < nlist {
                order[cursor[c]] = i;
                cursor[c] += 1;
            }
        }

        let mut new_blocks = Vec::with_capacity(acc);
        let mut new_perm = Vec::with_capacity(acc * VECTORS_PER_BLOCK);
        for bi in order {
            new_blocks.push(*get(bi));
            let start = bi * VECTORS_PER_BLOCK;
            for s in 0..VECTORS_PER_BLOCK {
                new_perm.push(
                    next_ivf
                        .row_perm
                        .get(start + s)
                        .copied()
                        .unwrap_or(u32::MAX),
                );
            }
        }
        next_ivf.row_perm = new_perm;
        next_ivf.cluster_ranges = offsets
            .windows(2)
            .map(|w| (w[0] as u32, w[1] as u32))
            .collect();
        new_blocks
    }

    /// Snapshot delta rows and read-only IVF routing metadata under a shared read lock
    /// so heavy centroid assignment and `PaxBlock64` encoding can run lock-free off to
    /// the side during background shadow compaction.
    ///
    /// Returns `Ok(None)` when there is nothing to compact, or `Err` is not used here:
    /// if the index is still in bootstrap mode (`ivf.nlist == 0`), returns `None` so
    /// the caller falls back to synchronous `compact_delta()`.
    pub(crate) fn snapshot_for_shadow_compaction(&self) -> Option<ShadowCompactionSnapshot> {
        if self.ivf.nlist == 0 {
            return None;
        }
        let (ids, embs, ts_vec, src_vec) = self.delta.live_rows_with_meta();
        let ext_tombstones: HashSet<u64> =
            self.delta.external_tombstones().iter().copied().collect();
        if ids.is_empty() && ext_tombstones.is_empty() {
            return None;
        }
        Some(ShadowCompactionSnapshot {
            ids,
            embs,
            ts_vec,
            src_vec,
            ext_tombstones,
            dims: self.dims,
            nlist: self.ivf.nlist,
            centroids: self.ivf.centroids.clone(),
            centroids_mrl: self.ivf.centroids_mrl.clone(),
            omeans: self.ivf.omeans.clone(),
            omeans_probe_cells: self.config.omeans_probe_cells.max(1),
            eden: self.eden.clone(),
            main: None,
        })
    }

    /// Apply a lock-free [`ShadowCompactionPlan`] under a brief write lock, reconciling
    /// any foreground tombstones or new inserts that arrived while the shadow plan was
    /// being built.
    pub(crate) fn apply_shadow_compaction(
        &mut self,
        mut plan: ShadowCompactionPlan,
    ) -> Result<CompactStats, LiveIvfError> {
        let t0 = plan.started_at;
        if self.ivf.nlist == 0 || self.ivf.nlist != plan.nlist {
            return self.compact_delta();
        }
        let d = self.dims;
        // Identify which snapshotted IDs are still live in delta (not tombstoned mid-flight).
        let mut surviving_indices: Vec<usize> = Vec::with_capacity(plan.ids.len());
        let mut compacted_ids: HashSet<u64> = HashSet::with_capacity(plan.ids.len());
        for (idx, &id) in plan.ids.iter().enumerate() {
            if self.delta.embedding_for_id(id).is_some() {
                surviving_indices.push(idx);
                compacted_ids.insert(id);
            }
        }
        let n_surviving = surviving_indices.len();

        // Append Stage-2 rows FIRST (before mutating main slab or WAL) for crash safety.
        if self.config.stage2_rerank && n_surviving > 0 {
            if let Some(s2) = self.stage2.as_mut() {
                let bits = s2.meta().bits;
                let expected_start = s2.meta().n as u64;
                if let Some(bad_id) = surviving_indices
                    .iter()
                    .map(|&idx| plan.ids[idx])
                    .find(|&id| id < expected_start)
                {
                    return Err(LiveIvfError::CorruptData(format!(
                        "apply_shadow_compaction: uncompacted delta id {bad_id} < stage2.meta().n ({expected_start}); rebuild stage2.bin to restore ordinal alignment"
                    )));
                }
                let max_id = surviving_indices
                    .iter()
                    .map(|&idx| plan.ids[idx])
                    .max()
                    .unwrap();
                let n_append = (max_id - expected_start) as usize + 1;
                let mut off_to_idx: HashMap<usize, usize> = HashMap::with_capacity(n_surviving);
                for &idx in &surviving_indices {
                    off_to_idx.insert((plan.ids[idx] - expected_start) as usize, idx);
                }
                let zero = vec![0.0f32; d];
                s2.append_rows(
                    |off| match off_to_idx.get(&off) {
                        Some(&idx) => &plan.embs[idx * d..(idx + 1) * d],
                        None => &zero,
                    },
                    n_append,
                    bits,
                )?;
            }
        }

        let published = match plan.prepared.take() {
            Some(prepared) => self.try_publish_prepared_shadow(
                prepared,
                &compacted_ids,
                &plan.ids,
                &plan.ext_tombstones,
            )?,
            None => false,
        };

        // Stage the spliced slab and persist it before swapping, so a failed save
        // leaves in-memory state consistent with disk.
        if !published {
            let mut added_blocks: Vec<PaxBlock64> = Vec::new();
            let mut staged_ivf = self.ivf.clone();
            for (mut block, mut slot_rows) in plan.new_blocks {
                let mut any_live = false;
                let mut mutated = false;
                for (s, rid) in slot_rows.iter_mut().enumerate() {
                    if *rid != u32::MAX {
                        if !compacted_ids.contains(&(*rid as u64)) {
                            *rid = u32::MAX;
                            block.set_tombstone(s);
                            mutated = true;
                        } else {
                            any_live = true;
                        }
                    }
                }
                if !any_live {
                    continue;
                }
                if mutated {
                    block.recompute_crc();
                }
                added_blocks.push(block);
                staged_ivf.row_perm.extend_from_slice(&slot_rows);
            }

            let staged_blocks = if n_surviving > 0 {
                BlockSlab::from(Self::gather_repacked(
                    &self.blocks,
                    &added_blocks,
                    &mut staged_ivf,
                ))
            } else {
                self.blocks.clone()
            };
            if n_surviving > 0
                || !plan.ext_tombstones.is_empty()
                || staged_ivf.next_id < self.next_id
            {
                staged_ivf.next_id = staged_ivf.next_id.max(self.next_id);
                self.persist_compacted(&staged_blocks, &staged_ivf, Some(&compacted_ids))?;
                self.blocks = self.mapped_or(staged_blocks);
                self.main_generation = self.main_generation.wrapping_add(1);
                self.ivf = staged_ivf;
                self.id_to_packed = None;
            }
        }

        // Remove only the compacted IDs and already-persisted external tombstones so any
        // foreground inserts/deletes that arrived during Phase 2 remain intact in delta.
        self.delta
            .remove_compacted_and_tombstones(&compacted_ids, &plan.ext_tombstones)?;
        if let Some(dm) = self.delta_meta.as_mut() {
            for &id in &compacted_ids {
                if let Ok(id_u32) = u32::try_from(id) {
                    dm.remove_id(id_u32);
                }
            }
            self.save_delta_metadata()?;
        }
        Ok(CompactStats {
            n_compacted: n_surviving,
            secs: t0.elapsed().as_secs_f64(),
        })
    }

    pub fn save_main(&self) -> Result<(), LiveIvfError> {
        crate::ivf::save_ivf_index(&self.dir, &self.blocks, &self.ivf)?;
        Ok(())
    }
}
