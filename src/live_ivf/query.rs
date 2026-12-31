//! Query execution for the live IVF index.

use super::*;

impl LiveIvfIndex {
    /// Scan IVF + delta; optional Stage-2; return corpus ids + timers.
    pub fn query_vector(
        &self,
        query: &[f32],
        nprobe: usize,
        shortlist_cand: usize,
    ) -> Result<QueryVectorResult, LiveIvfError> {
        let res =
            self.query_vector_scored(query, nprobe, shortlist_cand, self.config.stage2_top_k)?;
        Ok(QueryVectorResult {
            ids: res.hits.into_iter().map(|(id, _)| id).collect(),
            scan_ms: res.scan_ms,
            stage2_ms: res.stage2_ms,
            centroid_ms: res.centroid_ms,
        })
    }

    /// Scan IVF + delta; optional Stage-2; return `(corpus_id, score)` pairs + timers.
    ///
    /// Wires `prefix_ip` into `rerank_top_k_with_prefix` (supporting `Residual4Bit`/`Residual2Bit`)
    /// and scores fresh un-compacted delta rows (`id >= stage2.meta().n`) via exact fp32 dot
    /// product against the rotated query.
    pub fn query_vector_scored(
        &self,
        query: &[f32],
        nprobe: usize,
        shortlist_cand: usize,
        stage2_top_k: usize,
    ) -> Result<ScoredQueryResult, LiveIvfError> {
        self.query_vector_scored_filtered(
            query,
            nprobe,
            shortlist_cand,
            stage2_top_k,
            BlockFilter::default(),
        )
    }

    /// Scan IVF + delta with optional temporal (`time_lo`/`time_hi`) and `source_mask` filtering;
    /// optional Stage-2; return `(corpus_id, score)` pairs + timers.
    pub fn query_vector_scored_filtered(
        &self,
        query: &[f32],
        nprobe: usize,
        shortlist_cand: usize,
        stage2_top_k: usize,
        filter: BlockFilter,
    ) -> Result<ScoredQueryResult, LiveIvfError> {
        let out = self.run_query_internal(
            query,
            nprobe,
            shortlist_cand,
            stage2_top_k,
            filter,
            false,
            None,
            false,
        )?;
        Ok(ScoredQueryResult {
            hits: out.hits,
            scan_ms: out.scan_ms,
            stage2_ms: out.stage2_ms,
            centroid_ms: out.centroid_ms,
        })
    }

    /// Scan IVF + delta with optional [`BlockFilter`] and exact Roaring-bitmap [`FilterExpr`]
    /// using 3-regime selectivity-adaptive routing:
    /// - **Regime A (Ultra-Low Selectivity):** `phys_matches.len() <= shortlist_cand` — skips
    ///   Stage-1 completely and scores matching physical slots directly in Stage-2 `Int8`.
    /// - **Regime B (Low Selectivity):** `matching_blocks <= nprobe_blocks` — skips IVF centroid
    ///   pruning and iterates `iter_block_masks(&phys_matches)` with `scan_block_masked`.
    /// - **Regime C (Medium/High Selectivity):** normal IVF `nprobe` routing + `block_mask_u64`
    ///   skip-or-scan with `scan_block_masked`.
    ///
    /// When `metadata_filter` is `None`, delegates directly to [`Self::query_vector_scored_filtered`]
    /// with zero overhead.
    pub fn query_vector_scored_with_metadata(
        &self,
        query: &[f32],
        nprobe: usize,
        shortlist_cand: usize,
        stage2_top_k: usize,
        filter: BlockFilter,
        metadata_filter: Option<&FilterExpr>,
    ) -> Result<ScoredQueryResult, LiveIvfError> {
        let Some(expr) = metadata_filter else {
            return self.query_vector_scored_filtered(
                query,
                nprobe,
                shortlist_cand,
                stage2_top_k,
                filter,
            );
        };

        let q_rot = self.rotation.rotate_query(query);
        let q: &[f32] = &q_rot;
        let eff_k = stage2_top_k.max(1);
        let s2_dims = self
            .stage2
            .as_ref()
            .map(|s| s.meta().dims)
            .unwrap_or(self.dims)
            .min(q.len());

        let t_scan = Instant::now();
        let mut centroid_ms = 0.0;
        let mut stage2_ms = 0.0;
        let mut hits: Vec<(usize, f32)> = Vec::new();

        // --- 1. Compacted IVF tier (zero logical->physical projection at query time) ---
        if !self.blocks.is_empty() && !self.ivf.row_perm.is_empty() {
            let universe_len = self.ivf.row_perm.len() as u32;
            let phys_matches = match self.ivf_meta.as_ref() {
                Some(im) => im.evaluate(expr, universe_len),
                None => MetadataIndex::new().evaluate(expr, universe_len),
            };
            let n_phys = phys_matches.len();

            if n_phys > 0 {
                let mut cfg = self.config.clone();
                cfg.shortlist_cand = shortlist_cand;
                if filter.time_lo.is_some() || filter.time_hi.is_some() {
                    cfg.temporal_filter_enable = true;
                }

                if let (true, Some(s2)) = (
                    n_phys <= shortlist_cand as u64 && self.config.stage2_rerank,
                    self.stage2.as_ref(),
                ) {
                    // Regime A — Ultra-Low Selectivity: skip Stage-1, score matching slots directly in Stage-2.
                    let n_s2 = s2.meta().n;
                    let mut in_range: Vec<(usize, f32)> = Vec::with_capacity(n_phys as usize);
                    for phys_slot in phys_matches.iter() {
                        let p = phys_slot as usize;
                        let bi = p / VECTORS_PER_BLOCK;
                        let slot = p % VECTORS_PER_BLOCK;
                        let Some(blk) = self.blocks.get(bi) else {
                            continue;
                        };
                        if (blk.header.tombstone_mask & (1u64 << slot)) != 0 {
                            continue;
                        }
                        if cfg.temporal_filter_enable {
                            if let Some(lo) = filter.time_lo {
                                if blk.header.max_timestamp < lo {
                                    continue;
                                }
                            }
                            if let Some(hi) = filter.time_hi {
                                if blk.header.min_timestamp > hi {
                                    continue;
                                }
                            }
                        }
                        if let Some(mask) = filter.source_mask {
                            if mask != 0 && (blk.header.source_mask & mask) == 0 {
                                continue;
                            }
                        }
                        if let Some(&rid) = self.ivf.row_perm.get(p) {
                            if rid != u32::MAX && (rid as usize) < n_s2 {
                                in_range.push((rid as usize, 0.0));
                            }
                        }
                    }
                    if !in_range.is_empty() {
                        let t1 = Instant::now();
                        hits = s2.rerank_top_k_with_prefix(q, &in_range, eff_k)?;
                        stage2_ms = t1.elapsed().as_secs_f64() * 1000.0;
                    }
                } else {
                    let matching_blocks = count_matching_blocks(&phys_matches);
                    let nprobe_eff = nprobe.min(self.ivf.nlist.max(1));
                    let nprobe_blocks = if self.ivf.nlist > 0 {
                        (self.blocks.len() * nprobe_eff).div_ceil(self.ivf.nlist)
                    } else {
                        0
                    };

                    let pipe = QueryPipeline::with_eden(&cfg, &self.eden);
                    let plan = pipe.build_plan(q);
                    let mut shortlist = Shortlist::new(shortlist_cand);

                    if matching_blocks <= nprobe_blocks || self.ivf.nlist == 0 {
                        // Regime B — Low Selectivity: bypass IVF centroids and scan matching blocks directly.
                        for (bi, mask) in iter_block_masks(&phys_matches) {
                            if let Some(blk) = self.blocks.get(bi as usize) {
                                crate::scan::scan_block_masked(
                                    blk,
                                    bi,
                                    &plan,
                                    &cfg,
                                    &mut shortlist,
                                    filter,
                                    mask,
                                    None,
                                );
                            }
                        }
                    } else {
                        // Regime C — Medium/High Selectivity: normal IVF nprobe + per-block mask skip-or-scan.
                        let (probed_clusters, c_ms) = self.ivf.select_clusters_timed_with_probe(
                            q,
                            nprobe,
                            self.config.omeans_probe_cells,
                        );
                        centroid_ms = c_ms;
                        let mut seen = vec![false; self.ivf.cluster_ranges.len()];
                        for &c in &probed_clusters {
                            if c >= seen.len() || seen[c] {
                                continue;
                            }
                            seen[c] = true;
                            let (lo, hi) = self.ivf.cluster_ranges[c];
                            if lo >= hi {
                                continue;
                            }
                            let lo_i = lo as usize;
                            let hi_i = (hi as usize).min(self.blocks.len());
                            for bi in lo_i..hi_i {
                                let mask = block_mask_u64(&phys_matches, bi as u32);
                                if mask == 0 {
                                    continue;
                                }
                                crate::scan::scan_block_masked(
                                    &self.blocks[bi],
                                    bi as u32,
                                    &plan,
                                    &cfg,
                                    &mut shortlist,
                                    filter,
                                    mask,
                                    None,
                                );
                            }
                        }
                    }

                    let scanned = shortlist.into_sorted();
                    let mut candidates: Vec<(usize, f32, f32)> = Vec::with_capacity(scanned.len());
                    for h in &scanned {
                        let packed = h.id.block as usize * VECTORS_PER_BLOCK + h.id.slot as usize;
                        if let Some(&rid) = self.ivf.row_perm.get(packed) {
                            if rid != u32::MAX {
                                candidates.push((rid as usize, h.score, h.prefix_ip));
                            }
                        }
                    }
                    if self.config.stage2_rerank {
                        if let Some(s2) = self.stage2.as_ref() {
                            let t1 = Instant::now();
                            let n_s2 = s2.meta().n;
                            let in_range: Vec<(usize, f32)> = candidates
                                .iter()
                                .filter(|&&(id, _, _)| id < n_s2)
                                .map(|&(id, _, pip)| (id, pip))
                                .collect();
                            if !in_range.is_empty() {
                                hits = s2.rerank_top_k_with_prefix(q, &in_range, eff_k)?;
                            }
                            stage2_ms = t1.elapsed().as_secs_f64() * 1000.0;
                        } else {
                            hits = candidates
                                .into_iter()
                                .take(eff_k)
                                .map(|(id, sc, _)| (id, sc))
                                .collect();
                        }
                    } else {
                        hits = candidates
                            .into_iter()
                            .take(eff_k)
                            .map(|(id, sc, _)| (id, sc))
                            .collect();
                    }
                }
            }
        }
        let scan_ms = (t_scan.elapsed().as_secs_f64() * 1000.0 - stage2_ms).max(0.0);

        // --- 2. Live Delta tier (keyed by logical row_id, scored aligned to stage2_dims) ---
        if !self.delta.is_empty() {
            let universe_len = self.next_id.min(u32::MAX as u64) as u32;
            let delta_matches = match self.delta_meta.as_ref() {
                Some(dm) => dm.evaluate(expr, universe_len),
                None => MetadataIndex::new().evaluate(expr, universe_len),
            };
            if !delta_matches.is_empty() {
                let (d_ids, d_embs, d_ts, d_src) = self.delta.live_rows_with_meta();
                let check_filter = !filter.is_empty();
                let d_full = self.dims;
                let mut delta_hits = Vec::new();
                for (i, &id) in d_ids.iter().enumerate() {
                    if id <= u32::MAX as u64 && delta_matches.contains(id as u32) {
                        if check_filter && !filter.matches_row(d_ts[i], d_src[i]) {
                            continue;
                        }
                        let emb = &d_embs[i * d_full..(i + 1) * d_full];
                        let d_eff = s2_dims.min(emb.len());
                        let sc = crate::embed::dot(&q[..d_eff], &emb[..d_eff]);
                        delta_hits.push((id as usize, sc));
                    }
                }
                if !delta_hits.is_empty() {
                    hits.extend(delta_hits);
                    hits.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                    hits.truncate(eff_k);
                }
            }
        }

        Ok(ScoredQueryResult {
            hits,
            scan_ms,
            stage2_ms,
            centroid_ms,
        })
    }

    /// Scan IVF + delta with optional [`BlockFilter`] and an optional row-ID `predicate`
    /// evaluated on candidate corpus IDs before Stage-2/delta rescoring.
    pub fn query_vector_scored_with_predicate<F>(
        &self,
        query: &[f32],
        nprobe: usize,
        shortlist_cand: usize,
        stage2_top_k: usize,
        filter: BlockFilter,
        predicate: Option<F>,
    ) -> Result<ScoredQueryResult, LiveIvfError>
    where
        F: Fn(usize) -> bool + Sync,
    {
        let pred_ref: Option<&dyn Fn(usize) -> bool> =
            predicate.as_ref().map(|f| f as &dyn Fn(usize) -> bool);
        let out = self.run_query_internal(
            query,
            nprobe,
            shortlist_cand,
            stage2_top_k,
            filter,
            false,
            pred_ref,
            false,
        )?;
        Ok(ScoredQueryResult {
            hits: out.hits,
            scan_ms: out.scan_ms,
            stage2_ms: out.stage2_ms,
            centroid_ms: out.centroid_ms,
        })
    }

    /// Scan IVF + delta directly on a pre-rotated query (`rotated_query = Q * query`),
    /// skipping [`OrthogonalRotation::rotate_query`], with optional [`BlockFilter`] and row-ID `predicate`.
    pub fn query_prerotated_scored_with_predicate<F>(
        &self,
        rotated_query: &[f32],
        nprobe: usize,
        shortlist_cand: usize,
        stage2_top_k: usize,
        filter: BlockFilter,
        predicate: Option<F>,
    ) -> Result<ScoredQueryResult, LiveIvfError>
    where
        F: Fn(usize) -> bool + Sync,
    {
        let pred_ref: Option<&dyn Fn(usize) -> bool> =
            predicate.as_ref().map(|f| f as &dyn Fn(usize) -> bool);
        let out = self.run_query_internal(
            rotated_query,
            nprobe,
            shortlist_cand,
            stage2_top_k,
            filter,
            true,
            pred_ref,
            false,
        )?;
        Ok(ScoredQueryResult {
            hits: out.hits,
            scan_ms: out.scan_ms,
            stage2_ms: out.stage2_ms,
            centroid_ms: out.centroid_ms,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_query_internal(
        &self,
        query: &[f32],
        nprobe: usize,
        shortlist_cand: usize,
        stage2_top_k: usize,
        filter: BlockFilter,
        already_rotated: bool,
        row_predicate: Option<&dyn Fn(usize) -> bool>,
        collect_diag: bool,
    ) -> Result<InternalQueryOutput, LiveIvfError> {
        let mut scratch_guard = QueryScratchGuard::acquire();
        let scratch = scratch_guard.get_mut();
        let t_rot = if collect_diag && !already_rotated {
            Some(Instant::now())
        } else {
            None
        };
        let query: &[f32] = if already_rotated {
            if query.len() != self.dims {
                return Err(LiveIvfError::DimensionMismatch(format!(
                    "rotated query len {} != index dims {}",
                    query.len(),
                    self.dims
                )));
            }
            query
        } else {
            scratch.q_rot.resize(self.rotation.rows(), 0.0);
            self.rotation.rotate_query_into(query, &mut scratch.q_rot);
            &scratch.q_rot
        };
        let rotate_us = t_rot
            .map(|t| t.elapsed().as_secs_f64() * 1e6)
            .unwrap_or(0.0);
        let mut scan_cfg = self.config.scan_config();
        scan_cfg.shortlist_cand = shortlist_cand;
        if filter.time_lo.is_some() || filter.time_hi.is_some() {
            scan_cfg.temporal_filter_enable = true;
        }
        let pipe = QueryPipeline::with_eden(&self.config, &self.eden);
        let plan = pipe.build_plan(query);

        // Scan timer matches retrieval-bench: excludes plan build, includes centroid select.
        let t_scan = Instant::now();
        let (probed_clusters, centroid_ms) = if self.ivf.nlist > 0 && !self.blocks.is_empty() {
            self.ivf
                .select_clusters_timed_with_probe(query, nprobe, self.config.omeans_probe_cells)
        } else {
            (Vec::new(), 0.0)
        };
        // (corpus_id, scan_score, prefix_ip)
        scratch.candidates.clear();
        if let Some(pred) = row_predicate {
            let mut shortlist = Shortlist::new(shortlist_cand);
            let mut per_blk_scan = scan_cfg;
            per_blk_scan.shortlist_cand = VECTORS_PER_BLOCK;
            if !probed_clusters.is_empty() {
                scratch.seen_clusters.clear();
                scratch
                    .seen_clusters
                    .resize(self.ivf.cluster_ranges.len(), false);
                for &c in &probed_clusters {
                    if c >= scratch.seen_clusters.len() || scratch.seen_clusters[c] {
                        continue;
                    }
                    scratch.seen_clusters[c] = true;
                    let (lo, hi) = self.ivf.cluster_ranges[c];
                    if lo >= hi {
                        continue;
                    }
                    let lo_i = lo as usize;
                    let hi_i = (hi as usize).min(self.blocks.len());
                    for bi in lo_i..hi_i {
                        if bi + 1 < hi_i {
                            crate::scan::prefetch_block(&self.blocks[bi + 1]);
                        }
                        let mut blk_sl =
                            Shortlist::with_floor(VECTORS_PER_BLOCK, shortlist.threshold());
                        crate::scan::scan_block_filtered_with_scan_cfg(
                            &self.blocks[bi],
                            bi as u32,
                            &plan,
                            per_blk_scan,
                            &mut blk_sl,
                            filter,
                            None,
                        );
                        for h in blk_sl.into_sorted() {
                            let packed = bi * VECTORS_PER_BLOCK + h.id.slot as usize;
                            if let Some(&r) = self.ivf.row_perm.get(packed) {
                                if r != u32::MAX && pred(r as usize) {
                                    shortlist.push(h);
                                }
                            }
                        }
                    }
                }
            }
            if !self.delta.is_empty() {
                let sealed = self.delta.sealed_blocks();
                let sealed_count = sealed.len() as u32;
                let delta_base = self.blocks.len() as u32;
                let slot_ids = self.delta.slot_ids();
                let open_ids = self.delta.open_ids();
                let check_row_filter = !filter.is_empty();
                for (bi, blk) in sealed.iter().enumerate() {
                    if let Some(next) = sealed.get(bi + 1) {
                        crate::scan::prefetch_block(next);
                    }
                    let mut blk_sl =
                        Shortlist::with_floor(VECTORS_PER_BLOCK, shortlist.threshold());
                    crate::scan::scan_block_filtered_with_scan_cfg(
                        blk,
                        bi as u32,
                        &plan,
                        per_blk_scan,
                        &mut blk_sl,
                        filter,
                        None,
                    );
                    for h in blk_sl.into_sorted() {
                        let packed = bi * VECTORS_PER_BLOCK + h.id.slot as usize;
                        let Some(&id) = slot_ids.get(packed) else {
                            continue;
                        };
                        if id == u64::MAX {
                            continue;
                        }
                        if check_row_filter {
                            if let Some((ts, src)) = self.delta.meta_for_id(id) {
                                if !filter.matches_row(ts, src) {
                                    continue;
                                }
                            }
                        }
                        if !pred(id as usize) {
                            continue;
                        }
                        shortlist.push(ScoredHit {
                            id: crate::block::VectorId::new(delta_base + bi as u32, h.id.slot),
                            score: h.score,
                            prefix_ip: h.prefix_ip,
                        });
                    }
                }
                if let Some(open_blk) = self.delta.encode_open_block_opt() {
                    let mut open_sl =
                        Shortlist::with_floor(VECTORS_PER_BLOCK, shortlist.threshold());
                    crate::scan::scan_block_filtered_with_scan_cfg(
                        &open_blk,
                        0,
                        &plan,
                        per_blk_scan,
                        &mut open_sl,
                        filter,
                        None,
                    );
                    for h in open_sl.into_sorted() {
                        let Some(&id) = open_ids.get(h.id.slot as usize) else {
                            continue;
                        };
                        if id == u64::MAX {
                            continue;
                        }
                        if check_row_filter {
                            if let Some((ts, src)) = self.delta.meta_for_id(id) {
                                if !filter.matches_row(ts, src) {
                                    continue;
                                }
                            }
                        }
                        if !pred(id as usize) {
                            continue;
                        }
                        shortlist.push(ScoredHit {
                            id: crate::block::VectorId::new(delta_base + sealed_count, h.id.slot),
                            score: h.score,
                            prefix_ip: h.prefix_ip,
                        });
                    }
                }
            }
            let delta_base = self.blocks.len() as u32;
            let sealed_len = self.delta.sealed_blocks().len();
            let slot_ids = self.delta.slot_ids();
            let open_ids = self.delta.open_ids();
            let scanned = shortlist.into_sorted();
            scratch.candidates.reserve(scanned.len());
            for h in &scanned {
                if h.id.block >= delta_base {
                    let local = (h.id.block - delta_base) as usize;
                    let id_opt = if local < sealed_len {
                        let packed = local * VECTORS_PER_BLOCK + h.id.slot as usize;
                        slot_ids.get(packed).copied()
                    } else {
                        open_ids.get(h.id.slot as usize).copied()
                    };
                    if let Some(id) = id_opt {
                        if id != u64::MAX {
                            scratch.candidates.push((id as usize, h.score, h.prefix_ip));
                        }
                    }
                } else {
                    let packed = h.id.block as usize * VECTORS_PER_BLOCK + h.id.slot as usize;
                    if let Some(&r) = self.ivf.row_perm.get(packed) {
                        if r != u32::MAX {
                            scratch.candidates.push((r as usize, h.score, h.prefix_ip));
                        }
                    }
                }
            }
        } else if self.delta.is_empty() {
            // Fast path: identical to retrieval-bench IVF scan (no shortlist merge).
            if !probed_clusters.is_empty() {
                let hits = crate::ivf::scan_ivf_blocks_with_clusters_filtered_with_scan_cfg(
                    &self.blocks,
                    &plan,
                    scan_cfg,
                    &self.ivf,
                    &probed_clusters,
                    filter,
                );
                scratch.candidates.reserve(hits.len());
                for h in &hits {
                    let packed = h.id.block as usize * VECTORS_PER_BLOCK + h.id.slot as usize;
                    if let Some(&r) = self.ivf.row_perm.get(packed) {
                        if r != u32::MAX {
                            scratch.candidates.push((r as usize, h.score, h.prefix_ip));
                        }
                    }
                }
            }
        } else {
            let mut shortlist = Shortlist::new(shortlist_cand);
            if !probed_clusters.is_empty() {
                for h in crate::ivf::scan_ivf_blocks_with_clusters_filtered_with_scan_cfg(
                    &self.blocks,
                    &plan,
                    scan_cfg,
                    &self.ivf,
                    &probed_clusters,
                    filter,
                ) {
                    shortlist.push(h);
                }
            }
            // Scan sealed delta blocks by reference (zero clone) + optional stack open block.
            let sealed = self.delta.sealed_blocks();
            let sealed_count = sealed.len() as u32;
            let delta_base = self.blocks.len() as u32;
            if !sealed.is_empty() {
                let mut delta_sl = Shortlist::new(shortlist_cand);
                crate::scan::scan_blocks_into_filtered_with_scan_cfg(
                    sealed,
                    &plan,
                    scan_cfg,
                    &mut delta_sl,
                    filter,
                );
                for h in delta_sl.into_sorted() {
                    shortlist.push(ScoredHit {
                        id: crate::block::VectorId::new(delta_base + h.id.block, h.id.slot),
                        score: h.score,
                        prefix_ip: h.prefix_ip,
                    });
                }
            }
            if let Some(open_blk) = self.delta.encode_open_block_opt() {
                let mut open_sl = Shortlist::new(shortlist_cand);
                crate::scan::scan_blocks_into_filtered_with_scan_cfg(
                    std::slice::from_ref(&open_blk),
                    &plan,
                    scan_cfg,
                    &mut open_sl,
                    filter,
                );
                for h in open_sl.into_sorted() {
                    shortlist.push(ScoredHit {
                        id: crate::block::VectorId::new(delta_base + sealed_count, h.id.slot),
                        score: h.score,
                        prefix_ip: h.prefix_ip,
                    });
                }
            }
            let scanned = shortlist.into_sorted();
            let slot_ids = self.delta.slot_ids();
            let open_ids = self.delta.open_ids();
            let check_row_filter = !filter.is_empty();
            scratch.candidates.reserve(scanned.len());
            for h in &scanned {
                if h.id.block >= delta_base {
                    let local = (h.id.block - delta_base) as usize;
                    let id_opt = if local < sealed.len() {
                        let packed = local * VECTORS_PER_BLOCK + h.id.slot as usize;
                        slot_ids.get(packed).copied()
                    } else {
                        open_ids.get(h.id.slot as usize).copied()
                    };
                    if let Some(id) = id_opt {
                        if id != u64::MAX {
                            if check_row_filter {
                                if let Some((ts, src)) = self.delta.meta_for_id(id) {
                                    if !filter.matches_row(ts, src) {
                                        continue;
                                    }
                                }
                            }
                            scratch.candidates.push((id as usize, h.score, h.prefix_ip));
                        }
                    }
                } else {
                    let packed = h.id.block as usize * VECTORS_PER_BLOCK + h.id.slot as usize;
                    if let Some(&r) = self.ivf.row_perm.get(packed) {
                        if r != u32::MAX {
                            scratch.candidates.push((r as usize, h.score, h.prefix_ip));
                        }
                    }
                }
            }
        }
        let scan_ms = t_scan.elapsed().as_secs_f64() * 1000.0;
        let shortlist_ids = if collect_diag {
            scratch.candidates.iter().map(|&(id, _, _)| id).collect()
        } else {
            Vec::new()
        };

        let mut hits: Vec<(usize, f32)> = Vec::new();
        let mut stage2_ms = 0.0;
        let eff_k = stage2_top_k.max(1);
        if self.config.stage2_rerank {
            if let Some(s2) = self.stage2.as_ref() {
                let t1 = Instant::now();
                let n_s2 = s2.meta().n;
                let s2_dims = s2.meta().dims.min(query.len());
                scratch.pending_new.clear();
                scratch.in_range.clear();
                scratch.in_range.reserve(scratch.candidates.len());
                for &(id, scan_sc, prefix_ip) in &scratch.candidates {
                    if id < n_s2 {
                        scratch.in_range.push((id, prefix_ip));
                    } else {
                        let exact_sc = self
                            .delta
                            .embedding_for_id(id as u64)
                            .map(|emb| {
                                let d = s2_dims.min(emb.len());
                                crate::embed::dot(&query[..d], &emb[..d])
                            })
                            .unwrap_or(scan_sc);
                        scratch.pending_new.push((id, exact_sc));
                    }
                }
                let mut top = s2.rerank_top_k_with_prefix(query, &scratch.in_range, eff_k)?;
                stage2_ms = t1.elapsed().as_secs_f64() * 1000.0;
                if !scratch.pending_new.is_empty() {
                    top.extend(scratch.pending_new.iter().copied());
                    top.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                    top.truncate(eff_k);
                }
                hits = top;
            } else if !self.delta.is_empty() {
                let t1 = Instant::now();
                let mut top: Vec<(usize, f32)> = scratch
                    .candidates
                    .iter()
                    .map(|&(id, scan_sc, _)| {
                        let exact_sc = self
                            .delta
                            .embedding_for_id(id as u64)
                            .map(|emb| {
                                let d = query.len().min(emb.len());
                                crate::embed::dot(&query[..d], &emb[..d])
                            })
                            .unwrap_or(scan_sc);
                        (id, exact_sc)
                    })
                    .collect();
                top.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                top.truncate(eff_k);
                stage2_ms = t1.elapsed().as_secs_f64() * 1000.0;
                hits = top;
            }
        }
        if hits.is_empty() && !scratch.candidates.is_empty() {
            hits = if collect_diag {
                scratch
                    .candidates
                    .iter()
                    .take(eff_k)
                    .map(|&(id, sc, _)| (id, sc))
                    .collect()
            } else {
                scratch
                    .candidates
                    .iter()
                    .map(|&(id, sc, _)| (id, sc))
                    .collect()
            };
        }

        Ok(InternalQueryOutput {
            probed_clusters: if collect_diag {
                probed_clusters
            } else {
                Vec::new()
            },
            shortlist_ids,
            hits,
            rotate_us,
            centroid_ms,
            scan_ms,
            stage2_ms,
        })
    }

    /// Two-wave Stage-1 / Stage-2 lookahead pipeline (`io_uring` overlap on Linux).
    ///
    /// Splits `nprobe` into Wave 1 (top ~20 nearest clusters) and Wave 2 (remaining clusters).
    /// Immediately submits Wave-1 provisional candidates via non-blocking `io_uring` *before*
    /// scanning Wave 2, then drains Wave-1 completions and fetches only newly discovered Wave-2
    /// candidates — guaranteeing 100% exact shortlist and Stage-2 score parity.
    pub fn query_vector_lookahead(
        &self,
        query: &[f32],
        nprobe: usize,
        shortlist_cand: usize,
    ) -> Result<QueryVectorResult, LiveIvfError> {
        #[cfg(not(target_os = "linux"))]
        {
            self.query_vector(query, nprobe, shortlist_cand)
        }
        #[cfg(target_os = "linux")]
        {
            let s2 = match self.stage2.as_ref() {
                Some(s2)
                    if self.config.stage2_rerank
                        && self.delta.is_empty()
                        && self.ivf.nlist > 0
                        && !self.blocks.is_empty()
                        && s2.io_mode() == crate::config::Stage2IoMode::IoUring =>
                {
                    s2
                }
                _ => return self.query_vector(query, nprobe, shortlist_cand),
            };

            let mut scratch_guard = QueryScratchGuard::acquire();
            let scratch = scratch_guard.get_mut();
            scratch.q_rot.resize(self.rotation.rows(), 0.0);
            self.rotation.rotate_query_into(query, &mut scratch.q_rot);
            let query: &[f32] = &scratch.q_rot;
            let mut scan_cfg = self.config.scan_config();
            scan_cfg.shortlist_cand = shortlist_cand;
            let pipe = QueryPipeline::with_eden(&self.config, &self.eden);
            let plan = pipe.build_plan(query);

            let t_scan = Instant::now();
            let (clusters, centroid_ms) = self.ivf.select_clusters_timed_with_probe(
                query,
                nprobe,
                self.config.omeans_probe_cells,
            );
            let wave1_n = (clusters.len() / 3).clamp(1, 24).min(clusters.len());
            let (w1_clusters, w2_clusters) = clusters.split_at(wave1_n);

            // Wave 1 Stage-1 scan on closest clusters.
            let w1_hits = crate::ivf::scan_ivf_blocks_with_clusters_filtered_with_scan_cfg(
                &self.blocks,
                &plan,
                scan_cfg,
                &self.ivf,
                w1_clusters,
                BlockFilter::default(),
            );
            let mut prefetch_pairs: Vec<(usize, f32)> = Vec::with_capacity(w1_hits.len().min(256));
            for h in w1_hits.iter().take(256) {
                let packed = h.id.block as usize * VECTORS_PER_BLOCK + h.id.slot as usize;
                if let Some(&r) = self.ivf.row_perm.get(packed) {
                    if r != u32::MAX {
                        prefetch_pairs.push((r as usize, h.prefix_ip));
                    }
                }
            }
            prefetch_pairs.sort_unstable_by_key(|&(id, _)| id);
            prefetch_pairs.dedup_by_key(|p| p.0);
            let inflight = s2.iouring_submit_wave(&prefetch_pairs)?;

            // Wave 2 Stage-1 scan overlaps with in-flight Wave-1 NVMe I/O!
            let mut merged_hits = w1_hits;
            if !w2_clusters.is_empty() {
                let w2_hits = crate::ivf::scan_ivf_blocks_with_clusters_filtered_with_scan_cfg(
                    &self.blocks,
                    &plan,
                    scan_cfg,
                    &self.ivf,
                    w2_clusters,
                    BlockFilter::default(),
                );
                merged_hits.extend(w2_hits);
                if merged_hits.len() > shortlist_cand {
                    merged_hits.select_nth_unstable_by(shortlist_cand, |a, b| {
                        b.score
                            .total_cmp(&a.score)
                            .then_with(|| (a.id.block, a.id.slot).cmp(&(b.id.block, b.id.slot)))
                    });
                    merged_hits.truncate(shortlist_cand);
                }
                merged_hits.sort_by(|a, b| {
                    b.score
                        .total_cmp(&a.score)
                        .then_with(|| (a.id.block, a.id.slot).cmp(&(b.id.block, b.id.slot)))
                });
            }
            let scan_ms = t_scan.elapsed().as_secs_f64() * 1000.0;

            let mut final_pairs: Vec<(usize, f32, f32)> = Vec::with_capacity(merged_hits.len());
            for h in &merged_hits {
                let packed = h.id.block as usize * VECTORS_PER_BLOCK + h.id.slot as usize;
                if let Some(&r) = self.ivf.row_perm.get(packed) {
                    if r != u32::MAX {
                        final_pairs.push((r as usize, h.score, h.prefix_ip));
                    }
                }
            }
            let t_s2 = Instant::now();
            let n_s2 = s2.meta().n;
            let final_set: HashSet<usize> = final_pairs
                .iter()
                .map(|&(id, _, _)| id)
                .filter(|&id| id < n_s2)
                .collect();

            // Drain Wave-1 completions (already serviced during Wave-2 scan!).
            let mut scored: Vec<(usize, f32)> = Vec::with_capacity(final_pairs.len());
            let mut already_scored: HashSet<usize> = HashSet::with_capacity(prefetch_pairs.len());
            if let Some(wave) = inflight {
                let w1_scored = s2.iouring_finish_wave(query, wave)?;
                for (id, sc) in w1_scored {
                    if final_set.contains(&id) {
                        scored.push((id, sc));
                        already_scored.insert(id);
                    }
                }
            }

            // Submit io_uring reads ONLY for newly discovered Wave-2 shortlist candidates.
            let mut remaining: Vec<(usize, f32)> = Vec::new();
            for &(id, scan_sc, prefix_ip) in &final_pairs {
                if id < n_s2 {
                    if !already_scored.contains(&id) {
                        remaining.push((id, prefix_ip));
                    }
                } else {
                    // Preserve fallback scoring for any compacted row beyond `stage2.meta().n`,
                    // matching `query_vector_scored`.
                    scored.push((id, scan_sc));
                }
            }
            if !remaining.is_empty() {
                scored.extend(s2.score_pairs_all(query, &remaining)?);
            }

            let k = self.config.stage2_top_k.min(scored.len()).max(1);
            if scored.len() > k {
                scored.select_nth_unstable_by(k, |a, b| {
                    b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
                });
                scored.truncate(k);
            }
            scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            let stage2_ms = t_s2.elapsed().as_secs_f64() * 1000.0;
            let ids = scored.into_iter().map(|(i, _)| i).collect();

            Ok(QueryVectorResult {
                ids,
                scan_ms,
                stage2_ms,
                centroid_ms,
            })
        }
    }
}
