//! Filtered and batched block scanning.

use super::*;

/// Scan one PaxBlock64; push survivors into `shortlist`.
pub fn scan_block(
    block: &PaxBlock64,
    block_idx: u32,
    plan: &QueryPlan,
    cfg: &EngineConfig,
    shortlist: &mut Shortlist,
    time_range: (Option<u32>, Option<u32>),
) {
    scan_block_stats(block, block_idx, plan, cfg, shortlist, time_range, None);
}

/// Optional block-level temporal and modality/source channel filter.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct BlockFilter {
    /// Inclusive lower bound on `timestamp` (`None` = unbounded).
    pub time_lo: Option<u32>,
    /// Inclusive upper bound on `timestamp` (`None` = unbounded).
    pub time_hi: Option<u32>,
    /// Optional required channel bitmask (`None` or `Some(0)` = match all sources).
    /// A block passes if `(block.header.source_mask & mask) != 0`.
    pub source_mask: Option<u32>,
}

impl BlockFilter {
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.time_lo.is_none()
            && self.time_hi.is_none()
            && self.source_mask.map(|m| m == 0).unwrap_or(true)
    }

    /// Check whether a single row's `(timestamp, source)` passes this filter.
    #[inline]
    pub fn matches_row(&self, timestamp: u32, source: u32) -> bool {
        if let Some(lo) = self.time_lo {
            if timestamp < lo {
                return false;
            }
        }
        if let Some(hi) = self.time_hi {
            if timestamp > hi {
                return false;
            }
        }
        if let Some(mask) = self.source_mask {
            if mask != 0 && (source & mask) == 0 {
                return false;
            }
        }
        true
    }
}

/// Like [`scan_block`], optionally accumulating prune counters into `stats`.
pub fn scan_block_stats(
    block: &PaxBlock64,
    block_idx: u32,
    plan: &QueryPlan,
    cfg: &EngineConfig,
    shortlist: &mut Shortlist,
    time_range: (Option<u32>, Option<u32>),
    stats: Option<&mut ScanStats>,
) {
    scan_block_filtered(
        block,
        block_idx,
        plan,
        cfg,
        shortlist,
        BlockFilter {
            time_lo: time_range.0,
            time_hi: time_range.1,
            source_mask: None,
        },
        stats,
    );
}

/// Scan a single [`PaxBlock64`] with optional temporal and `source_mask` pruning.
pub fn scan_block_filtered(
    block: &PaxBlock64,
    block_idx: u32,
    plan: &QueryPlan,
    cfg: &EngineConfig,
    shortlist: &mut Shortlist,
    filter: BlockFilter,
    stats: Option<&mut ScanStats>,
) {
    scan_block_masked(
        block,
        block_idx,
        plan,
        cfg,
        shortlist,
        filter,
        u64::MAX,
        stats,
    );
}

/// Scan a single [`PaxBlock64`] using a lightweight `Copy` [`ScanConfig`] (avoids cloning `EngineConfig`).
pub(crate) fn scan_block_filtered_with_scan_cfg(
    block: &PaxBlock64,
    block_idx: u32,
    plan: &QueryPlan,
    scan: ScanConfig,
    shortlist: &mut Shortlist,
    filter: BlockFilter,
    stats: Option<&mut ScanStats>,
) {
    scan_block_masked_with_scan_cfg(
        block,
        block_idx,
        plan,
        scan,
        shortlist,
        filter,
        u64::MAX,
        stats,
    );
}

/// Scan a single [`PaxBlock64`] with an explicit 64-bit metadata active mask
/// intersected directly with `!block.header.tombstone_mask` (zero overhead when `block_mask == u64::MAX`).
#[allow(clippy::too_many_arguments)]
pub fn scan_block_masked(
    block: &PaxBlock64,
    block_idx: u32,
    plan: &QueryPlan,
    cfg: &EngineConfig,
    shortlist: &mut Shortlist,
    filter: BlockFilter,
    block_mask: u64,
    stats: Option<&mut ScanStats>,
) {
    scan_block_masked_with_scan_cfg(
        block,
        block_idx,
        plan,
        cfg.scan_config(),
        shortlist,
        filter,
        block_mask,
        stats,
    );
}

#[allow(clippy::too_many_arguments)]
pub(super) fn scan_block_masked_with_scan_cfg(
    block: &PaxBlock64,
    block_idx: u32,
    plan: &QueryPlan,
    scan: ScanConfig,
    shortlist: &mut Shortlist,
    filter: BlockFilter,
    block_mask: u64,
    mut stats: Option<&mut ScanStats>,
) {
    let active = block_mask & !block.header.tombstone_mask;
    if active == 0 {
        return;
    }
    if scan.temporal_filter_enable {
        if let Some(lo) = filter.time_lo {
            if block.header.max_timestamp < lo {
                return;
            }
        }
        if let Some(hi) = filter.time_hi {
            if block.header.min_timestamp > hi {
                return;
            }
        }
    }
    if let Some(mask) = filter.source_mask {
        if mask != 0 && (block.header.source_mask & mask) == 0 {
            return;
        }
    }

    let tau = shortlist.threshold();
    let alpha = scan.cs_tolerance;
    if let Some(s) = stats.as_deref_mut() {
        s.blocks += 1;
        s.active_vecs += active.count_ones() as u64;
    }

    if !scan.strata_depth.includes_prefix_4bit() {
        // L0 ablation: MSB/sign plane only. EdenProd must not use MinMax affine.
        let use_eden = plan.prefix_codec == PrefixCodec::EdenProd;
        let mut code_dot = if use_eden {
            [plan.eden_l0_base; VECTORS_PER_BLOCK]
        } else {
            [0.0f32; VECTORS_PER_BLOCK]
        };
        if block.is_v2_fastscan() {
            for bank in 0..4 {
                let bytes = block.v2_prefix_bank(bank);
                for local_d in 0..16 {
                    let d = bank * 16 + local_d;
                    let w = if use_eden {
                        plan.eden_l0_weights[d]
                    } else {
                        plan.bit_weight_msb[d]
                    };
                    let row = &bytes[local_d * 32..(local_d + 1) * 32];
                    for j in 0..32 {
                        let b = row[j];
                        if (active & (1u64 << j)) != 0 && (b & 0x08) != 0 {
                            code_dot[j] += w;
                        }
                        if (active & (1u64 << (j + 32))) != 0 && (b & 0x80) != 0 {
                            code_dot[j + 32] += w;
                        }
                    }
                }
            }
        } else {
            for d in 0..MRL_PREFIX_DIMS {
                let w = if use_eden {
                    plan.eden_l0_weights[d]
                } else {
                    plan.bit_weight_msb[d]
                };
                accum_plane(block.stratum0_sign.dim_bits[d], active, w, &mut code_dot);
            }
        }
        let mut state = BlockScanState::new(active);
        let mut survivors = 0u64;
        for v in 0..VECTORS_PER_BLOCK {
            let bit = 1u64 << v;
            if active & bit == 0 {
                continue;
            }
            let scale = block.meta[v].scale_f32();
            let prefix_ip = if use_eden {
                plan.eden_mean_ip + scale * code_dot[v]
            } else {
                let offset = block.meta[v].offset_f32();
                code_dot[v] * scale + offset * plan.prefix_sum
            };
            state.scores[v] = prefix_ip;
            state.prefix_ips[v] = prefix_ip;
            let x_rest = block.meta[v].tail_norm_f32().max(0.0);
            let ub = prefix_ip + alpha * plan.q_after_prefix * x_rest;
            if ub >= tau {
                survivors |= bit;
            }
        }
        if survivors != 0 {
            if let Some(s) = stats.as_deref_mut() {
                let n = survivors.count_ones() as u64;
                s.after_prefix += n;
                s.after_s1 += n;
                s.after_s4_budget += n;
                s.pushed += n;
            }
            finish_push(
                block_idx,
                survivors,
                &state.scores,
                &state.prefix_ips,
                shortlist,
            );
        }
        return;
    }

    if block.is_v2_fastscan() {
        #[cfg(target_arch = "x86_64")]
        if plan.prefix_codec == PrefixCodec::EdenProd
            && plan.has_quant_lut
            && plan.mid_codec == MidCodec::Rabitq
            && !force_scalar_prefix()
            && avx2_v2_fastscan_available()
        {
            // SAFETY: `avx2_v2_fastscan_available()` confirmed AVX2, FMA, and F16C support. The
            // nibble helper receives 512, 1024, and 512 initialized bytes paired with 16, 32,
            // and 16 LUTs respectively, so every 32-byte row and 16-byte LUT read is in bounds.
            // The `u8` flag indexes the 256-entry cosine table, and the remaining
            // unaligned-capable loads and stores cover complete eight-element local arrays.
            unsafe {
                scan_block_v2_avx2(block, block_idx, plan, scan, active, shortlist, stats);
            }
            return;
        }
        #[cfg(target_arch = "aarch64")]
        if plan.prefix_codec == PrefixCodec::EdenProd
            && plan.has_quant_lut
            && plan.mid_codec == MidCodec::Rabitq
            && !force_scalar_prefix()
        {
            // SAFETY: NEON is mandatory on aarch64. Each accumulation reads four 32-byte rows
            // and four 16-byte LUTs: 4 groups per 512-byte prefix or tail bank and 8 groups per
            // 1024-byte RaBitQ region, with LUT slices checked by the slicing operations.
            // Dequantization writes eight pairs of four `f32` values into 64-element local
            // arrays, and all NEON memory accesses support unaligned addresses.
            unsafe {
                scan_block_v2_neon(block, block_idx, plan, scan, active, shortlist, stats);
            }
            return;
        }
        scan_block_v2_scalar(block, block_idx, plan, scan, active, shortlist, stats);
        return;
    }

    let mut state = BlockScanState::new(active);
    let ctx = BlockScanCtx {
        block,
        plan,
        scan,
        tau,
        alpha,
    };
    run_default_scan_kernel(&ctx, &mut state, &mut stats);
    if state.survivors != 0 {
        if let Some(s) = stats {
            s.pushed += state.survivors.count_ones() as u64;
        }
        finish_push(
            block_idx,
            state.survivors,
            &state.scores,
            &state.prefix_ips,
            shortlist,
        );
    }
}

/// Scan a contiguous slice of blocks (parallelized across Rayon shards when `numa_sharding` is enabled).
pub fn scan_blocks(
    blocks: &[PaxBlock64],
    plan: &QueryPlan,
    cfg: &EngineConfig,
    time_lo: Option<u32>,
    time_hi: Option<u32>,
) -> Vec<ScoredHit> {
    scan_blocks_stats(blocks, plan, cfg, time_lo, time_hi, None)
}

/// Fill an existing [`Shortlist`] from a contiguous block slab (no intermediate `Vec`).
///
/// Prefer this over [`scan_blocks`] when the caller already owns a shortlist
/// (e.g. [`crate::pipeline::QueryPipeline::scan_segments_into`]).
pub fn scan_blocks_into(
    blocks: &[PaxBlock64],
    plan: &QueryPlan,
    cfg: &EngineConfig,
    shortlist: &mut Shortlist,
    time_lo: Option<u32>,
    time_hi: Option<u32>,
) {
    scan_blocks_into_stats_filtered_with_scan_cfg(
        blocks,
        plan,
        cfg.scan_config(),
        shortlist,
        BlockFilter {
            time_lo,
            time_hi,
            source_mask: None,
        },
        None,
    );
}

/// Fill an existing [`Shortlist`] from a contiguous block slab with temporal & `source_mask` filter.
pub fn scan_blocks_into_filtered(
    blocks: &[PaxBlock64],
    plan: &QueryPlan,
    cfg: &EngineConfig,
    shortlist: &mut Shortlist,
    filter: BlockFilter,
) {
    scan_blocks_into_stats_filtered_with_scan_cfg(
        blocks,
        plan,
        cfg.scan_config(),
        shortlist,
        filter,
        None,
    );
}

/// Fill an existing [`Shortlist`] using a `Copy` [`ScanConfig`] (avoids cloning `EngineConfig`).
pub(crate) fn scan_blocks_into_filtered_with_scan_cfg(
    blocks: &[PaxBlock64],
    plan: &QueryPlan,
    scan: ScanConfig,
    shortlist: &mut Shortlist,
    filter: BlockFilter,
) {
    scan_blocks_into_stats_filtered_with_scan_cfg(blocks, plan, scan, shortlist, filter, None);
}

/// Like [`scan_blocks`], optionally accumulating prune counters (parallel-safe).
pub fn scan_blocks_stats(
    blocks: &[PaxBlock64],
    plan: &QueryPlan,
    cfg: &EngineConfig,
    time_lo: Option<u32>,
    time_hi: Option<u32>,
    stats: Option<&mut ScanStats>,
) -> Vec<ScoredHit> {
    let mut shortlist = Shortlist::new(cfg.shortlist_cand);
    scan_blocks_into_stats_filtered_with_scan_cfg(
        blocks,
        plan,
        cfg.scan_config(),
        &mut shortlist,
        BlockFilter {
            time_lo,
            time_hi,
            source_mask: None,
        },
        stats,
    );
    shortlist.into_sorted()
}

pub(super) fn scan_blocks_into_stats_filtered_with_scan_cfg(
    blocks: &[PaxBlock64],
    plan: &QueryPlan,
    scan: ScanConfig,
    shortlist: &mut Shortlist,
    filter: BlockFilter,
    mut stats: Option<&mut ScanStats>,
) {
    if blocks.is_empty() {
        return;
    }

    const PAR_THRESHOLD: usize = 64;
    if scan.numa_sharding && blocks.len() >= PAR_THRESHOLD {
        let want_stats = stats.is_some();
        let warmup = (scan.shortlist_cand / VECTORS_PER_BLOCK + 1)
            .clamp(4, 16)
            .min(blocks.len());
        for i in 0..warmup {
            scan_block_filtered_with_scan_cfg(
                &blocks[i],
                i as u32,
                plan,
                scan,
                shortlist,
                filter,
                stats.as_deref_mut(),
            );
        }
        let rest = &blocks[warmup..];
        let shards = (rayon::current_num_threads() * 2).max(8);
        let chunk_size = rest.len().div_ceil(shards).max(16);
        let floor_tau = shortlist.threshold();
        let partials: Vec<(Shortlist, ScanStats)> = rest
            .par_chunks(chunk_size)
            .enumerate()
            .map(|(ci, chunk)| {
                let mut local = Shortlist::with_floor(scan.shortlist_cand, floor_tau);
                let mut local_stats = ScanStats::default();
                let base_idx = (warmup + ci * chunk_size) as u32;
                for (j, block) in chunk.iter().enumerate() {
                    if let Some(next) = chunk.get(j + 1) {
                        prefetch_block(next);
                    }
                    let st = if want_stats {
                        Some(&mut local_stats)
                    } else {
                        None
                    };
                    scan_block_filtered_with_scan_cfg(
                        block,
                        base_idx + j as u32,
                        plan,
                        scan,
                        &mut local,
                        filter,
                        st,
                    );
                }
                (local, local_stats)
            })
            .collect();

        for (p, st) in &partials {
            shortlist.merge(p);
            if let Some(s) = stats.as_deref_mut() {
                s.merge(st);
            }
        }
        return;
    }

    for (i, block) in blocks.iter().enumerate() {
        if let Some(next) = blocks.get(i + 1) {
            prefetch_block(next);
        }
        scan_block_filtered_with_scan_cfg(
            block,
            i as u32,
            plan,
            scan,
            shortlist,
            filter,
            stats.as_deref_mut(),
        );
    }
}
