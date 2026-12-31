//! Scan IVF clusters.

use super::*;

/// Scan only the probed IVF cluster block ranges into a shared shortlist.
pub fn scan_ivf_blocks(
    blocks: &[PaxBlock64],
    plan: &QueryPlan,
    cfg: &EngineConfig,
    ivf: &IvfIndex,
    nprobe: usize,
    query: &[f32],
) -> Vec<ScoredHit> {
    let clusters = ivf.select_clusters(query, nprobe);
    scan_ivf_blocks_with_clusters(blocks, plan, cfg, ivf, &clusters)
}

/// Scan using a precomputed cluster list (avoids double centroid scoring).
pub fn scan_ivf_blocks_with_clusters(
    blocks: &[PaxBlock64],
    plan: &QueryPlan,
    cfg: &EngineConfig,
    ivf: &IvfIndex,
    clusters: &[usize],
) -> Vec<ScoredHit> {
    scan_ivf_blocks_with_clusters_filtered(
        blocks,
        plan,
        cfg,
        ivf,
        clusters,
        crate::scan::BlockFilter::default(),
    )
}

/// Scan using a precomputed cluster list with optional temporal and `source_mask` pruning.
pub fn scan_ivf_blocks_with_clusters_filtered(
    blocks: &[PaxBlock64],
    plan: &QueryPlan,
    cfg: &EngineConfig,
    ivf: &IvfIndex,
    clusters: &[usize],
    filter: crate::scan::BlockFilter,
) -> Vec<ScoredHit> {
    scan_ivf_blocks_with_clusters_filtered_with_scan_cfg(
        blocks,
        plan,
        cfg.scan_config(),
        ivf,
        clusters,
        filter,
    )
}

/// Scan using a precomputed cluster list and a `Copy` [`crate::config::ScanConfig`].
pub(crate) fn scan_ivf_blocks_with_clusters_filtered_with_scan_cfg(
    blocks: &[PaxBlock64],
    plan: &QueryPlan,
    scan: crate::config::ScanConfig,
    ivf: &IvfIndex,
    clusters: &[usize],
    filter: crate::scan::BlockFilter,
) -> Vec<ScoredHit> {
    let n_ranges = ivf.cluster_ranges.len();
    let mut shortlist = Shortlist::new(scan.shortlist_cand);
    if n_ranges == 0 || clusters.is_empty() {
        return shortlist.into_sorted();
    }

    // Stack bitset avoids a 4–16 KiB per-query heap allocation for all standard nlist <= 16_384.
    const STACK_WORDS: usize = 256; // 16,384 bits
    let mut stack_seen = [0u64; STACK_WORDS];
    let mut heap_seen: Vec<u64> = if n_ranges > STACK_WORDS * 64 {
        vec![0u64; n_ranges.div_ceil(64)]
    } else {
        Vec::new()
    };
    let seen_words: &mut [u64] = if heap_seen.is_empty() {
        &mut stack_seen
    } else {
        &mut heap_seen
    };

    let n_threads = rayon::current_num_threads();
    if n_threads <= 1 {
        // Zero-allocation 1T fast path: iterate cluster block ranges directly without
        // materializing an intermediate `idxs: Vec<usize>`.
        for &c in clusters {
            if c >= n_ranges {
                continue;
            }
            let word = &mut seen_words[c >> 6];
            let bit = 1u64 << (c & 63);
            if (*word & bit) != 0 {
                continue;
            }
            *word |= bit;
            let (lo, hi) = ivf.cluster_ranges[c];
            if lo >= hi {
                continue;
            }
            let lo_i = lo as usize;
            let hi_i = (hi as usize).min(blocks.len());
            for bi in lo_i..hi_i {
                if bi + 1 < hi_i {
                    crate::scan::prefetch_block(&blocks[bi + 1]);
                }
                crate::scan::scan_block_filtered_with_scan_cfg(
                    &blocks[bi],
                    bi as u32,
                    plan,
                    scan,
                    &mut shortlist,
                    filter,
                    None,
                );
            }
        }
        return shortlist.into_sorted();
    }

    // Preserve closest-centroid-first order so `Shortlist::threshold()` rises
    // within the first few clusters; deduplicate clusters without sorting blocks.
    let mut idxs: Vec<usize> = Vec::with_capacity(clusters.len() * 24);
    for &c in clusters {
        if c >= n_ranges {
            continue;
        }
        let word = &mut seen_words[c >> 6];
        let bit = 1u64 << (c & 63);
        if (*word & bit) != 0 {
            continue;
        }
        *word |= bit;
        let (lo, hi) = ivf.cluster_ranges[c];
        if lo >= hi {
            continue;
        }
        let lo_i = lo as usize;
        let hi_i = (hi as usize).min(blocks.len());
        idxs.extend(lo_i..hi_i);
    }

    if idxs.is_empty() {
        return shortlist.into_sorted();
    }
    if idxs.len() <= 64 {
        for (i, &bi) in idxs.iter().enumerate() {
            if let Some(&next) = idxs.get(i + 1) {
                crate::scan::prefetch_block(&blocks[next]);
            }
            crate::scan::scan_block_filtered_with_scan_cfg(
                &blocks[bi],
                bi as u32,
                plan,
                scan,
                &mut shortlist,
                filter,
                None,
            );
        }
        return shortlist.into_sorted();
    }

    // Warm up `tau` on the closest-centroid blocks before sharding across threads.
    let warmup = (scan.shortlist_cand / VECTORS_PER_BLOCK)
        .clamp(4, 16)
        .min(idxs.len());
    let (head, tail) = idxs.split_at(warmup);
    for (i, &bi) in head.iter().enumerate() {
        if let Some(&next) = head.get(i + 1) {
            crate::scan::prefetch_block(&blocks[next]);
        }
        crate::scan::scan_block_filtered_with_scan_cfg(
            &blocks[bi],
            bi as u32,
            plan,
            scan,
            &mut shortlist,
            filter,
            None,
        );
    }
    if tail.is_empty() {
        return shortlist.into_sorted();
    }

    let floor_tau = shortlist.threshold();
    let chunk = tail.len().div_ceil((n_threads * 2).max(1)).max(1);
    let partials: Vec<Shortlist> = tail
        .par_chunks(chunk)
        .map(|chunk_idxs| {
            let mut local = Shortlist::with_floor(scan.shortlist_cand, floor_tau);
            for (i, &bi) in chunk_idxs.iter().enumerate() {
                if let Some(&next) = chunk_idxs.get(i + 1) {
                    crate::scan::prefetch_block(&blocks[next]);
                }
                crate::scan::scan_block_filtered_with_scan_cfg(
                    &blocks[bi],
                    bi as u32,
                    plan,
                    scan,
                    &mut local,
                    filter,
                    None,
                );
            }
            local
        })
        .collect();
    for p in &partials {
        shortlist.merge(p);
    }
    shortlist.into_sorted()
}
