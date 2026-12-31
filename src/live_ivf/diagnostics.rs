//! Diagnostic and evaluation routines for the live IVF index.

use super::*;

impl LiveIvfIndex {
    /// Run a diagnostic search that records per-stage microsecond timings, probed IVF clusters,
    /// Stage-1 shortlist IDs, Stage-2 hits, and—when `ground_truth` is provided—exact per-stage
    /// coverage ceilings (`cluster_cov@k`, `shortlist_cov@k`, `recall@k`, `stage2_retention@k`).
    pub fn explain_query_vector(
        &self,
        query: &[f32],
        nprobe: usize,
        shortlist_cand: usize,
        stage2_top_k: usize,
        filter: BlockFilter,
        ground_truth: Option<&[usize]>,
    ) -> Result<QueryDiagnostics, LiveIvfError> {
        let t_total = Instant::now();
        let out = self.run_query_internal(
            query,
            nprobe,
            shortlist_cand,
            stage2_top_k,
            filter,
            false,
            None,
            true,
        )?;
        let total_us = t_total.elapsed().as_secs_f64() * 1e6;

        let probed_clusters = out.probed_clusters;
        let shortlist_ids = out.shortlist_ids;
        let final_hits = out.hits;
        let centroid_us = out.centroid_ms * 1000.0;
        let scan_us = (out.scan_ms * 1000.0 - centroid_us).max(0.0);
        let stage2_us = out.stage2_ms * 1000.0;
        let eff_k = stage2_top_k.max(1);

        let mut blocks_scanned = 0usize;
        let mut vectors_in_probed_clusters = 0usize;
        let mut seen_clusters = vec![false; self.ivf.cluster_ranges.len()];
        for &c in &probed_clusters {
            if c >= seen_clusters.len() || seen_clusters[c] {
                continue;
            }
            seen_clusters[c] = true;
            let (lo, hi) = self.ivf.cluster_ranges[c];
            if lo < hi {
                let lo_i = lo as usize;
                let hi_i = (hi as usize).min(self.blocks.len());
                blocks_scanned += hi_i - lo_i;
                for bi in lo_i..hi_i {
                    vectors_in_probed_clusters += self.blocks[bi].active_count() as usize;
                }
            }
        }
        blocks_scanned += self.delta.sealed_blocks().len();
        if !self.delta.open_ids().is_empty() {
            blocks_scanned += 1;
        }
        vectors_in_probed_clusters += self.delta.len();

        let ceiling = ground_truth.and_then(|gt| {
            let k = eff_k.min(gt.len());
            if k == 0 {
                return None;
            }
            let gt_set: HashSet<usize> = gt[..k].iter().copied().collect();
            let mut in_cluster: HashSet<usize> = HashSet::with_capacity(k);
            let mut seen_c = vec![false; self.ivf.cluster_ranges.len()];
            for &c in &probed_clusters {
                if c >= seen_c.len() || seen_c[c] {
                    continue;
                }
                seen_c[c] = true;
                let (lo, hi) = self.ivf.cluster_ranges[c];
                if lo < hi {
                    let start = lo as usize * VECTORS_PER_BLOCK;
                    let end = (hi as usize * VECTORS_PER_BLOCK).min(self.ivf.row_perm.len());
                    for &r in &self.ivf.row_perm[start..end] {
                        if r != u32::MAX && gt_set.contains(&(r as usize)) {
                            in_cluster.insert(r as usize);
                        }
                    }
                }
            }
            for &id in self.delta.slot_ids() {
                if id != u64::MAX && gt_set.contains(&(id as usize)) {
                    in_cluster.insert(id as usize);
                }
            }
            for &id in self.delta.open_ids() {
                if gt_set.contains(&(id as usize)) {
                    in_cluster.insert(id as usize);
                }
            }
            let sl_hits = shortlist_ids
                .iter()
                .filter(|id| gt_set.contains(id))
                .collect::<HashSet<_>>()
                .len();
            let final_gt_hits = final_hits
                .iter()
                .take(k)
                .filter(|&&(id, _)| gt_set.contains(&id))
                .count();
            let cluster_cov_at_k = in_cluster.len() as f64 / k as f64;
            let shortlist_cov_at_k = sl_hits as f64 / k as f64;
            let recall_at_k = final_gt_hits as f64 / k as f64;
            let stage2_retention_at_k = if shortlist_cov_at_k > 0.0 {
                recall_at_k / shortlist_cov_at_k
            } else {
                0.0
            };
            Some(StageCeiling {
                k,
                cluster_cov_at_k,
                shortlist_cov_at_k,
                recall_at_k,
                stage2_retention_at_k,
            })
        });

        Ok(QueryDiagnostics {
            probed_clusters,
            blocks_scanned,
            vectors_in_probed_clusters,
            shortlist_ids,
            final_hits,
            rotate_us: out.rotate_us,
            centroid_us,
            scan_us,
            stage2_us,
            total_us,
            ceiling,
        })
    }
}
