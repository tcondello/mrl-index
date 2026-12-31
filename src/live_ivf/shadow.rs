//! Snapshot and encode delta rows for shadow compaction.

use super::*;

pub(super) fn merge_compaction_metadata(
    ivf_meta: Option<&MetadataIndex>,
    delta_meta: Option<&MetadataIndex>,
    old_perm: &[u32],
    new_perm: &[u32],
    delta_ids: Option<&HashSet<u64>>,
) -> MetadataIndex {
    let mut logical_to_new_phys: HashMap<u32, u32> = HashMap::with_capacity(new_perm.len());
    for (packed, &rid) in new_perm.iter().enumerate() {
        if rid != u32::MAX {
            logical_to_new_phys.insert(rid, packed as u32);
        }
    }
    let mut merged = if let Some(existing) = ivf_meta {
        let mut old_to_new_phys: HashMap<u32, u32> = HashMap::with_capacity(old_perm.len());
        for (old_packed, &rid) in old_perm.iter().enumerate() {
            if rid != u32::MAX {
                if let Some(&new_packed) = logical_to_new_phys.get(&rid) {
                    old_to_new_phys.insert(old_packed as u32, new_packed);
                }
            }
        }
        existing.remap_ids(&old_to_new_phys)
    } else {
        MetadataIndex::new()
    };
    if let Some(dm) = delta_meta.as_ref() {
        let remapped_delta = match delta_ids {
            Some(ids) => {
                let mut compacted_to_phys = HashMap::with_capacity(ids.len());
                for &id in ids {
                    if let Ok(id_u32) = u32::try_from(id) {
                        if let Some(&phys) = logical_to_new_phys.get(&id_u32) {
                            compacted_to_phys.insert(id_u32, phys);
                        }
                    }
                }
                dm.remap_ids(&compacted_to_phys)
            }
            None => dm.remap_ids(&logical_to_new_phys),
        };
        merged.merge_from(&remapped_delta);
    }
    merged
}

/// Read-only snapshot of delta rows and IVF routing metadata for lock-free shadow compaction.
pub(crate) struct ShadowCompactionSnapshot {
    pub(super) ids: Vec<u64>,
    pub(super) embs: Vec<f32>,
    pub(super) ts_vec: Vec<u32>,
    pub(super) src_vec: Vec<u32>,
    pub(super) ext_tombstones: HashSet<u64>,
    pub(super) dims: usize,
    pub(super) nlist: usize,
    pub(super) centroids: Vec<f32>,
    pub(super) centroids_mrl: Vec<f32>,
    pub(super) omeans: Option<crate::ivf::OMeansCoarse>,
    pub(super) omeans_probe_cells: usize,
    pub(super) eden: EdenFit,
    pub(super) main: Option<MainSnapshot>,
}

/// Pre-assigned, pre-encoded shadow compaction output ready to be spliced under a brief write lock.
pub(crate) struct ShadowCompactionPlan {
    pub(super) started_at: Instant,
    pub(super) nlist: usize,
    pub(super) ids: Vec<u64>,
    pub(super) embs: Vec<f32>,
    pub(super) ext_tombstones: HashSet<u64>,
    pub(super) new_blocks: Vec<(PaxBlock64, [u32; VECTORS_PER_BLOCK])>,
    pub(super) prepared: Option<PreparedShadow>,
}

impl ShadowCompactionSnapshot {
    /// Run centroid assignment and `PaxBlock64` v2 encoding completely lock-free.
    pub(crate) fn build_plan(mut self) -> ShadowCompactionPlan {
        let main = self.main.take();
        let started_at = Instant::now();
        let n = self.ids.len();
        let d = self.dims;
        let nlist = self.nlist;
        let mut new_blocks = Vec::new();
        if n > 0 {
            let mut assigns = vec![0u16; n];
            let mut i = 0;
            while i < n {
                let bsz = (n - i).min(ASSIGN_BATCH);
                let batch = &self.embs[i * d..(i + bsz) * d];
                let a = assign_centroids_auto_batch(
                    batch,
                    bsz,
                    d,
                    &self.centroids,
                    &self.centroids_mrl,
                    nlist,
                    self.omeans.as_ref(),
                    self.omeans_probe_cells,
                );
                assigns[i..i + bsz].copy_from_slice(&a);
                i += bsz;
            }
            let mut buckets: Vec<Vec<usize>> = vec![Vec::new(); nlist];
            for (j, &c) in assigns.iter().enumerate() {
                buckets[c as usize].push(j);
            }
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
                        refs.push(&self.embs[ji * d..(ji + 1) * d]);
                        ts.push(self.ts_vec[ji]);
                        src.push(self.src_vec[ji]);
                        slot_rows[s] = self.ids[ji] as u32;
                    }
                    let mut block = encode_block_with_fit(&refs, &ts, &src, d, Some(&self.eden));
                    block.header.coarse_cluster_id = c as u16;
                    block.recompute_crc();
                    new_blocks.push((block, slot_rows));
                }
            }
        }
        // If background preparation fails, the final apply step retries and reports any error.
        let prepared = main.and_then(|m| {
            m.prepare(&self.ids, &new_blocks, &self.ext_tombstones)
                .ok()
                .flatten()
        });
        ShadowCompactionPlan {
            started_at,
            nlist,
            ids: self.ids,
            embs: self.embs,
            ext_tombstones: self.ext_tombstones,
            new_blocks,
            prepared,
        }
    }
}
