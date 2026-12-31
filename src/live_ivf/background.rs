//! Prepare and persist background compaction output without holding the database lock.

use std::collections::HashSet;
use std::path::PathBuf;

use super::*;
use crate::commit::{MetadataChange, PreparedCommit};

pub(super) struct MainSnapshot {
    dir: PathBuf,
    blocks: BlockSlab,
    tombstone_masks: Option<Vec<u64>>,
    ivf: IvfIndex,
    ivf_meta: Option<MetadataIndex>,
    delta_meta: Option<MetadataIndex>,
    next_id: u64,
    generation: u64,
}

pub(super) struct PreparedShadow {
    dir: PathBuf,
    commit: PreparedCommit,
    blocks: BlockSlab,
    ivf: IvfIndex,
    metadata: Option<Option<MetadataIndex>>,
    base_row_perm: Vec<u32>,
    generation: u64,
}

impl LiveIvfIndex {
    /// Capture the main slab for background preparation. A mapped slab is opened as an
    /// independent copy-on-write mapping, so this does not copy the whole slab under the lock.
    pub(crate) fn snapshot_for_background_compaction(&self) -> Option<ShadowCompactionSnapshot> {
        let mut snap = self.snapshot_for_shadow_compaction()?;
        let mapped = if self.blocks.is_mmap() {
            BlockSlab::open_mmap(self.dir.join("blocks.bin"), self.config.slab_residency)
                .ok()
                .filter(|b| b.len() == self.blocks.len())
        } else {
            None
        };
        let (blocks, tombstone_masks) = match mapped {
            Some(b) => {
                let masks = if snap.ext_tombstones.is_empty() {
                    None
                } else {
                    Some(
                        self.blocks
                            .iter()
                            .map(|b| b.header.tombstone_mask)
                            .collect(),
                    )
                };
                (b, masks)
            }
            None => (self.blocks.clone(), None),
        };
        snap.main = Some(MainSnapshot {
            dir: self.dir.clone(),
            blocks,
            tombstone_masks,
            ivf: self.ivf.clone(),
            ivf_meta: self.ivf_meta.clone(),
            delta_meta: self.delta_meta.clone(),
            next_id: self.next_id,
            generation: self.main_generation,
        });
        Some(snap)
    }

    pub(super) fn try_publish_prepared_shadow(
        &mut self,
        mut prepared: PreparedShadow,
        compacted_ids: &HashSet<u64>,
        snapshot_ids: &[u64],
        ext_tombstones: &HashSet<u64>,
    ) -> Result<bool, LiveIvfError> {
        let current_ext: HashSet<u64> = self.delta.external_tombstones().iter().copied().collect();
        let valid = self.dir == prepared.dir
            && self.main_generation == prepared.generation
            && self.ivf.row_perm == prepared.base_row_perm
            && &current_ext == ext_tombstones
            && snapshot_ids.iter().all(|id| compacted_ids.contains(id));
        if !valid {
            return Ok(false);
        }
        if prepared.ivf.next_id < self.next_id {
            // Concurrent inserts remain in the delta buffer; persist the higher ID watermark.
            prepared.ivf.next_id = self.next_id;
            let bytes = crate::ivf::encoded_ivf(&prepared.ivf)?;
            prepared.commit.replace_ivf(&bytes)?;
        }
        prepared.commit.publish()?;
        if let Some(meta) = prepared.metadata {
            self.ivf_meta = meta;
        }
        self.blocks = self.mapped_or(prepared.blocks);
        self.ivf = prepared.ivf;
        self.id_to_packed = None;
        self.main_generation = self.main_generation.wrapping_add(1);
        Ok(true)
    }
}

impl MainSnapshot {
    pub(super) fn prepare(
        mut self,
        ids: &[u64],
        new_blocks: &[(PaxBlock64, [u32; VECTORS_PER_BLOCK])],
        ext_tombstones: &HashSet<u64>,
    ) -> std::io::Result<Option<PreparedShadow>> {
        if let Some(masks) = self.tombstone_masks.take() {
            for (bi, mask) in masks.into_iter().enumerate() {
                if self.blocks[bi].header.tombstone_mask != mask {
                    let block = &mut self.blocks[bi];
                    block.header.tombstone_mask = mask;
                    block.recompute_crc();
                }
            }
        }

        let base_row_perm = self.ivf.row_perm.clone();
        let mut ivf = self.ivf;
        let blocks = if !ids.is_empty() {
            let mut added = Vec::with_capacity(new_blocks.len());
            for (block, rows) in new_blocks {
                added.push(*block);
                ivf.row_perm.extend_from_slice(rows);
            }
            LiveIvfIndex::gather_repacked(&self.blocks, &added, &mut ivf)
        } else if !ext_tombstones.is_empty() || ivf.next_id < self.next_id {
            self.blocks.to_vec()
        } else {
            return Ok(None);
        };
        drop(self.blocks);
        ivf.next_id = ivf.next_id.max(self.next_id);

        let compacted: HashSet<u64> = ids.iter().copied().collect();
        let mut metadata = if self.ivf_meta.is_some() || self.delta_meta.is_some() {
            let merged = merge_compaction_metadata(
                self.ivf_meta.as_ref(),
                self.delta_meta.as_ref(),
                &base_row_perm,
                &ivf.row_perm,
                Some(&compacted),
            );
            Some(if merged.is_empty() {
                None
            } else {
                Some(merged)
            })
        } else {
            None
        };
        let change = match metadata.as_mut() {
            None => MetadataChange::Keep,
            Some(Some(m)) => MetadataChange::Write(m),
            Some(None) => MetadataChange::Remove,
        };
        let commit = crate::ivf::prepare_ivf_with_metadata(&self.dir, &blocks, &ivf, change)?;
        Ok(Some(PreparedShadow {
            dir: self.dir,
            commit,
            blocks: BlockSlab::from(blocks),
            ivf,
            metadata,
            base_row_perm,
            generation: self.generation,
        }))
    }
}

impl LiveIvfIndex {
    /// Replace a freshly persisted heap slab with a copy-on-write mapping of the saved file,
    /// reducing Query RAM. Falls back to the heap slab if mapping is unavailable.
    pub(super) fn mapped_or(&self, blocks: BlockSlab) -> BlockSlab {
        match BlockSlab::open_mmap(self.dir.join("blocks.bin"), self.config.slab_residency) {
            Ok(mapped) if mapped.is_mmap() && mapped.len() == blocks.len() => mapped,
            _ => blocks,
        }
    }
}
