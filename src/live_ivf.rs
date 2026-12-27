//! Live IVF index with append-only [`crate::delta::DeltaBuffer`].
//!
//! Scans main IVF clusters and the flat delta Pax ring into one [`Shortlist`],
//! with optional Stage-2 rerank. `compact_delta` assigns buffered vectors via
//! [`crate::ivf::assign_centroids_auto_batch`] and appends them into cluster slabs.

mod background;
use background::{MainSnapshot, PreparedShadow};

use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::time::Instant;

use crate::block::{source, PaxBlock64, VECTORS_PER_BLOCK};
use crate::config::EngineConfig;
use crate::delta::{DeltaBuffer, DeltaError};
use crate::eden::EdenFit;
use crate::ivf::{assign_centroids_auto_batch, BlockSlab, IvfIndex, ASSIGN_BATCH};
use crate::metadata::{
    block_mask_u64, count_matching_blocks, iter_block_masks, FilterExpr, MetadataDoc, MetadataIndex,
};
use crate::pipeline::QueryPipeline;
use crate::quantize::encode_block_with_fit;
use crate::rotation::OrthogonalRotation;
use crate::scan::{BlockFilter, ScoredHit, Shortlist};
use crate::stage2::{Stage2Bits, Stage2Store};

mod shadow;
#[allow(unused_imports)]
use shadow::merge_compaction_metadata;
#[allow(unused_imports)]
pub(crate) use shadow::ShadowCompactionPlan;
#[allow(unused_imports)]
pub(crate) use shadow::ShadowCompactionSnapshot;
mod evaluation;
pub use evaluation::eval_live_ivf_recall;
#[allow(unused_imports)]
use evaluation::recall_at;

mod compaction;
mod diagnostics;
mod query;

/// Reusable per-thread scratch buffers for [`LiveIvfIndex`] queries.
///
/// Acquired via [`QueryScratchGuard`] which takes ownership out of the `RefCell`
/// and restores it on drop, making it both panic-safe and re-entrancy-safe.
#[derive(Default)]
struct QueryScratch {
    q_rot: Vec<f32>,
    candidates: Vec<(usize, f32, f32)>,
    in_range: Vec<(usize, f32)>,
    pending_new: Vec<(usize, f32)>,
    seen_clusters: Vec<bool>,
}

thread_local! {
    static LIVE_QUERY_SCRATCH: RefCell<Option<QueryScratch>> = const { RefCell::new(None) };
}

struct QueryScratchGuard {
    scratch: Option<QueryScratch>,
}

impl QueryScratchGuard {
    #[inline]
    fn acquire() -> Self {
        let scratch = LIVE_QUERY_SCRATCH
            .try_with(|cell| cell.borrow_mut().take())
            .ok()
            .flatten()
            .unwrap_or_default();
        Self {
            scratch: Some(scratch),
        }
    }

    #[inline]
    fn get_mut(&mut self) -> &mut QueryScratch {
        self.scratch.as_mut().unwrap()
    }
}

impl Drop for QueryScratchGuard {
    fn drop(&mut self) {
        if let Some(scratch) = self.scratch.take() {
            let _ = LIVE_QUERY_SCRATCH.try_with(|cell| {
                if let Ok(mut slot) = cell.try_borrow_mut() {
                    if slot.is_none() {
                        *slot = Some(scratch);
                    }
                }
            });
        }
    }
}

#[derive(Debug, thiserror::Error)]
pub enum LiveIvfError {
    #[error(transparent)]
    Delta(#[from] DeltaError),
    #[error(transparent)]
    Io(#[from] std::io::Error),
    /// The caller supplied an invalid argument.
    #[error("live ivf: {0}")]
    InvalidInput(String),
    /// The engine configuration is invalid.
    #[error("live ivf: {0}")]
    InvalidConfig(String),
    /// A vector, batch, or stored structure has incompatible dimensions.
    #[error("live ivf: {0}")]
    DimensionMismatch(String),
    /// Persisted index data is corrupt or inconsistent.
    #[error("live ivf: {0}")]
    CorruptData(String),
    /// The requested operation is not valid for the current index state.
    #[error("live ivf: {0}")]
    InvalidState(String),
    /// Other errors retained for compatibility.
    #[error("live ivf: {0}")]
    Msg(String),
}

/// IVF main slab + WAL delta + optional Stage-2.
///
/// Use the read-only accessors to inspect the index. The public fields remain available for
/// compatibility with existing low-level callers; modifying them directly can violate the
/// consistency between the slab, routing table, and metadata.
pub struct LiveIvfIndex {
    pub dir: PathBuf,
    pub config: EngineConfig,
    pub dims: usize,
    pub blocks: BlockSlab,
    pub ivf: IvfIndex,
    pub stage2: Option<Stage2Store>,
    pub delta: DeltaBuffer,
    pub eden: EdenFit,
    /// Mandatory orthogonal SVD rotation applied at insert and query time.
    pub rotation: OrthogonalRotation,
    /// Next corpus-row id for inserts.
    pub next_id: u64,
    /// Lazily populated `O(1)` reverse map (`corpus_id -> packed_slot` in `ivf.row_perm`).
    ///
    /// Remains `None` on `open()` and pure-search workloads (`0 B` read-only Query RAM),
    /// populated on first main-slab `tombstone()`, and invalidated whenever `row_perm`
    /// is repacked or rebuilt.
    id_to_packed: Option<HashMap<u32, usize>>,
    /// Optional compacted IVF metadata index keyed by physical slot (`block_idx * 64 + slot`).
    /// `None` when `metadata.bin` is absent (`0 B` extra Query RAM).
    pub ivf_meta: Option<MetadataIndex>,
    /// Optional live delta metadata index keyed by logical `row_id`.
    /// `None` when `delta/delta_metadata.bin` is absent.
    pub delta_meta: Option<MetadataIndex>,
    /// Incremented whenever the main slab is persisted or replaced.
    main_generation: u64,
}

impl LiveIvfIndex {
    /// Directory containing this index.
    pub fn dir(&self) -> &Path {
        &self.dir
    }

    /// Configuration used by this index.
    pub fn config(&self) -> &EngineConfig {
        &self.config
    }

    /// Embedding dimension.
    pub fn dims(&self) -> usize {
        self.dims
    }

    /// Main IVF block slab.
    pub fn blocks(&self) -> &[PaxBlock64] {
        &self.blocks
    }

    /// IVF routing table.
    pub fn ivf(&self) -> &IvfIndex {
        &self.ivf
    }

    /// Stage-2 reranking store, if enabled and present.
    pub fn stage2(&self) -> Option<&Stage2Store> {
        self.stage2.as_ref()
    }

    /// Uncompacted delta buffer.
    pub fn delta(&self) -> &DeltaBuffer {
        &self.delta
    }

    /// Rotation applied to documents and queries.
    pub fn rotation(&self) -> &OrthogonalRotation {
        &self.rotation
    }

    /// Identifier that will be assigned to the next inserted vector.
    pub fn next_id(&self) -> u64 {
        self.next_id
    }

    /// Metadata for the main IVF slab.
    pub fn metadata(&self) -> Option<&MetadataIndex> {
        self.ivf_meta.as_ref()
    }

    /// Metadata for uncompacted delta rows.
    pub fn delta_metadata(&self) -> Option<&MetadataIndex> {
        self.delta_meta.as_ref()
    }
}

impl LiveIvfIndex {
    /// Load IVF (`blocks.bin` via `MAP_PRIVATE` mmap + binary `ivf.bin` with `ivf.json` fallback),
    /// mandatory `rotation.f32`, optional `stage2.bin`, and delta under `dir`.
    pub fn open(
        dir: impl AsRef<Path>,
        config: EngineConfig,
        eden: EdenFit,
    ) -> Result<Self, LiveIvfError> {
        Self::open_verified(dir, config, eden, false)
    }

    /// Like [`Self::open`], optionally verifying every `PaxBlock64` CRC32 checksum in `blocks.bin`
    /// when `verify_crcs` is `true` (recommended for downloaded/untrusted indexes).
    pub fn open_verified(
        dir: impl AsRef<Path>,
        mut config: EngineConfig,
        eden: EdenFit,
        verify_crcs: bool,
    ) -> Result<Self, LiveIvfError> {
        let dir = dir.as_ref().to_path_buf();
        crate::commit::recover(&dir)?;
        let (mut blocks, mut ivf) = if dir.join("ivf.bin").exists() || dir.join("ivf.json").exists()
        {
            crate::ivf::load_ivf_index_mmap_verified(&dir, config.slab_residency, verify_crcs)?
        } else {
            (
                BlockSlab::empty(),
                IvfIndex::empty(config.embed_dims.max(crate::ivf::MRL_CENTROID_DIMS)),
            )
        };
        ivf.try_ensure_mrl_prefix()?;
        let dims = if ivf.cluster_dims > 0 {
            config.embed_dims = ivf.cluster_dims;
            ivf.cluster_dims
        } else {
            config.embed_dims
        };
        if dims == 0 || dims > crate::ivf::MAX_EMBED_DIMS {
            return Err(LiveIvfError::CorruptData(format!(
                "index dims {dims} out of allowed bounds [1, {}]",
                crate::ivf::MAX_EMBED_DIMS
            )));
        }
        let stage2 = if config.stage2_rerank {
            let p = dir.join("stage2.bin");
            if p.exists() {
                let s2 = Stage2Store::open_with_mode(
                    p,
                    config.stage2_io_mode,
                    config.stage2_auto_mmap_bytes,
                )?;
                if s2.meta().dims > dims || s2.meta().stage2_dims > dims {
                    return Err(LiveIvfError::CorruptData(format!(
                        "stage2 dims ({}/{}) exceed index dims ({dims})",
                        s2.meta().dims,
                        s2.meta().stage2_dims
                    )));
                }
                Some(s2)
            } else {
                None
            }
        } else {
            None
        };
        let mut delta = DeltaBuffer::open_or_create(dir.join("delta"), dims, Some(eden.clone()))?;
        delta.set_wal_sync_all(config.wal_sync_all);
        let mut ivf_meta = {
            let mp = dir.join("metadata.bin");
            if mp.is_file() {
                Some(MetadataIndex::load(&mp)?)
            } else {
                None
            }
        };
        let delta_meta = {
            let dmp = dir.join("delta").join("delta_metadata.bin");
            if dmp.is_file() {
                Some(MetadataIndex::load(&dmp)?)
            } else {
                None
            }
        };
        // Replay durable main-slab tombstones persisted in delta WAL.
        if !delta.external_tombstones().is_empty() && !ivf.row_perm.is_empty() {
            let ext: HashSet<u64> = delta.external_tombstones().iter().copied().collect();
            for (packed, rid) in ivf.row_perm.iter_mut().enumerate() {
                if *rid != u32::MAX && ext.contains(&(*rid as u64)) {
                    *rid = u32::MAX;
                    let bi = packed / VECTORS_PER_BLOCK;
                    let slot = packed % VECTORS_PER_BLOCK;
                    if let Some(b) = blocks.get_mut(bi) {
                        b.set_tombstone(slot);
                    }
                    if let Some(im) = ivf_meta.as_mut() {
                        im.remove_id(packed as u32);
                    }
                }
            }
        }
        // Deduplicate any replayed delta rows already committed to the main IVF slab
        // (crash recovery window between `save_main()` and `delta.clear_atomic()`).
        if !delta.is_empty() && !ivf.row_perm.is_empty() {
            let main_live_ids: HashSet<u64> = ivf
                .row_perm
                .iter()
                .copied()
                .filter(|&r| r != u32::MAX)
                .map(|r| r as u64)
                .collect();
            delta.remove_already_compacted(&main_live_ids)?;
        }
        let rotation = match OrthogonalRotation::load_dir(&dir)? {
            Some(rot) => {
                if rot.rows() != dims || rot.cols() != dims {
                    return Err(LiveIvfError::CorruptData(format!(
                        "rotation shape {}x{} != index dims {dims}x{dims}",
                        rot.rows(),
                        rot.cols()
                    )));
                }
                rot
            }
            None => {
                #[cfg(feature = "ablation")]
                {
                    OrthogonalRotation::identity(dims)
                }
                #[cfg(not(feature = "ablation"))]
                {
                    return Err(LiveIvfError::CorruptData(format!(
                        "rotation.f32 missing in {}; mandatory orthogonal SVD rotation is required (fit via OrthogonalRotation::fit_svd_from_sample or pass a pre-computed rotation.f32)",
                        dir.display()
                    )));
                }
            }
        };
        let next_id = ivf
            .next_id
            .max(
                ivf.row_perm
                    .iter()
                    .copied()
                    .filter(|&r| r != u32::MAX)
                    .map(|r| r as u64 + 1)
                    .max()
                    .unwrap_or(0),
            )
            .max(
                delta
                    .live_rows()
                    .0
                    .iter()
                    .map(|&x| x + 1)
                    .max()
                    .unwrap_or(0),
            )
            .max(
                delta
                    .external_tombstones()
                    .iter()
                    .map(|&x| x + 1)
                    .max()
                    .unwrap_or(0),
            )
            .max(stage2.as_ref().map(|s| s.meta().n as u64).unwrap_or(0));
        ivf.next_id = next_id;
        Ok(Self {
            dir,
            config,
            dims,
            blocks,
            ivf,
            stage2,
            delta,
            eden,
            rotation,
            next_id,
            id_to_packed: None,
            ivf_meta,
            delta_meta,
            main_generation: 0,
        })
    }

    /// Create a zero-centroid bootstrap index (all inserts → flat delta) with a mandatory
    /// [`OrthogonalRotation`] persisted as `rotation.f32` + `rotation.json`.
    pub fn create_bootstrap(
        dir: impl AsRef<Path>,
        config: EngineConfig,
        eden: EdenFit,
        rotation: OrthogonalRotation,
    ) -> Result<Self, LiveIvfError> {
        let dir = dir.as_ref().to_path_buf();
        std::fs::create_dir_all(&dir)?;
        let dims = config.embed_dims;
        if rotation.rows() != dims {
            return Err(LiveIvfError::DimensionMismatch(format!(
                "rotation rows {} != index dims {}",
                rotation.rows(),
                dims
            )));
        }
        rotation.save_dir(&dir)?;
        let mut delta = DeltaBuffer::create(dir.join("delta"), dims, Some(eden.clone()))?;
        delta.set_wal_sync_all(config.wal_sync_all);
        let ivf = IvfIndex::empty(dims);
        crate::ivf::save_ivf_index(&dir, &[], &ivf)?;
        Ok(Self {
            dir,
            config,
            dims,
            blocks: BlockSlab::empty(),
            ivf,
            stage2: None,
            delta,
            eden,
            rotation,
            next_id: 0,
            id_to_packed: None,
            ivf_meta: None,
            delta_meta: None,
            main_generation: 0,
        })
    }

    /// Replace and persist an [`OrthogonalRotation`] (`rotation.f32`) in this index directory.
    pub fn with_rotation(mut self, rot: OrthogonalRotation) -> Result<Self, LiveIvfError> {
        if rot.rows() != self.dims {
            return Err(LiveIvfError::DimensionMismatch(format!(
                "rotation rows {} != index dims {}",
                rot.rows(),
                self.dims
            )));
        }
        rot.save_dir(&self.dir)?;
        self.rotation = rot;
        Ok(self)
    }

    pub fn delta_len(&self) -> usize {
        self.delta.len()
    }

    /// Synchronize buffered delta WAL frames to stable storage.
    pub fn sync_delta(&self) -> Result<(), LiveIvfError> {
        self.delta.sync_wal()?;
        Ok(())
    }

    pub fn live_count(&self) -> usize {
        let main = self.ivf.row_perm.iter().filter(|&&r| r != u32::MAX).count();
        main + self.delta.len()
    }

    /// Insert a precomputed embedding (TTFQ path — excludes text embedding time).
    ///
    /// Durably appends to the WAL-backed delta buffer (immediately queryable with exact
    /// fp32 scoring for fresh rows). Stage-2 file appends are batched at `compact_delta`
    /// to avoid per-vector `sync_all` + mmap reopen overhead.
    pub fn insert_vector(
        &mut self,
        emb: &[f32],
        timestamp: u32,
        source_mask: u32,
    ) -> Result<u64, LiveIvfError> {
        self.insert_vector_with_metadata(emb, timestamp, source_mask, None)
    }

    /// Insert a single embedding with optional structured metadata.
    pub fn insert_vector_with_metadata(
        &mut self,
        emb: &[f32],
        timestamp: u32,
        source_mask: u32,
        metadata: Option<&MetadataDoc>,
    ) -> Result<u64, LiveIvfError> {
        let expected_in_dims = self.rotation.cols();
        if emb.len() != expected_in_dims {
            return Err(LiveIvfError::DimensionMismatch(format!(
                "emb len {} != {}",
                emb.len(),
                expected_in_dims
            )));
        }
        let emb_rot = self.rotation.rotate_query(emb);
        let id = self.insert_rotated_single(&emb_rot, timestamp, source_mask, metadata)?;
        if metadata.is_some_and(|m| !m.is_empty()) {
            self.save_delta_metadata()?;
        }
        Ok(id)
    }

    /// Insert a batch of precomputed (unrotated) embeddings using batched rotation.
    pub fn insert_vectors_batch(
        &mut self,
        embs: &[f32],
        n: usize,
        timestamp: u32,
        source_mask: u32,
    ) -> Result<Vec<u64>, LiveIvfError> {
        self.insert_vectors_batch_with_metadata(embs, n, timestamp, source_mask, None)
    }

    /// Insert a batch of precomputed (unrotated) embeddings with optional per-doc metadata.
    pub fn insert_vectors_batch_with_metadata(
        &mut self,
        embs: &[f32],
        n: usize,
        timestamp: u32,
        source_mask: u32,
        metadata: Option<&[MetadataDoc]>,
    ) -> Result<Vec<u64>, LiveIvfError> {
        let in_dims = self.rotation.cols();
        if embs.len() != n * in_dims {
            return Err(LiveIvfError::DimensionMismatch(format!(
                "batch len {} != {} * {}",
                embs.len(),
                n,
                in_dims
            )));
        }
        if let Some(ms) = metadata {
            if ms.len() != n {
                return Err(LiveIvfError::InvalidInput(format!(
                    "metadata len {} != batch n {}",
                    ms.len(),
                    n
                )));
            }
        }
        let rotated = self.rotation.rotate_batch(embs, n);
        let d = self.dims;
        let mut ids = Vec::with_capacity(n);
        let mut any_meta = false;
        for i in 0..n {
            let doc_opt = metadata.map(|ms| &ms[i]);
            if doc_opt.is_some_and(|m| !m.is_empty()) {
                any_meta = true;
            }
            let id = self.insert_rotated_single(
                &rotated[i * d..(i + 1) * d],
                timestamp,
                source_mask,
                doc_opt,
            )?;
            ids.push(id);
        }
        if any_meta {
            self.save_delta_metadata()?;
        }
        Ok(ids)
    }

    fn save_delta_metadata(&mut self) -> Result<(), LiveIvfError> {
        let path = self.dir.join("delta").join("delta_metadata.bin");
        if let Some(dm) = self.delta_meta.as_mut() {
            if dm.is_empty() {
                let _ = std::fs::remove_file(&path);
            } else {
                dm.save(&path)?;
            }
        } else if path.exists() {
            let _ = std::fs::remove_file(&path);
        }
        Ok(())
    }

    fn insert_rotated_single(
        &mut self,
        emb_rot: &[f32],
        timestamp: u32,
        source_mask: u32,
        metadata: Option<&MetadataDoc>,
    ) -> Result<u64, LiveIvfError> {
        let id = self.next_id;
        let src = if source_mask == 0 {
            source::DOC
        } else {
            source_mask
        };
        self.delta.append(id, emb_rot, timestamp, src)?;
        if let Some(doc) = metadata {
            if !doc.is_empty() {
                self.delta_meta
                    .get_or_insert_with(MetadataIndex::new)
                    .insert_doc(id as u32, doc);
            }
        }
        self.next_id += 1;
        if self.ivf.nlist == 0 {
            if self.live_count() >= self.config.ivf_auto_promote_threshold {
                let nlist = self
                    .config
                    .ivf_nlist
                    .filter(|&n| n >= 16)
                    .unwrap_or_else(|| {
                        ((self.live_count() as f64).sqrt() as usize).clamp(16, 4096)
                    });
                self.build_ivf(nlist, 1)?;
            }
        } else if self.delta.len() >= self.config.delta_compact_threshold {
            self.compact_delta()?;
        }
        Ok(id)
    }

    /// Returns `true` if the lazy `O(1)` reverse ID map (`corpus_id -> packed_slot`)
    /// has been initialized. Always `false` on read-only / pure-search workloads.
    pub fn has_reverse_id_map(&self) -> bool {
        self.id_to_packed.is_some()
    }

    fn ensure_reverse_id_map(&mut self) -> &mut HashMap<u32, usize> {
        let row_perm = &self.ivf.row_perm;
        self.id_to_packed.get_or_insert_with(|| {
            let mut map = HashMap::with_capacity(row_perm.len());
            for (packed, &rid) in row_perm.iter().enumerate() {
                if rid != u32::MAX {
                    map.insert(rid, packed);
                }
            }
            map
        })
    }

    pub fn tombstone(&mut self, id: u64) -> Result<bool, LiveIvfError> {
        if self.delta.tombstone(id)? {
            if let Some(dm) = self.delta_meta.as_mut() {
                dm.remove_id(id as u32);
                self.save_delta_metadata()?;
            }
            return Ok(true);
        }
        let Ok(id_u32) = u32::try_from(id) else {
            return Ok(false);
        };
        let Some(packed) = self.ensure_reverse_id_map().remove(&id_u32) else {
            return Ok(false);
        };
        if let Some(rid) = self.ivf.row_perm.get_mut(packed) {
            if *rid == id_u32 {
                *rid = u32::MAX;
                let bi = packed / VECTORS_PER_BLOCK;
                let slot = packed % VECTORS_PER_BLOCK;
                if let Some(b) = self.blocks.get_mut(bi) {
                    b.set_tombstone(slot);
                }
                if let Some(im) = self.ivf_meta.as_mut() {
                    im.remove_id(packed as u32);
                }
                return Ok(true);
            }
        }
        Ok(false)
    }
}

struct InternalQueryOutput {
    probed_clusters: Vec<usize>,
    shortlist_ids: Vec<usize>,
    hits: Vec<(usize, f32)>,
    rotate_us: f64,
    centroid_ms: f64,
    scan_ms: f64,
    stage2_ms: f64,
}

/// Per-stage recall ceiling breakdown against exact ground truth (`cluster_cov >= shortlist_cov >= recall`).
#[derive(Debug, Clone, Copy, serde::Serialize, serde::Deserialize)]
pub struct StageCeiling {
    pub k: usize,
    /// Fraction of true top-`k` present in the probed IVF clusters (+ live delta).
    pub cluster_cov_at_k: f64,
    /// Fraction of true top-`k` surviving Stage-1 `PaxBlock64` shortlist filtering.
    pub shortlist_cov_at_k: f64,
    /// Final `Recall@k` after Stage-2 reranking.
    pub recall_at_k: f64,
    /// Fraction of shortlisted true top-`k` retained by Stage-2 (`recall@k / shortlist_cov@k`).
    pub stage2_retention_at_k: f64,
}

impl StageCeiling {
    /// Identify which compartment is currently losing the most recall (`ivf_routing`,
    /// `stage1_shortlist`, `stage2_quantization`, or `at_ceiling`).
    pub fn bottleneck(&self) -> &'static str {
        let ivf_loss = (1.0 - self.cluster_cov_at_k).max(0.0);
        let stage1_loss = (self.cluster_cov_at_k - self.shortlist_cov_at_k).max(0.0);
        let stage2_loss = (self.shortlist_cov_at_k - self.recall_at_k).max(0.0);
        if ivf_loss <= 0.01 && stage1_loss <= 0.01 && stage2_loss <= 0.01 {
            "at_ceiling"
        } else if ivf_loss >= stage1_loss && ivf_loss >= stage2_loss {
            "ivf_routing"
        } else if stage1_loss >= stage2_loss {
            "stage1_shortlist"
        } else {
            "stage2_quantization"
        }
    }
}

/// Full per-stage telemetry returned by [`LiveIvfIndex::explain_query_vector`] and
/// [`crate::db::MrlDatabase::explain_search`].
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct QueryDiagnostics {
    pub probed_clusters: Vec<usize>,
    pub blocks_scanned: usize,
    pub vectors_in_probed_clusters: usize,
    pub shortlist_ids: Vec<usize>,
    pub final_hits: Vec<(usize, f32)>,
    pub rotate_us: f64,
    pub centroid_us: f64,
    pub scan_us: f64,
    pub stage2_us: f64,
    pub total_us: f64,
    pub ceiling: Option<StageCeiling>,
}

#[derive(Debug, Clone)]
pub struct QueryVectorResult {
    pub ids: Vec<usize>,
    pub scan_ms: f64,
    pub stage2_ms: f64,
    pub centroid_ms: f64,
}

#[derive(Debug, Clone)]
pub struct ScoredQueryResult {
    pub hits: Vec<(usize, f32)>,
    pub scan_ms: f64,
    pub stage2_ms: f64,
    pub centroid_ms: f64,
}

#[derive(Debug, Clone)]
pub struct CompactStats {
    pub n_compacted: usize,
    pub secs: f64,
}

#[cfg(test)]
mod tests;

#[cfg(test)]
impl ShadowCompactionPlan {
    pub(crate) fn has_prepared_commit(&self) -> bool {
        self.prepared.is_some()
    }
}
