//! Live IVF index with append-only [`crate::delta::DeltaBuffer`].
//!
//! Scans main IVF clusters and the flat delta Pax ring into one [`Shortlist`],
//! with optional Stage-2 rerank. `compact_delta` assigns buffered vectors via
//! [`crate::ivf::assign_centroids_auto_batch`] and appends them into cluster slabs.

use std::collections::{HashMap, HashSet};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Instant;

use serde::{Deserialize, Serialize};

use crate::block::{source, PaxBlock64, VECTORS_PER_BLOCK};
use crate::config::EngineConfig;
use crate::delta::{DeltaBuffer, DeltaError};
use crate::eden::EdenFit;
use crate::ivf::{
    assign_centroids_auto_batch, scan_ivf_blocks_with_clusters_filtered, IvfIndex, ASSIGN_BATCH,
};
use crate::pipeline::QueryPipeline;
use crate::quantize::encode_block_with_fit;
use crate::rotation::OrthogonalRotation;
use crate::scan::{scan_blocks_into_filtered, BlockFilter, ScoredHit, Shortlist};
use crate::stage2::{Stage2Bits, Stage2Store};

/// Atomic generation pointer file written at the root of an index directory when
/// generation-isolated compaction (`gen_<id>/`) is active.
pub const GENERATION_MANIFEST_FILE: &str = "generation.json";

/// On-disk atomic pointer to the currently active immutable main-slab generation.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct GenerationManifest {
    pub version: u32,
    pub active_gen: u64,
    pub gen_dir: String,
}

/// Canonical subdirectory name for a generation ID (`gen_000001`, ...).
pub fn generation_dir_name(gen_id: u64) -> String {
    format!("gen_{gen_id:06}")
}

fn load_generation_manifest(dir: &Path) -> Result<Option<GenerationManifest>, LiveIvfError> {
    let path = dir.join(GENERATION_MANIFEST_FILE);
    if !path.exists() {
        return Ok(None);
    }
    let bytes = std::fs::read(&path)?;
    let manifest: GenerationManifest = serde_json::from_slice(&bytes)
        .map_err(|e| LiveIvfError::Msg(format!("parse {}: {e}", path.display())))?;
    if manifest.version != 1 || manifest.gen_dir.is_empty() {
        return Err(LiveIvfError::Msg(format!(
            "unsupported generation manifest in {}: version={}, gen_dir='{}'",
            path.display(),
            manifest.version,
            manifest.gen_dir
        )));
    }
    Ok(Some(manifest))
}

fn write_generation_manifest_atomic(
    dir: &Path,
    manifest: &GenerationManifest,
) -> Result<(), LiveIvfError> {
    let tmp_path = dir.join(format!("{GENERATION_MANIFEST_FILE}.tmp"));
    let final_path = dir.join(GENERATION_MANIFEST_FILE);
    let payload = serde_json::to_vec_pretty(manifest)
        .map_err(|e| LiveIvfError::Msg(format!("serialize generation manifest: {e}")))?;
    {
        let mut f = std::fs::File::create(&tmp_path)?;
        f.write_all(&payload)?;
        f.sync_all()?;
    }
    std::fs::rename(&tmp_path, &final_path)?;
    if let Ok(d) = std::fs::File::open(dir) {
        let _ = d.sync_all();
    }
    Ok(())
}

/// Best-effort cleanup of superseded or orphaned `gen_*` directories.
/// Safe on POSIX even if an active reader still holds an open FD on a previous generation's
/// `stage2.bin`, because unlinked inodes remain readable until the last FD closes.
pub fn gc_stale_generations(dir: &Path, keep_gen_dir: Option<&str>) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let name = entry.file_name();
        let Some(name_str) = name.to_str() else {
            continue;
        };
        if !name_str.starts_with("gen_") {
            continue;
        }
        if keep_gen_dir == Some(name_str) {
            continue;
        }
        let path = entry.path();
        if path.is_dir() {
            let _ = std::fs::remove_dir_all(&path);
        }
    }
}

#[derive(Debug, thiserror::Error)]
pub enum LiveIvfError {
    #[error(transparent)]
    Delta(#[from] DeltaError),
    #[error(transparent)]
    Io(#[from] std::io::Error),
    #[error("live ivf: {0}")]
    Msg(String),
}

/// IVF main slab + WAL delta + optional Stage-2.
pub struct LiveIvfIndex {
    pub dir: PathBuf,
    pub config: EngineConfig,
    pub dims: usize,
    pub blocks: Vec<PaxBlock64>,
    pub ivf: IvfIndex,
    pub stage2: Option<Stage2Store>,
    pub delta: DeltaBuffer,
    pub eden: EdenFit,
    /// Mandatory orthogonal SVD rotation applied at insert and query time.
    pub rotation: OrthogonalRotation,
    /// Next corpus-row id for inserts.
    pub next_id: u64,
    /// Active immutable main-slab generation (`0` = legacy root directory layout, `>= 1` = `gen_XXXXXX/`).
    pub active_generation: u64,
}

impl LiveIvfIndex {
    /// Load IVF (`blocks.bin` + `ivf.json`), mandatory `rotation.f32`, optional `stage2.bin`,
    /// and delta under `dir`. Supports both legacy root-level slabs and generation-isolated
    /// `gen_<id>/` slabs pointed to by `generation.json`.
    pub fn open(
        dir: impl AsRef<Path>,
        mut config: EngineConfig,
        eden: EdenFit,
    ) -> Result<Self, LiveIvfError> {
        let dir = dir.as_ref().to_path_buf();
        let manifest = load_generation_manifest(&dir)?;
        let (slab_dir, active_generation) = match &manifest {
            Some(m) => (dir.join(&m.gen_dir), m.active_gen),
            None => (dir.clone(), 0),
        };
        gc_stale_generations(&dir, manifest.as_ref().map(|m| m.gen_dir.as_str()));

        let (mut blocks, mut ivf) = if slab_dir.join("ivf.json").exists() {
            crate::ivf::load_ivf_index(&slab_dir)?
        } else {
            (
                Vec::new(),
                IvfIndex::empty(config.embed_dims.max(crate::ivf::MRL_CENTROID_DIMS)),
            )
        };
        ivf.ensure_mrl_prefix();
        let dims = if ivf.cluster_dims > 0 {
            config.embed_dims = ivf.cluster_dims;
            ivf.cluster_dims
        } else {
            config.embed_dims
        };
        let stage2 = if config.stage2_rerank {
            let p = slab_dir.join("stage2.bin");
            if p.exists() {
                Some(Stage2Store::open_with_mode(
                    p,
                    config.stage2_io_mode,
                    config.stage2_auto_mmap_bytes,
                )?)
            } else {
                None
            }
        } else {
            None
        };
        let mut delta = DeltaBuffer::open_or_create(dir.join("delta"), dims, Some(eden.clone()))?;
        delta.set_wal_sync_all(config.wal_sync_all);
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
                if rot.rows() != dims {
                    return Err(LiveIvfError::Msg(format!(
                        "rotation rows {} != index dims {}",
                        rot.rows(),
                        dims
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
                    return Err(LiveIvfError::Msg(format!(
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
            active_generation,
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
            return Err(LiveIvfError::Msg(format!(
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
            blocks: Vec::new(),
            ivf,
            stage2: None,
            delta,
            eden,
            rotation,
            next_id: 0,
            active_generation: 0,
        })
    }

    /// Replace and persist an [`OrthogonalRotation`] (`rotation.f32`) in this index directory.
    pub fn with_rotation(mut self, rot: OrthogonalRotation) -> Result<Self, LiveIvfError> {
        if rot.rows() != self.dims {
            return Err(LiveIvfError::Msg(format!(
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
        let expected_in_dims = self.rotation.cols();
        if emb.len() != expected_in_dims {
            return Err(LiveIvfError::Msg(format!(
                "emb len {} != {}",
                emb.len(),
                expected_in_dims
            )));
        }
        let emb_rot = self.rotation.rotate_query(emb);
        self.insert_rotated_single(&emb_rot, timestamp, source_mask)
    }

    /// Insert a batch of precomputed (unrotated) embeddings using batched rotation.
    pub fn insert_vectors_batch(
        &mut self,
        embs: &[f32],
        n: usize,
        timestamp: u32,
        source_mask: u32,
    ) -> Result<Vec<u64>, LiveIvfError> {
        let in_dims = self.rotation.cols();
        if embs.len() != n * in_dims {
            return Err(LiveIvfError::Msg(format!(
                "batch len {} != {} * {}",
                embs.len(),
                n,
                in_dims
            )));
        }
        let rotated = self.rotation.rotate_batch(embs, n);
        let d = self.dims;
        let mut ids = Vec::with_capacity(n);
        for i in 0..n {
            let id =
                self.insert_rotated_single(&rotated[i * d..(i + 1) * d], timestamp, source_mask)?;
            ids.push(id);
        }
        Ok(ids)
    }

    fn insert_rotated_single(
        &mut self,
        emb_rot: &[f32],
        timestamp: u32,
        source_mask: u32,
    ) -> Result<u64, LiveIvfError> {
        let id = self.next_id;
        let src = if source_mask == 0 {
            source::DOC
        } else {
            source_mask
        };
        self.delta.append(id, emb_rot, timestamp, src)?;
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

    pub fn tombstone(&mut self, id: u64) -> Result<bool, LiveIvfError> {
        if self.delta.tombstone(id)? {
            return Ok(true);
        }
        let mut found = false;
        for (packed, rid) in self.ivf.row_perm.iter_mut().enumerate() {
            if *rid as u64 == id {
                *rid = u32::MAX;
                let bi = packed / VECTORS_PER_BLOCK;
                let slot = packed % VECTORS_PER_BLOCK;
                if let Some(b) = self.blocks.get_mut(bi) {
                    b.set_tombstone(slot);
                }
                found = true;
            }
        }
        Ok(found)
    }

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
        let out =
            self.run_query_internal(query, nprobe, shortlist_cand, stage2_top_k, filter, false)?;
        Ok(ScoredQueryResult {
            hits: out.hits,
            scan_ms: out.scan_ms,
            stage2_ms: out.stage2_ms,
            centroid_ms: out.centroid_ms,
        })
    }

    fn run_query_internal(
        &self,
        query: &[f32],
        nprobe: usize,
        shortlist_cand: usize,
        stage2_top_k: usize,
        filter: BlockFilter,
        collect_diag: bool,
    ) -> Result<InternalQueryOutput, LiveIvfError> {
        let t_rot = if collect_diag {
            Some(Instant::now())
        } else {
            None
        };
        let q_rot = self.rotation.rotate_query(query);
        let rotate_us = t_rot
            .map(|t| t.elapsed().as_secs_f64() * 1e6)
            .unwrap_or(0.0);
        let query: &[f32] = &q_rot;
        let mut cfg = self.config.clone();
        cfg.shortlist_cand = shortlist_cand;
        if filter.time_lo.is_some() || filter.time_hi.is_some() {
            cfg.temporal_filter_enable = true;
        }
        let pipe = QueryPipeline::with_eden(&cfg, &self.eden);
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
        let candidates: Vec<(usize, f32, f32)> = if self.delta.is_empty() {
            // Fast path: identical to retrieval-bench IVF scan (no shortlist merge).
            if !probed_clusters.is_empty() {
                let hits = scan_ivf_blocks_with_clusters_filtered(
                    &self.blocks,
                    &plan,
                    &cfg,
                    &self.ivf,
                    &probed_clusters,
                    filter,
                );
                let mut out = Vec::with_capacity(hits.len());
                for h in &hits {
                    let packed = h.id.block as usize * VECTORS_PER_BLOCK + h.id.slot as usize;
                    if let Some(&r) = self.ivf.row_perm.get(packed) {
                        if r != u32::MAX {
                            out.push((r as usize, h.score, h.prefix_ip));
                        }
                    }
                }
                out
            } else {
                Vec::new()
            }
        } else {
            let mut shortlist = Shortlist::new(shortlist_cand);
            if !probed_clusters.is_empty() {
                for h in scan_ivf_blocks_with_clusters_filtered(
                    &self.blocks,
                    &plan,
                    &cfg,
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
                scan_blocks_into_filtered(sealed, &plan, &cfg, &mut delta_sl, filter);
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
                scan_blocks_into_filtered(
                    std::slice::from_ref(&open_blk),
                    &plan,
                    &cfg,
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
            let mut out = Vec::with_capacity(scanned.len());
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
                            out.push((id as usize, h.score, h.prefix_ip));
                        }
                    }
                } else {
                    let packed = h.id.block as usize * VECTORS_PER_BLOCK + h.id.slot as usize;
                    if let Some(&r) = self.ivf.row_perm.get(packed) {
                        if r != u32::MAX {
                            out.push((r as usize, h.score, h.prefix_ip));
                        }
                    }
                }
            }
            out
        };
        let scan_ms = t_scan.elapsed().as_secs_f64() * 1000.0;
        let shortlist_ids = if collect_diag {
            candidates.iter().map(|&(id, _, _)| id).collect()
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
                let mut pending_new: Vec<(usize, f32)> = Vec::new();
                let mut in_range: Vec<(usize, f32)> = Vec::with_capacity(candidates.len());
                for &(id, scan_sc, prefix_ip) in &candidates {
                    if id < n_s2 {
                        in_range.push((id, prefix_ip));
                    } else {
                        let exact_sc = self
                            .delta
                            .embedding_for_id(id as u64)
                            .map(|emb| {
                                let d = s2_dims.min(emb.len());
                                crate::embed::dot(&query[..d], &emb[..d])
                            })
                            .unwrap_or(scan_sc);
                        pending_new.push((id, exact_sc));
                    }
                }
                let mut top = s2.rerank_top_k_with_prefix(query, &in_range, eff_k);
                stage2_ms = t1.elapsed().as_secs_f64() * 1000.0;
                if !pending_new.is_empty() {
                    top.extend(pending_new);
                    top.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                    top.truncate(eff_k);
                }
                hits = top;
            }
        }
        if hits.is_empty() && !candidates.is_empty() {
            hits = if collect_diag {
                candidates
                    .into_iter()
                    .take(eff_k)
                    .map(|(id, sc, _)| (id, sc))
                    .collect()
            } else {
                candidates.into_iter().map(|(id, sc, _)| (id, sc)).collect()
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

            let q_rot = self.rotation.rotate_query(query);
            let query: &[f32] = &q_rot;
            let mut cfg = self.config.clone();
            cfg.shortlist_cand = shortlist_cand;
            let pipe = QueryPipeline::with_eden(&cfg, &self.eden);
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
            let w1_hits = crate::ivf::scan_ivf_blocks_with_clusters(
                &self.blocks,
                &plan,
                &cfg,
                &self.ivf,
                w1_clusters,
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
                let w2_hits = crate::ivf::scan_ivf_blocks_with_clusters(
                    &self.blocks,
                    &plan,
                    &cfg,
                    &self.ivf,
                    w2_clusters,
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
                scored.extend(s2.score_pairs_all(query, &remaining));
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

    /// Fit IVF on all live rows (main + delta) and replace the slab.
    pub fn build_ivf(&mut self, nlist: usize, seed: u64) -> Result<(), LiveIvfError> {
        if !(16..=16_384).contains(&nlist) {
            return Err(LiveIvfError::Msg(format!(
                "build_ivf nlist {nlist} out of range"
            )));
        }
        // Reconstruct fp32 rows from delta (always available) + require delta-only
        // bootstrap OR that all live rows are already in delta after a full reload.
        let (ids, embs, ts_vec, src_vec) = self.delta.live_rows_with_meta();
        if self.ivf.nlist > 0 && !self.blocks.is_empty() {
            return Err(LiveIvfError::Msg(
                "build_ivf on non-empty IVF requires a fp32 corpus reload; use compact_delta for delta-only promotion".into(),
            ));
        }
        if ids.is_empty() {
            return Err(LiveIvfError::Msg("build_ivf: no live rows".into()));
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
                LiveIvfError::Msg(format!("bad stage2 bits {}", self.config.stage2_bits))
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

        self.blocks = blocks;
        self.ivf = remapped;
        self.stage2 = new_stage2;
        // Persist main slab atomically BEFORE clearing delta WAL for crash safety.
        self.save_main()?;
        self.delta.clear_atomic()?;
        Ok(())
    }

    /// Promote delta into main IVF clusters (+ Stage-2 append).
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
        let (ids, embs, ts_vec, src_vec) = self.delta.live_rows_with_meta();
        if ids.is_empty() {
            // Persist any main-slab tombstones and updated `next_id` before clearing WAL.
            if !self.delta.external_tombstones().is_empty() || self.ivf.next_id < self.next_id {
                self.ivf.next_id = self.ivf.next_id.max(self.next_id);
                self.save_main()?;
            }
            self.delta.clear_atomic()?;
            return Ok(CompactStats {
                n_compacted: 0,
                secs: 0.0,
            });
        }
        let n = ids.len();
        let d = self.dims;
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

        // Append Stage-2 rows FIRST (using the on-disk store's own `bits`) before mutating
        // `self.blocks`/`self.ivf` or clearing `delta.wal`, so any I/O error leaves state intact.
        if self.config.stage2_rerank {
            if let Some(s2) = self.stage2.as_mut() {
                let bits = s2.meta().bits;
                // Append aligned by corpus-id ordinal (`expected_start..=max_id`), zero-padding
                // any tombstoned delta gaps so sparse deltas remain ordinal-aligned in Stage-2.
                let expected_start = s2.meta().n as u64;
                if ids.iter().all(|&id| id >= expected_start) {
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
                } else {
                    // Fall back only if out-of-order ids precede `s2.meta().n`.
                    // Caller should rebuild stage2 for full parity when ids are sparse.
                }
            }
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
                    refs.push(&embs[ji * d..(ji + 1) * d]);
                    ts.push(ts_vec[ji]);
                    src.push(src_vec[ji]);
                    slot_rows[s] = ids[ji] as u32;
                }
                let mut block = encode_block_with_fit(&refs, &ts, &src, d, Some(&self.eden));
                block.header.coarse_cluster_id = c as u16;
                block.recompute_crc();
                self.blocks.push(block);
                self.ivf.row_perm.extend_from_slice(&slot_rows);
            }
        }

        self.repack_blocks_by_cluster();
        self.ivf.next_id = self.ivf.next_id.max(self.next_id);

        // Persist main slab atomically BEFORE clearing delta WAL for crash safety.
        self.save_main()?;
        self.delta.clear_atomic()?;
        Ok(CompactStats {
            n_compacted: n,
            secs: t0.elapsed().as_secs_f64(),
        })
    }

    fn repack_blocks_by_cluster(&mut self) {
        let nlist = self.ivf.nlist;
        let (new_blocks, new_perm, ranges) =
            repack_blocks_by_cluster_parts(&self.blocks, &self.ivf.row_perm, nlist);
        self.blocks = new_blocks;
        self.ivf.row_perm = new_perm;
        self.ivf.cluster_ranges = ranges;
    }

    /// Directory holding the currently active main slab (`dir/` for legacy gen 0,
    /// `dir/gen_XXXXXX/` for generation-isolated slabs).
    pub fn active_slab_dir(&self) -> PathBuf {
        if self.active_generation == 0 {
            self.dir.clone()
        } else {
            self.dir.join(generation_dir_name(self.active_generation))
        }
    }

    pub fn save_main(&self) -> Result<(), LiveIvfError> {
        let target = self.active_slab_dir();
        crate::ivf::save_ivf_index(&target, &self.blocks, &self.ivf)?;
        Ok(())
    }

    /// Phase 1 of generation-isolated compaction (requires only a short `&self` read lock).
    ///
    /// Snapshots the current delta buffer and main-slab metadata so Phase 2
    /// ([`Self::build_compacted_generation`]) can execute centroid assignment, `PaxBlock64`
    /// encoding, Stage-2 copy-on-write append, and disk fsyncs completely lock-free while
    /// concurrent `search()` and `add()` calls proceed unblocked.
    pub fn prepare_compaction_snapshot(&self) -> Option<CompactionSnapshot> {
        let (delta_ids, delta_embs, delta_ts, delta_src) = self.delta.live_rows_with_meta();
        let ext_tombstones = self.delta.external_tombstones().to_vec();
        if delta_ids.is_empty() && ext_tombstones.is_empty() && self.ivf.next_id >= self.next_id {
            return None;
        }
        Some(CompactionSnapshot {
            dir: self.dir.clone(),
            base_gen: self.active_generation,
            config: self.config.clone(),
            dims: self.dims,
            blocks: self.blocks.clone(),
            ivf: self.ivf.clone(),
            eden: self.eden.clone(),
            rotation: self.rotation.clone(),
            next_id: self.next_id,
            base_stage2_path: self.stage2.as_ref().map(|s| s.path().to_path_buf()),
            base_stage2_bits: self.stage2.as_ref().map(|s| s.meta().bits),
            base_stage2_n: self.stage2.as_ref().map(|s| s.meta().n).unwrap_or(0),
            delta_ids,
            delta_embs,
            delta_ts,
            delta_src,
            ext_tombstones,
        })
    }

    /// Phase 2 of generation-isolated compaction (**100% lock-free**, no `&self` held).
    ///
    /// Materializes a complete, self-contained immutable main slab (`blocks.bin`, `ivf.json`,
    /// and optional copy-on-write `stage2.bin`) inside `dir/gen_<next_gen>/` without mutating
    /// any file currently pinned by active readers.
    pub fn build_compacted_generation(
        snapshot: CompactionSnapshot,
    ) -> Result<PreparedGeneration, LiveIvfError> {
        let t0 = Instant::now();
        let gen_id = snapshot.base_gen + 1;
        let gen_name = generation_dir_name(gen_id);
        let gen_dir = snapshot.dir.join(&gen_name);

        // Clean any aborted leftover directory from a previous crash before writing.
        if gen_dir.exists() {
            std::fs::remove_dir_all(&gen_dir)?;
        }
        std::fs::create_dir_all(&gen_dir)?;

        let d = snapshot.dims;
        let compacted_ids: HashSet<u64> = snapshot.delta_ids.iter().copied().collect();
        let compacted_ext_tombstones: HashSet<u64> =
            snapshot.ext_tombstones.iter().copied().collect();

        // Case 1: Bootstrap promotion (ivf.nlist == 0).
        if snapshot.ivf.nlist == 0 {
            if snapshot.delta_ids.is_empty() {
                let mut ivf = snapshot.ivf;
                ivf.next_id = ivf.next_id.max(snapshot.next_id);
                crate::ivf::save_ivf_index(&gen_dir, &snapshot.blocks, &ivf)?;
                return Ok(PreparedGeneration {
                    base_gen: snapshot.base_gen,
                    gen_id,
                    gen_name,
                    gen_dir,
                    blocks: snapshot.blocks,
                    ivf,
                    stage2: None,
                    compacted_ids,
                    compacted_ext_tombstones,
                    n_compacted: 0,
                    secs: t0.elapsed().as_secs_f64(),
                });
            }
            let n = snapshot.delta_ids.len();
            let nlist = snapshot
                .config
                .ivf_nlist
                .filter(|&nl| nl >= 16)
                .unwrap_or_else(|| ((n as f64).sqrt() as usize).clamp(16, 4096));
            if !(16..=16_384).contains(&nlist) {
                return Err(LiveIvfError::Msg(format!(
                    "build_compacted_generation nlist {nlist} out of range"
                )));
            }
            let encoder = crate::encoder::EdenPrefixEncoder::new(d, snapshot.eden.clone());
            let (blocks, ivf) = crate::ivf::encode_ivf_packed_with_meta_and_opts(
                &encoder,
                |i| &snapshot.delta_embs[i * d..(i + 1) * d],
                n,
                nlist,
                d,
                1,
                Some(&snapshot.delta_ts),
                Some(&snapshot.delta_src),
                source::DOC,
                crate::ivf::FitEmeansOpts::from_engine(&snapshot.config),
            );
            let mut remapped = ivf;
            for slot in remapped.row_perm.iter_mut() {
                if *slot != u32::MAX {
                    *slot = snapshot.delta_ids[*slot as usize] as u32;
                }
            }
            let max_id = snapshot.delta_ids.iter().copied().max().unwrap_or(0);
            remapped.next_id = snapshot.next_id.max(max_id + 1);

            let new_stage2 = if snapshot.config.stage2_rerank {
                let bits = Stage2Bits::from_u8(snapshot.config.stage2_bits).ok_or_else(|| {
                    LiveIvfError::Msg(format!("bad stage2 bits {}", snapshot.config.stage2_bits))
                })?;
                let total_slots = max_id as usize + 1;
                let mut id_to_idx: HashMap<usize, usize> = HashMap::with_capacity(n);
                for (idx, &id) in snapshot.delta_ids.iter().enumerate() {
                    id_to_idx.insert(id as usize, idx);
                }
                let zero = vec![0.0f32; d];
                let path = gen_dir.join("stage2.bin");
                let s2_dims = snapshot.config.resolve_stage2_dims(&snapshot.rotation);
                let _built = Stage2Store::build_from_f32_with_dims(
                    &path,
                    |slot| match id_to_idx.get(&slot) {
                        Some(&idx) => &snapshot.delta_embs[idx * d..(idx + 1) * d],
                        None => &zero,
                    },
                    total_slots,
                    d,
                    Some(s2_dims),
                    snapshot.config.stage2_quant_mode,
                    bits,
                )?;
                Some(Stage2Store::open_with_mode(
                    &path,
                    snapshot.config.stage2_io_mode,
                    snapshot.config.stage2_auto_mmap_bytes,
                )?)
            } else {
                None
            };

            crate::ivf::save_ivf_index(&gen_dir, &blocks, &remapped)?;
            let n_compacted = remapped.row_perm.iter().filter(|&&r| r != u32::MAX).count();
            return Ok(PreparedGeneration {
                base_gen: snapshot.base_gen,
                gen_id,
                gen_name,
                gen_dir,
                blocks,
                ivf: remapped,
                stage2: new_stage2,
                compacted_ids,
                compacted_ext_tombstones,
                n_compacted,
                secs: t0.elapsed().as_secs_f64(),
            });
        }

        // Case 2: Incremental delta promotion into existing IVF clusters.
        let mut blocks = snapshot.blocks;
        let mut ivf = snapshot.ivf;
        let n = snapshot.delta_ids.len();
        let nlist = ivf.nlist;

        let new_stage2 = if snapshot.config.stage2_rerank {
            if let (Some(base_path), Some(bits)) =
                (&snapshot.base_stage2_path, snapshot.base_stage2_bits)
            {
                let dst_path = gen_dir.join("stage2.bin");
                // Copy-on-write into the isolated generation directory so the prior generation's
                // open FD / mmap pinned by concurrent readers is never mutated in place.
                std::fs::copy(base_path, &dst_path)?;
                let mut s2 = Stage2Store::open_with_mode(
                    &dst_path,
                    snapshot.config.stage2_io_mode,
                    snapshot.config.stage2_auto_mmap_bytes,
                )?;
                if n > 0 {
                    let expected_start = snapshot.base_stage2_n as u64;
                    if snapshot.delta_ids.iter().all(|&id| id >= expected_start) {
                        let max_id = snapshot.delta_ids.iter().copied().max().unwrap();
                        let n_append = (max_id - expected_start) as usize + 1;
                        let mut off_to_idx: HashMap<usize, usize> = HashMap::with_capacity(n);
                        for (idx, &id) in snapshot.delta_ids.iter().enumerate() {
                            off_to_idx.insert((id - expected_start) as usize, idx);
                        }
                        let zero = vec![0.0f32; d];
                        s2.append_rows(
                            |off| match off_to_idx.get(&off) {
                                Some(&idx) => &snapshot.delta_embs[idx * d..(idx + 1) * d],
                                None => &zero,
                            },
                            n_append,
                            bits,
                        )?;
                    }
                }
                Some(s2)
            } else {
                None
            }
        } else {
            None
        };

        if n > 0 {
            let mut assigns = vec![0u16; n];
            let mut i = 0;
            while i < n {
                let bsz = (n - i).min(ASSIGN_BATCH);
                let batch = &snapshot.delta_embs[i * d..(i + bsz) * d];
                let a = assign_centroids_auto_batch(
                    batch,
                    bsz,
                    d,
                    &ivf.centroids,
                    &ivf.centroids_mrl,
                    nlist,
                    ivf.omeans.as_ref(),
                    snapshot.config.omeans_probe_cells.max(1),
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
                        refs.push(&snapshot.delta_embs[ji * d..(ji + 1) * d]);
                        ts.push(snapshot.delta_ts[ji]);
                        src.push(snapshot.delta_src[ji]);
                        slot_rows[s] = snapshot.delta_ids[ji] as u32;
                    }
                    let mut block =
                        encode_block_with_fit(&refs, &ts, &src, d, Some(&snapshot.eden));
                    block.header.coarse_cluster_id = c as u16;
                    block.recompute_crc();
                    blocks.push(block);
                    ivf.row_perm.extend_from_slice(&slot_rows);
                }
            }

            let (new_blocks, new_perm, ranges) =
                repack_blocks_by_cluster_parts(&blocks, &ivf.row_perm, nlist);
            blocks = new_blocks;
            ivf.row_perm = new_perm;
            ivf.cluster_ranges = ranges;
        }

        ivf.next_id = ivf.next_id.max(snapshot.next_id);
        crate::ivf::save_ivf_index(&gen_dir, &blocks, &ivf)?;

        Ok(PreparedGeneration {
            base_gen: snapshot.base_gen,
            gen_id,
            gen_name,
            gen_dir,
            blocks,
            ivf,
            stage2: new_stage2,
            compacted_ids,
            compacted_ext_tombstones,
            n_compacted: n,
            secs: t0.elapsed().as_secs_f64(),
        })
    }

    /// Phase 3 of generation-isolated compaction (short `&mut self` write lock).
    ///
    /// Reconciles any concurrent deletes that landed while Phase 2 ran, atomically flips
    /// `generation.json` to the new generation, swaps the in-memory slab, prunes only the
    /// compacted IDs from `delta` (preserving any concurrent inserts), and garbage-collects
    /// superseded `gen_*` directories.
    pub fn commit_prepared_generation(
        &mut self,
        mut prepared: PreparedGeneration,
    ) -> Result<CompactStats, LiveIvfError> {
        if self.active_generation != prepared.base_gen {
            let _ = std::fs::remove_dir_all(&prepared.gen_dir);
            return Err(LiveIvfError::Msg(format!(
                "stale compaction generation: expected base_gen={}, active={}",
                prepared.base_gen, self.active_generation
            )));
        }

        // Detect any deletes that occurred concurrently while Phase 2 ran:
        // 1. Delta rows in `prepared.compacted_ids` that are no longer live in `self.delta`.
        // 2. New main-slab tombstones added to `self.delta.external_tombstones()`.
        let (live_delta_ids, _) = self.delta.live_rows();
        let live_delta_set: HashSet<u64> = live_delta_ids.into_iter().collect();
        let mut concurrent_tombstones: HashSet<u64> = HashSet::new();
        for &id in &prepared.compacted_ids {
            if !live_delta_set.contains(&id) {
                concurrent_tombstones.insert(id);
            }
        }
        let mut all_baked_ext_tombstones = prepared.compacted_ext_tombstones.clone();
        for &id in self.delta.external_tombstones() {
            if !prepared.compacted_ext_tombstones.contains(&id) {
                concurrent_tombstones.insert(id);
                all_baked_ext_tombstones.insert(id);
            }
        }

        if !concurrent_tombstones.is_empty() && !prepared.ivf.row_perm.is_empty() {
            let mut touched = false;
            for (packed, rid) in prepared.ivf.row_perm.iter_mut().enumerate() {
                if *rid != u32::MAX && concurrent_tombstones.contains(&(*rid as u64)) {
                    *rid = u32::MAX;
                    let bi = packed / VECTORS_PER_BLOCK;
                    let slot = packed % VECTORS_PER_BLOCK;
                    if let Some(b) = prepared.blocks.get_mut(bi) {
                        b.set_tombstone(slot);
                    }
                    touched = true;
                }
            }
            if touched {
                crate::ivf::save_ivf_index(&prepared.gen_dir, &prepared.blocks, &prepared.ivf)?;
            }
        }

        prepared.ivf.next_id = prepared.ivf.next_id.max(self.next_id);

        // Atomic generation flip BEFORE pruning delta WAL (crash-safe).
        let manifest = GenerationManifest {
            version: 1,
            active_gen: prepared.gen_id,
            gen_dir: prepared.gen_name.clone(),
        };
        write_generation_manifest_atomic(&self.dir, &manifest)?;

        // Swap in-memory slab to the newly committed generation.
        self.blocks = prepared.blocks;
        self.ivf = prepared.ivf;
        self.stage2 = prepared.stage2;
        self.active_generation = prepared.gen_id;

        // Prune ONLY the compacted rows/tombstones, keeping any concurrent inserts intact.
        self.delta
            .prune_compacted_state(&prepared.compacted_ids, &all_baked_ext_tombstones)?;

        // Best-effort cleanup of superseded generation directories.
        gc_stale_generations(&self.dir, Some(&prepared.gen_name));

        Ok(CompactStats {
            n_compacted: prepared.n_compacted,
            secs: prepared.secs,
        })
    }

    /// Convenience single-threaded wrapper running all three phases of generation-isolated
    /// compaction (`prepare_compaction_snapshot` → `build_compacted_generation` →
    /// `commit_prepared_generation`).
    pub fn compact_delta_generational(&mut self) -> Result<CompactStats, LiveIvfError> {
        let Some(snapshot) = self.prepare_compaction_snapshot() else {
            return Ok(CompactStats {
                n_compacted: 0,
                secs: 0.0,
            });
        };
        let prepared = Self::build_compacted_generation(snapshot)?;
        self.commit_prepared_generation(prepared)
    }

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
        let out =
            self.run_query_internal(query, nprobe, shortlist_cand, stage2_top_k, filter, true)?;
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

fn repack_blocks_by_cluster_parts(
    blocks: &[PaxBlock64],
    row_perm: &[u32],
    nlist: usize,
) -> (Vec<PaxBlock64>, Vec<u32>, Vec<(u32, u32)>) {
    let mut buckets: Vec<Vec<(PaxBlock64, [u32; VECTORS_PER_BLOCK])>> = vec![Vec::new(); nlist];
    for (bi, block) in blocks.iter().enumerate() {
        let c = block.header.coarse_cluster_id as usize;
        if c >= nlist {
            continue;
        }
        let mut slots = [u32::MAX; VECTORS_PER_BLOCK];
        let base = bi * VECTORS_PER_BLOCK;
        for (s, slot) in slots.iter_mut().enumerate() {
            if let Some(&r) = row_perm.get(base + s) {
                *slot = r;
            }
        }
        buckets[c].push((*block, slots));
    }
    let mut new_blocks = Vec::new();
    let mut new_perm = Vec::new();
    let mut ranges = Vec::with_capacity(nlist);
    for bucket in buckets {
        let start = new_blocks.len() as u32;
        for (b, slots) in bucket {
            new_blocks.push(b);
            new_perm.extend_from_slice(&slots);
        }
        ranges.push((start, new_blocks.len() as u32));
    }
    (new_blocks, new_perm, ranges)
}

/// Owned read-only snapshot produced in Phase 1 ([`LiveIvfIndex::prepare_compaction_snapshot`])
/// so Phase 2 ([`LiveIvfIndex::build_compacted_generation`]) can build the next immutable
/// generation directory (`gen_<id>/`) completely lock-free.
pub struct CompactionSnapshot {
    dir: PathBuf,
    base_gen: u64,
    config: EngineConfig,
    dims: usize,
    blocks: Vec<PaxBlock64>,
    ivf: IvfIndex,
    eden: EdenFit,
    rotation: OrthogonalRotation,
    next_id: u64,
    base_stage2_path: Option<PathBuf>,
    base_stage2_bits: Option<Stage2Bits>,
    base_stage2_n: usize,
    delta_ids: Vec<u64>,
    delta_embs: Vec<f32>,
    delta_ts: Vec<u32>,
    delta_src: Vec<u32>,
    ext_tombstones: Vec<u64>,
}

/// Materialized next-generation slab built lock-free in Phase 2
/// ([`LiveIvfIndex::build_compacted_generation`]) and ready for atomic swap in Phase 3
/// ([`LiveIvfIndex::commit_prepared_generation`]).
pub struct PreparedGeneration {
    base_gen: u64,
    gen_id: u64,
    gen_name: String,
    gen_dir: PathBuf,
    blocks: Vec<PaxBlock64>,
    ivf: IvfIndex,
    stage2: Option<Stage2Store>,
    compacted_ids: HashSet<u64>,
    compacted_ext_tombstones: HashSet<u64>,
    n_compacted: usize,
    secs: f64,
}

impl PreparedGeneration {
    /// Target generation ID that will become active upon commit.
    pub fn gen_id(&self) -> u64 {
        self.gen_id
    }

    /// Number of delta vectors promoted into this generation.
    pub fn n_compacted(&self) -> usize {
        self.n_compacted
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
#[derive(Debug, Clone, Copy)]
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
#[derive(Debug, Clone)]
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

/// Eval ANN recall for [`LiveIvfIndex`] against neighbor lists.
///
/// Matches the retrieval-bench protocol: Stage-2 refine then exact fp32 IP
/// rerank over corpus rows.
pub fn eval_live_ivf_recall(
    live: &LiveIvfIndex,
    queries: impl Fn(usize) -> Vec<f32>,
    corpus: impl Fn(usize) -> Vec<f32>,
    neighbors: &[Vec<usize>],
    n_queries: usize,
    nprobe: usize,
    shortlist: usize,
) -> (f64, f64, f64, f64) {
    let mut r10 = 0.0;
    let mut r100 = 0.0;
    let mut scan = 0.0;
    let mut s2 = 0.0;
    for qi in 0..n_queries {
        let q = queries(qi);
        let res = live.query_vector(&q, nprobe, shortlist).expect("query");
        let mut ranked: Vec<(usize, f32)> = res
            .ids
            .iter()
            .copied()
            .map(|i| {
                let row = corpus(i);
                (i, crate::embed::dot(&q, &row))
            })
            .collect();
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
        let ids: Vec<usize> = ranked.into_iter().map(|(i, _)| i).collect();
        let truth10: HashSet<usize> = neighbors[qi].iter().take(10).copied().collect();
        let truth100: HashSet<usize> = neighbors[qi].iter().take(100).copied().collect();
        r10 += recall_at(&truth10, &ids, 10);
        r100 += recall_at(&truth100, &ids, 100);
        scan += res.scan_ms;
        s2 += res.stage2_ms;
    }
    let n = n_queries as f64;
    (r10 / n, r100 / n, scan / n, s2 / n)
}

fn recall_at(truth: &HashSet<usize>, pred: &[usize], k: usize) -> f64 {
    if truth.is_empty() {
        return 1.0;
    }
    let denom = k.min(truth.len()) as f64;
    pred.iter().take(k).filter(|id| truth.contains(id)).count() as f64 / denom
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::EngineConfig;
    use crate::eden::EdenFit;
    use tempfile::tempdir;

    fn unit_cfg(dims: usize) -> EngineConfig {
        EngineConfig {
            embed_dims: dims,
            shortlist_cand: 64,
            final_top_k: 10,
            delta_compact_threshold: 10_000,
            ivf_auto_promote_threshold: 50_000,
            ivf_nlist: Some(0),
            ivf_nprobe: Some(1),
            ..EngineConfig::default()
        }
    }

    fn rand_emb(dims: usize, seed: u64) -> Vec<f32> {
        let mut v = vec![0.0f32; dims];
        let mut s = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        for x in &mut v {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
            *x = ((s >> 33) as f32 / u32::MAX as f32) - 0.5;
        }
        let n = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-12);
        for x in &mut v {
            *x /= n;
        }
        v
    }

    /// Deterministic non-trivial orthogonal permutation matrix for unit tests.
    fn test_orthogonal(dims: usize) -> OrthogonalRotation {
        let mut mat = vec![0.0f32; dims * dims];
        for i in 0..dims {
            mat[i * dims + (dims - 1 - i)] = 1.0;
        }
        OrthogonalRotation::from_row_major(dims, dims, mat).unwrap()
    }

    #[test]
    fn insert_immediately_queryable() {
        let dir = tempdir().unwrap();
        let dims = 384;
        let eden = EdenFit::default_prefix(1);
        let mut live =
            LiveIvfIndex::create_bootstrap(dir.path(), unit_cfg(dims), eden, test_orthogonal(dims))
                .unwrap();
        let emb = rand_emb(dims, 7);
        let id = live.insert_vector(&emb, 0, 0).unwrap();
        let res = live.query_vector(&emb, 1, 64).unwrap();
        assert!(
            res.ids.contains(&(id as usize)),
            "inserted id {id} missing from {:?}",
            res.ids
        );
    }

    #[test]
    fn tombstone_hides_from_query() {
        let dir = tempdir().unwrap();
        let dims = 384;
        let eden = EdenFit::default_prefix(1);
        let mut live =
            LiveIvfIndex::create_bootstrap(dir.path(), unit_cfg(dims), eden, test_orthogonal(dims))
                .unwrap();
        let emb = rand_emb(dims, 9);
        let id = live.insert_vector(&emb, 0, 0).unwrap();
        assert!(live.tombstone(id).unwrap());
        let res = live.query_vector(&emb, 1, 64).unwrap();
        assert!(!res.ids.contains(&(id as usize)));
    }

    #[test]
    fn wal_replay_after_reopen() {
        let dir = tempdir().unwrap();
        let dims = 384;
        let eden = EdenFit::default_prefix(1);
        let emb = rand_emb(dims, 11);
        let id = {
            let mut live = LiveIvfIndex::create_bootstrap(
                dir.path(),
                unit_cfg(dims),
                eden.clone(),
                test_orthogonal(dims),
            )
            .unwrap();
            live.insert_vector(&emb, 0, 0).unwrap()
        };
        let live = LiveIvfIndex::open(dir.path(), unit_cfg(dims), eden).unwrap();
        assert_eq!(live.delta_len(), 1);
        let res = live.query_vector(&emb, 1, 64).unwrap();
        assert!(res.ids.contains(&(id as usize)));
    }

    #[test]
    fn compact_delta_promotes_bootstrap() {
        let dir = tempdir().unwrap();
        let dims = 384;
        let eden = EdenFit::default_prefix(1);
        let mut cfg = unit_cfg(dims);
        cfg.ivf_nlist = Some(16);
        cfg.ivf_nprobe = Some(4);
        let mut live =
            LiveIvfIndex::create_bootstrap(dir.path(), cfg, eden, test_orthogonal(dims)).unwrap();
        let mut target = None;
        for i in 0..128 {
            let emb = rand_emb(dims, 100 + i);
            let id = live.insert_vector(&emb, 0, 0).unwrap();
            if i == 0 {
                target = Some((id, emb));
            }
        }
        assert_eq!(live.ivf.nlist, 0);
        let stats = live.compact_delta().unwrap();
        assert!(stats.n_compacted >= 128);
        assert!(live.ivf.nlist >= 16);
        assert_eq!(live.delta_len(), 0);
        let (id, emb) = target.unwrap();
        let res = live.query_vector(&emb, 8, 64).unwrap();
        assert!(
            res.ids.contains(&(id as usize)),
            "post-compact missing {id} in {:?}",
            res.ids
        );
    }

    #[test]
    fn rotation_persists_across_reopen_and_preserves_search() {
        let dir = tempdir().unwrap();
        let dims = 384;
        let eden = EdenFit::default_prefix(1);
        let rot = test_orthogonal(dims);
        let emb = rand_emb(dims, 77);
        let id = {
            let mut live =
                LiveIvfIndex::create_bootstrap(dir.path(), unit_cfg(dims), eden.clone(), rot)
                    .unwrap();
            live.insert_vector(&emb, 0, 0).unwrap()
        };
        let reopened = LiveIvfIndex::open(dir.path(), unit_cfg(dims), eden).unwrap();
        assert_eq!(reopened.rotation.rows(), dims);
        let res = reopened.query_vector(&emb, 1, 64).unwrap();
        assert!(res.ids.contains(&(id as usize)));
    }

    #[cfg(not(feature = "ablation"))]
    #[test]
    fn open_requires_rotation_in_production() {
        let dir = tempdir().unwrap();
        let dims = 384;
        let eden = EdenFit::default_prefix(1);
        let err = LiveIvfIndex::open(dir.path(), unit_cfg(dims), eden)
            .err()
            .expect("production open must reject missing rotation.f32");
        assert!(err.to_string().contains("rotation.f32"));
    }

    #[test]
    fn query_vector_lookahead_matches_query_vector() {
        let dir = tempdir().unwrap();
        let dims = 384;
        let eden = EdenFit::default_prefix(1);
        let mut cfg = unit_cfg(dims);
        cfg.ivf_nlist = Some(16);
        cfg.ivf_nprobe = Some(8);
        cfg.stage2_rerank = true;
        cfg.stage2_dims = Some(256);
        cfg.stage2_top_k = 20;
        cfg.stage2_io_mode = crate::config::Stage2IoMode::IoUring;

        let mut live = LiveIvfIndex::create_bootstrap(
            dir.path(),
            cfg.clone(),
            eden.clone(),
            test_orthogonal(dims),
        )
        .unwrap();
        let mut queries = Vec::new();
        for i in 0..256u64 {
            let emb = rand_emb(dims, 1000 + i);
            live.insert_vector(&emb, 0, 0).unwrap();
            if i < 4 {
                queries.push(emb);
            }
        }
        live.compact_delta().unwrap();
        assert_eq!(live.delta_len(), 0);

        // Reopen with Stage2IoMode::IoUring active and verify exact top-k parity across nprobe values.
        let mut reopened = LiveIvfIndex::open(dir.path(), cfg, eden).unwrap();
        for q in &queries {
            for &nprobe in &[2usize, 12] {
                let baseline = reopened.query_vector(q, nprobe, 64).unwrap();
                let lookahead = reopened.query_vector_lookahead(q, nprobe, 64).unwrap();
                assert_eq!(
                    baseline.ids, lookahead.ids,
                    "lookahead mismatch at nprobe={nprobe}"
                );
            }
        }

        // Non-empty delta must also match baseline via fallback.
        let extra = rand_emb(dims, 9999);
        reopened.insert_vector(&extra, 0, 0).unwrap();
        let baseline = reopened.query_vector(&extra, 8, 64).unwrap();
        let lookahead = reopened.query_vector_lookahead(&extra, 8, 64).unwrap();
        assert_eq!(baseline.ids, lookahead.ids);
    }

    #[test]
    fn sparse_delta_tombstones_preserve_stage2_alignment_and_meta() {
        let dir = tempdir().unwrap();
        let dims = 384;
        let eden = EdenFit::default_prefix(1);
        let mut cfg = unit_cfg(dims);
        cfg.ivf_nlist = Some(16);
        cfg.ivf_nprobe = Some(16);
        cfg.stage2_rerank = true;
        cfg.stage2_dims = Some(256);
        cfg.stage2_top_k = 16;

        let mut live =
            LiveIvfIndex::create_bootstrap(dir.path(), cfg, eden, test_orthogonal(dims)).unwrap();

        let mut embs = Vec::new();
        for i in 0..64u64 {
            let e = rand_emb(dims, 2000 + i);
            let ts = 10_000 + i as u32;
            let src_mask = 1u32 << (i % 3); // Text (1) | Image (2) | Audio (4)
            let id = live.insert_vector(&e, ts, src_mask).unwrap();
            assert_eq!(id, i);
            embs.push(e);
        }

        // Tombstone rows 5 and 17 BEFORE initial build_ivf promotion.
        assert!(live.tombstone(5).unwrap());
        assert!(live.tombstone(17).unwrap());
        live.build_ivf(16, 1).unwrap();

        // Stage-2 must be built and ordinal-aligned up to max_id + 1 (64).
        let s2 = live
            .stage2
            .as_ref()
            .expect("stage2 must exist after sparse build_ivf");
        assert_eq!(s2.meta().n, 64);

        // Verify live row 20 ranks #1, tombstones absent, and timestamp/source_mask preserved.
        let res = live.query_vector_scored(&embs[20], 16, 64, 10).unwrap();
        assert_eq!(res.hits[0].0, 20);
        assert!(res.hits.iter().all(|&(id, _)| id != 5 && id != 17));
        let packed_pos = live
            .ivf
            .row_perm
            .iter()
            .position(|&r| r == 20)
            .expect("row 20 must be in row_perm");
        let blk = &live.blocks[packed_pos / VECTORS_PER_BLOCK];
        assert!(
            blk.header.min_timestamp >= 10_000 && blk.header.min_timestamp <= 10_020,
            "min_timestamp={}",
            blk.header.min_timestamp
        );
        assert!(
            blk.header.max_timestamp >= 10_020 && blk.header.max_timestamp <= 10_063,
            "max_timestamp={}",
            blk.header.max_timestamp
        );
        assert_ne!(
            blk.header.source_mask & (1u32 << (20 % 3)),
            0,
            "source_mask={:#x}",
            blk.header.source_mask
        );

        // Now append 10 delta rows (64..73), tombstone row 66 BEFORE compact_delta, and compact.
        for i in 64..74u64 {
            let e = rand_emb(dims, 2000 + i);
            let id = live
                .insert_vector(&e, 10_000 + i as u32, 1u32 << (i % 3))
                .unwrap();
            assert_eq!(id, i);
            embs.push(e);
        }
        assert!(live.tombstone(66).unwrap());
        live.compact_delta().unwrap();

        let s2_after = live.stage2.as_ref().unwrap();
        assert_eq!(s2_after.meta().n, 74);
        let res2 = live.query_vector_scored(&embs[70], 16, 64, 10).unwrap();
        assert_eq!(res2.hits[0].0, 70);
        assert!(res2.hits.iter().all(|&(id, _)| id != 66));
    }

    #[test]
    fn uncentered_stage2_and_delta_scores_align() {
        let dir = tempdir().unwrap();
        let dims = 384;
        let eden = EdenFit::default_prefix(1);
        let mut cfg = unit_cfg(dims);
        cfg.ivf_nlist = Some(16);
        cfg.ivf_nprobe = Some(16);
        cfg.stage2_rerank = true;
        cfg.stage2_dims = Some(256);
        cfg.stage2_top_k = 10;

        // Low-rank corpus (256-d active subspace + zero tail, n > 256 so SVD spans all 256 dims)
        // where Stage-2 (256-d) and Delta (384-d) both score exact uncentered `⟨Q q, Q x⟩ == 1.0`.
        let n = 300usize;
        let mut raw_sample = Vec::with_capacity(n * dims);
        let mut corpus = Vec::with_capacity(n);
        for i in 0..n as u64 {
            let mut v = rand_emb(dims, 4000 + i);
            for slot in &mut v[256..dims] {
                *slot = 0.0;
            }
            let norm = v.iter().map(|&x| x * x).sum::<f32>().sqrt();
            for x in &mut v {
                *x /= norm;
            }
            raw_sample.extend_from_slice(&v);
            corpus.push(v);
        }
        let rot = OrthogonalRotation::fit_svd_from_sample(&raw_sample, n, dims).unwrap();

        let mut live = LiveIvfIndex::create_bootstrap(dir.path(), cfg, eden, rot).unwrap();
        for (i, e) in corpus.iter().enumerate() {
            live.insert_vector(e, i as u32, source::DOC).unwrap();
        }
        live.build_ivf(16, 1).unwrap();

        let delta_id = live
            .insert_vector(&corpus[0], n as u32, source::DOC)
            .unwrap();
        assert_eq!(delta_id, n as u64);

        let q = &corpus[0];
        let res = live.query_vector_scored(q, 16, 64, 10).unwrap();
        let s2_sc = res.hits.iter().find(|&&(id, _)| id == 0).unwrap().1;
        let delta_sc = res.hits.iter().find(|&&(id, _)| id == n).unwrap().1;
        assert!((delta_sc - 1.0).abs() < 1e-3, "delta_sc={delta_sc}");
        assert!(
            (s2_sc - delta_sc).abs() < 0.05,
            "Stage-2 ({s2_sc}) and Delta ({delta_sc}) must align on uncentered inner product"
        );
    }

    #[test]
    fn tombstone_max_id_reopen_never_reuses_id_or_corrupts_stage2() {
        let dir = tempdir().unwrap();
        let dims = 384;
        let eden = EdenFit::default_prefix(1);
        let mut cfg = unit_cfg(dims);
        cfg.ivf_nlist = Some(16);
        cfg.ivf_nprobe = Some(16);
        cfg.stage2_rerank = true;
        cfg.stage2_dims = Some(256);
        cfg.stage2_top_k = 16;

        let mut live = LiveIvfIndex::create_bootstrap(
            dir.path(),
            cfg.clone(),
            eden.clone(),
            test_orthogonal(dims),
        )
        .unwrap();

        let mut embs = Vec::new();
        for i in 0..64u64 {
            let e = rand_emb(dims, 5000 + i);
            assert_eq!(live.insert_vector(&e, i as u32, source::DOC).unwrap(), i);
            embs.push(e);
        }
        live.build_ivf(16, 1).unwrap();

        // Tombstone the current max ID (63), drop, reopen, and insert a brand new vector.
        assert!(live.tombstone(63).unwrap());
        drop(live);

        let mut reopened = LiveIvfIndex::open(dir.path(), cfg.clone(), eden.clone()).unwrap();
        let new_vec = rand_emb(dims, 99_999);
        let new_id = reopened.insert_vector(&new_vec, 100, source::DOC).unwrap();
        assert_eq!(
            new_id, 64,
            "must never reuse tombstoned max ID 63 after reopen"
        );

        let res = reopened.query_vector_scored(&new_vec, 16, 64, 10).unwrap();
        assert_eq!(res.hits[0].0, 64);
        assert!(res.hits.iter().all(|&(id, _)| id != 63));

        // Second and third reopens must retain ID 64 and keep ID 63 tombstoned.
        drop(reopened);
        let reopened2 = LiveIvfIndex::open(dir.path(), cfg.clone(), eden.clone()).unwrap();
        assert_eq!(reopened2.live_count(), 64);
        drop(reopened2);
        let reopened3 = LiveIvfIndex::open(dir.path(), cfg, eden).unwrap();
        assert_eq!(reopened3.live_count(), 64);
        let res3 = reopened3.query_vector_scored(&new_vec, 16, 64, 10).unwrap();
        assert_eq!(res3.hits[0].0, 64);
        assert!(res3.hits.iter().all(|&(id, _)| id != 63));
    }

    #[test]
    fn crash_between_save_main_and_wal_clear_recovers_without_duplicates() {
        let dir = tempdir().unwrap();
        let dims = 384;
        let eden = EdenFit::default_prefix(1);
        let mut cfg = unit_cfg(dims);
        cfg.ivf_nlist = Some(16);
        cfg.ivf_nprobe = Some(16);
        cfg.stage2_rerank = true;
        cfg.stage2_dims = Some(256);
        cfg.stage2_top_k = 16;

        let mut live = LiveIvfIndex::create_bootstrap(
            dir.path(),
            cfg.clone(),
            eden.clone(),
            test_orthogonal(dims),
        )
        .unwrap();

        let mut embs = Vec::new();
        for i in 0..64u64 {
            let e = rand_emb(dims, 6000 + i);
            live.insert_vector(&e, i as u32, source::DOC).unwrap();
            embs.push(e);
        }
        live.build_ivf(16, 1).unwrap();

        // Insert 8 delta rows and snapshot `delta.wal` BEFORE `compact_delta` clears it.
        for i in 64..72u64 {
            let e = rand_emb(dims, 6000 + i);
            live.insert_vector(&e, i as u32, source::DOC).unwrap();
            embs.push(e);
        }
        let wal_path = dir.path().join("delta").join("delta.wal");
        let pre_clear_wal = std::fs::read(&wal_path).unwrap();

        live.compact_delta().unwrap();
        drop(live);

        // Simulate a crash right after `save_main()` and before `delta.clear_atomic()`.
        std::fs::write(&wal_path, &pre_clear_wal).unwrap();

        let reopened = LiveIvfIndex::open(dir.path(), cfg, eden).unwrap();
        assert_eq!(reopened.live_count(), 72);
        assert_eq!(reopened.delta_len(), 0);
        let res = reopened.query_vector_scored(&embs[70], 16, 64, 16).unwrap();
        assert_eq!(res.hits[0].0, 70);
        let count_70 = res.hits.iter().filter(|&&(id, _)| id == 70).count();
        assert_eq!(count_70, 1, "reopened index must not emit duplicate hits");
    }

    #[test]
    fn truncated_stage2_and_delta_scores_do_not_invert() {
        let dir = tempdir().unwrap();
        let dims = 384;
        let eden = EdenFit::default_prefix(1);
        let mut cfg = unit_cfg(dims);
        cfg.ivf_nlist = Some(16);
        cfg.ivf_nprobe = Some(16);
        cfg.stage2_rerank = true;
        cfg.stage2_dims = Some(256); // Truncates 384-d -> 256-d in Stage-2
        cfg.stage2_top_k = 10;

        let mut live =
            LiveIvfIndex::create_bootstrap(dir.path(), cfg, eden, test_orthogonal(dims)).unwrap();

        // Full-rank 384-d unit vectors where dims 256..384 carry ~1/3 of the L2 norm.
        let mut corpus = Vec::new();
        for i in 0..80u64 {
            let e = rand_emb(dims, 7000 + i);
            live.insert_vector(&e, i as u32, source::DOC).unwrap();
            corpus.push(e);
        }
        live.build_ivf(16, 1).unwrap();

        // Construct a delta vector with true inner product ~0.95 with corpus[3] (< 1.0 self-hit).
        let target = &corpus[3];
        let noise = rand_emb(dims, 7999);
        let mut near: Vec<f32> = target
            .iter()
            .zip(noise.iter())
            .map(|(&a, &b)| 0.95 * a + 0.312 * b)
            .collect();
        let norm = near.iter().map(|&x| x * x).sum::<f32>().sqrt();
        for x in &mut near {
            *x /= norm;
        }
        let delta_id = live.insert_vector(&near, 80, source::DOC).unwrap();
        assert_eq!(delta_id, 80);

        let res = live.query_vector_scored(target, 16, 64, 10).unwrap();
        assert_eq!(
            res.hits[0].0, 3,
            "exact self-match in Stage-2 (row 3) must beat lower-similarity delta row 80; hits={:?}",
            &res.hits[..3]
        );
    }

    #[test]
    fn compact_delta_uses_existing_stage2_bits_not_config() {
        let dir = tempdir().unwrap();
        let dims = 384;
        let eden = EdenFit::default_prefix(1);
        let mut cfg = unit_cfg(dims);
        cfg.ivf_nlist = Some(16);
        cfg.ivf_nprobe = Some(16);
        cfg.stage2_rerank = true;
        cfg.stage2_bits = 8;
        cfg.stage2_dims = Some(256);

        let mut live = LiveIvfIndex::create_bootstrap(
            dir.path(),
            cfg.clone(),
            eden.clone(),
            test_orthogonal(dims),
        )
        .unwrap();
        for i in 0..64u64 {
            let e = rand_emb(dims, 8000 + i);
            live.insert_vector(&e, i as u32, source::DOC).unwrap();
        }
        live.build_ivf(16, 1).unwrap();
        drop(live);

        // Reopen with a mismatched config.stage2_bits (4 vs on-disk 8); compact_delta must
        // use the on-disk Stage2Store's bits rather than failing.
        cfg.stage2_bits = 4;
        let mut reopened = LiveIvfIndex::open(dir.path(), cfg, eden).unwrap();
        let extra = rand_emb(dims, 8999);
        let id = reopened.insert_vector(&extra, 64, source::DOC).unwrap();
        assert_eq!(id, 64);
        reopened.compact_delta().unwrap();
        assert_eq!(reopened.stage2.as_ref().unwrap().meta().n, 65);
        let res = reopened.query_vector_scored(&extra, 16, 64, 5).unwrap();
        assert_eq!(res.hits[0].0, 64);
    }

    #[test]
    fn filtered_query_enforces_source_mask_temporal_and_wal_sync_all() {
        let dir = tempdir().unwrap();
        let dims = 384;
        let eden = EdenFit::default_prefix(1);
        let mut cfg = unit_cfg(dims);
        cfg.ivf_nlist = Some(16);
        cfg.ivf_nprobe = Some(16);
        cfg.stage2_rerank = true;
        cfg.stage2_dims = Some(256);
        cfg.wal_sync_all = true;

        let mut live = LiveIvfIndex::create_bootstrap(
            dir.path(),
            cfg.clone(),
            eden.clone(),
            test_orthogonal(dims),
        )
        .unwrap();
        assert!(live.delta.wal_sync_all());

        // 64 compacted CODE rows with timestamps 1000..1063
        let mut code_embs = Vec::new();
        for i in 0..64u64 {
            let e = rand_emb(dims, 9000 + i);
            live.insert_vector(&e, 1000 + i as u32, source::CODE)
                .unwrap();
            code_embs.push(e);
        }
        live.build_ivf(16, 1).unwrap();

        // 8 delta DOC rows with timestamps 2000..2007
        let mut doc_embs = Vec::new();
        for i in 0..8u64 {
            let e = rand_emb(dims, 9500 + i);
            live.insert_vector(&e, 2000 + i as u32, source::DOC)
                .unwrap();
            doc_embs.push(e);
        }

        // Filter to DOC only: must exclude all compacted CODE blocks (0..64).
        let doc_res = live
            .query_vector_scored_filtered(
                &doc_embs[3],
                16,
                64,
                10,
                BlockFilter {
                    time_lo: None,
                    time_hi: None,
                    source_mask: Some(source::DOC),
                },
            )
            .unwrap();
        assert!(!doc_res.hits.is_empty());
        assert_eq!(doc_res.hits[0].0, 67);
        assert!(doc_res.hits.iter().all(|&(id, _)| id >= 64));

        // Filter to temporal window [1000, 1063] + CODE: must exclude all delta CHAT rows (64..72).
        let code_res = live
            .query_vector_scored_filtered(
                &code_embs[10],
                16,
                64,
                10,
                BlockFilter {
                    time_lo: Some(1000),
                    time_hi: Some(1063),
                    source_mask: Some(source::CODE),
                },
            )
            .unwrap();
        assert!(!code_res.hits.is_empty());
        assert_eq!(code_res.hits[0].0, 10);
        assert!(code_res.hits.iter().all(|&(id, _)| id < 64));

        // Reopen with wal_sync_all=true and verify delta rows survived.
        drop(live);
        let reopened = LiveIvfIndex::open(dir.path(), cfg, eden).unwrap();
        assert!(reopened.delta.wal_sync_all());
        assert_eq!(reopened.live_count(), 72);
    }

    #[test]
    fn generation_isolated_compaction_persists_and_reopens_with_gc() {
        let dir = tempdir().unwrap();
        let d = 384;
        let eden = EdenFit::default_prefix(1);
        let mut cfg = unit_cfg(d);
        cfg.stage2_rerank = true;
        cfg.stage2_bits = 8;
        cfg.ivf_nlist = Some(16);

        let mut live = LiveIvfIndex::create_bootstrap(
            dir.path(),
            cfg.clone(),
            eden.clone(),
            test_orthogonal(d),
        )
        .unwrap();
        assert_eq!(live.active_generation, 0);

        let mut vecs = Vec::new();
        for i in 0..80 {
            let v = rand_emb(d, 700 + i as u64);
            live.insert_vector(&v, 100 + i as u32, source::DOC).unwrap();
            vecs.push(v);
        }

        // First generational compaction: bootstrap -> gen_000001.
        let s1 = live.compact_delta_generational().unwrap();
        assert_eq!(s1.n_compacted, 80);
        assert_eq!(live.active_generation, 1);
        assert!(dir.path().join(GENERATION_MANIFEST_FILE).exists());
        assert!(dir.path().join(generation_dir_name(1)).exists());

        // Second generational compaction: incremental -> gen_000002 (gen_000001 GC'd).
        for i in 80..96 {
            let v = rand_emb(d, 700 + i as u64);
            live.insert_vector(&v, 100 + i as u32, source::DOC).unwrap();
            vecs.push(v);
        }
        let s2 = live.compact_delta_generational().unwrap();
        assert_eq!(s2.n_compacted, 16);
        assert_eq!(live.active_generation, 2);
        assert!(dir.path().join(generation_dir_name(2)).exists());
        assert!(!dir.path().join(generation_dir_name(1)).exists());

        // Reopen from disk and verify gen_000002 loads with 100% self-match.
        drop(live);
        let reopened = LiveIvfIndex::open(dir.path(), cfg, eden).unwrap();
        assert_eq!(reopened.active_generation, 2);
        assert_eq!(reopened.live_count(), 96);
        for &probe in &[0usize, 42, 85, 95] {
            let res = reopened.query_vector(&vecs[probe], 16, 64).unwrap();
            assert_eq!(res.ids[0], probe, "self-match failed for row {probe}");
        }
    }

    #[test]
    fn generation_compaction_preserves_concurrent_inserts_and_reconciles_deletes() {
        let dir = tempdir().unwrap();
        let d = 384;
        let eden = EdenFit::default_prefix(1);
        let mut cfg = unit_cfg(d);
        cfg.stage2_rerank = true;
        cfg.stage2_bits = 8;
        cfg.ivf_nlist = Some(16);

        let mut live = LiveIvfIndex::create_bootstrap(
            dir.path(),
            cfg.clone(),
            eden.clone(),
            test_orthogonal(d),
        )
        .unwrap();

        let mut vecs = Vec::new();
        for i in 0..64 {
            let v = rand_emb(d, 900 + i as u64);
            live.insert_vector(&v, i as u32, source::DOC).unwrap();
            vecs.push(v);
        }
        live.compact_delta_generational().unwrap();
        assert_eq!(live.active_generation, 1);

        // Append delta rows 64..72 and take Phase 1 snapshot.
        for i in 64..72 {
            let v = rand_emb(d, 900 + i as u64);
            live.insert_vector(&v, i as u32, source::DOC).unwrap();
            vecs.push(v);
        }
        let snapshot = live.prepare_compaction_snapshot().unwrap();

        // Phase 2 runs lock-free while concurrent writes and deletes land on `live`:
        let prepared = LiveIvfIndex::build_compacted_generation(snapshot).unwrap();

        // Concurrent inserts 72..76 arriving during Phase 2:
        for i in 72..76 {
            let v = rand_emb(d, 900 + i as u64);
            live.insert_vector(&v, i as u32, source::DOC).unwrap();
            vecs.push(v);
        }
        // Concurrent delete of a delta row inside the snapshot (66) AND a main-slab row (5):
        assert!(live.tombstone(66).unwrap());
        assert!(live.tombstone(5).unwrap());

        // Phase 3 commits generation 2 while preserving 72..76 and NOT resurrecting 5 or 66.
        let stats = live.commit_prepared_generation(prepared).unwrap();
        assert_eq!(stats.n_compacted, 8);
        assert_eq!(live.active_generation, 2);
        assert_eq!(
            live.delta.len(),
            4,
            "concurrent inserts 72..76 must stay in delta"
        );
        assert_eq!(live.live_count(), 74);

        // Deleted rows 5 and 66 must NOT appear in queries; concurrent insert 75 MUST appear.
        let r5 = live.query_vector(&vecs[5], 16, 64).unwrap();
        assert!(!r5.ids.contains(&5), "main-slab delete 5 resurrected!");
        let r66 = live.query_vector(&vecs[66], 16, 64).unwrap();
        assert!(!r66.ids.contains(&66), "delta delete 66 resurrected!");
        let r75 = live.query_vector(&vecs[75], 16, 64).unwrap();
        assert_eq!(r75.ids[0], 75, "concurrent insert 75 lost!");

        // Reopen from disk and verify exact durability of concurrent inserts + deletes.
        drop(live);
        let reopened = LiveIvfIndex::open(dir.path(), cfg, eden).unwrap();
        assert_eq!(reopened.active_generation, 2);
        assert_eq!(reopened.delta.len(), 4);
        assert_eq!(reopened.live_count(), 74);
        assert!(!reopened
            .query_vector(&vecs[5], 16, 64)
            .unwrap()
            .ids
            .contains(&5));
        assert!(!reopened
            .query_vector(&vecs[66], 16, 64)
            .unwrap()
            .ids
            .contains(&66));
        assert_eq!(reopened.query_vector(&vecs[75], 16, 64).unwrap().ids[0], 75);
    }

    #[test]
    fn stale_generation_directory_cleaned_on_open() {
        let dir = tempdir().unwrap();
        let d = 384;
        let eden = EdenFit::default_prefix(1);
        let mut cfg = unit_cfg(d);
        cfg.stage2_rerank = false;
        cfg.ivf_nlist = Some(16);

        let mut live = LiveIvfIndex::create_bootstrap(
            dir.path(),
            cfg.clone(),
            eden.clone(),
            test_orthogonal(d),
        )
        .unwrap();
        for i in 0..64 {
            let v = rand_emb(d, 1100 + i as u64);
            live.insert_vector(&v, i as u32, source::DOC).unwrap();
        }
        live.compact_delta_generational().unwrap();
        drop(live);

        // Simulate an orphaned generation directory left by a crash before manifest flip.
        let orphan = dir.path().join("gen_000099");
        std::fs::create_dir_all(&orphan).unwrap();
        std::fs::write(orphan.join("partial.bin"), b"incomplete").unwrap();
        assert!(orphan.exists());

        let reopened = LiveIvfIndex::open(dir.path(), cfg, eden).unwrap();
        assert_eq!(reopened.active_generation, 1);
        assert!(!orphan.exists(), "orphan gen_000099 should be GC'd on open");
        assert!(dir.path().join(generation_dir_name(1)).exists());
    }
}
