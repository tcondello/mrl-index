//! IVF coarse centroid routing over [`crate::block::BlockHeader::coarse_cluster_id`].
//!
//! **Mandatory MRL layout:** every IVF build requires `cluster_dims >= 64` and
//! maintains a contiguous `nlist × 64` centroid-prefix table beside the full
//! `nlist × D` matrix. Assignment and (when `nlist > 256`) query routing use a
//! two-stage MRL cascade:
//!
//! 1. **Stage A (64-d):** score against all prefixes via `matrixmultiply::sgemm`
//! 2. **Stage B (full D):** refine only the top-`M` candidates at full width
//!
//! When `nlist > `[`OMEANS_NLIST_THRESHOLD`], assignment and query routing
//! upgrade to **o-means** three-stage filtering:
//!
//! 1. **Stage A (coarse cells, 64-d):** score `n_coarse` cells, keep top
//!    `probe_cells` (default 16)
//! 2. **Stage B (fine centroids, 64-d):** score only member centroids inside
//!    those cells, keep top `M = 64`
//! 3. **Stage C (exact refine, full D):** identical to the flat MRL Stage B
//!
//! Pass-1 training is pure-Rust **e-means** (arXiv:2611.09501): mini-batch EMA
//! updates with cosine-annealed step, dead-cluster revival, and last-epoch-mean
//! finalization. Peak build RSS stays under 4 GiB by streaming batches (no full
//! distance matrix).

use rand::seq::SliceRandom;
use rand::Rng;
use rand_chacha::rand_core::SeedableRng;
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use std::fs::{self, File};
use std::io::Read;
use std::ops::{Deref, DerefMut};
use std::path::Path;
use std::time::Instant;

use crate::block::{PaxBlock64, BLOCK_BYTES, VECTORS_PER_BLOCK};
use crate::config::{EngineConfig, SlabResidency};
use crate::encoder::Encoder;
use crate::scan::{QueryPlan, ScoredHit, Shortlist};

mod search;
pub use search::scan_ivf_blocks;
pub use search::scan_ivf_blocks_with_clusters;
pub use search::scan_ivf_blocks_with_clusters_filtered;
#[allow(unused_imports)]
pub(crate) use search::scan_ivf_blocks_with_clusters_filtered_with_scan_cfg;
mod training;
#[allow(unused_imports)]
use training::assign_all_auto;
pub use training::assign_centroids_auto_batch;
pub use training::assign_centroids_mrl_batch;
pub use training::assign_centroids_omeans_batch;
pub use training::encode_ivf_packed;
pub use training::encode_ivf_packed_with_meta_and_opts;
pub use training::encode_ivf_packed_with_opts;
pub use training::fit_assign_prefix;
pub use training::fit_emeans_assign;
pub use training::fit_emeans_assign_opts;
pub use training::FitAssignResult;
pub use training::FitEmeansOpts;
mod persistence;
#[allow(unused_imports)]
use persistence::decode_ivf_bin;
#[allow(unused_imports)]
use persistence::decode_ivf_meta_raw;
#[allow(unused_imports)]
use persistence::encode_ivf_bin;
#[allow(unused_imports)]
pub(crate) use persistence::encoded_ivf;
#[allow(unused_imports)]
use persistence::finish_loaded_ivf;
pub use persistence::load_ivf_index;
pub use persistence::load_ivf_index_mmap;
pub use persistence::load_ivf_index_mmap_verified;
pub use persistence::load_ivf_index_verified;
pub use persistence::load_ivf_meta;
#[allow(unused_imports)]
pub(crate) use persistence::prepare_ivf_with_metadata;
pub use persistence::save_ivf_index;
#[allow(unused_imports)]
pub(crate) use persistence::save_ivf_with_metadata;
#[allow(unused_imports)]
use persistence::verify_block_crcs;
pub use persistence::BlockSlab;
#[allow(unused_imports)]
use persistence::IVF_BIN_HEADER_BYTES;
#[allow(unused_imports)]
use persistence::IVF_BIN_MAGIC;
#[allow(unused_imports)]
use persistence::IVF_BIN_VERSION;
#[allow(unused_imports)]
use persistence::IVF_FLAG_HAS_MRL;
#[allow(unused_imports)]
use persistence::IVF_FLAG_HAS_OMEANS;
#[allow(unused_imports)]
use persistence::IVF_FLAG_OMEANS_HAS_MEMBERS_MRL;
#[allow(unused_imports)]
use persistence::IVF_MAX_DIMS;
#[allow(unused_imports)]
use persistence::IVF_MAX_NLIST;
mod kernels;
pub use kernels::build_omeans_coarse;
#[allow(unused_imports)]
use kernels::cosine_alpha;
#[allow(unused_imports)]
use kernels::dot_full;
#[cfg(target_arch = "x86_64")]
#[allow(unused_imports)]
use kernels::dot_full_avx2;
#[cfg(target_arch = "x86_64")]
#[allow(unused_imports)]
use kernels::dot_full_avx512;
#[cfg(target_arch = "aarch64")]
#[allow(unused_imports)]
use kernels::dot_full_neon;
#[cfg(not(target_arch = "aarch64"))]
#[allow(unused_imports)]
use kernels::dot_full_scalar;
#[allow(unused_imports)]
use kernels::emeans_hyperparams;
#[allow(unused_imports)]
use kernels::extract_mrl_prefixes;
#[allow(unused_imports)]
use kernels::l2_normalize_inplace;
#[allow(unused_imports)]
use kernels::nearest_pow2;
pub use kernels::omeans_n_coarse;
#[allow(unused_imports)]
use kernels::refresh_mrl_prefixes;
#[allow(unused_imports)]
use kernels::resolve_dot_full;
#[allow(unused_imports)]
use kernels::revive_dead_clusters;
#[allow(unused_imports)]
use kernels::score_mrl_prefix_all;
#[allow(unused_imports)]
use kernels::select_clusters_omeans;
#[allow(unused_imports)]
use kernels::sgemm_mrl_scores;

/// Mandatory MRL centroid-prefix width (always scored in Stage A).
pub const MRL_CENTROID_DIMS: usize = 64;
/// Default Stage-A/B assign batch size (SGEMM left dimension).
pub const ASSIGN_BATCH: usize = 256;
/// Full-dim refine shortlist size during assignment.
pub const ASSIGN_REFINE_M: usize = 64;
/// Default e-means epochs.
pub const EMEANS_EPOCHS: usize = 3;
/// Query-time two-stage gate: below this, score full-dim against all centroids.
pub const QUERY_TWOSTAGE_NLIST: usize = 256;
/// Enable o-means two-level assignment when `nlist` exceeds this.
pub const OMEANS_NLIST_THRESHOLD: usize = 2048;
/// Default coarse cells probed in o-means Stage A (~128 centroids/cell × 16).
pub const OMEANS_PROBE_CELLS: usize = 16;
/// Target fine centroids per coarse cell (`n_coarse = nlist / this`).
pub const OMEANS_CENTROIDS_PER_CELL: usize = 128;
/// Refresh coarse-cell grouping every N mini-batches during e-means.
pub const OMEANS_REFRESH_EVERY: usize = 10;
/// Few-iteration 64-d k-means for coarse cell centroids.
const OMEANS_COARSE_ITERS: usize = 5;

/// Coarse-cell grouping over 64-d MRL centroid prefixes for o-means routing.
///
/// Layout: contiguous `n_coarse × 64` cell centroids + CSR member centroid ids,
/// plus a CSR-ordered packed copy of fine MRL prefixes for gather-free Stage B.
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct OMeansCoarse {
    pub n_coarse: usize,
    /// Row-major `n_coarse × 64` L2-normalized coarse-cell centroids.
    pub coarse_centroids: Vec<f32>,
    /// CSR offsets into [`Self::cell_members`] (`len = n_coarse + 1`).
    pub cell_offsets: Vec<u32>,
    /// Packed fine-centroid ids per coarse cell.
    pub cell_members: Vec<u16>,
    /// Fine MRL prefixes in CSR member order (`nlist × 64`) for Stage B SGEMM.
    #[serde(default)]
    pub members_mrl: Vec<f32>,
}

impl OMeansCoarse {
    pub fn is_valid(&self, nlist: usize) -> bool {
        self.n_coarse > 0
            && self.coarse_centroids.len() == self.n_coarse * MRL_CENTROID_DIMS
            && self.cell_offsets.len() == self.n_coarse + 1
            && self.cell_members.len() == nlist
            && self.cell_offsets.last().copied().unwrap_or(0) as usize == nlist
            && (self.members_mrl.is_empty() || self.members_mrl.len() == nlist * MRL_CENTROID_DIMS)
    }

    #[inline]
    pub fn cell_members(&self, cell: usize) -> &[u16] {
        let lo = self.cell_offsets[cell] as usize;
        let hi = self.cell_offsets[cell + 1] as usize;
        &self.cell_members[lo..hi]
    }

    #[inline]
    pub fn cell_members_mrl(&self, cell: usize) -> &[f32] {
        let lo = self.cell_offsets[cell] as usize;
        let hi = self.cell_offsets[cell + 1] as usize;
        &self.members_mrl[lo * MRL_CENTROID_DIMS..hi * MRL_CENTROID_DIMS]
    }
}

/// Persisted / in-memory IVF routing table for a packed PaxBlock slab.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IvfIndex {
    pub nlist: usize,
    pub cluster_dims: usize,
    /// Row-major `nlist × cluster_dims` L2-normalized centroids (full width).
    pub centroids: Vec<f32>,
    /// Contiguous cache-hot `nlist × 64` MRL prefixes (L2-normalized on 64-d).
    #[serde(default)]
    pub centroids_mrl: Vec<f32>,
    /// Per-cluster `[start_block, end_block)` ranges into the packed slab.
    pub cluster_ranges: Vec<(u32, u32)>,
    /// `packed_row → original corpus row` (length = n_vectors).
    pub row_perm: Vec<u32>,
    /// Per-cluster max ‖x − c‖ on the clustering subspace.
    pub cluster_radius: Vec<f32>,
    /// Pass-1 (e-means) wall time in seconds (0 when loaded from cache).
    #[serde(default)]
    pub pass1_secs: f64,
    /// Mean active vectors per packed PaxBlock64 after encode.
    #[serde(default)]
    pub active_per_block: f64,
    /// o-means coarse cells (present when `nlist > `[`OMEANS_NLIST_THRESHOLD`]).
    #[serde(default)]
    pub omeans: Option<OMeansCoarse>,
    /// High-water mark for monotonically allocated corpus IDs (including tombstoned IDs).
    #[serde(default)]
    pub next_id: u64,
}

/// Maximum supported embedding dimensionality for untrusted index loading (`16,384`).
pub const MAX_EMBED_DIMS: usize = 16_384;
/// Maximum supported IVF `nlist` for untrusted index loading (`1,048,576`).
pub const MAX_IVF_NLIST: usize = 1_048_576;

impl IvfIndex {
    /// Empty (0-centroid) routing table for flat delta-only bootstrap indexes.
    pub fn empty(cluster_dims: usize) -> Self {
        Self {
            nlist: 0,
            cluster_dims,
            centroids: Vec::new(),
            centroids_mrl: Vec::new(),
            cluster_ranges: Vec::new(),
            row_perm: Vec::new(),
            cluster_radius: Vec::new(),
            pass1_secs: 0.0,
            active_per_block: 0.0,
            omeans: None,
            next_id: 0,
        }
    }

    /// Validate internal invariants of `ivf.json` against `n_blocks` from `blocks.bin`
    /// before allocating `centroids_mrl` or indexing into `blocks` / `row_perm`.
    pub fn validate_against_blocks(&self, n_blocks: usize) -> std::io::Result<()> {
        let bad = |msg: String| std::io::Error::new(std::io::ErrorKind::InvalidData, msg);
        if self.nlist > MAX_IVF_NLIST {
            return Err(bad(format!(
                "ivf nlist {} exceeds maximum allowed {}",
                self.nlist, MAX_IVF_NLIST
            )));
        }
        if self.nlist > 0 {
            if self.cluster_dims < MRL_CENTROID_DIMS || self.cluster_dims > MAX_EMBED_DIMS {
                return Err(bad(format!(
                    "ivf cluster_dims {} out of allowed bounds [{}, {}]",
                    self.cluster_dims, MRL_CENTROID_DIMS, MAX_EMBED_DIMS
                )));
            }
            let expected_centroids = self
                .nlist
                .checked_mul(self.cluster_dims)
                .ok_or_else(|| bad("ivf nlist * cluster_dims overflow".into()))?;
            if self.centroids.len() != expected_centroids {
                return Err(bad(format!(
                    "ivf centroids len {} != nlist ({}) * cluster_dims ({}) = {}",
                    self.centroids.len(),
                    self.nlist,
                    self.cluster_dims,
                    expected_centroids
                )));
            }
            if !self.centroids_mrl.is_empty() {
                let expected_mrl = self
                    .nlist
                    .checked_mul(MRL_CENTROID_DIMS)
                    .ok_or_else(|| bad("ivf centroids_mrl size overflow".into()))?;
                if self.centroids_mrl.len() != expected_mrl {
                    return Err(bad(format!(
                        "ivf centroids_mrl len {} != expected {}",
                        self.centroids_mrl.len(),
                        expected_mrl
                    )));
                }
            }
            if self.cluster_ranges.len() != self.nlist {
                return Err(bad(format!(
                    "ivf cluster_ranges len {} != nlist {}",
                    self.cluster_ranges.len(),
                    self.nlist
                )));
            }
            for (c, &(lo, hi)) in self.cluster_ranges.iter().enumerate() {
                if lo > hi || (hi as usize) > n_blocks {
                    return Err(bad(format!(
                        "ivf cluster_ranges[{c}] = ({lo}, {hi}) out of bounds for n_blocks={n_blocks}"
                    )));
                }
            }
        } else if self.cluster_dims > MAX_EMBED_DIMS {
            return Err(bad(format!(
                "ivf cluster_dims {} exceeds maximum allowed {}",
                self.cluster_dims, MAX_EMBED_DIMS
            )));
        }
        let expected_perm = n_blocks
            .checked_mul(VECTORS_PER_BLOCK)
            .ok_or_else(|| bad("ivf row_perm size overflow".into()))?;
        if n_blocks > 0 && self.row_perm.len() != expected_perm {
            return Err(bad(format!(
                "ivf row_perm len {} != n_blocks ({n_blocks}) * {VECTORS_PER_BLOCK} ({expected_perm})",
                self.row_perm.len()
            )));
        }
        Ok(())
    }

    /// Fallible version of [`Self::ensure_mrl_prefix`] for untrusted index loading.
    pub fn try_ensure_mrl_prefix(&mut self) -> std::io::Result<()> {
        if self.nlist == 0 {
            self.centroids_mrl.clear();
            return Ok(());
        }
        if self.cluster_dims < MRL_CENTROID_DIMS || self.cluster_dims > MAX_EMBED_DIMS {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!(
                    "IVF cluster_dims {} out of allowed bounds [{}, {}]",
                    self.cluster_dims, MRL_CENTROID_DIMS, MAX_EMBED_DIMS
                ),
            ));
        }
        let expected_centroids = self.nlist.checked_mul(self.cluster_dims).ok_or_else(|| {
            std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "IVF nlist * cluster_dims overflow",
            )
        })?;
        if self.centroids.len() != expected_centroids {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!(
                    "IVF centroids len {} != expected {}",
                    self.centroids.len(),
                    expected_centroids
                ),
            ));
        }
        if self.centroids_mrl.len() == self.nlist * MRL_CENTROID_DIMS {
            return Ok(());
        }
        self.centroids_mrl = extract_mrl_prefixes(&self.centroids, self.nlist, self.cluster_dims);
        Ok(())
    }

    /// Rebuild `centroids_mrl` from the leading 64 dims of `centroids` if missing.
    pub fn ensure_mrl_prefix(&mut self) {
        self.try_ensure_mrl_prefix()
            .expect("invalid IvfIndex dimensions in ensure_mrl_prefix");
    }

    /// Build / refresh o-means coarse cells when `nlist` exceeds `OMEANS_NLIST_THRESHOLD`.
    pub fn ensure_omeans(&mut self, seed: u64) {
        self.ensure_omeans_with_threshold(seed, OMEANS_NLIST_THRESHOLD);
    }

    /// Build / refresh o-means coarse cells when `nlist` exceeds `threshold`.
    pub fn ensure_omeans_with_threshold(&mut self, seed: u64, threshold: usize) {
        if self.nlist <= threshold {
            self.omeans = None;
            return;
        }
        self.ensure_mrl_prefix();
        if self.omeans.as_ref().is_some_and(|c| c.is_valid(self.nlist)) {
            return;
        }
        self.omeans = Some(build_omeans_coarse(&self.centroids_mrl, self.nlist, seed));
    }

    /// Whether query/assign should use the o-means coarse-cell filter.
    pub fn uses_omeans(&self) -> bool {
        self.omeans.as_ref().is_some_and(|c| c.is_valid(self.nlist))
    }

    pub fn nprobe_clamped(&self, nprobe: usize) -> usize {
        if self.nlist == 0 {
            return 0;
        }
        nprobe.clamp(1, self.nlist)
    }

    /// Rank centroids by inner product with the query; return top-`nprobe` ids.
    pub fn select_clusters(&self, query: &[f32], nprobe: usize) -> Vec<usize> {
        self.select_clusters_timed(query, nprobe).0
    }

    /// Like [`Self::select_clusters`], also returning wall time in milliseconds.
    ///
    /// When `nlist > `[`OMEANS_NLIST_THRESHOLD`] and coarse cells are present,
    /// uses the three-stage o-means cascade. Otherwise when `nlist > 256`,
    /// scores all centroids on the 64-d MRL prefix first, then refines the top
    /// `M = (nprobe * 4).clamp(256, nlist)` at full width.
    pub fn select_clusters_timed(&self, query: &[f32], nprobe: usize) -> (Vec<usize>, f64) {
        self.select_clusters_timed_with_probe(query, nprobe, OMEANS_PROBE_CELLS)
    }

    /// Like [`Self::select_clusters_timed`], honoring a caller-specified `omeans_probe_cells`.
    pub fn select_clusters_timed_with_probe(
        &self,
        query: &[f32],
        nprobe: usize,
        omeans_probe_cells: usize,
    ) -> (Vec<usize>, f64) {
        let t0 = Instant::now();
        if self.nlist == 0 {
            return (Vec::new(), t0.elapsed().as_secs_f64() * 1000.0);
        }
        let nprobe = self.nprobe_clamped(nprobe);
        let d = self.cluster_dims.min(query.len());
        assert!(
            d >= MRL_CENTROID_DIMS,
            "query/cluster dims {d} < mandatory MRL {MRL_CENTROID_DIMS}"
        );
        let mrl = if self.centroids_mrl.len() == self.nlist * MRL_CENTROID_DIMS {
            &self.centroids_mrl
        } else {
            // Fallback for legacy ivf.json without prefixes.
            return self.select_clusters_full_only(query, nprobe, t0);
        };

        let m_lo = 256usize.min(self.nlist);
        let m_refine = (nprobe.saturating_mul(4)).clamp(m_lo, self.nlist);
        let ids = if self.uses_omeans() {
            let coarse = self.omeans.as_ref().unwrap();
            select_clusters_omeans(
                query,
                self.cluster_dims,
                d,
                &self.centroids,
                mrl,
                coarse,
                nprobe,
                m_refine,
                omeans_probe_cells.max(1),
            )
        } else if self.nlist > QUERY_TWOSTAGE_NLIST && m_refine * 2 < self.nlist {
            // Flat two-stage when the refine shortlist is a proper subset of nlist.
            let mut coarse = score_mrl_prefix_all(query, mrl, self.nlist);
            let k = m_refine.min(coarse.len());
            if k < coarse.len() {
                coarse.select_nth_unstable_by(k, |a, b| b.0.total_cmp(&a.0));
                coarse.truncate(k);
            }
            let stride = self.cluster_dims;
            let mut refined: Vec<(f32, usize)> = coarse
                .into_iter()
                .map(|(_, c)| {
                    let ip = dot_full(query, &self.centroids[c * stride..c * stride + d], d);
                    (ip, c)
                })
                .collect();
            let k2 = nprobe.min(refined.len());
            if k2 < refined.len() {
                refined.select_nth_unstable_by(k2, |a, b| b.0.total_cmp(&a.0));
                refined.truncate(k2);
            }
            refined.sort_by(|a, b| b.0.total_cmp(&a.0));
            refined.into_iter().map(|(_, c)| c).collect()
        } else {
            self.select_top_full(query, nprobe, d)
        };
        (ids, t0.elapsed().as_secs_f64() * 1000.0)
    }

    fn select_clusters_full_only(
        &self,
        query: &[f32],
        nprobe: usize,
        t0: Instant,
    ) -> (Vec<usize>, f64) {
        let d = self.cluster_dims.min(query.len());
        let ids = self.select_top_full(query, nprobe, d);
        (ids, t0.elapsed().as_secs_f64() * 1000.0)
    }

    fn select_top_full(&self, query: &[f32], nprobe: usize, d: usize) -> Vec<usize> {
        let stride = self.cluster_dims;
        let mut scores: Vec<(f32, usize)> = (0..self.nlist)
            .into_par_iter()
            .map(|c| {
                let ip = dot_full(query, &self.centroids[c * stride..c * stride + d], d);
                (ip, c)
            })
            .collect();
        let k = nprobe.min(scores.len());
        if k < scores.len() {
            scores.select_nth_unstable_by(k, |a, b| b.0.total_cmp(&a.0));
            scores.truncate(k);
        }
        scores.sort_by(|a, b| b.0.total_cmp(&a.0));
        scores.into_iter().map(|(_, c)| c).collect()
    }

    /// Map packed scan hits back to original corpus row ids.
    pub fn remap_hits(&self, hits: &[ScoredHit]) -> Vec<usize> {
        hits.iter()
            .filter(|h| h.id.block != u32::MAX)
            .filter_map(|h| {
                let packed = h.id.block as usize * VECTORS_PER_BLOCK + h.id.slot as usize;
                self.row_perm
                    .get(packed)
                    .copied()
                    .filter(|&r| r != u32::MAX)
                    .map(|r| r as usize)
            })
            .collect()
    }

    /// Like [`Self::remap_hits`], preserving Stage-1 `prefix_ip` for residual Stage-2.
    pub fn remap_hits_with_prefix(&self, hits: &[ScoredHit]) -> Vec<(usize, f32)> {
        hits.iter()
            .filter(|h| h.id.block != u32::MAX)
            .filter_map(|h| {
                let packed = h.id.block as usize * VECTORS_PER_BLOCK + h.id.slot as usize;
                self.row_perm
                    .get(packed)
                    .copied()
                    .filter(|&r| r != u32::MAX)
                    .map(|r| (r as usize, h.prefix_ip))
            })
            .collect()
    }

    /// Per-cluster live vector counts (non-tombstone slots).
    pub fn cluster_vec_counts(&self) -> Vec<u32> {
        let mut counts = vec![0u32; self.nlist];
        for (c, &(lo, hi)) in self.cluster_ranges.iter().enumerate() {
            let mut n = 0u32;
            for bi in lo..hi {
                let base = bi as usize * VECTORS_PER_BLOCK;
                for s in 0..VECTORS_PER_BLOCK {
                    if self.row_perm.get(base + s).copied().unwrap_or(u32::MAX) != u32::MAX {
                        n += 1;
                    }
                }
            }
            counts[c] = n;
        }
        counts
    }
}

#[cfg(test)]
mod tests;
