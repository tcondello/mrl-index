//! Vertical bitplane scan (v1) and branchless full-block SIMD FastScan (v2).
//!
//! Scoring reconstructs an approximate inner product from the **full** 4-bit
//! MRL prefix (strata 0/2/3/5) plus a scaled RaBitQ mid-band (stratum 1) and
//! folded tail (stratum 4).
//!
//! - **v2 `PaxBlock64` (`BLOCK_FLAG_V2_FASTSCAN`, production default):** branchless
//!   full-block SIMD FastScan via 1 KiB nibble LUTs (`vpshufb` on x86_64 AVX2,
//!   `vqtbl1q_u8` on aarch64 NEON, portable scalar fallback). Evaluates all active
//!   vectors without per-stage CS/S4 pruning (`cs_tolerance` applies only to v1).
//! - **v1 `PaxBlock64` (legacy):** progressive bitplane strata with Cauchy–Schwarz
//!   and S4 abs-budget pruning.

use std::sync::atomic::{AtomicBool, Ordering};

use rayon::prelude::*;

#[cfg(target_arch = "x86_64")]
use crate::block::BLOCK_BYTES;
use crate::block::{
    PaxBlock64, VectorId, MRL_PREFIX_DIMS, RABITQ_DIMS, TAIL_FOLD_DIMS, TAIL_START,
    VECTORS_PER_BLOCK,
};
use crate::config::{EngineConfig, MidCodec, PrefixCodec, ScanConfig};
use crate::eden::{lloyd_max_normal, rotate_query, EdenFit};
use crate::rotate::{rabitq_bit_scale, rotate_mid_band, rotate_tail_fold, tail_fold_bit_scale};

mod prefix;
#[allow(unused_imports)]
use prefix::accum_plane;
#[cfg(target_arch = "x86_64")]
#[allow(unused_imports)]
use prefix::bit8_mask_table;
pub use prefix::eden_prefix_code_dots_from_quant_lut;
#[allow(unused_imports)]
use prefix::finish_prefix_cs_from_code_dots;
#[allow(unused_imports)]
use prefix::finish_push;
#[cfg(target_arch = "x86_64")]
#[allow(unused_imports)]
use prefix::pack_codes8_pdep;
#[allow(unused_imports)]
use prefix::run_default_scan_kernel;
pub use prefix::stage_cs_tail;
pub use prefix::stage_prefix_ip_and_cs_split;
pub use prefix::stage_prefix_ip_and_cs_split_scalar;
#[cfg(target_arch = "x86_64")]
#[allow(unused_imports)]
use prefix::stage_prefix_ip_fastscan_avx2;
pub use prefix::stage_rabitq_ip;
#[cfg(target_arch = "x86_64")]
#[allow(unused_imports)]
use prefix::stage_rabitq_ip_avx2;
#[allow(unused_imports)]
use prefix::stage_rabitq_ip_scalar;
pub use prefix::stage_s4_abs_budget;
pub use prefix::stage_tail_fold_ip;
#[cfg(target_arch = "x86_64")]
#[allow(unused_imports)]
use prefix::stage_tail_fold_ip_avx2;
#[allow(unused_imports)]
use prefix::stage_tail_fold_ip_scalar;
pub use prefix::BlockScanCtx;
pub use prefix::BlockScanState;
#[allow(unused_imports)]
use prefix::SWAR_M8;
mod kernels;
#[cfg(target_arch = "x86_64")]
#[allow(unused_imports)]
use kernels::fastscan_nibble_rows_avx2;
#[cfg(target_arch = "x86_64")]
#[allow(unused_imports)]
use kernels::rho_cos_table;
#[cfg(target_arch = "x86_64")]
#[allow(unused_imports)]
use kernels::scan_block_v2_avx2;
#[cfg(target_arch = "aarch64")]
#[allow(unused_imports)]
use kernels::scan_block_v2_neon;
#[allow(unused_imports)]
use kernels::scan_block_v2_scalar;
mod dispatch;
pub use dispatch::scan_block;
pub use dispatch::scan_block_filtered;
#[allow(unused_imports)]
pub(crate) use dispatch::scan_block_filtered_with_scan_cfg;
pub use dispatch::scan_block_masked;
#[allow(unused_imports)]
use dispatch::scan_block_masked_with_scan_cfg;
pub use dispatch::scan_block_stats;
pub use dispatch::scan_blocks;
pub use dispatch::scan_blocks_into;
pub use dispatch::scan_blocks_into_filtered;
#[allow(unused_imports)]
pub(crate) use dispatch::scan_blocks_into_filtered_with_scan_cfg;
#[allow(unused_imports)]
use dispatch::scan_blocks_into_stats_filtered_with_scan_cfg;
pub use dispatch::scan_blocks_stats;
pub use dispatch::BlockFilter;

/// When set, EDEN prefix scoring always uses the portable f32 SWAR path.
static FORCE_SCALAR_PREFIX: AtomicBool = AtomicBool::new(false);

/// Force portable scalar prefix scan (for same-process scalar vs AVX2 gates).
///
/// Also honors `MRL_FORCE_SCALAR_PREFIX=1` when first queried.
pub fn set_force_scalar_prefix_scan(force: bool) {
    FORCE_SCALAR_PREFIX.store(force, Ordering::Relaxed);
}

/// Whether this process will use the AVX2 FastScan EDEN prefix kernel by default.
///
/// Resolved once per process via [`std::sync::OnceLock`] to avoid repeated CPUID
/// / feature-bit checks inside per-block scan loops.
#[inline]
pub fn avx2_prefix_fastscan_available() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        static AVAILABLE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *AVAILABLE.get_or_init(|| {
            // BMI2 `_pdep_u64` packs 4-bit codes; FMA dequantizes u16 sums.
            is_x86_feature_detected!("avx2")
                && is_x86_feature_detected!("bmi2")
                && is_x86_feature_detected!("fma")
        })
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Whether this process can run the AVX2+F16C+FMA full-block `v2` FastScan kernel.
#[cfg(target_arch = "x86_64")]
#[inline]
fn avx2_v2_fastscan_available() -> bool {
    static AVAILABLE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *AVAILABLE.get_or_init(|| avx2_prefix_fastscan_available() && is_x86_feature_detected!("f16c"))
}

#[inline]
fn force_scalar_prefix() -> bool {
    use std::sync::Once;
    static ENV_INIT: Once = Once::new();
    ENV_INIT.call_once(|| {
        if matches!(
            std::env::var("MRL_FORCE_SCALAR_PREFIX").ok().as_deref(),
            Some("1") | Some("true") | Some("TRUE")
        ) {
            FORCE_SCALAR_PREFIX.store(true, Ordering::Relaxed);
        }
    });
    FORCE_SCALAR_PREFIX.load(Ordering::Relaxed)
}

/// Software-prefetch the next `PaxBlock64` (monotonic IVF / flat scan).
#[inline]
pub fn prefetch_block(block: &PaxBlock64) {
    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: `block` is a live 4096-byte `PaxBlock64`, and every prefetch offset is at most
        // 4032 bytes, within that block. Prefetching is an SSE hint available on all x86_64 CPUs
        // and neither reads nor writes Rust memory.
        unsafe {
            use std::arch::x86_64::{_mm_prefetch, _MM_HINT_T0};
            let p = (block as *const PaxBlock64) as *const i8;
            // Touch header (0), meta (64), stratum0_sign (512 = header(64) + meta(448)),
            // stratum1_rabitq (1024), stratum2 (2048), stratum3 (2560), stratum4 (3072), stratum5 (3584).
            _mm_prefetch::<_MM_HINT_T0>(p);
            _mm_prefetch::<_MM_HINT_T0>(p.add(64));
            _mm_prefetch::<_MM_HINT_T0>(p.add(512));
            _mm_prefetch::<_MM_HINT_T0>(p.add(1024));
            _mm_prefetch::<_MM_HINT_T0>(p.add(2048));
            _mm_prefetch::<_MM_HINT_T0>(p.add(2560));
            _mm_prefetch::<_MM_HINT_T0>(p.add(3072));
            _mm_prefetch::<_MM_HINT_T0>(p.add(3584));
            _mm_prefetch::<_MM_HINT_T0>(p.add(BLOCK_BYTES.saturating_sub(64)));
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = block;
    }
}

/// Precomputed query side for bitplane scoring.
#[derive(Debug, Clone)]
pub struct QueryPlan {
    pub dims: usize,
    pub prefix_codec: PrefixCodec,
    pub mid_codec: MidCodec,
    pub prefix: [f32; MRL_PREFIX_DIMS],
    /// Per-dim MSB weight for MinMax L0 ablation: `q_d * 8`.
    pub bit_weight_msb: [f32; MRL_PREFIX_DIMS],
    /// `2.0 * rabitq_q[d] * rabitq_scale` for single-pass bit=1 accumulation.
    pub rabitq_weights2: [f32; RABITQ_DIMS],
    /// `- Σ_d rabitq_q[d] * rabitq_scale` baseline when all bits are 0.
    pub rabitq_base: f32,
    pub tail_fold_weights2: [f32; TAIL_FOLD_DIMS],
    pub tail_fold_base: f32,
    pub has_tail_fold: bool,
    /// `‖q[192:]‖₂` — high-dim tail only (post-S1 residual).
    pub q_tail_norm: f32,
    /// `‖q[64..192]‖₂` — mid-band energy for split residual CS.
    pub q_mid_norm: f32,
    /// `‖q[64:]‖₂` — remainder after leading 64 dims (loose single-term CS).
    pub q_after_prefix: f32,
    /// Alias of `q_tail_norm` (post-S1 residual energy).
    pub q_after_s1: f32,
    /// `Σ_d |tail_fold_q[d] · bit_scale|` — max `|s4_dot|` over bit assignments.
    pub s4_abs_budget: f32,
    /// Σ q_d over prefix — for O(1) affine offset dot product.
    pub prefix_sum: f32,
    /// EDEN: R(q_prefix) in codebook domain.
    pub eden_q_rot: [f32; MRL_PREFIX_DIMS],
    /// EDEN: ⟨q_prefix, μ⟩.
    pub eden_mean_ip: f32,
    /// EDEN: 1/√d for Lloyd–Max codewords.
    pub eden_inv_sqrt_d: f32,
    /// EDEN: per-level centroid values (length 16 for b=4).
    pub eden_codebook: [f32; 16],
    /// EDEN mid: ⟨q_mid, μ_mid⟩.
    pub eden_mid_mean_ip: f32,
    /// Precomputed EDEN-mid all-zero baseline `Σ c0 · q_rot · inv_sqrt`.
    pub eden_mid_base: f32,
    /// Precomputed EDEN-mid bit=1 deltas `(c1−c0)·q_rot·inv_sqrt`.
    pub eden_mid_deltas: [f32; RABITQ_DIMS],
    /// EDEN L0 ablation: weight for sign-bit → ± extreme codebook levels.
    pub eden_l0_weights: [f32; MRL_PREFIX_DIMS],
    pub eden_l0_base: f32,
    /// Quantized 16-entry LUT per prefix dim (`codebook[level] * weight` → u8).
    /// 1 KiB total; L1-resident for AVX2 `vpshufb` FastScan.
    pub eden_lut_u8: [[u8; 16]; MRL_PREFIX_DIMS],
    /// Affine dequant: `code_dot ≈ lut_scale * Σ u8 + lut_bias * 64`.
    pub lut_scale: f32,
    pub lut_bias: f32,
    /// True when [`Self::eden_lut_u8`] is populated (EdenProd plans).
    pub has_quant_lut: bool,
    /// How many dims the AVX2 kernel may accumulate in u8 before widening
    /// (`1..=16`, from `255 / max_lut_entry`).
    pub lut_flush_every: u8,
    /// Quantized 16-entry LUT per 4-dim RaBitQ group (`32 × 16 = 512 B`, L1-resident).
    pub rabitq_lut_u8: [[u8; 16]; RABITQ_DIMS / 4],
    pub rabitq_lut_scale: f32,
    pub rabitq_lut_bias: f32,
    pub rabitq_lut_flush_every: u8,
    /// Quantized 16-entry LUT per 4-dim folded-tail group (`16 × 16 = 256 B`, L1-resident).
    pub tail_lut_u8: [[u8; 16]; TAIL_FOLD_DIMS / 4],
    pub tail_lut_scale: f32,
    pub tail_lut_bias: f32,
    pub tail_lut_flush_every: u8,
}

impl QueryPlan {
    pub fn from_query(query: &[f32], dims: usize) -> Self {
        Self::from_query_codec(
            query,
            dims,
            PrefixCodec::MinMax4,
            MidCodec::Rabitq,
            None,
            None,
        )
    }

    pub fn from_query_eden(query: &[f32], dims: usize, fit: &EdenFit) -> Self {
        Self::from_query_codec(
            query,
            dims,
            PrefixCodec::EdenProd,
            MidCodec::Rabitq,
            Some(fit),
            None,
        )
    }

    #[cfg(feature = "ablation")]
    pub fn from_query_eden_dual(
        query: &[f32],
        dims: usize,
        prefix: &EdenFit,
        mid: &EdenFit,
    ) -> Self {
        Self::from_query_codec(
            query,
            dims,
            PrefixCodec::EdenProd,
            MidCodec::EdenB1,
            Some(prefix),
            Some(mid),
        )
    }

    pub fn from_query_codec(
        query: &[f32],
        dims: usize,
        prefix_codec: PrefixCodec,
        mid_codec: MidCodec,
        eden: Option<&EdenFit>,
        eden_mid: Option<&EdenFit>,
    ) -> Self {
        assert_eq!(query.len(), dims);
        assert!(dims >= MRL_PREFIX_DIMS + RABITQ_DIMS);
        if prefix_codec == PrefixCodec::EdenProd {
            let fit = eden.expect("EdenProd requires EdenFit");
            assert_eq!(fit.dim, MRL_PREFIX_DIMS);
            assert_eq!(fit.bits, 4);
        }
        #[cfg(feature = "ablation")]
        if mid_codec == MidCodec::EdenB1 {
            let mf = eden_mid.expect("EdenB1 mid requires EdenFit");
            assert_eq!(mf.dim, RABITQ_DIMS);
            assert_eq!(mf.bits, 1);
        }
        #[cfg(not(feature = "ablation"))]
        let _ = eden_mid;

        let mut prefix = [0.0f32; MRL_PREFIX_DIMS];
        prefix.copy_from_slice(&query[..MRL_PREFIX_DIMS]);

        let mut bit_weight_msb = [0.0f32; MRL_PREFIX_DIMS];
        let mut prefix_sum = 0.0f32;
        for d in 0..MRL_PREFIX_DIMS {
            let q = prefix[d];
            prefix_sum += q;
            bit_weight_msb[d] = q * 8.0;
        }

        let mut eden_q_rot = [0.0f32; MRL_PREFIX_DIMS];
        let mut eden_mean_ip = 0.0f32;
        let mut eden_inv_sqrt_d = 1.0 / (MRL_PREFIX_DIMS as f32).sqrt();
        let mut eden_codebook = [0.0f32; 16];
        let mut eden_l0_weights = [0.0f32; MRL_PREFIX_DIMS];
        let mut eden_l0_base = 0.0f32;
        let mut eden_lut_u8 = [[0u8; 16]; MRL_PREFIX_DIMS];
        let mut lut_scale = 0.0f32;
        let mut lut_bias = 0.0f32;
        let mut has_quant_lut = false;
        let mut lut_flush_every = 1u8;
        if let Some(fit) = eden {
            let rot = rotate_query(fit, query);
            eden_q_rot.copy_from_slice(&rot);
            for d in 0..MRL_PREFIX_DIMS {
                eden_mean_ip += query[d] * fit.mean[d];
            }
            eden_inv_sqrt_d = 1.0 / (fit.dim as f32).sqrt();
            let cb = lloyd_max_normal(fit.bits);
            for (i, &c) in cb.iter().enumerate() {
                eden_codebook[i] = c;
            }
            // L0 ablation: map sign bit → extreme Lloyd levels (0 vs 15).
            let c0 = eden_codebook[0];
            let c15 = eden_codebook[15];
            for d in 0..MRL_PREFIX_DIMS {
                let q = eden_q_rot[d] * eden_inv_sqrt_d;
                eden_l0_base += c0 * q;
                eden_l0_weights[d] = (c15 - c0) * q;
            }
            if prefix_codec == PrefixCodec::EdenProd {
                let (lut, scale, bias) =
                    build_eden_quant_lut(&eden_q_rot, eden_inv_sqrt_d, &eden_codebook);
                eden_lut_u8 = lut;
                lut_scale = scale;
                lut_bias = bias;
                has_quant_lut = true;
                let mut lut_max = 0u8;
                for row in &eden_lut_u8 {
                    for &e in row {
                        lut_max = lut_max.max(e);
                    }
                }
                lut_flush_every = match lut_max {
                    0 => 16,
                    m => (255u8 / m).clamp(1, 16),
                };
            }
        }

        let mut eden_mid_mean_ip = 0.0f32;
        let mut eden_mid_base = 0.0f32;
        let mut eden_mid_deltas = [0.0f32; RABITQ_DIMS];
        if let Some(mf) = eden_mid {
            let mid_raw = &query[MRL_PREFIX_DIMS..MRL_PREFIX_DIMS + RABITQ_DIMS];
            let rot = rotate_query(mf, mid_raw);
            for d in 0..RABITQ_DIMS {
                eden_mid_mean_ip += mid_raw[d] * mf.mean[d];
            }
            let eden_mid_inv_sqrt_d = 1.0 / (mf.dim as f32).sqrt();
            let cb = lloyd_max_normal(1);
            let c0 = cb[0];
            let c1 = cb[1];
            for d in 0..RABITQ_DIMS {
                let q = rot[d] * eden_mid_inv_sqrt_d;
                eden_mid_base += c0 * q;
                eden_mid_deltas[d] = (c1 - c0) * q;
            }
        }

        let mid = &query[MRL_PREFIX_DIMS..MRL_PREFIX_DIMS + RABITQ_DIMS];
        let rabitq_q = rotate_mid_band(mid);
        let rabitq_scale = rabitq_bit_scale();

        let mut rabitq_weights2 = [0.0f32; RABITQ_DIMS];
        let mut rabitq_base = 0.0f32;
        for d in 0..RABITQ_DIMS {
            let pos = rabitq_q[d] * rabitq_scale;
            rabitq_base -= pos;
            rabitq_weights2[d] = 2.0 * pos;
        }

        let mut q_tail_sq = 0.0f32;
        for &x in &query[TAIL_START..] {
            q_tail_sq += x * x;
        }
        let q_tail_norm = q_tail_sq.sqrt();

        let mut q_mid_sq = 0.0f32;
        for i in 0..RABITQ_DIMS {
            q_mid_sq += query[MRL_PREFIX_DIMS + i].powi(2);
        }
        let q_mid_norm = q_mid_sq.sqrt();
        let q_after_prefix = (q_mid_sq + q_tail_sq).sqrt();

        let has_tail_fold = dims > TAIL_START;
        let tail_fold_q = if has_tail_fold {
            rotate_tail_fold(query)
        } else {
            [0.0f32; TAIL_FOLD_DIMS]
        };
        let tail_fold_scale = tail_fold_bit_scale();
        let mut tail_fold_weights2 = [0.0f32; TAIL_FOLD_DIMS];
        let mut tail_fold_base = 0.0f32;
        let mut s4_abs_budget = 0.0f32;
        if has_tail_fold {
            for d in 0..TAIL_FOLD_DIMS {
                let pos = tail_fold_q[d] * tail_fold_scale;
                tail_fold_base -= pos;
                tail_fold_weights2[d] = 2.0 * pos;
                s4_abs_budget += pos.abs();
            }
        }

        let (rabitq_lut_u8, rabitq_lut_scale, rabitq_lut_bias, rabitq_lut_flush_every) =
            build_4dim_quant_lut::<{ RABITQ_DIMS / 4 }>(&rabitq_weights2, 63);
        let (tail_lut_u8, tail_lut_scale, tail_lut_bias, tail_lut_flush_every) =
            build_4dim_quant_lut::<{ TAIL_FOLD_DIMS / 4 }>(&tail_fold_weights2, 63);

        Self {
            dims,
            prefix_codec,
            mid_codec,
            prefix,
            bit_weight_msb,
            rabitq_weights2,
            rabitq_base,
            tail_fold_weights2,
            tail_fold_base,
            has_tail_fold,
            q_tail_norm,
            q_mid_norm,
            q_after_prefix,
            q_after_s1: q_tail_norm,
            s4_abs_budget,
            prefix_sum,
            eden_q_rot,
            eden_mean_ip,
            eden_inv_sqrt_d,
            eden_codebook,
            eden_mid_mean_ip,
            eden_mid_base,
            eden_mid_deltas,
            eden_l0_weights,
            eden_l0_base,
            eden_lut_u8,
            lut_scale,
            lut_bias,
            has_quant_lut,
            lut_flush_every,
            rabitq_lut_u8,
            rabitq_lut_scale,
            rabitq_lut_bias,
            rabitq_lut_flush_every,
            tail_lut_u8,
            tail_lut_scale,
            tail_lut_bias,
            tail_lut_flush_every,
        }
    }
}

/// Build a 1 KiB quantized LUT: `round((codebook[level]*weight − bias) / scale)`.
///
/// Quantized to `0..=63` so 4 consecutive dims accumulate in `u8` (`4 * 63 = 252 ≤ 255`)
/// before a single `u8 → u16` widen (4× fewer widenings, <0.1% dot-product RMSE over 64 dims).
fn build_eden_quant_lut(
    eden_q_rot: &[f32; MRL_PREFIX_DIMS],
    inv_sqrt_d: f32,
    codebook: &[f32; 16],
) -> ([[u8; 16]; MRL_PREFIX_DIMS], f32, f32) {
    const MAX_Q: f32 = 63.0;
    let mut vals = [[0.0f32; 16]; MRL_PREFIX_DIMS];
    let mut min_v = f32::INFINITY;
    let mut max_v = f32::NEG_INFINITY;
    for d in 0..MRL_PREFIX_DIMS {
        let w = eden_q_rot[d] * inv_sqrt_d;
        for level in 0..16 {
            let v = codebook[level] * w;
            vals[d][level] = v;
            min_v = min_v.min(v);
            max_v = max_v.max(v);
        }
    }
    let range = (max_v - min_v).max(1e-12);
    let scale = range / MAX_Q;
    let bias = min_v;
    let mut lut = [[0u8; 16]; MRL_PREFIX_DIMS];
    for d in 0..MRL_PREFIX_DIMS {
        for level in 0..16 {
            let q = ((vals[d][level] - bias) / scale).round().clamp(0.0, MAX_Q);
            lut[d][level] = q as u8;
        }
    }
    (lut, scale, bias)
}

/// Build `G` quantized 16-entry LUTs for `4 * G` 1-bit weights grouped 4 dims at a time.
///
/// Entry `p ∈ 0..16` encodes `Σ_{b=0..4} ((p >> b) & 1) * weights[4*g + b]`.
fn build_4dim_quant_lut<const G: usize>(
    weights: &[f32],
    max_q: u8,
) -> ([[u8; 16]; G], f32, f32, u8) {
    debug_assert_eq!(weights.len(), G * 4);
    let mut vals = [[0.0f32; 16]; G];
    let mut min_v = f32::INFINITY;
    let mut max_v = f32::NEG_INFINITY;
    for g in 0..G {
        let w0 = weights[g * 4];
        let w1 = weights[g * 4 + 1];
        let w2 = weights[g * 4 + 2];
        let w3 = weights[g * 4 + 3];
        for p in 0..16usize {
            let mut s = 0.0f32;
            if p & 1 != 0 {
                s += w0;
            }
            if p & 2 != 0 {
                s += w1;
            }
            if p & 4 != 0 {
                s += w2;
            }
            if p & 8 != 0 {
                s += w3;
            }
            vals[g][p] = s;
            min_v = min_v.min(s);
            max_v = max_v.max(s);
        }
    }
    let range = (max_v - min_v).max(1e-12);
    let scale = range / (max_q as f32);
    let bias = min_v;
    let mut lut = [[0u8; 16]; G];
    let mut actual_max = 0u8;
    for g in 0..G {
        for p in 0..16 {
            let q = ((vals[g][p] - bias) / scale)
                .round()
                .clamp(0.0, max_q as f32) as u8;
            lut[g][p] = q;
            actual_max = actual_max.max(q);
        }
    }
    let flush_every = match actual_max {
        0 => 16,
        m => (255u8 / m).clamp(1, 16),
    };
    (lut, scale, bias, flush_every)
}

/// Optional aggregate counters for diagnosing prune effectiveness.
#[derive(Debug, Clone, Default)]
pub struct ScanStats {
    pub blocks: u64,
    pub active_vecs: u64,
    pub after_prefix: u64,
    pub after_s1: u64,
    pub after_s4_budget: u64,
    pub pushed: u64,
}

impl ScanStats {
    pub fn merge(&mut self, other: &ScanStats) {
        self.blocks += other.blocks;
        self.active_vecs += other.active_vecs;
        self.after_prefix += other.after_prefix;
        self.after_s1 += other.after_s1;
        self.after_s4_budget += other.after_s4_budget;
        self.pushed += other.pushed;
    }

    pub fn print_summary(&self) {
        let a = self.active_vecs.max(1) as f64;
        println!(
            "scan-stats: blocks={} active={}  keep_prefix={:.2}%  keep_s1={:.2}%  keep_s4bud={:.2}%  pushed={:.2}%",
            self.blocks,
            self.active_vecs,
            100.0 * self.after_prefix as f64 / a,
            100.0 * self.after_s1 as f64 / a,
            100.0 * self.after_s4_budget as f64 / a,
            100.0 * self.pushed as f64 / a,
        );
    }
}

#[derive(Debug, Clone, Copy)]
pub struct ScoredHit {
    pub id: VectorId,
    /// Full sketch score (prefix + mid + optional S4) used for shortlist ranking.
    pub score: f32,
    /// Stage-1 MRL prefix IP only (dims `0..64`) for residual Stage-2 fusion.
    pub prefix_ip: f32,
}

/// Fixed-capacity top-K tracker as a binary min-heap (`heap[0]` = threshold).
///
/// Cherry-picked from archived `exp/02a` for Exp03b IVF shortlist audit
/// (no LUT / hoisted prefix / SoA — heap only).
#[derive(Debug, Clone)]
pub struct Shortlist {
    capacity: usize,
    flush_at: usize,
    buf: Vec<ScoredHit>,
    min_top: f32,
    floor_tau: f32,
}

impl Shortlist {
    pub fn new(capacity: usize) -> Self {
        Self::with_floor(capacity, f32::NEG_INFINITY)
    }

    pub fn with_floor(capacity: usize, floor_tau: f32) -> Self {
        let cap = capacity.max(1);
        let flush_at = cap.saturating_add(cap.clamp(64, 2048));
        Self {
            capacity: cap,
            flush_at,
            buf: Vec::with_capacity(flush_at),
            min_top: f32::NEG_INFINITY,
            floor_tau,
        }
    }

    #[inline]
    pub fn threshold(&self) -> f32 {
        self.min_top.max(self.floor_tau)
    }

    /// Raise the rejection floor (IVF multi-slice / shared-τ probing).
    #[inline]
    pub fn raise_floor(&mut self, floor: f32) {
        if floor > self.floor_tau {
            self.floor_tau = floor;
        }
    }

    #[inline]
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    #[inline]
    pub fn push(&mut self, hit: ScoredHit) {
        if hit.score < self.floor_tau {
            return;
        }
        if self.min_top > f32::NEG_INFINITY && hit.score <= self.min_top {
            return;
        }
        self.buf.push(hit);
        if self.buf.len() >= self.flush_at {
            self.compact();
        }
    }

    #[cold]
    #[inline(never)]
    fn compact(&mut self) {
        if self.buf.len() <= self.capacity {
            return;
        }
        let k = self.capacity - 1;
        self.buf
            .select_nth_unstable_by(k, |a, b| b.score.total_cmp(&a.score));
        self.buf.truncate(self.capacity);
        self.min_top = self.buf[k].score;
    }

    pub fn merge(&mut self, other: &Shortlist) {
        for &hit in &other.buf {
            self.push(hit);
        }
    }

    pub fn into_sorted(mut self) -> Vec<ScoredHit> {
        if self.buf.len() > self.capacity {
            self.compact();
        }
        // `total_cmp` is NaN-safe (unlike `partial_cmp(...).unwrap()`).
        self.buf.sort_by(|a, b| b.score.total_cmp(&a.score));
        self.buf
    }

    pub fn len(&self) -> usize {
        self.buf.len().min(self.capacity)
    }

    pub fn is_empty(&self) -> bool {
        self.buf.is_empty()
    }
}

#[cfg(test)]
mod tests;
