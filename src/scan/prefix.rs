//! Prefix and staged scan kernels.

use super::*;

/// Accumulate one transposed bitplane into parallel scores for live slots.
#[inline]
pub(super) fn accum_plane(
    plane: u64,
    live: u64,
    weight: f32,
    scores: &mut [f32; VECTORS_PER_BLOCK],
) {
    if weight == 0.0 {
        return;
    }
    let mut bits = plane & live;
    while bits != 0 {
        let v = bits.trailing_zeros() as usize;
        scores[v] += weight;
        bits &= bits - 1;
    }
}

/// SWAR 4-bit nibble unpack mask (selects 1 bit per byte across 8 bytes).
pub(super) const SWAR_M8: u64 = 0x0101_0101_0101_0101;

/// Per-block mutable state shared across composable scan stages.
#[derive(Clone, Debug)]
pub struct BlockScanState {
    pub scores: [f32; VECTORS_PER_BLOCK],
    /// Prefix-only IP captured after [`stage_prefix_ip_and_cs_split`].
    pub prefix_ips: [f32; VECTORS_PER_BLOCK],
    pub survivors: u64,
    pub mid_n: [f32; VECTORS_PER_BLOCK],
    pub high_n: [f32; VECTORS_PER_BLOCK],
    pub active: u64,
}

impl BlockScanState {
    pub fn new(active: u64) -> Self {
        Self {
            scores: [0.0; VECTORS_PER_BLOCK],
            prefix_ips: [0.0; VECTORS_PER_BLOCK],
            survivors: 0,
            mid_n: [0.0; VECTORS_PER_BLOCK],
            high_n: [0.0; VECTORS_PER_BLOCK],
            active,
        }
    }

    /// Snapshot current `scores` into `prefix_ips` (call right after prefix stage).
    #[inline]
    pub fn capture_prefix_ips(&mut self) {
        self.prefix_ips = self.scores;
    }
}

/// Immutable inputs for one block scan (stages borrow this).
#[derive(Clone, Copy, Debug)]
pub struct BlockScanCtx<'a> {
    pub block: &'a PaxBlock64,
    pub plan: &'a QueryPlan,
    pub scan: ScanConfig,
    pub tau: f32,
    pub alpha: f32,
}

/// Stage: SWAR / AVX2 FastScan 4-bit prefix IP + split residual CS prune.
///
/// `ub = prefix_ip + α (‖q_mid‖ ‖x_mid‖ + ‖q_tail‖ ‖x_tail‖)`.
pub fn stage_prefix_ip_and_cs_split(ctx: &BlockScanCtx<'_>, state: &mut BlockScanState) {
    let use_eden = ctx.plan.prefix_codec == PrefixCodec::EdenProd;
    if use_eden
        && ctx.plan.has_quant_lut
        && !force_scalar_prefix()
        && avx2_prefix_fastscan_available()
    {
        #[cfg(target_arch = "x86_64")]
        {
            // SAFETY: `avx2_prefix_fastscan_available()` confirmed AVX2, BMI2, and FMA support.
            // The kernel reads 16-byte LUTs from fixed `[u8; 16]` entries and 512-byte prefix
            // banks paired with 16 LUTs, each covering 32-byte rows. It writes four 16-element
            // groups into `sums` and eight 8-element groups into `code_dots`, both 64-element
            // local arrays, using unaligned-capable stores.
            unsafe {
                stage_prefix_ip_fastscan_avx2(ctx, state);
            }
            return;
        }
    }
    stage_prefix_ip_and_cs_split_scalar(ctx, state);
}

/// Portable f32 SWAR Eden / MinMax4 prefix path (reference + non-AVX2 fallback).
pub fn stage_prefix_ip_and_cs_split_scalar(ctx: &BlockScanCtx<'_>, state: &mut BlockScanState) {
    let use_eden = ctx.plan.prefix_codec == PrefixCodec::EdenProd;
    if ctx.block.is_v2_fastscan() {
        let mut acc = [0.0f32; VECTORS_PER_BLOCK];
        for bank in 0..4 {
            let bytes = ctx.block.v2_prefix_bank(bank);
            for local_d in 0..16 {
                let d = bank * 16 + local_d;
                let weight = if use_eden {
                    ctx.plan.eden_q_rot[d] * ctx.plan.eden_inv_sqrt_d
                } else {
                    ctx.plan.prefix[d]
                };
                if weight == 0.0 {
                    continue;
                }
                let row: &[u8; 32] = bytes[local_d * 32..(local_d + 1) * 32].try_into().unwrap();
                for j in 0..32 {
                    let b = row[j];
                    let lo = (b & 0x0f) as usize;
                    let hi = (b >> 4) as usize;
                    if use_eden {
                        acc[j] += ctx.plan.eden_codebook[lo] * weight;
                        acc[j + 32] += ctx.plan.eden_codebook[hi] * weight;
                    } else {
                        acc[j] += (lo as f32) * weight;
                        acc[j + 32] += (hi as f32) * weight;
                    }
                }
            }
        }
        finish_prefix_cs_from_code_dots(ctx, state, use_eden, |v| acc[v]);
        return;
    }
    let mut acc = [[0.0f32; 8]; 8];
    for d in 0..MRL_PREFIX_DIMS {
        let weight = if use_eden {
            ctx.plan.eden_q_rot[d] * ctx.plan.eden_inv_sqrt_d
        } else {
            ctx.plan.prefix[d]
        };
        if weight == 0.0 {
            continue;
        }
        let b0 = ctx.block.stratum5_lsb.dim_bits[d];
        let b1 = ctx.block.stratum3_msb2.dim_bits[d];
        let b2 = ctx.block.stratum2_msb1.dim_bits[d];
        let b3 = ctx.block.stratum0_sign.dim_bits[d];

        for s in 0..8 {
            let packed = ((b0 >> s) & SWAR_M8)
                | (((b1 >> s) & SWAR_M8) << 1)
                | (((b2 >> s) & SWAR_M8) << 2)
                | (((b3 >> s) & SWAR_M8) << 3);
            let bytes = packed.to_le_bytes();
            if use_eden {
                for k in 0..8 {
                    let level = bytes[k] as usize;
                    acc[s][k] += ctx.plan.eden_codebook[level] * weight;
                }
            } else {
                for k in 0..8 {
                    acc[s][k] += (bytes[k] as f32) * weight;
                }
            }
        }
    }

    finish_prefix_cs_from_code_dots(ctx, state, use_eden, |v| acc[v & 7][v >> 3]);
}

/// Quantized-LUT scalar reference (same affine math as AVX2 FastScan).
pub fn eden_prefix_code_dots_from_quant_lut(
    block: &PaxBlock64,
    plan: &QueryPlan,
) -> [f32; VECTORS_PER_BLOCK] {
    debug_assert!(plan.has_quant_lut);
    let mut sums = [0u16; VECTORS_PER_BLOCK];
    if block.is_v2_fastscan() {
        for bank in 0..4 {
            let bytes = block.v2_prefix_bank(bank);
            for local_d in 0..16 {
                let d = bank * 16 + local_d;
                let lut = &plan.eden_lut_u8[d];
                let row: &[u8; 32] = bytes[local_d * 32..(local_d + 1) * 32].try_into().unwrap();
                for j in 0..32 {
                    let b = row[j];
                    sums[j] = sums[j].wrapping_add(u16::from(lut[(b & 0x0f) as usize]));
                    sums[j + 32] = sums[j + 32].wrapping_add(u16::from(lut[(b >> 4) as usize]));
                }
            }
        }
    } else {
        for d in 0..MRL_PREFIX_DIMS {
            let lut = &plan.eden_lut_u8[d];
            let b0 = block.stratum5_lsb.dim_bits[d];
            let b1 = block.stratum3_msb2.dim_bits[d];
            let b2 = block.stratum2_msb1.dim_bits[d];
            let b3 = block.stratum0_sign.dim_bits[d];
            for v in 0..VECTORS_PER_BLOCK {
                let level = (((b0 >> v) & 1)
                    | (((b1 >> v) & 1) << 1)
                    | (((b2 >> v) & 1) << 2)
                    | (((b3 >> v) & 1) << 3)) as usize;
                sums[v] = sums[v].wrapping_add(u16::from(lut[level]));
            }
        }
    }
    let bias_term = plan.lut_bias * (MRL_PREFIX_DIMS as f32);
    let mut out = [0.0f32; VECTORS_PER_BLOCK];
    for v in 0..VECTORS_PER_BLOCK {
        out[v] = plan.lut_scale * (sums[v] as f32) + bias_term;
    }
    out
}

#[inline]
pub(super) fn finish_prefix_cs_from_code_dots(
    ctx: &BlockScanCtx<'_>,
    state: &mut BlockScanState,
    use_eden: bool,
    mut code_dot_at: impl FnMut(usize) -> f32,
) {
    let mut survivors = 0u64;
    for v in 0..VECTORS_PER_BLOCK {
        let bit = 1u64 << v;
        if state.active & bit == 0 {
            continue;
        }
        state.mid_n[v] = ctx.block.meta[v].mid_norm_f32().max(1e-6);
        state.high_n[v] = ctx.block.meta[v].high_tail_norm_f32().max(0.0);
        let scale = ctx.block.meta[v].scale_f32();
        let code_dot_v = code_dot_at(v);
        let prefix_ip = if use_eden {
            // meta.scale holds α = ‖x−μ‖·S; offset unused.
            ctx.plan.eden_mean_ip + scale * code_dot_v
        } else {
            let offset = ctx.block.meta[v].offset_f32();
            code_dot_v * scale + offset * ctx.plan.prefix_sum
        };
        state.scores[v] = prefix_ip;

        let ub = prefix_ip
            + ctx.alpha
                * (ctx.plan.q_mid_norm * state.mid_n[v] + ctx.plan.q_tail_norm * state.high_n[v]);
        if ub >= ctx.tau {
            survivors |= bit;
        }
    }
    state.survivors = survivors;
}

/// Pack 8 consecutive vectors' 4-bit codes into 8 bytes via BMI2 `pdep`.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
pub(super) unsafe fn pack_codes8_pdep(b0: u64, b1: u64, b2: u64, b3: u64) -> u64 {
    use std::arch::x86_64::_pdep_u64;
    _pdep_u64(b0, 0x0101_0101_0101_0101)
        | _pdep_u64(b1, 0x0202_0202_0202_0202)
        | _pdep_u64(b2, 0x0404_0404_0404_0404)
        | _pdep_u64(b3, 0x0808_0808_0808_0808)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "bmi2", enable = "fma")]
pub(super) unsafe fn stage_prefix_ip_fastscan_avx2(
    ctx: &BlockScanCtx<'_>,
    state: &mut BlockScanState,
) {
    use std::arch::x86_64::*;

    let plan = ctx.plan;
    let block = ctx.block;
    // Four groups of 16 vectors → 16×u16 accumulators.
    let mut acc = [
        _mm256_setzero_si256(),
        _mm256_setzero_si256(),
        _mm256_setzero_si256(),
        _mm256_setzero_si256(),
    ];
    // u8 partials: flush to u16 every `lut_flush_every` dims (≤16).
    let flush_every = plan.lut_flush_every.max(1) as usize;
    if block.is_v2_fastscan() {
        for bank in 0..4 {
            let bank_bytes = block.v2_prefix_bank(bank);
            let luts = &plan.eden_lut_u8[bank * 16..(bank + 1) * 16];
            fastscan_nibble_rows_avx2(bank_bytes.as_ptr(), luts, flush_every, &mut acc);
        }
    } else {
        let mut partial = [_mm256_setzero_si256(); 2];
        let mut dims_in_partial = 0usize;

        for d in 0..MRL_PREFIX_DIMS {
            let lut128 = _mm_loadu_si128(plan.eden_lut_u8[d].as_ptr() as *const __m128i);
            let lut256 = _mm256_broadcastsi128_si256(lut128);

            let b0 = block.stratum5_lsb.dim_bits[d];
            let b1 = block.stratum3_msb2.dim_bits[d];
            let b2 = block.stratum2_msb1.dim_bits[d];
            let b3 = block.stratum0_sign.dim_bits[d];

            // Pack 32+32 codes with BMI2 into registers (no stack bounce), then `vpshufb`.
            let pack32 = |base: u32| {
                let c0 = pack_codes8_pdep(
                    (b0 >> base) & 0xff,
                    (b1 >> base) & 0xff,
                    (b2 >> base) & 0xff,
                    (b3 >> base) & 0xff,
                );
                let c1 = pack_codes8_pdep(
                    (b0 >> (base + 8)) & 0xff,
                    (b1 >> (base + 8)) & 0xff,
                    (b2 >> (base + 8)) & 0xff,
                    (b3 >> (base + 8)) & 0xff,
                );
                let c2 = pack_codes8_pdep(
                    (b0 >> (base + 16)) & 0xff,
                    (b1 >> (base + 16)) & 0xff,
                    (b2 >> (base + 16)) & 0xff,
                    (b3 >> (base + 16)) & 0xff,
                );
                let c3 = pack_codes8_pdep(
                    (b0 >> (base + 24)) & 0xff,
                    (b1 >> (base + 24)) & 0xff,
                    (b2 >> (base + 24)) & 0xff,
                    (b3 >> (base + 24)) & 0xff,
                );
                _mm256_set_epi64x(c3 as i64, c2 as i64, c1 as i64, c0 as i64)
            };
            let looked0 = _mm256_shuffle_epi8(lut256, pack32(0));
            let looked1 = _mm256_shuffle_epi8(lut256, pack32(32));
            partial[0] = _mm256_add_epi8(partial[0], looked0);
            partial[1] = _mm256_add_epi8(partial[1], looked1);
            dims_in_partial += 1;
            if dims_in_partial >= flush_every {
                for half in 0..2 {
                    let looked = partial[half];
                    let lo128 = _mm256_castsi256_si128(looked);
                    let hi128 = _mm256_extracti128_si256::<1>(looked);
                    let g0 = half * 2;
                    acc[g0] = _mm256_add_epi16(acc[g0], _mm256_cvtepu8_epi16(lo128));
                    acc[g0 + 1] = _mm256_add_epi16(acc[g0 + 1], _mm256_cvtepu8_epi16(hi128));
                    partial[half] = _mm256_setzero_si256();
                }
                dims_in_partial = 0;
            }
        }
        if dims_in_partial > 0 {
            for half in 0..2 {
                let looked = partial[half];
                let lo128 = _mm256_castsi256_si128(looked);
                let hi128 = _mm256_extracti128_si256::<1>(looked);
                let g0 = half * 2;
                acc[g0] = _mm256_add_epi16(acc[g0], _mm256_cvtepu8_epi16(lo128));
                acc[g0 + 1] = _mm256_add_epi16(acc[g0 + 1], _mm256_cvtepu8_epi16(hi128));
            }
        }
    }

    let mut sums = [0u16; VECTORS_PER_BLOCK];
    for g in 0..4 {
        _mm256_storeu_si256(sums.as_mut_ptr().add(g * 16) as *mut __m256i, acc[g]);
    }

    // Dequantize 64 sums once per block, then CS prune.
    let bias_term = _mm256_set1_ps(plan.lut_bias * (MRL_PREFIX_DIMS as f32));
    let scale_ps = _mm256_set1_ps(plan.lut_scale);
    let mut code_dots = [0.0f32; VECTORS_PER_BLOCK];
    for g in 0..8 {
        let base = g * 8;
        let u16s = [
            i32::from(sums[base]),
            i32::from(sums[base + 1]),
            i32::from(sums[base + 2]),
            i32::from(sums[base + 3]),
            i32::from(sums[base + 4]),
            i32::from(sums[base + 5]),
            i32::from(sums[base + 6]),
            i32::from(sums[base + 7]),
        ];
        let vi = _mm256_loadu_si256(u16s.as_ptr() as *const __m256i);
        let vf = _mm256_cvtepi32_ps(vi);
        let deq = _mm256_fmadd_ps(scale_ps, vf, bias_term);
        _mm256_storeu_ps(code_dots.as_mut_ptr().add(base), deq);
    }
    finish_prefix_cs_from_code_dots(ctx, state, true, |v| code_dots[v]);
}

/// Stage: RaBitQ 1-bit mid-band IP (or EDEN b=1) for current survivors.
pub fn stage_rabitq_ip(ctx: &BlockScanCtx<'_>, state: &mut BlockScanState) {
    #[cfg(feature = "ablation")]
    if ctx.plan.mid_codec == MidCodec::EdenB1 {
        let mut cw_dot = [ctx.plan.eden_mid_base; VECTORS_PER_BLOCK];
        for d in 0..RABITQ_DIMS {
            let mut bits = ctx.block.stratum1_rabitq.dim_bits[d] & state.survivors;
            let delta = ctx.plan.eden_mid_deltas[d];
            while bits != 0 {
                let v = bits.trailing_zeros() as usize;
                cw_dot[v] += delta;
                bits &= bits - 1;
            }
        }
        let mut s_bits = state.survivors;
        while s_bits != 0 {
            let v = s_bits.trailing_zeros() as usize;
            let mid_alpha = ctx.block.meta[v].offset_f32();
            state.scores[v] += ctx.plan.eden_mid_mean_ip + mid_alpha * cw_dot[v];
            s_bits &= s_bits - 1;
        }
        return;
    }

    #[cfg(target_arch = "x86_64")]
    if avx2_prefix_fastscan_available() && !force_scalar_prefix() {
        // SAFETY: `avx2_prefix_fastscan_available()` confirmed AVX2 and FMA support. Each mask
        // load reads one complete `[i32; 8]` table entry selected by a `u8`, and the eight
        // stores write disjoint groups of eight `f32` values into the 64-element local `s1_dot`
        // array. All SIMD memory accesses are unaligned-capable.
        unsafe {
            stage_rabitq_ip_avx2(ctx, state);
        }
        return;
    }

    stage_rabitq_ip_scalar(ctx, state);
}

pub(super) fn stage_rabitq_ip_scalar(ctx: &BlockScanCtx<'_>, state: &mut BlockScanState) {
    let mut s1_dot = [ctx.plan.rabitq_base; VECTORS_PER_BLOCK];
    for d in 0..RABITQ_DIMS {
        let mut bits = ctx.block.stratum1_rabitq.dim_bits[d] & state.survivors;
        let w = ctx.plan.rabitq_weights2[d];
        while bits != 0 {
            let v = bits.trailing_zeros() as usize;
            s1_dot[v] += w;
            bits &= bits - 1;
        }
    }
    let mut s_bits = state.survivors;
    while s_bits != 0 {
        let v = s_bits.trailing_zeros() as usize;
        state.scores[v] += s1_dot[v] * state.mid_n[v];
        s_bits &= s_bits - 1;
    }
}

/// Precomputed 8-bit → 8×i32 masks (0 / -1) for dense 1-bit plane scoring.
#[cfg(target_arch = "x86_64")]
#[allow(clippy::large_stack_arrays)]
pub(super) fn bit8_mask_table() -> &'static [[i32; 8]; 256] {
    use std::sync::OnceLock;
    static TABLE: OnceLock<[[i32; 8]; 256]> = OnceLock::new();
    TABLE.get_or_init(|| {
        let mut t = [[0i32; 8]; 256];
        for (b, row) in t.iter_mut().enumerate() {
            for bit in 0..8 {
                row[bit] = -(((b >> bit) & 1) as i32);
            }
        }
        t
    })
}

/// Dense AVX2 RaBitQ: for each dim, broadcast weight and mask-add into 8×8-lane accs.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
pub(super) unsafe fn stage_rabitq_ip_avx2(ctx: &BlockScanCtx<'_>, state: &mut BlockScanState) {
    use std::arch::x86_64::*;

    let survivors = state.survivors;
    // Sparse survivor sets: scalar bit-scan is cheaper than dense 64-wide adds.
    if survivors.count_ones() < 16 {
        stage_rabitq_ip_scalar(ctx, state);
        return;
    }

    let masks_tbl = bit8_mask_table();
    let mut acc = [_mm256_set1_ps(ctx.plan.rabitq_base); 8];

    for d in 0..RABITQ_DIMS {
        let bits = ctx.block.stratum1_rabitq.dim_bits[d] & survivors;
        if bits == 0 {
            continue;
        }
        let w = _mm256_set1_ps(ctx.plan.rabitq_weights2[d]);
        let bit_bytes = bits.to_le_bytes();
        for g in 0..8 {
            let byte = bit_bytes[g];
            if byte == 0 {
                continue;
            }
            let masks = _mm256_loadu_si256(masks_tbl[byte as usize].as_ptr() as *const __m256i);
            let add = _mm256_and_ps(w, _mm256_castsi256_ps(masks));
            acc[g] = _mm256_add_ps(acc[g], add);
        }
    }

    let mut s1_dot = [0.0f32; VECTORS_PER_BLOCK];
    for g in 0..8 {
        _mm256_storeu_ps(s1_dot.as_mut_ptr().add(g * 8), acc[g]);
    }
    let mut s_bits = survivors;
    while s_bits != 0 {
        let v = s_bits.trailing_zeros() as usize;
        state.scores[v] += s1_dot[v] * state.mid_n[v];
        s_bits &= s_bits - 1;
    }
}

/// Stage: post-S1 true-residual CS prune (`dims ≥ 192`).
pub fn stage_cs_tail(ctx: &BlockScanCtx<'_>, state: &mut BlockScanState) {
    let mut survivors2 = 0u64;
    let mut check_bits = state.survivors;
    while check_bits != 0 {
        let v = check_bits.trailing_zeros() as usize;
        let ub = state.scores[v] + ctx.alpha * ctx.plan.q_after_s1 * state.high_n[v];
        if ub >= ctx.tau {
            survivors2 |= 1u64 << v;
        }
        check_bits &= check_bits - 1;
    }
    state.survivors = survivors2;
}

/// Stage: pre-S4 ranking budget prune (skip S4 bitplanes that cannot beat τ).
pub fn stage_s4_abs_budget(ctx: &BlockScanCtx<'_>, state: &mut BlockScanState) {
    if !ctx.scan.strata_depth.includes_tail_fold() {
        return;
    }
    if !(ctx.plan.has_tail_fold && ctx.plan.s4_abs_budget > 0.0) {
        return;
    }
    let w_s4 = ctx.scan.stratum4_weight;
    let mut survivors3 = 0u64;
    let mut bits = state.survivors;
    while bits != 0 {
        let v = bits.trailing_zeros() as usize;
        let ub =
            state.scores[v] + ctx.alpha * state.high_n[v].max(1e-6) * w_s4 * ctx.plan.s4_abs_budget;
        if ub >= ctx.tau {
            survivors3 |= 1u64 << v;
        }
        bits &= bits - 1;
    }
    state.survivors = survivors3;
}

/// Stage: folded-tail 1-bit IP into scores for survivors.
pub fn stage_tail_fold_ip(ctx: &BlockScanCtx<'_>, state: &mut BlockScanState) {
    if !ctx.scan.strata_depth.includes_tail_fold() {
        return;
    }
    if !ctx.plan.has_tail_fold {
        return;
    }

    #[cfg(target_arch = "x86_64")]
    if avx2_prefix_fastscan_available() && !force_scalar_prefix() {
        // SAFETY: `avx2_prefix_fastscan_available()` confirmed AVX2 and FMA support. Each mask
        // load reads one complete `[i32; 8]` table entry selected by a `u8`, and the eight
        // stores write disjoint groups of eight `f32` values into the 64-element local `s4_dot`
        // array. All SIMD memory accesses are unaligned-capable.
        unsafe {
            stage_tail_fold_ip_avx2(ctx, state);
        }
        return;
    }

    stage_tail_fold_ip_scalar(ctx, state);
}

pub(super) fn stage_tail_fold_ip_scalar(ctx: &BlockScanCtx<'_>, state: &mut BlockScanState) {
    let w_s4 = ctx.scan.stratum4_weight;
    let mut s4_dot = [ctx.plan.tail_fold_base; VECTORS_PER_BLOCK];
    for d in 0..TAIL_FOLD_DIMS {
        let mut bits = ctx.block.stratum4_mid.dim_bits[d] & state.survivors;
        let w = ctx.plan.tail_fold_weights2[d];
        while bits != 0 {
            let v = bits.trailing_zeros() as usize;
            s4_dot[v] += w;
            bits &= bits - 1;
        }
    }
    let mut s_bits = state.survivors;
    while s_bits != 0 {
        let v = s_bits.trailing_zeros() as usize;
        state.scores[v] += s4_dot[v] * state.high_n[v].max(1e-6) * w_s4;
        s_bits &= s_bits - 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
pub(super) unsafe fn stage_tail_fold_ip_avx2(ctx: &BlockScanCtx<'_>, state: &mut BlockScanState) {
    use std::arch::x86_64::*;

    let survivors = state.survivors;
    if survivors.count_ones() < 16 {
        stage_tail_fold_ip_scalar(ctx, state);
        return;
    }

    let masks_tbl = bit8_mask_table();
    let w_s4 = ctx.scan.stratum4_weight;
    let mut acc = [_mm256_set1_ps(ctx.plan.tail_fold_base); 8];
    for d in 0..TAIL_FOLD_DIMS {
        let bits = ctx.block.stratum4_mid.dim_bits[d] & survivors;
        if bits == 0 {
            continue;
        }
        let w = _mm256_set1_ps(ctx.plan.tail_fold_weights2[d]);
        let bit_bytes = bits.to_le_bytes();
        for g in 0..8 {
            let byte = bit_bytes[g];
            if byte == 0 {
                continue;
            }
            let masks = _mm256_loadu_si256(masks_tbl[byte as usize].as_ptr() as *const __m256i);
            let add = _mm256_and_ps(w, _mm256_castsi256_ps(masks));
            acc[g] = _mm256_add_ps(acc[g], add);
        }
    }

    let mut s4_dot = [0.0f32; VECTORS_PER_BLOCK];
    for g in 0..8 {
        _mm256_storeu_ps(s4_dot.as_mut_ptr().add(g * 8), acc[g]);
    }
    let mut s_bits = survivors;
    while s_bits != 0 {
        let v = s_bits.trailing_zeros() as usize;
        state.scores[v] += s4_dot[v] * state.high_n[v].max(1e-6) * w_s4;
        s_bits &= s_bits - 1;
    }
}

pub(super) fn finish_push(
    block_idx: u32,
    survivors: u64,
    scores: &[f32; VECTORS_PER_BLOCK],
    prefix_ips: &[f32; VECTORS_PER_BLOCK],
    shortlist: &mut Shortlist,
) {
    let mut bits = survivors;
    while bits != 0 {
        let v = bits.trailing_zeros() as usize;
        shortlist.push(ScoredHit {
            id: VectorId::new(block_idx, v as u16),
            score: scores[v],
            prefix_ip: prefix_ips[v],
        });
        bits &= bits - 1;
    }
}

/// Default Gemma@768 scan kernel: compose score + prune stages gated by [`StrataDepth`].
pub(super) fn run_default_scan_kernel(
    ctx: &BlockScanCtx<'_>,
    state: &mut BlockScanState,
    stats: &mut Option<&mut ScanStats>,
) {
    stage_prefix_ip_and_cs_split(ctx, state);
    state.capture_prefix_ips();
    if let Some(s) = stats.as_deref_mut() {
        s.after_prefix += state.survivors.count_ones() as u64;
    }
    if state.survivors == 0 {
        return;
    }

    if ctx.scan.strata_depth.includes_rabitq() {
        stage_rabitq_ip(ctx, state);
        stage_cs_tail(ctx, state);
    }
    if let Some(s) = stats.as_deref_mut() {
        s.after_s1 += state.survivors.count_ones() as u64;
    }
    if state.survivors == 0 {
        return;
    }

    if ctx.scan.strata_depth.includes_tail_fold() {
        stage_s4_abs_budget(ctx, state);
        if let Some(s) = stats.as_deref_mut() {
            s.after_s4_budget += state.survivors.count_ones() as u64;
        }
        if state.survivors == 0 {
            return;
        }
        stage_tail_fold_ip(ctx, state);
    } else if let Some(s) = stats.as_deref_mut() {
        // No S4 stage: budget keep-rate == post-S1 keep-rate.
        s.after_s4_budget += state.survivors.count_ones() as u64;
    }
}
