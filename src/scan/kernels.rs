//! Architecture-specific and scalar block scan kernels.

use super::*;

/// Precomputed `sqrt(1 - (flags / 255)^2)` table so `mid_norm` avoids 64 scalar `sqrt()` per block.
#[cfg(target_arch = "x86_64")]
pub(super) fn rho_cos_table() -> &'static [f32; 256] {
    use std::sync::OnceLock;
    static TABLE: OnceLock<[f32; 256]> = OnceLock::new();
    TABLE.get_or_init(|| {
        let mut t = [0.0f32; 256];
        for (i, slot) in t.iter_mut().enumerate() {
            let r = (i as f32) / 255.0;
            *slot = (1.0 - r * r).max(0.0).sqrt();
        }
        t
    })
}

/// Score `luts.len()` contiguous 32-byte nibble rows (lo nibble = vecs `0..31`, hi = vecs `32..63`)
/// via branchless unrolled-by-4 AVX2 `vpshufb` + `vpaddb`, widening to `u16` in-lane via
/// `vpand`/`vpsrlw` (avoiding Port-5 `vextracti128`/`vpmovzxbw` contention with `vpshufb`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
pub(super) unsafe fn fastscan_nibble_rows_avx2(
    rows: *const u8,
    luts: &[[u8; 16]],
    _flush_every: usize,
    acc: &mut [std::arch::x86_64::__m256i; 4],
) {
    use std::arch::x86_64::*;

    debug_assert_eq!(luts.len() % 4, 0);
    let mask_0f = _mm256_set1_epi8(0x0f);
    let mask_00ff = _mm256_set1_epi16(0x00ff);
    let n_chunks = luts.len() / 4;

    let mut e0 = _mm256_setzero_si256();
    let mut o0 = _mm256_setzero_si256();
    let mut e1 = _mm256_setzero_si256();
    let mut o1 = _mm256_setzero_si256();

    for c in 0..n_chunks {
        let g0 = c * 4;
        let packed0 = _mm256_loadu_si256(rows.add(g0 * 32) as *const __m256i);
        let lut0 = _mm256_broadcastsi128_si256(_mm_loadu_si128(
            luts.get_unchecked(g0).as_ptr() as *const __m128i
        ));
        let mut p0 = _mm256_shuffle_epi8(lut0, _mm256_and_si256(packed0, mask_0f));
        let mut p1 = _mm256_shuffle_epi8(
            lut0,
            _mm256_and_si256(_mm256_srli_epi16::<4>(packed0), mask_0f),
        );

        for off in 1..4 {
            let g = g0 + off;
            let packed = _mm256_loadu_si256(rows.add(g * 32) as *const __m256i);
            let lo = _mm256_and_si256(packed, mask_0f);
            let hi = _mm256_and_si256(_mm256_srli_epi16::<4>(packed), mask_0f);
            let lut256 = _mm256_broadcastsi128_si256(_mm_loadu_si128(
                luts.get_unchecked(g).as_ptr() as *const __m128i,
            ));
            p0 = _mm256_add_epi8(p0, _mm256_shuffle_epi8(lut256, lo));
            p1 = _mm256_add_epi8(p1, _mm256_shuffle_epi8(lut256, hi));
        }

        e0 = _mm256_add_epi16(e0, _mm256_and_si256(p0, mask_00ff));
        o0 = _mm256_add_epi16(o0, _mm256_srli_epi16::<8>(p0));
        e1 = _mm256_add_epi16(e1, _mm256_and_si256(p1, mask_00ff));
        o1 = _mm256_add_epi16(o1, _mm256_srli_epi16::<8>(p1));
    }

    let u0_lo = _mm256_unpacklo_epi16(e0, o0);
    let u0_hi = _mm256_unpackhi_epi16(e0, o0);
    acc[0] = _mm256_add_epi16(acc[0], _mm256_permute2x128_si256::<0x20>(u0_lo, u0_hi));
    acc[1] = _mm256_add_epi16(acc[1], _mm256_permute2x128_si256::<0x31>(u0_lo, u0_hi));

    let u1_lo = _mm256_unpacklo_epi16(e1, o1);
    let u1_hi = _mm256_unpackhi_epi16(e1, o1);
    acc[2] = _mm256_add_epi16(acc[2], _mm256_permute2x128_si256::<0x20>(u1_lo, u1_hi));
    acc[3] = _mm256_add_epi16(acc[3], _mm256_permute2x128_si256::<0x31>(u1_lo, u1_hi));
}

/// Fused v2 Full-Block AVX2 FastScan: Prefix (64 dims) + RaBitQ (32×4 dims) + Tail-fold (16×4 dims),
/// followed by 8-wide AVX2 FMA + hardware F16C score combination and `movemask` threshold filtering.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma", enable = "f16c")]
pub(super) unsafe fn scan_block_v2_avx2(
    block: &PaxBlock64,
    block_idx: u32,
    plan: &QueryPlan,
    scan: ScanConfig,
    active: u64,
    shortlist: &mut Shortlist,
    stats: Option<&mut ScanStats>,
) {
    use std::arch::x86_64::*;

    // 1) Prefix: 4 banks × 16 dims = 64 dims
    let mut pref_acc = [_mm256_setzero_si256(); 4];
    for bank in 0..4 {
        let bank_bytes = block.v2_prefix_bank(bank);
        let luts = &plan.eden_lut_u8[bank * 16..(bank + 1) * 16];
        fastscan_nibble_rows_avx2(bank_bytes.as_ptr(), luts, 4, &mut pref_acc);
    }

    // 2) RaBitQ: 32 groups × 4 dims = 128 dims
    let include_rabitq = scan.strata_depth.includes_rabitq();
    let mut rab_acc = [_mm256_setzero_si256(); 4];
    if include_rabitq {
        fastscan_nibble_rows_avx2(
            block.v2_rabitq_bytes().as_ptr(),
            &plan.rabitq_lut_u8,
            4,
            &mut rab_acc,
        );
    }

    // 3) Tail-fold: 16 groups × 4 dims = 64 dims
    let include_tail = scan.strata_depth.includes_tail_fold() && plan.has_tail_fold;
    let mut tail_acc = [_mm256_setzero_si256(); 4];
    if include_tail {
        fastscan_nibble_rows_avx2(
            block.v2_tail_bytes().as_ptr(),
            &plan.tail_lut_u8,
            4,
            &mut tail_acc,
        );
    }

    // 4) 8-wide AVX2 FMA + hardware F16C score combination + movemask threshold filter.
    let v_eden_mean = _mm256_set1_ps(plan.eden_mean_ip);
    let v_pref_scale = _mm256_set1_ps(plan.lut_scale);
    let v_pref_bias = _mm256_set1_ps(plan.lut_bias * (MRL_PREFIX_DIMS as f32));
    let v_rab_scale = _mm256_set1_ps(plan.rabitq_lut_scale);
    let v_rab_bias =
        _mm256_set1_ps(plan.rabitq_base + plan.rabitq_lut_bias * ((RABITQ_DIMS / 4) as f32));
    let v_tail_scale = _mm256_set1_ps(plan.tail_lut_scale);
    let v_tail_bias =
        _mm256_set1_ps(plan.tail_fold_base + plan.tail_lut_bias * ((TAIL_FOLD_DIMS / 4) as f32));
    let v_w_s4 = _mm256_set1_ps(scan.stratum4_weight);
    let v_zero = _mm256_setzero_ps();
    let v_eps = _mm256_set1_ps(1e-6);
    let v_inv255 = _mm256_set1_ps(1.0 / 255.0);
    let cos_tbl = rho_cos_table();

    let mut tau = shortlist.threshold();
    let mut v_tau = _mm256_set1_ps(tau);
    let mut pushed = 0u64;

    for g in 0..8usize {
        let active_byte = ((active >> (g * 8)) & 0xff) as u32;
        if active_byte == 0 {
            continue;
        }
        let base = g * 8;
        let acc_idx = g >> 1;
        let hi_half = (g & 1) != 0;

        let pref_128 = if hi_half {
            _mm256_extracti128_si256::<1>(pref_acc[acc_idx])
        } else {
            _mm256_castsi256_si128(pref_acc[acc_idx])
        };
        let v_pref_sum = _mm256_cvtepi32_ps(_mm256_cvtepu16_epi32(pref_128));

        let mut sc_f16 = [0u16; 8];
        let mut tn_f16 = [0u16; 8];
        let mut rho_f = [0.0f32; 8];
        let mut cos_f = [0.0f32; 8];
        for lane in 0..8 {
            let m = block.meta[base + lane];
            sc_f16[lane] = m.scale;
            tn_f16[lane] = m.tail_norm;
            let f = m.flags;
            rho_f[lane] = f as f32;
            cos_f[lane] = *cos_tbl.get_unchecked(f as usize);
        }

        let v_scale = _mm256_cvtph_ps(_mm_loadu_si128(sc_f16.as_ptr() as *const __m128i));
        let v_code_dot = _mm256_fmadd_ps(v_pref_scale, v_pref_sum, v_pref_bias);
        let v_prefix_ip = _mm256_fmadd_ps(v_scale, v_code_dot, v_eden_mean);
        let mut v_score = v_prefix_ip;

        if include_rabitq || include_tail {
            let v_tn = _mm256_max_ps(
                _mm256_cvtph_ps(_mm_loadu_si128(tn_f16.as_ptr() as *const __m128i)),
                v_zero,
            );
            if include_rabitq {
                let rab_128 = if hi_half {
                    _mm256_extracti128_si256::<1>(rab_acc[acc_idx])
                } else {
                    _mm256_castsi256_si128(rab_acc[acc_idx])
                };
                let v_rab_sum = _mm256_cvtepi32_ps(_mm256_cvtepu16_epi32(rab_128));
                let v_s1_dot = _mm256_fmadd_ps(v_rab_scale, v_rab_sum, v_rab_bias);
                let v_mid_n =
                    _mm256_max_ps(_mm256_mul_ps(v_tn, _mm256_loadu_ps(cos_f.as_ptr())), v_eps);
                v_score = _mm256_fmadd_ps(v_s1_dot, v_mid_n, v_score);
            }
            if include_tail {
                let tail_128 = if hi_half {
                    _mm256_extracti128_si256::<1>(tail_acc[acc_idx])
                } else {
                    _mm256_castsi256_si128(tail_acc[acc_idx])
                };
                let v_tail_sum = _mm256_cvtepi32_ps(_mm256_cvtepu16_epi32(tail_128));
                let v_s4_dot = _mm256_fmadd_ps(v_tail_scale, v_tail_sum, v_tail_bias);
                let v_rho = _mm256_mul_ps(_mm256_loadu_ps(rho_f.as_ptr()), v_inv255);
                let v_high_n = _mm256_max_ps(_mm256_mul_ps(v_tn, v_rho), v_eps);
                let v_tail_w = _mm256_mul_ps(v_high_n, v_w_s4);
                v_score = _mm256_fmadd_ps(v_s4_dot, v_tail_w, v_score);
            }
        }

        let cmp = _mm256_cmp_ps::<_CMP_GT_OQ>(v_score, v_tau);
        let mut mask = (_mm256_movemask_ps(cmp) as u32) & active_byte;
        if mask != 0 {
            let mut scores_arr = [0.0f32; 8];
            let mut pref_arr = [0.0f32; 8];
            _mm256_storeu_ps(scores_arr.as_mut_ptr(), v_score);
            _mm256_storeu_ps(pref_arr.as_mut_ptr(), v_prefix_ip);
            while mask != 0 {
                let lane = mask.trailing_zeros() as usize;
                mask &= mask - 1;
                let sc = scores_arr[lane];
                if sc > tau {
                    shortlist.push(ScoredHit {
                        id: VectorId::new(block_idx, (base + lane) as u16),
                        score: sc,
                        prefix_ip: pref_arr[lane],
                    });
                    tau = shortlist.threshold();
                    v_tau = _mm256_set1_ps(tau);
                    pushed += 1;
                }
            }
        }
    }

    if let Some(s) = stats {
        let n_active = active.count_ones() as u64;
        s.after_prefix += n_active;
        s.after_s1 += n_active;
        s.after_s4_budget += n_active;
        s.pushed += pushed;
    }
}

/// aarch64 NEON v2 Full-Block FastScan (`vqtbl1q_u8` nibble LUTs + 4-row u8 groups).
///
/// Preserves exact `<= 4`-row `u8` sum groups (`4 * 63 = 252 <= 255`) before widening
/// into `u16` via `vaddw_u8` / `vaddw_high_u8`, then dequantizes with `vfmaq_f32`.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
pub(super) unsafe fn scan_block_v2_neon(
    block: &PaxBlock64,
    block_idx: u32,
    plan: &QueryPlan,
    scan: ScanConfig,
    active: u64,
    shortlist: &mut Shortlist,
    stats: Option<&mut ScanStats>,
) {
    use std::arch::aarch64::*;

    #[inline(always)]
    unsafe fn accum_4rows_neon(
        rows_ptr: *const u8,
        luts: &[[u8; 16]],
        u16_acc: &mut [uint16x8_t; 8],
        mask0f: uint8x16_t,
    ) {
        let mut s0 = vdupq_n_u8(0); // vecs 0..16
        let mut s1 = vdupq_n_u8(0); // vecs 16..32
        let mut s2 = vdupq_n_u8(0); // vecs 32..48
        let mut s3 = vdupq_n_u8(0); // vecs 48..64
        for r in 0..4 {
            let lut = vld1q_u8(luts.get_unchecked(r).as_ptr());
            let row = rows_ptr.add(r * 32);
            let b_a = vld1q_u8(row);
            let b_b = vld1q_u8(row.add(16));
            let lo_a = vandq_u8(b_a, mask0f);
            let hi_a = vshrq_n_u8::<4>(b_a);
            let lo_b = vandq_u8(b_b, mask0f);
            let hi_b = vshrq_n_u8::<4>(b_b);
            s0 = vaddq_u8(s0, vqtbl1q_u8(lut, lo_a));
            s1 = vaddq_u8(s1, vqtbl1q_u8(lut, lo_b));
            s2 = vaddq_u8(s2, vqtbl1q_u8(lut, hi_a));
            s3 = vaddq_u8(s3, vqtbl1q_u8(lut, hi_b));
        }
        u16_acc[0] = vaddw_u8(u16_acc[0], vget_low_u8(s0));
        u16_acc[1] = vaddw_high_u8(u16_acc[1], s0);
        u16_acc[2] = vaddw_u8(u16_acc[2], vget_low_u8(s1));
        u16_acc[3] = vaddw_high_u8(u16_acc[3], s1);
        u16_acc[4] = vaddw_u8(u16_acc[4], vget_low_u8(s2));
        u16_acc[5] = vaddw_high_u8(u16_acc[5], s2);
        u16_acc[6] = vaddw_u8(u16_acc[6], vget_low_u8(s3));
        u16_acc[7] = vaddw_high_u8(u16_acc[7], s3);
    }

    #[inline(always)]
    unsafe fn dequant_u16x64(
        u16_acc: &[uint16x8_t; 8],
        scale: f32,
        bias: f32,
        out: &mut [f32; VECTORS_PER_BLOCK],
    ) {
        let vscale = vdupq_n_f32(scale);
        let vbias = vdupq_n_f32(bias);
        let dst = out.as_mut_ptr();
        for i in 0..8 {
            let v = u16_acc[i];
            let lo = vcvtq_f32_u32(vmovl_u16(vget_low_u16(v)));
            let hi = vcvtq_f32_u32(vmovl_high_u16(v));
            vst1q_f32(dst.add(i * 8), vfmaq_f32(vbias, lo, vscale));
            vst1q_f32(dst.add(i * 8 + 4), vfmaq_f32(vbias, hi, vscale));
        }
    }

    let mask0f = vdupq_n_u8(0x0f);
    let zero16 = vdupq_n_u16(0);

    // 1. Prefix: 4 banks × 16 dims (4 groups of 4 rows per bank)
    let mut pref_u16 = [zero16; 8];
    for bank in 0..4 {
        let bytes = block.v2_prefix_bank(bank);
        let base_d = bank * 16;
        for grp in 0..4 {
            let row_off = grp * 4;
            accum_4rows_neon(
                bytes.as_ptr().add(row_off * 32),
                &plan.eden_lut_u8[base_d + row_off..base_d + row_off + 4],
                &mut pref_u16,
                mask0f,
            );
        }
    }
    let mut pref_code_dots = [0.0f32; VECTORS_PER_BLOCK];
    dequant_u16x64(
        &pref_u16,
        plan.lut_scale,
        plan.lut_bias * (MRL_PREFIX_DIMS as f32),
        &mut pref_code_dots,
    );

    // 2. RaBitQ: 32 groups (8 groups of 4 rows)
    let include_rabitq = scan.strata_depth.includes_rabitq();
    let mut rab_dots = [0.0f32; VECTORS_PER_BLOCK];
    if include_rabitq {
        let rbytes = block.v2_rabitq_bytes();
        let mut rab_u16 = [zero16; 8];
        for grp in 0..8 {
            let row_off = grp * 4;
            accum_4rows_neon(
                rbytes.as_ptr().add(row_off * 32),
                &plan.rabitq_lut_u8[row_off..row_off + 4],
                &mut rab_u16,
                mask0f,
            );
        }
        dequant_u16x64(
            &rab_u16,
            plan.rabitq_lut_scale,
            plan.rabitq_base + plan.rabitq_lut_bias * ((RABITQ_DIMS / 4) as f32),
            &mut rab_dots,
        );
    }

    // 3. Tail-fold: 16 groups (4 groups of 4 rows)
    let include_tail = scan.strata_depth.includes_tail_fold() && plan.has_tail_fold;
    let mut tail_dots = [0.0f32; VECTORS_PER_BLOCK];
    if include_tail {
        let tbytes = block.v2_tail_bytes();
        let mut tail_u16 = [zero16; 8];
        for grp in 0..4 {
            let row_off = grp * 4;
            accum_4rows_neon(
                tbytes.as_ptr().add(row_off * 32),
                &plan.tail_lut_u8[row_off..row_off + 4],
                &mut tail_u16,
                mask0f,
            );
        }
        dequant_u16x64(
            &tail_u16,
            plan.tail_lut_scale,
            plan.tail_fold_base + plan.tail_lut_bias * ((TAIL_FOLD_DIMS / 4) as f32),
            &mut tail_dots,
        );
    }

    let w_s4 = scan.stratum4_weight;
    let mut tau = shortlist.threshold();
    let mut pushed = 0u64;
    let mut bits = active;
    while bits != 0 {
        let v = bits.trailing_zeros() as usize;
        bits &= bits - 1;

        let meta = block.meta[v];
        let prefix_ip = plan.eden_mean_ip + meta.scale_f32() * pref_code_dots[v];
        let mut score = prefix_ip;
        if include_rabitq {
            score += rab_dots[v] * meta.mid_norm_f32().max(1e-6);
        }
        if include_tail {
            score += tail_dots[v] * meta.high_tail_norm_f32().max(1e-6) * w_s4;
        }
        if score > tau {
            shortlist.push(ScoredHit {
                id: VectorId::new(block_idx, v as u16),
                score,
                prefix_ip,
            });
            tau = shortlist.threshold();
            pushed += 1;
        }
    }

    if let Some(s) = stats {
        let n_active = active.count_ones() as u64;
        s.after_prefix += n_active;
        s.after_s1 += n_active;
        s.after_s4_budget += n_active;
        s.pushed += pushed;
    }
}

/// Portable scalar v2 Full-Block FastScan (used on non-AVX2/NEON targets, MinMax4, and ablation modes).
pub(super) fn scan_block_v2_scalar(
    block: &PaxBlock64,
    block_idx: u32,
    plan: &QueryPlan,
    scan: ScanConfig,
    active: u64,
    shortlist: &mut Shortlist,
    stats: Option<&mut ScanStats>,
) {
    let use_eden = plan.prefix_codec == PrefixCodec::EdenProd;
    let mut pref_code_dots = [0.0f32; VECTORS_PER_BLOCK];
    if use_eden && plan.has_quant_lut {
        pref_code_dots = eden_prefix_code_dots_from_quant_lut(block, plan);
    } else {
        for bank in 0..4 {
            let bytes = block.v2_prefix_bank(bank);
            for local_d in 0..16 {
                let d = bank * 16 + local_d;
                let w = if use_eden {
                    plan.eden_q_rot[d] * plan.eden_inv_sqrt_d
                } else {
                    plan.prefix[d]
                };
                if w == 0.0 {
                    continue;
                }
                let row: &[u8; 32] = bytes[local_d * 32..(local_d + 1) * 32].try_into().unwrap();
                for j in 0..32 {
                    let b = row[j];
                    let lo = (b & 0x0f) as usize;
                    let hi = (b >> 4) as usize;
                    if use_eden {
                        pref_code_dots[j] += plan.eden_codebook[lo] * w;
                        pref_code_dots[j + 32] += plan.eden_codebook[hi] * w;
                    } else {
                        pref_code_dots[j] += (lo as f32) * w;
                        pref_code_dots[j + 32] += (hi as f32) * w;
                    }
                }
            }
        }
    }

    let include_rabitq = scan.strata_depth.includes_rabitq();
    let mut rab_dots = [0.0f32; VECTORS_PER_BLOCK];
    if include_rabitq {
        #[cfg(feature = "ablation")]
        let use_eden_mid = plan.mid_codec == MidCodec::EdenB1;
        #[cfg(not(feature = "ablation"))]
        let use_eden_mid = false;

        let rbytes = block.v2_rabitq_bytes();
        if use_eden_mid {
            rab_dots.fill(plan.eden_mid_base);
            for g in 0..(RABITQ_DIMS / 4) {
                let row = &rbytes[g * 32..(g + 1) * 32];
                let d0 = g * 4;
                for j in 0..32 {
                    let b = row[j];
                    let lo = b & 0x0f;
                    let hi = b >> 4;
                    for bit in 0..4 {
                        let w = plan.eden_mid_deltas[d0 + bit];
                        if lo & (1 << bit) != 0 {
                            rab_dots[j] += w;
                        }
                        if hi & (1 << bit) != 0 {
                            rab_dots[j + 32] += w;
                        }
                    }
                }
            }
        } else {
            let mut sums = [0u16; VECTORS_PER_BLOCK];
            for g in 0..(RABITQ_DIMS / 4) {
                let lut = &plan.rabitq_lut_u8[g];
                let row = &rbytes[g * 32..(g + 1) * 32];
                for j in 0..32 {
                    let b = row[j];
                    sums[j] = sums[j].wrapping_add(u16::from(lut[(b & 0x0f) as usize]));
                    sums[j + 32] = sums[j + 32].wrapping_add(u16::from(lut[(b >> 4) as usize]));
                }
            }
            let bias = plan.rabitq_base + plan.rabitq_lut_bias * ((RABITQ_DIMS / 4) as f32);
            for v in 0..VECTORS_PER_BLOCK {
                rab_dots[v] = plan.rabitq_lut_scale * (sums[v] as f32) + bias;
            }
        }
    }

    let include_tail = scan.strata_depth.includes_tail_fold() && plan.has_tail_fold;
    let mut tail_dots = [0.0f32; VECTORS_PER_BLOCK];
    if include_tail {
        let tbytes = block.v2_tail_bytes();
        let mut sums = [0u16; VECTORS_PER_BLOCK];
        for g in 0..(TAIL_FOLD_DIMS / 4) {
            let lut = &plan.tail_lut_u8[g];
            let row = &tbytes[g * 32..(g + 1) * 32];
            for j in 0..32 {
                let b = row[j];
                sums[j] = sums[j].wrapping_add(u16::from(lut[(b & 0x0f) as usize]));
                sums[j + 32] = sums[j + 32].wrapping_add(u16::from(lut[(b >> 4) as usize]));
            }
        }
        let bias = plan.tail_fold_base + plan.tail_lut_bias * ((TAIL_FOLD_DIMS / 4) as f32);
        for v in 0..VECTORS_PER_BLOCK {
            tail_dots[v] = plan.tail_lut_scale * (sums[v] as f32) + bias;
        }
    }

    #[cfg(feature = "ablation")]
    let use_eden_mid = plan.mid_codec == MidCodec::EdenB1;
    #[cfg(not(feature = "ablation"))]
    let use_eden_mid = false;

    let w_s4 = scan.stratum4_weight;
    let mut tau = shortlist.threshold();
    let mut pushed = 0u64;
    let mut bits = active;
    while bits != 0 {
        let v = bits.trailing_zeros() as usize;
        bits &= bits - 1;

        let meta = block.meta[v];
        let prefix_ip = if use_eden {
            plan.eden_mean_ip + meta.scale_f32() * pref_code_dots[v]
        } else {
            pref_code_dots[v] * meta.scale_f32() + meta.offset_f32() * plan.prefix_sum
        };
        let mut score = prefix_ip;

        if include_rabitq {
            if use_eden_mid {
                score += plan.eden_mid_mean_ip + meta.offset_f32() * rab_dots[v];
            } else {
                score += rab_dots[v] * meta.mid_norm_f32().max(1e-6);
            }
        }
        if include_tail {
            score += tail_dots[v] * meta.high_tail_norm_f32().max(1e-6) * w_s4;
        }

        if score > tau {
            shortlist.push(ScoredHit {
                id: VectorId::new(block_idx, v as u16),
                score,
                prefix_ip,
            });
            tau = shortlist.threshold();
            pushed += 1;
        }
    }

    if let Some(s) = stats {
        let n_active = active.count_ones() as u64;
        s.after_prefix += n_active;
        s.after_s1 += n_active;
        s.after_s4_budget += n_active;
        s.pushed += pushed;
    }
}
