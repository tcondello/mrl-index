//! Encode and score Stage-2 rows.

use super::*;

pub fn encode_row(
    v: &[f32],
    quant_mode: Stage2QuantMode,
    bits: Stage2Bits,
    dims: usize,
    out: &mut [u8],
) {
    debug_assert_eq!(v.len(), dims);
    debug_assert_eq!(out.len(), quant_mode.bytes_per_vec(dims, bits));
    let start = if quant_mode.residual_encoding() {
        MRL_PREFIX_DIMS
    } else {
        0
    };
    let enc_dims = quant_mode.residual_dims(dims);
    let tail = &v[start..start + enc_dims];
    if bits == Stage2Bits::Bit8 {
        let mut min_v = f32::INFINITY;
        let mut max_v = f32::NEG_INFINITY;
        for &x in tail {
            min_v = min_v.min(x);
            max_v = max_v.max(x);
        }
        if !min_v.is_finite() || !max_v.is_finite() {
            min_v = 0.0;
            max_v = 0.0;
        }
        let range = (max_v - min_v).max(0.0);
        let scale = if range < 1e-12 { 0.0 } else { range / 255.0 };
        let min_f16 = f16::from_f32(min_v);
        let scale_f16 = f16::from_f32(scale);
        let min_q = min_f16.to_f32();
        let scale_q = scale_f16.to_f32();
        let inv = if scale_q > 0.0 { 1.0 / scale_q } else { 0.0 };
        out[0..2].copy_from_slice(&min_f16.to_le_bytes());
        out[2..4].copy_from_slice(&scale_f16.to_le_bytes());
        let codes = &mut out[4..4 + enc_dims];
        for (dst, &x) in codes.iter_mut().zip(tail.iter()) {
            *dst = ((x - min_q) * inv).round().clamp(0.0, 255.0) as u8;
        }
        return;
    }
    let half = bits.half_levels();
    let max_code = bits.max_code();
    let mut max_abs = 0.0f32;
    for &x in tail {
        max_abs = max_abs.max(x.abs());
    }
    let scale = if max_abs < 1e-12 { 0.0 } else { max_abs / half };
    let inv = if scale > 0.0 { 1.0 / scale } else { 0.0 };
    out[0..2].copy_from_slice(&f16::from_f32(scale).to_le_bytes());
    let codes = &mut out[2..];
    codes.fill(0);
    match bits {
        Stage2Bits::Bit4 => {
            for i in 0..enc_dims {
                let c = ((tail[i] * inv) + half).round().clamp(0.0, max_code as f32) as u8;
                let bi = i / 2;
                if i % 2 == 0 {
                    codes[bi] = c & 0x0f;
                } else {
                    codes[bi] |= (c & 0x0f) << 4;
                }
            }
        }
        Stage2Bits::Bit2 => {
            for i in 0..enc_dims {
                let c = ((tail[i] * inv) + half).round().clamp(0.0, max_code as f32) as u8;
                let bi = i / 4;
                let shift = (i % 4) * 2;
                codes[bi] |= (c & 0x03) << shift;
            }
        }
        Stage2Bits::Bit8 => unreachable!(),
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn score_mmap_monomorphic(
    mmap: &[u8],
    pairs: &[(usize, f32)],
    n: usize,
    data_offset: usize,
    bpv: usize,
    q_eff: &[f32],
    qsum: f32,
    mode: Stage2QuantMode,
    bits: Stage2Bits,
) -> Vec<(usize, f32)> {
    match (mode, bits) {
        (Stage2QuantMode::Full4Bit, Stage2Bits::Bit8) => pairs
            .par_iter()
            .filter(|&&(id, _)| id < n)
            .map(|&(id, _)| {
                let start = data_offset + id * bpv;
                let bytes = &mmap[start..start + bpv];
                let min_val = f16::from_le_bytes([bytes[0], bytes[1]]).to_f32();
                let scale = f16::from_le_bytes([bytes[2], bytes[3]]).to_f32();
                (
                    id,
                    score_bit8_with_qsum(q_eff, &bytes[4..], min_val, scale, qsum),
                )
            })
            .collect(),
        (Stage2QuantMode::Full4Bit, Stage2Bits::Bit4) => {
            let half = Stage2Bits::Bit4.half_levels();
            pairs
                .par_iter()
                .filter(|&&(id, _)| id < n)
                .map(|&(id, _)| {
                    let start = data_offset + id * bpv;
                    let bytes = &mmap[start..start + bpv];
                    let scale = f16::from_le_bytes([bytes[0], bytes[1]]).to_f32();
                    (
                        id,
                        score_bit4_with_qsum(q_eff, &bytes[2..], scale, half, qsum),
                    )
                })
                .collect()
        }
        (Stage2QuantMode::Full4Bit, Stage2Bits::Bit2) => {
            let half = Stage2Bits::Bit2.half_levels();
            pairs
                .par_iter()
                .filter(|&&(id, _)| id < n)
                .map(|&(id, _)| {
                    let start = data_offset + id * bpv;
                    let bytes = &mmap[start..start + bpv];
                    let scale = f16::from_le_bytes([bytes[0], bytes[1]]).to_f32();
                    (
                        id,
                        score_bit2_with_qsum(q_eff, &bytes[2..], scale, half, qsum),
                    )
                })
                .collect()
        }
        (Stage2QuantMode::Residual4Bit, Stage2Bits::Bit8)
        | (Stage2QuantMode::Residual2Bit, Stage2Bits::Bit8) => pairs
            .par_iter()
            .filter(|&&(id, _)| id < n)
            .map(|&(id, prefix_ip)| {
                let start = data_offset + id * bpv;
                let bytes = &mmap[start..start + bpv];
                let min_val = f16::from_le_bytes([bytes[0], bytes[1]]).to_f32();
                let scale = f16::from_le_bytes([bytes[2], bytes[3]]).to_f32();
                (
                    id,
                    prefix_ip + score_bit8_with_qsum(q_eff, &bytes[4..], min_val, scale, qsum),
                )
            })
            .collect(),
        (Stage2QuantMode::Residual4Bit, _) => {
            let half = Stage2Bits::Bit4.half_levels();
            pairs
                .par_iter()
                .filter(|&&(id, _)| id < n)
                .map(|&(id, prefix_ip)| {
                    let start = data_offset + id * bpv;
                    let bytes = &mmap[start..start + bpv];
                    let scale = f16::from_le_bytes([bytes[0], bytes[1]]).to_f32();
                    (
                        id,
                        prefix_ip + score_bit4_with_qsum(q_eff, &bytes[2..], scale, half, qsum),
                    )
                })
                .collect()
        }
        (Stage2QuantMode::Residual2Bit, _) => {
            let half = Stage2Bits::Bit2.half_levels();
            pairs
                .par_iter()
                .filter(|&&(id, _)| id < n)
                .map(|&(id, prefix_ip)| {
                    let start = data_offset + id * bpv;
                    let bytes = &mmap[start..start + bpv];
                    let scale = f16::from_le_bytes([bytes[0], bytes[1]]).to_f32();
                    (
                        id,
                        prefix_ip + score_bit2_with_qsum(q_eff, &bytes[2..], scale, half, qsum),
                    )
                })
                .collect()
        }
    }
}

/// Maximum skipped-row gap between consecutive sorted candidate IDs that will be
/// coalesced into a single `read_exact_at` syscall.
pub(super) const COALESCE_MAX_GAP_ROWS: usize = 2;
/// Maximum byte span for a single coalesced `read_exact_at` syscall (64 KiB).
pub(super) const COALESCE_MAX_SPAN_BYTES: usize = 64 * 1024;

#[derive(Clone, Copy)]
pub(super) struct ReadSpan {
    pub(super) start_row: usize,
    pub(super) byte_len: usize,
    pub(super) start_idx: usize,
    pub(super) end_idx: usize,
}

/// Coalesce a sorted slice of `(row_id, prefix_ip)` pairs into contiguous `ReadSpan`s.
pub(super) fn coalesce_sorted_spans(order: &[(usize, f32)], bpv: usize) -> Vec<ReadSpan> {
    if order.is_empty() {
        return Vec::new();
    }
    let mut spans = Vec::with_capacity(order.len());
    let mut start_idx = 0usize;
    let mut start_row = order[0].0;
    let mut prev_row = start_row;

    for (i, &(row, _)) in order.iter().enumerate().skip(1) {
        let gap = row.saturating_sub(prev_row);
        let new_rows = row - start_row + 1;
        let new_bytes = new_rows.saturating_mul(bpv);
        if gap <= COALESCE_MAX_GAP_ROWS + 1 && new_bytes <= COALESCE_MAX_SPAN_BYTES {
            prev_row = row;
        } else {
            spans.push(ReadSpan {
                start_row,
                byte_len: (prev_row - start_row + 1) * bpv,
                start_idx,
                end_idx: i,
            });
            start_idx = i;
            start_row = row;
            prev_row = row;
        }
    }
    spans.push(ReadSpan {
        start_row,
        byte_len: (prev_row - start_row + 1) * bpv,
        start_idx,
        end_idx: order.len(),
    });
    spans
}

#[allow(clippy::too_many_arguments)]
pub(super) fn score_pread_spans<F>(
    file: &File,
    order: &[(usize, f32)],
    spans: &[ReadSpan],
    data_offset: usize,
    bpv: usize,
    score_row: F,
) -> std::io::Result<Vec<(usize, f32)>>
where
    F: Fn(&[u8], f32) -> f32 + Sync,
{
    use crate::file_io::FileExt;
    if spans.is_empty() {
        return Ok(Vec::new());
    }
    // 1T sequential fast path (or single coalesced span): avoid Rayon dispatch overhead.
    if rayon::current_num_threads() <= 1 || spans.len() <= 1 {
        let mut buf = Vec::new();
        let mut out = Vec::with_capacity(order.len());
        for span in spans {
            if buf.len() < span.byte_len {
                buf.resize(span.byte_len, 0u8);
            }
            let off = (data_offset + span.start_row * bpv) as u64;
            file.read_exact_at(&mut buf[..span.byte_len], off)?;
            for &(id, prefix_ip) in &order[span.start_idx..span.end_idx] {
                let rel = (id - span.start_row) * bpv;
                out.push((id, score_row(&buf[rel..rel + bpv], prefix_ip)));
            }
        }
        return Ok(out);
    }

    let chunks: Vec<Vec<(usize, f32)>> = spans
        .par_iter()
        .try_fold(
            || (Vec::<u8>::new(), Vec::<(usize, f32)>::new()),
            |(mut buf, mut local), span| -> std::io::Result<_> {
                if buf.len() < span.byte_len {
                    buf.resize(span.byte_len, 0u8);
                }
                let off = (data_offset + span.start_row * bpv) as u64;
                file.read_exact_at(&mut buf[..span.byte_len], off)?;
                for &(id, prefix_ip) in &order[span.start_idx..span.end_idx] {
                    let rel = (id - span.start_row) * bpv;
                    local.push((id, score_row(&buf[rel..rel + bpv], prefix_ip)));
                }
                Ok((buf, local))
            },
        )
        .map(|res| res.map(|(_, local)| local))
        .collect::<std::io::Result<Vec<_>>>()?;

    let mut out = Vec::with_capacity(order.len());
    for mut chunk in chunks {
        out.append(&mut chunk);
    }
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn score_pread_monomorphic(
    file: &File,
    order: &[(usize, f32)],
    data_offset: usize,
    bpv: usize,
    q_eff: &[f32],
    qsum: f32,
    mode: Stage2QuantMode,
    bits: Stage2Bits,
) -> std::io::Result<Vec<(usize, f32)>> {
    let spans = coalesce_sorted_spans(order, bpv);
    match (mode, bits) {
        (Stage2QuantMode::Full4Bit, Stage2Bits::Bit8) => {
            score_pread_spans(file, order, &spans, data_offset, bpv, |buf, _| {
                let min_val = f16::from_le_bytes([buf[0], buf[1]]).to_f32();
                let scale = f16::from_le_bytes([buf[2], buf[3]]).to_f32();
                score_bit8_with_qsum(q_eff, &buf[4..], min_val, scale, qsum)
            })
        }
        (Stage2QuantMode::Full4Bit, Stage2Bits::Bit4) => {
            let half = Stage2Bits::Bit4.half_levels();
            score_pread_spans(file, order, &spans, data_offset, bpv, |buf, _| {
                let scale = f16::from_le_bytes([buf[0], buf[1]]).to_f32();
                score_bit4_with_qsum(q_eff, &buf[2..], scale, half, qsum)
            })
        }
        (Stage2QuantMode::Full4Bit, Stage2Bits::Bit2) => {
            let half = Stage2Bits::Bit2.half_levels();
            score_pread_spans(file, order, &spans, data_offset, bpv, |buf, _| {
                let scale = f16::from_le_bytes([buf[0], buf[1]]).to_f32();
                score_bit2_with_qsum(q_eff, &buf[2..], scale, half, qsum)
            })
        }
        (Stage2QuantMode::Residual4Bit, Stage2Bits::Bit8)
        | (Stage2QuantMode::Residual2Bit, Stage2Bits::Bit8) => {
            score_pread_spans(file, order, &spans, data_offset, bpv, |buf, prefix_ip| {
                let min_val = f16::from_le_bytes([buf[0], buf[1]]).to_f32();
                let scale = f16::from_le_bytes([buf[2], buf[3]]).to_f32();
                prefix_ip + score_bit8_with_qsum(q_eff, &buf[4..], min_val, scale, qsum)
            })
        }
        (Stage2QuantMode::Residual4Bit, _) => {
            let half = Stage2Bits::Bit4.half_levels();
            score_pread_spans(file, order, &spans, data_offset, bpv, |buf, prefix_ip| {
                let scale = f16::from_le_bytes([buf[0], buf[1]]).to_f32();
                prefix_ip + score_bit4_with_qsum(q_eff, &buf[2..], scale, half, qsum)
            })
        }
        (Stage2QuantMode::Residual2Bit, _) => {
            let half = Stage2Bits::Bit2.half_levels();
            score_pread_spans(file, order, &spans, data_offset, bpv, |buf, prefix_ip| {
                let scale = f16::from_le_bytes([buf[0], buf[1]]).to_f32();
                prefix_ip + score_bit2_with_qsum(q_eff, &buf[2..], scale, half, qsum)
            })
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
pub(super) unsafe fn dot_f32_u8_neon(query: &[f32], codes: &[u8]) -> f32 {
    use std::arch::aarch64::*;
    let len = query.len();
    let mut acc0 = vdupq_n_f32(0.0);
    let mut acc1 = vdupq_n_f32(0.0);
    let mut acc2 = vdupq_n_f32(0.0);
    let mut acc3 = vdupq_n_f32(0.0);
    let qp = query.as_ptr();
    let cp = codes.as_ptr();
    let mut i = 0usize;
    while i + 16 <= len {
        let b16 = vld1q_u8(cp.add(i));
        let lo8 = vmovl_u8(vget_low_u8(b16));
        let hi8 = vmovl_high_u8(b16);
        let f0 = vcvtq_f32_u32(vmovl_u16(vget_low_u16(lo8)));
        let f1 = vcvtq_f32_u32(vmovl_high_u16(lo8));
        let f2 = vcvtq_f32_u32(vmovl_u16(vget_low_u16(hi8)));
        let f3 = vcvtq_f32_u32(vmovl_high_u16(hi8));
        acc0 = vfmaq_f32(acc0, vld1q_f32(qp.add(i)), f0);
        acc1 = vfmaq_f32(acc1, vld1q_f32(qp.add(i + 4)), f1);
        acc2 = vfmaq_f32(acc2, vld1q_f32(qp.add(i + 8)), f2);
        acc3 = vfmaq_f32(acc3, vld1q_f32(qp.add(i + 12)), f3);
        i += 16;
    }
    let sum4 = vaddq_f32(vaddq_f32(acc0, acc1), vaddq_f32(acc2, acc3));
    let mut acc = vaddvq_f32(sum4);
    while i < len {
        acc += *qp.add(i) * (*cp.add(i) as f32);
        i += 1;
    }
    acc
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn dot_f32_u8_avx2(query: &[f32], codes: &[u8]) -> f32 {
    use std::arch::x86_64::*;
    let len = query.len();
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let qp = query.as_ptr();
    let cp = codes.as_ptr();
    let mut i = 0usize;
    while i + 16 <= len {
        let b0 = _mm_loadl_epi64(cp.add(i) as *const __m128i);
        let b1 = _mm_loadl_epi64(cp.add(i + 8) as *const __m128i);
        let f0 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(b0));
        let f1 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(b1));
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(qp.add(i)), f0, acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(qp.add(i + 8)), f1, acc1);
        i += 16;
    }
    let sum = _mm256_add_ps(acc0, acc1);
    let hi = _mm256_extractf128_ps::<1>(sum);
    let lo = _mm256_castps256_ps128(sum);
    let s4 = _mm_add_ps(lo, hi);
    let shuf = _mm_movehdup_ps(s4);
    let s2 = _mm_add_ps(s4, shuf);
    let mut acc = _mm_cvtss_f32(_mm_add_ss(s2, _mm_movehl_ps(shuf, s2)));
    while i < len {
        acc += *qp.add(i) * (*cp.add(i) as f32);
        i += 1;
    }
    acc
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
pub(super) unsafe fn dot_f32_u8_avx512(query: &[f32], codes: &[u8]) -> f32 {
    use std::arch::x86_64::*;
    let len = query.len();
    let mut acc0 = _mm512_setzero_ps();
    let mut acc1 = _mm512_setzero_ps();
    let qp = query.as_ptr();
    let cp = codes.as_ptr();
    let mut i = 0usize;
    while i + 32 <= len {
        let b0 = _mm_loadu_si128(cp.add(i) as *const __m128i);
        let b1 = _mm_loadu_si128(cp.add(i + 16) as *const __m128i);
        let f0 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(b0));
        let f1 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(b1));
        acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(qp.add(i)), f0, acc0);
        acc1 = _mm512_fmadd_ps(_mm512_loadu_ps(qp.add(i + 16)), f1, acc1);
        i += 32;
    }
    if i + 16 <= len {
        let b0 = _mm_loadu_si128(cp.add(i) as *const __m128i);
        let f0 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(b0));
        acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(qp.add(i)), f0, acc0);
        i += 16;
    }
    let mut acc = _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1));
    while i < len {
        acc += *qp.add(i) * (*cp.add(i) as f32);
        i += 1;
    }
    acc
}

#[cfg(target_arch = "x86_64")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Bit8SimdKind {
    Avx512,
    Avx2Fma,
    Scalar,
}

#[cfg(target_arch = "x86_64")]
#[inline]
pub(super) fn bit8_simd_kind() -> Bit8SimdKind {
    static KIND: std::sync::OnceLock<Bit8SimdKind> = std::sync::OnceLock::new();
    *KIND.get_or_init(|| {
        if is_x86_feature_detected!("avx512f") {
            Bit8SimdKind::Avx512
        } else if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            Bit8SimdKind::Avx2Fma
        } else {
            Bit8SimdKind::Scalar
        }
    })
}

#[cfg_attr(target_arch = "aarch64", allow(dead_code))]
#[inline]
pub(super) fn dot_f32_u8_scalar(query: &[f32], codes: &[u8]) -> f32 {
    let mut acc0 = 0.0f32;
    let mut acc1 = 0.0f32;
    let mut acc2 = 0.0f32;
    let mut acc3 = 0.0f32;
    let chunks = query.len() / 4;
    for i in 0..chunks {
        let j = i * 4;
        acc0 += query[j] * (codes[j] as f32);
        acc1 += query[j + 1] * (codes[j + 1] as f32);
        acc2 += query[j + 2] * (codes[j + 2] as f32);
        acc3 += query[j + 3] * (codes[j + 3] as f32);
    }
    let mut acc = (acc0 + acc1) + (acc2 + acc3);
    for j in (chunks * 4)..query.len() {
        acc += query[j] * (codes[j] as f32);
    }
    acc
}

/// Asymmetric Int8 dot-product score (`min_val * qsum + scale * dot(query, codes)`).
///
/// Dispatches via a process-wide [`std::sync::OnceLock`] to AVX-512 (`avx512f`),
/// AVX2+FMA, NEON (`aarch64`), or scalar fallback. Note that 32-lane AVX-512 FMA
/// reduction order may differ from 16-lane AVX2 or 4-lane scalar by `< 1e-5`
/// relative FP32 rounding error.
#[inline]
pub(super) fn score_bit8_with_qsum(
    query: &[f32],
    codes: &[u8],
    min_val: f32,
    scale: f32,
    qsum: f32,
) -> f32 {
    debug_assert!(codes.len() >= query.len());
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is mandatory on aarch64. Callers pass `codes` from a validated Bit8 row,
        // which contains one byte per effective query dimension after its four-byte header. The
        // kernel reads only indices below `query.len()`: 16 code bytes and four groups of four
        // `f32` values per vector iteration, followed by scalar tail reads.
        let acc = unsafe { dot_f32_u8_neon(query, codes) };
        min_val * qsum + scale * acc
    }
    #[cfg(target_arch = "x86_64")]
    {
        let acc = match bit8_simd_kind() {
            Bit8SimdKind::Avx512 => {
                // SAFETY: `bit8_simd_kind()` selected this branch only after detecting AVX-512F.
                // Callers pass `codes` from a validated Bit8 row with one byte per effective
                // query dimension. The kernel reads only indices below `query.len()`, using
                // unaligned 16-byte code loads and 16-lane `f32` loads followed by scalar tail
                // reads.
                unsafe { dot_f32_u8_avx512(query, codes) }
            }
            Bit8SimdKind::Avx2Fma => {
                // SAFETY: `bit8_simd_kind()` selected this branch only after detecting AVX2 and
                // FMA. Callers pass `codes` from a validated Bit8 row with one byte per
                // effective query dimension. The kernel reads only indices below `query.len()`,
                // using unaligned 8-byte code loads and 8-lane `f32` loads followed by scalar
                // tail reads.
                unsafe { dot_f32_u8_avx2(query, codes) }
            }
            Bit8SimdKind::Scalar => dot_f32_u8_scalar(query, codes),
        };
        min_val * qsum + scale * acc
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        let acc = dot_f32_u8_scalar(query, codes);
        min_val * qsum + scale * acc
    }
}

#[inline]
pub(super) fn score_bit4_with_qsum(
    query: &[f32],
    codes: &[u8],
    scale: f32,
    half: f32,
    qsum: f32,
) -> f32 {
    let dims = query.len();
    let mut acc = 0.0f32;
    let n_full = dims / 2;
    for i in 0..n_full {
        let b = codes[i];
        let c0 = (b & 0x0f) as f32;
        let c1 = ((b >> 4) & 0x0f) as f32;
        let j = i * 2;
        acc += query[j] * c0 + query[j + 1] * c1;
    }
    if dims % 2 == 1 {
        let j = dims - 1;
        let c0 = (codes[n_full] & 0x0f) as f32;
        acc += query[j] * c0;
    }
    scale * (acc - half * qsum)
}

#[inline]
pub(super) fn score_bit2_with_qsum(
    query: &[f32],
    codes: &[u8],
    scale: f32,
    half: f32,
    qsum: f32,
) -> f32 {
    let dims = query.len();
    let mut acc = 0.0f32;
    for i in 0..dims {
        let b = codes[i / 4];
        let shift = (i % 4) * 2;
        let c = ((b >> shift) & 0x03) as f32;
        acc += query[i] * c;
    }
    scale * (acc - half * qsum)
}
