//! Centroid training, assignment, and distance helpers.

use super::*;

// ---------------------------------------------------------------------------
// Internals
// ---------------------------------------------------------------------------

pub(super) fn emeans_hyperparams(n: usize, k: usize, t: usize) -> (usize, f32) {
    // Table 2 (arXiv:2611.09501): B = b_c * k^{b_k} * n^{b_n} * T^{b_t}
    // b_c=0.035, b_k=0.13, b_n=0.88, b_t=0.81  (n ≤ 2M)
    let n_f = n as f64;
    let k_f = k as f64;
    let t_f = t.max(1) as f64;
    let mut b = 0.035 * k_f.powf(0.13) * n_f.powf(0.88) * t_f.powf(0.81);
    if n > 2_000_000 {
        b /= 8.0;
    }
    let mut batch = nearest_pow2(b.round().max(1.0) as usize);
    // Cap batch for CPU refine cost: Stage-B is O(B·M·D). Keep SGEMM-friendly
    // multiples of ASSIGN_BATCH without blowing the 4-core host.
    let max_b = (n / 4).clamp(1, 8192);
    let min_b = 32usize.min(max_b).max(1);
    batch = batch.clamp(min_b, max_b);
    if batch >= ASSIGN_BATCH {
        batch = (batch / ASSIGN_BATCH) * ASSIGN_BATCH;
        batch = batch.max(ASSIGN_BATCH).min(max_b);
    }

    // α0 = min(a_c * k^{a_k} * B^{a_B} * n^{a_n} * T^{a_T}, 1)
    // a_c=0.824, a_k=-0.46, a_B=0.90, a_n=-0.45, a_T=-0.11
    let alpha0 =
        (0.824 * k_f.powf(-0.46) * (batch as f64).powf(0.90) * n_f.powf(-0.45) * t_f.powf(-0.11))
            .clamp(1e-4, 1.0) as f32;
    (batch, alpha0)
}

pub(super) fn nearest_pow2(x: usize) -> usize {
    if x <= 1 {
        return 1;
    }
    let lo = 1usize << x.ilog2();
    let hi = lo << 1;
    if x - lo <= hi - x {
        lo
    } else {
        hi
    }
}

pub(super) fn cosine_alpha(alpha0: f32, t: usize, m: usize) -> f32 {
    // α(t) = α0 * (ε + (1-ε) * ½ (1 + cos(π t / M))), ε = 0.1
    let m = m.max(1) as f64;
    let t = (t as f64).min(m - 1.0);
    let eps = 0.1;
    let frac = eps + (1.0 - eps) * 0.5 * (1.0 + (std::f64::consts::PI * t / m).cos());
    (alpha0 as f64 * frac).clamp(1e-6, 1.0) as f32
}

pub(super) fn revive_dead_clusters(
    n_ema: &mut [f32],
    s_ema: &mut [f32],
    centroids: &mut [f32],
    centroids_mrl: &mut [f32],
    nlist: usize,
    d: usize,
    rng: &mut ChaCha8Rng,
) {
    let mean_n = n_ema.iter().sum::<f32>() / nlist.max(1) as f32;
    let thresh = 0.15 * mean_n;
    let dead: Vec<usize> = (0..nlist).filter(|&c| n_ema[c] < thresh).collect();
    if dead.is_empty() {
        return;
    }
    // Donor sampled proportional to N_j among healthy clusters.
    let mut donor_ids: Vec<usize> = (0..nlist).filter(|&c| n_ema[c] >= thresh).collect();
    if donor_ids.is_empty() {
        donor_ids = (0..nlist).collect();
    }
    let delta = 1e-3f32; // slightly above bf16 eps for f32 stability
    for &dead_c in &dead {
        let total: f32 = donor_ids.iter().map(|&c| n_ema[c].max(1e-12)).sum();
        let mut r = rng.gen::<f32>() * total;
        let mut donor = donor_ids[0];
        for &c in &donor_ids {
            r -= n_ema[c].max(1e-12);
            if r <= 0.0 {
                donor = c;
                break;
            }
        }
        let db = donor * d;
        let zb = dead_c * d;
        // Child centroids via alternating ±δ (Faiss-style).
        for j in 0..d {
            let v = centroids[db + j];
            let s = if j % 2 == 0 { 1.0 + delta } else { 1.0 - delta };
            let t = if j % 2 == 0 { 1.0 - delta } else { 1.0 + delta };
            centroids[zb + j] = v * s;
            centroids[db + j] = v * t;
        }
        l2_normalize_inplace(&mut centroids[zb..zb + d]);
        l2_normalize_inplace(&mut centroids[db..db + d]);
        let half = (n_ema[donor] * 0.5).max(1e-10);
        n_ema[dead_c] = half;
        n_ema[donor] = half;
        for j in 0..d {
            s_ema[zb + j] = n_ema[dead_c] * centroids[zb + j];
            s_ema[db + j] = n_ema[donor] * centroids[db + j];
        }
    }
    refresh_mrl_prefixes(centroids, nlist, d, centroids_mrl);
}

pub(super) fn extract_mrl_prefixes(centroids: &[f32], nlist: usize, d: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; nlist * MRL_CENTROID_DIMS];
    refresh_mrl_prefixes(centroids, nlist, d, &mut out);
    out
}

pub(super) fn refresh_mrl_prefixes(centroids: &[f32], nlist: usize, d: usize, out: &mut [f32]) {
    debug_assert_eq!(out.len(), nlist * MRL_CENTROID_DIMS);
    for c in 0..nlist {
        let src = &centroids[c * d..c * d + MRL_CENTROID_DIMS];
        let dst = &mut out[c * MRL_CENTROID_DIMS..(c + 1) * MRL_CENTROID_DIMS];
        dst.copy_from_slice(src);
        l2_normalize_inplace(dst);
    }
}

pub(super) fn l2_normalize_inplace(v: &mut [f32]) {
    let mut n2 = 0.0f32;
    for &x in v.iter() {
        n2 += x * x;
    }
    let inv = 1.0 / n2.sqrt().max(1e-12);
    for x in v.iter_mut() {
        *x *= inv;
    }
}

#[inline]
pub(super) fn resolve_dot_full() -> fn(&[f32], &[f32], usize) -> f32 {
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is mandatory on aarch64. Every caller passes slices with at least `d`
        // initialized elements: queries are limited to `cluster_dims.min(query.len())`, and the
        // other slices are checked ranges of length `d` or `MRL_CENTROID_DIMS`. The kernel reads
        // only indices below `d`, using unaligned-capable NEON loads and scalar tail reads.
        |a, b, d| unsafe { dot_full_neon(a, b, d) }
    }
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx512f") {
            // SAFETY: AVX-512F was detected before returning this function. Every caller passes
            // slices with at least `d` initialized elements: queries are limited to
            // `cluster_dims.min(query.len())`, and the other slices are checked ranges of length
            // `d` or `MRL_CENTROID_DIMS`. The kernel reads only indices below `d`, using
            // unaligned 16-lane loads and scalar tail reads.
            return |a, b, d| unsafe { dot_full_avx512(a, b, d) };
        }
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            // SAFETY: AVX2 and FMA were detected before returning this function. Every caller
            // passes slices with at least `d` initialized elements: queries are limited to
            // `cluster_dims.min(query.len())`, and the other slices are checked ranges of length
            // `d` or `MRL_CENTROID_DIMS`. The kernel reads only indices below `d`, using
            // unaligned eight-lane loads and scalar tail reads.
            return |a, b, d| unsafe { dot_full_avx2(a, b, d) };
        }
        dot_full_scalar
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        dot_full_scalar
    }
}

#[inline]
pub(super) fn dot_full(a: &[f32], b: &[f32], d: usize) -> f32 {
    debug_assert!(a.len() >= d && b.len() >= d);
    resolve_dot_full()(a, b, d)
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
pub(super) unsafe fn dot_full_neon(a: &[f32], b: &[f32], d: usize) -> f32 {
    use std::arch::aarch64::*;
    let mut acc0 = vdupq_n_f32(0.0);
    let mut acc1 = vdupq_n_f32(0.0);
    let mut acc2 = vdupq_n_f32(0.0);
    let mut acc3 = vdupq_n_f32(0.0);
    let ap = a.as_ptr();
    let bp = b.as_ptr();
    let mut i = 0usize;
    while i + 16 <= d {
        acc0 = vfmaq_f32(acc0, vld1q_f32(ap.add(i)), vld1q_f32(bp.add(i)));
        acc1 = vfmaq_f32(acc1, vld1q_f32(ap.add(i + 4)), vld1q_f32(bp.add(i + 4)));
        acc2 = vfmaq_f32(acc2, vld1q_f32(ap.add(i + 8)), vld1q_f32(bp.add(i + 8)));
        acc3 = vfmaq_f32(acc3, vld1q_f32(ap.add(i + 12)), vld1q_f32(bp.add(i + 12)));
        i += 16;
    }
    while i + 4 <= d {
        acc0 = vfmaq_f32(acc0, vld1q_f32(ap.add(i)), vld1q_f32(bp.add(i)));
        i += 4;
    }
    let mut ip = vaddvq_f32(vaddq_f32(vaddq_f32(acc0, acc1), vaddq_f32(acc2, acc3)));
    while i < d {
        ip += *ap.add(i) * *bp.add(i);
        i += 1;
    }
    ip
}

#[cfg(not(target_arch = "aarch64"))]
#[inline]
pub(super) fn dot_full_scalar(a: &[f32], b: &[f32], d: usize) -> f32 {
    let mut ip = 0.0f32;
    let mut i = 0;
    while i + 4 <= d {
        ip += a[i] * b[i] + a[i + 1] * b[i + 1] + a[i + 2] * b[i + 2] + a[i + 3] * b[i + 3];
        i += 4;
    }
    while i < d {
        ip += a[i] * b[i];
        i += 1;
    }
    ip
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
pub(super) unsafe fn dot_full_avx512(a: &[f32], b: &[f32], d: usize) -> f32 {
    use std::arch::x86_64::*;
    let mut i = 0usize;
    let mut acc = _mm512_setzero_ps();
    while i + 16 <= d {
        let va = _mm512_loadu_ps(a.as_ptr().add(i));
        let vb = _mm512_loadu_ps(b.as_ptr().add(i));
        acc = _mm512_fmadd_ps(va, vb, acc);
        i += 16;
    }
    let mut ip = _mm512_reduce_add_ps(acc);
    while i < d {
        ip += *a.get_unchecked(i) * *b.get_unchecked(i);
        i += 1;
    }
    ip
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
pub(super) unsafe fn dot_full_avx2(a: &[f32], b: &[f32], d: usize) -> f32 {
    use std::arch::x86_64::*;
    let mut i = 0usize;
    let mut acc = _mm256_setzero_ps();
    while i + 8 <= d {
        let va = _mm256_loadu_ps(a.as_ptr().add(i));
        let vb = _mm256_loadu_ps(b.as_ptr().add(i));
        acc = _mm256_fmadd_ps(va, vb, acc);
        i += 8;
    }
    // Horizontal sum of AVX2 register.
    let hi = _mm256_extractf128_ps(acc, 1);
    let lo = _mm256_castps256_ps128(acc);
    let sum = _mm_add_ps(lo, hi);
    let shuf = _mm_movehdup_ps(sum);
    let sums = _mm_add_ps(sum, shuf);
    let shuf2 = _mm_movehl_ps(sums, sums);
    let sumss = _mm_add_ss(sums, shuf2);
    let mut ip = _mm_cvtss_f32(sumss);
    while i < d {
        ip += *a.get_unchecked(i) * *b.get_unchecked(i);
        i += 1;
    }
    ip
}

pub(super) fn score_mrl_prefix_all(
    query: &[f32],
    centroids_mrl: &[f32],
    nlist: usize,
) -> Vec<(f32, usize)> {
    let mut batch = [0.0f32; MRL_CENTROID_DIMS];
    batch.copy_from_slice(&query[..MRL_CENTROID_DIMS]);
    let mut scores = vec![0.0f32; nlist];
    sgemm_mrl_scores(&batch, 1, centroids_mrl, nlist, &mut scores);
    scores
        .into_iter()
        .enumerate()
        .map(|(c, s)| (s, c))
        .collect()
}

/// `scores[bsz, nlist] = batch_mrl[bsz, 64] * centroids_mrl^T[64, nlist]` via sgemm.
pub(super) fn sgemm_mrl_scores(
    batch_mrl: &[f32],
    bsz: usize,
    centroids_mrl: &[f32],
    nlist: usize,
    scores: &mut [f32],
) {
    assert!(
        bsz.checked_mul(MRL_CENTROID_DIMS) == Some(batch_mrl.len())
            && nlist.checked_mul(MRL_CENTROID_DIMS) == Some(centroids_mrl.len())
            && bsz.checked_mul(nlist) == Some(scores.len()),
        "sgemm_mrl_scores: matrix dimensions do not match buffer lengths"
    );
    // C = A * B, A: bsz×64, B: 64×nlist (centroids row-major nlist×64 → transpose view)
    // SAFETY: The assertions above ensure that the three slices contain the checked numbers of
    // initialized elements required by the matrix dimensions. The strides read `batch_mrl` as
    // row-major and `centroids_mrl` transposed, and write contiguous row-major `scores`. The
    // exclusive output borrow cannot alias either input, and the dimensions fit in `isize`
    // because the slices are bounded by `isize::MAX` bytes.
    unsafe {
        matrixmultiply::sgemm(
            bsz,
            MRL_CENTROID_DIMS,
            nlist,
            1.0,
            batch_mrl.as_ptr(),
            MRL_CENTROID_DIMS as isize,
            1,
            centroids_mrl.as_ptr(),
            1,
            MRL_CENTROID_DIMS as isize,
            0.0,
            scores.as_mut_ptr(),
            nlist as isize,
            1,
        );
    }
}

/// `n_coarse = (nlist / 128).max(16)`, capped at `nlist`.
pub fn omeans_n_coarse(nlist: usize) -> usize {
    (nlist / OMEANS_CENTROIDS_PER_CELL)
        .max(16)
        .min(nlist)
        .max(1)
}

/// Few-iteration 64-d k-means over MRL prefixes → CSR coarse cells.
pub fn build_omeans_coarse(centroids_mrl: &[f32], nlist: usize, seed: u64) -> OMeansCoarse {
    assert_eq!(centroids_mrl.len(), nlist * MRL_CENTROID_DIMS);
    let n_coarse = omeans_n_coarse(nlist);
    let mut rng = ChaCha8Rng::seed_from_u64(seed);

    // Init coarse centroids from strided fine prefixes.
    let mut coarse = vec![0.0f32; n_coarse * MRL_CENTROID_DIMS];
    for c in 0..n_coarse {
        let src = (c * nlist / n_coarse).min(nlist - 1);
        let dst = c * MRL_CENTROID_DIMS;
        coarse[dst..dst + MRL_CENTROID_DIMS].copy_from_slice(
            &centroids_mrl[src * MRL_CENTROID_DIMS..(src + 1) * MRL_CENTROID_DIMS],
        );
        l2_normalize_inplace(&mut coarse[dst..dst + MRL_CENTROID_DIMS]);
    }

    let mut assign = vec![0u16; nlist];
    for _ in 0..OMEANS_COARSE_ITERS {
        // Assign each fine centroid to nearest coarse cell (SGEMM  nlist×n_coarse).
        let mut scores = vec![0.0f32; nlist * n_coarse];
        sgemm_mrl_scores(centroids_mrl, nlist, &coarse, n_coarse, &mut scores);
        for i in 0..nlist {
            let mut best = 0usize;
            let mut best_ip = f32::NEG_INFINITY;
            for c in 0..n_coarse {
                let s = scores[i * n_coarse + c];
                if s > best_ip {
                    best_ip = s;
                    best = c;
                }
            }
            assign[i] = best as u16;
        }

        // Update means.
        let mut sums = vec![0.0f32; n_coarse * MRL_CENTROID_DIMS];
        let mut counts = vec![0u32; n_coarse];
        for i in 0..nlist {
            let c = assign[i] as usize;
            counts[c] += 1;
            let base = c * MRL_CENTROID_DIMS;
            let src = &centroids_mrl[i * MRL_CENTROID_DIMS..(i + 1) * MRL_CENTROID_DIMS];
            for j in 0..MRL_CENTROID_DIMS {
                sums[base + j] += src[j];
            }
        }
        for c in 0..n_coarse {
            let base = c * MRL_CENTROID_DIMS;
            if counts[c] == 0 {
                // Revive empty cell from a random fine centroid.
                let src = rng.gen_range(0..nlist);
                coarse[base..base + MRL_CENTROID_DIMS].copy_from_slice(
                    &centroids_mrl[src * MRL_CENTROID_DIMS..(src + 1) * MRL_CENTROID_DIMS],
                );
            } else {
                let inv = 1.0 / counts[c] as f32;
                for j in 0..MRL_CENTROID_DIMS {
                    coarse[base + j] = sums[base + j] * inv;
                }
            }
            l2_normalize_inplace(&mut coarse[base..base + MRL_CENTROID_DIMS]);
        }
    }

    // Final assign + CSR pack (stable order by cell, then fine id).
    let mut scores = vec![0.0f32; nlist * n_coarse];
    sgemm_mrl_scores(centroids_mrl, nlist, &coarse, n_coarse, &mut scores);
    for i in 0..nlist {
        let mut best = 0usize;
        let mut best_ip = f32::NEG_INFINITY;
        for c in 0..n_coarse {
            let s = scores[i * n_coarse + c];
            if s > best_ip {
                best_ip = s;
                best = c;
            }
        }
        assign[i] = best as u16;
    }

    let mut buckets: Vec<Vec<u16>> = vec![Vec::new(); n_coarse];
    for (i, &c) in assign.iter().enumerate() {
        buckets[c as usize].push(i as u16);
    }
    let mut cell_offsets = Vec::with_capacity(n_coarse + 1);
    let mut cell_members = Vec::with_capacity(nlist);
    let mut members_mrl = vec![0.0f32; nlist * MRL_CENTROID_DIMS];
    cell_offsets.push(0);
    for b in &buckets {
        for &cid in b {
            let dst = cell_members.len() * MRL_CENTROID_DIMS;
            let c = cid as usize;
            members_mrl[dst..dst + MRL_CENTROID_DIMS].copy_from_slice(
                &centroids_mrl[c * MRL_CENTROID_DIMS..(c + 1) * MRL_CENTROID_DIMS],
            );
            cell_members.push(cid);
        }
        cell_offsets.push(cell_members.len() as u32);
    }

    OMeansCoarse {
        n_coarse,
        coarse_centroids: coarse,
        cell_offsets,
        cell_members,
        members_mrl,
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn select_clusters_omeans(
    query: &[f32],
    centroid_stride: usize,
    d: usize,
    centroids: &[f32],
    centroids_mrl: &[f32],
    coarse: &OMeansCoarse,
    nprobe: usize,
    m_refine: usize,
    probe_cells: usize,
) -> Vec<usize> {
    let n_coarse = coarse.n_coarse;
    let probe = probe_cells.clamp(1, n_coarse);

    let mut batch_mrl = [0.0f32; MRL_CENTROID_DIMS];
    batch_mrl.copy_from_slice(&query[..MRL_CENTROID_DIMS]);
    let mut cell_scores = vec![0.0f32; n_coarse];
    sgemm_mrl_scores(
        &batch_mrl,
        1,
        &coarse.coarse_centroids,
        n_coarse,
        &mut cell_scores,
    );

    let mut cells: Vec<(f32, usize)> = cell_scores
        .into_iter()
        .enumerate()
        .map(|(c, s)| (s, c))
        .collect();
    if probe < n_coarse {
        cells.select_nth_unstable_by(probe, |a, b| b.0.total_cmp(&a.0));
    }
    cells.truncate(probe);

    let mut fine: Vec<(f32, usize)> = Vec::with_capacity(probe * OMEANS_CENTROIDS_PER_CELL);
    let use_packed = !coarse.members_mrl.is_empty();
    for &(_, cell) in &cells {
        let members = coarse.cell_members(cell);
        if use_packed {
            // Contiguous CSR member prefixes: sequential L1/L2 cache-line scan.
            let mem_mrl = coarse.cell_members_mrl(cell);
            for (j, &cid) in members.iter().enumerate() {
                let ip = dot_full(
                    &batch_mrl,
                    &mem_mrl[j * MRL_CENTROID_DIMS..(j + 1) * MRL_CENTROID_DIMS],
                    MRL_CENTROID_DIMS,
                );
                fine.push((ip, cid as usize));
            }
        } else {
            for &cid in members {
                let c = cid as usize;
                let ip = dot_full(
                    &batch_mrl,
                    &centroids_mrl[c * MRL_CENTROID_DIMS..(c + 1) * MRL_CENTROID_DIMS],
                    MRL_CENTROID_DIMS,
                );
                fine.push((ip, c));
            }
        }
    }
    if fine.is_empty() {
        return Vec::new();
    }
    let k = m_refine.min(fine.len());
    if k < fine.len() {
        fine.select_nth_unstable_by(k, |a, b| b.0.total_cmp(&a.0));
    }

    let mut refined: Vec<(f32, usize)> = fine
        .into_iter()
        .take(k)
        .map(|(_, c)| {
            let ip = dot_full(
                query,
                &centroids[c * centroid_stride..c * centroid_stride + d],
                d,
            );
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
}
