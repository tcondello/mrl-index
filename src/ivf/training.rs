//! Fit IVF centroids and encode packed clusters.

use super::*;

/// Result of Pass-1 e-means + Pass-2 assignment.
pub struct FitAssignResult {
    pub centroids: Vec<f32>,
    pub centroids_mrl: Vec<f32>,
    pub assignments: Vec<u16>,
    pub pass1_secs: f64,
    pub pass2_secs: f64,
    /// o-means coarse cells when `nlist > `[`OMEANS_NLIST_THRESHOLD`].
    pub omeans: Option<OMeansCoarse>,
}

/// Optional knobs for [`fit_emeans_assign_opts`].
#[derive(Debug, Clone, Copy)]
pub struct FitEmeansOpts {
    pub epochs: usize,
    pub omeans_threshold: usize,
    pub omeans_probe_cells: usize,
    pub omeans_refresh_every: usize,
}

impl Default for FitEmeansOpts {
    fn default() -> Self {
        Self {
            epochs: EMEANS_EPOCHS,
            omeans_threshold: OMEANS_NLIST_THRESHOLD,
            omeans_probe_cells: OMEANS_PROBE_CELLS,
            omeans_refresh_every: OMEANS_REFRESH_EVERY,
        }
    }
}

impl FitEmeansOpts {
    pub fn from_engine(cfg: &EngineConfig) -> Self {
        Self {
            epochs: EMEANS_EPOCHS,
            omeans_threshold: cfg.omeans_nlist_threshold,
            omeans_probe_cells: cfg.omeans_probe_cells.max(1),
            omeans_refresh_every: OMEANS_REFRESH_EVERY,
        }
    }
}

/// Fit e-means on the full `cluster_dims` subspace; assign all rows via MRL cascade.
pub fn fit_assign_prefix<'a, F>(
    rows: F,
    n_rows: usize,
    nlist: usize,
    cluster_dims: usize,
    _sample_n: usize,
    _iters: usize,
    seed: u64,
) -> (Vec<f32>, Vec<u16>)
where
    F: Sync + Fn(usize) -> &'a [f32],
{
    let r = fit_emeans_assign(rows, n_rows, nlist, cluster_dims, EMEANS_EPOCHS, seed);
    (r.centroids, r.assignments)
}

/// Pure-Rust e-means (arXiv:2611.09501) + batched MRL / o-means assignment.
pub fn fit_emeans_assign<'a, F>(
    rows: F,
    n_rows: usize,
    nlist: usize,
    cluster_dims: usize,
    epochs: usize,
    seed: u64,
) -> FitAssignResult
where
    F: Sync + Fn(usize) -> &'a [f32],
{
    fit_emeans_assign_opts(
        rows,
        n_rows,
        nlist,
        cluster_dims,
        seed,
        FitEmeansOpts {
            epochs,
            ..FitEmeansOpts::default()
        },
    )
}

/// Pure-Rust e-means with explicit o-means threshold / probe knobs.
pub fn fit_emeans_assign_opts<'a, F>(
    rows: F,
    n_rows: usize,
    nlist: usize,
    cluster_dims: usize,
    seed: u64,
    opts: FitEmeansOpts,
) -> FitAssignResult
where
    F: Sync + Fn(usize) -> &'a [f32],
{
    assert!(n_rows > 0, "e-means requires n_rows > 0");
    let nlist = nlist.clamp(1, n_rows);
    let d = cluster_dims.min(rows(0).len());
    assert!(
        d >= MRL_CENTROID_DIMS,
        "IVF cluster_dims {d} < mandatory MRL {MRL_CENTROID_DIMS}"
    );
    let epochs = opts.epochs.max(1);
    let use_omeans = nlist > opts.omeans_threshold;
    let probe_cells = opts.omeans_probe_cells.max(1);
    let refresh_every = opts.omeans_refresh_every.max(1);
    let mut rng = ChaCha8Rng::seed_from_u64(seed);

    // --- init centroids from strided sample ---
    let mut centroids = vec![0.0f32; nlist * d];
    for c in 0..nlist {
        let ri = (c * n_rows / nlist).min(n_rows - 1);
        let row = rows(ri);
        let base = c * d;
        centroids[base..base + d].copy_from_slice(&row[..d]);
        l2_normalize_inplace(&mut centroids[base..base + d]);
    }
    let mut centroids_mrl = extract_mrl_prefixes(&centroids, nlist, d);
    let mut omeans = if use_omeans {
        Some(build_omeans_coarse(
            &centroids_mrl,
            nlist,
            seed ^ 0x0A5E_u64,
        ))
    } else {
        None
    };

    // EMA state: S_j, N_j
    let mut n_ema = vec![1e-10f32; nlist];
    let mut s_ema = vec![0.0f32; nlist * d];
    for c in 0..nlist {
        let base = c * d;
        for i in 0..d {
            s_ema[base + i] = n_ema[c] * centroids[base + i];
        }
    }

    let (batch_b, alpha0) = emeans_hyperparams(n_rows, nlist, epochs);
    let batches_per_epoch = (n_rows / batch_b).max(1);
    let m_updates = epochs * batches_per_epoch;
    eprintln!(
        "e-means: n={n_rows} k={nlist} d={d} epochs={epochs} B={batch_b} α0={alpha0:.4} M={m_updates} omeans={}",
        if use_omeans {
            format!(
                "on(n_coarse={}, probe={probe_cells})",
                omeans.as_ref().map(|c| c.n_coarse).unwrap_or(0)
            )
        } else {
            "off".into()
        }
    );

    let mut order: Vec<usize> = (0..n_rows).collect();
    let mut last_epoch_assign = vec![0u16; n_rows];
    let t_pass1 = Instant::now();
    let mut update_t = 0usize;

    for epoch in 0..epochs {
        order.shuffle(&mut rng);
        let usable = batches_per_epoch * batch_b;
        for bi in 0..batches_per_epoch {
            let start = bi * batch_b;
            let end = start + batch_b;
            let batch_idx = &order[start..end.min(usable)];

            // Materialize batch rows for SGEMM (B × d, but Stage A uses 64).
            let bsz = batch_idx.len();
            let mut batch_full = vec![0.0f32; bsz * d];
            for (i, &ri) in batch_idx.iter().enumerate() {
                batch_full[i * d..i * d + d].copy_from_slice(&rows(ri)[..d]);
            }
            let assigns = assign_centroids_auto_batch(
                &batch_full,
                bsz,
                d,
                &centroids,
                &centroids_mrl,
                nlist,
                omeans.as_ref(),
                probe_cells,
            );

            // Batch contributions n_j, s_j
            let mut n_batch = vec![0.0f32; nlist];
            let mut s_batch = vec![0.0f32; nlist * d];
            for (i, &c) in assigns.iter().enumerate() {
                let c = c as usize;
                n_batch[c] += 1.0;
                let base = c * d;
                let row = &batch_full[i * d..i * d + d];
                for j in 0..d {
                    s_batch[base + j] += row[j];
                }
                if epoch + 1 == epochs {
                    last_epoch_assign[batch_idx[i]] = c as u16;
                }
            }

            let alpha = cosine_alpha(alpha0, update_t, m_updates);
            let gamma = 1.0 - alpha;
            for c in 0..nlist {
                n_ema[c] = gamma * n_ema[c] + alpha * n_batch[c];
                let base = c * d;
                for j in 0..d {
                    s_ema[base + j] = gamma * s_ema[base + j] + alpha * s_batch[base + j];
                }
            }
            // Refresh centroids = S/N (normalized for IP assign)
            for c in 0..nlist {
                let base = c * d;
                let inv = 1.0 / n_ema[c].max(1e-12);
                for j in 0..d {
                    centroids[base + j] = s_ema[base + j] * inv;
                }
                l2_normalize_inplace(&mut centroids[base..base + d]);
            }
            refresh_mrl_prefixes(&centroids, nlist, d, &mut centroids_mrl);

            update_t += 1;
            // Paper default is every 5 batches; revive more often to limit
            // SuperEMeans-style dense-cluster bloat on the IVF scan path.
            let mut revived = false;
            if update_t.is_multiple_of(3) {
                revive_dead_clusters(
                    &mut n_ema,
                    &mut s_ema,
                    &mut centroids,
                    &mut centroids_mrl,
                    nlist,
                    d,
                    &mut rng,
                );
                revived = true;
            }
            if use_omeans && (revived || update_t.is_multiple_of(refresh_every)) {
                omeans = Some(build_omeans_coarse(
                    &centroids_mrl,
                    nlist,
                    seed ^ update_t as u64,
                ));
            }
        }
        // Points beyond floor(n/B)*B in the last partial slice: assign for final epoch bookkeeping.
        if epoch + 1 == epochs && usable < n_rows {
            for &ri in &order[usable..] {
                let row = rows(ri);
                let mut tmp = vec![0.0f32; d];
                tmp.copy_from_slice(&row[..d]);
                let a = assign_centroids_auto_batch(
                    &tmp,
                    1,
                    d,
                    &centroids,
                    &centroids_mrl,
                    nlist,
                    omeans.as_ref(),
                    probe_cells,
                );
                last_epoch_assign[ri] = a[0];
            }
        }
        eprintln!(
            "  e-means epoch {}/{} done ({:.1}s)",
            epoch + 1,
            epochs,
            t_pass1.elapsed().as_secs_f64()
        );
    }

    // Final coarse refresh for Pass-2 / query routing.
    if use_omeans {
        omeans = Some(build_omeans_coarse(
            &centroids_mrl,
            nlist,
            seed ^ 0xF1A1_u64,
        ));
    }

    // Last-epoch-mean finalization: full assignment over training set, then exact means.
    let t_fin = Instant::now();
    last_epoch_assign = assign_all_auto(
        &rows,
        n_rows,
        d,
        &centroids,
        &centroids_mrl,
        nlist,
        omeans.as_ref(),
        probe_cells,
    );
    let mut sums = vec![0.0f32; nlist * d];
    let mut counts = vec![0u32; nlist];
    for (ri, &c) in last_epoch_assign.iter().enumerate() {
        let c = c as usize;
        counts[c] += 1;
        let row = rows(ri);
        let base = c * d;
        for j in 0..d {
            sums[base + j] += row[j];
        }
    }
    for c in 0..nlist {
        let base = c * d;
        if counts[c] == 0 {
            continue;
        }
        let inv = 1.0 / counts[c] as f32;
        for j in 0..d {
            centroids[base + j] = sums[base + j] * inv;
        }
        l2_normalize_inplace(&mut centroids[base..base + d]);
    }
    refresh_mrl_prefixes(&centroids, nlist, d, &mut centroids_mrl);
    if use_omeans {
        omeans = Some(build_omeans_coarse(
            &centroids_mrl,
            nlist,
            seed ^ 0xF1A1_u64,
        ));
    }
    let pass1_secs = t_pass1.elapsed().as_secs_f64();
    eprintln!(
        "e-means finalize ({:.1}s) pass1_total={pass1_secs:.1}s",
        t_fin.elapsed().as_secs_f64()
    );

    // Pass-2: full corpus assignment with MRL cascade (may reuse finalize assigns).
    let t_pass2 = Instant::now();
    let assignments = last_epoch_assign; // already full assign from finalize
    let pass2_secs = t_pass2.elapsed().as_secs_f64();

    FitAssignResult {
        centroids,
        centroids_mrl,
        assignments,
        pass1_secs,
        pass2_secs,
        omeans,
    }
}

/// Dispatch flat MRL or o-means assignment based on whether coarse cells are supplied.
#[allow(clippy::too_many_arguments)]
pub fn assign_centroids_auto_batch(
    batch_full: &[f32],
    bsz: usize,
    d: usize,
    centroids: &[f32],
    centroids_mrl: &[f32],
    nlist: usize,
    omeans: Option<&OMeansCoarse>,
    probe_cells: usize,
) -> Vec<u16> {
    if let Some(coarse) = omeans {
        if coarse.is_valid(nlist) {
            return assign_centroids_omeans_batch(
                batch_full,
                bsz,
                d,
                centroids,
                centroids_mrl,
                nlist,
                coarse,
                probe_cells,
            );
        }
    }
    assign_centroids_mrl_batch(batch_full, bsz, d, centroids, centroids_mrl, nlist)
}

/// Batched two-stage MRL assignment for `bsz` packed rows (`row-major bsz × d`).
///
/// Stage A: SGEMM `[B × 64] × [64 × nlist]` against MRL prefixes.
/// Stage B: refine top `M = 64.min(nlist)` at full `d`.
pub fn assign_centroids_mrl_batch(
    batch_full: &[f32],
    bsz: usize,
    d: usize,
    centroids: &[f32],
    centroids_mrl: &[f32],
    nlist: usize,
) -> Vec<u16> {
    assert_eq!(batch_full.len(), bsz * d);
    assert!(d >= MRL_CENTROID_DIMS);
    assert_eq!(centroids_mrl.len(), nlist * MRL_CENTROID_DIMS);
    assert_eq!(centroids.len(), nlist * d);

    let m_refine = ASSIGN_REFINE_M.min(nlist);
    // Stage A scores: bsz × nlist
    let mut scores = vec![0.0f32; bsz * nlist];
    // Pack 64-d prefixes of the batch.
    let mut batch_mrl = vec![0.0f32; bsz * MRL_CENTROID_DIMS];
    for i in 0..bsz {
        batch_mrl[i * MRL_CENTROID_DIMS..(i + 1) * MRL_CENTROID_DIMS]
            .copy_from_slice(&batch_full[i * d..i * d + MRL_CENTROID_DIMS]);
    }
    sgemm_mrl_scores(&batch_mrl, bsz, centroids_mrl, nlist, &mut scores);

    let k = m_refine.min(nlist);
    let dot_fn = resolve_dot_full();
    // Parallel Stage-B: top-M then full-dim refine per row (reusing worker scratch).
    let out: Vec<u16> = (0..bsz)
        .into_par_iter()
        .map_init(
            || Vec::<(f32, usize)>::with_capacity(nlist),
            |row_scores, i| {
                row_scores.clear();
                let s_row = &scores[i * nlist..(i + 1) * nlist];
                row_scores.extend((0..nlist).map(|c| (s_row[c], c)));
                if k < nlist {
                    row_scores.select_nth_unstable_by(k, |a, b| b.0.total_cmp(&a.0));
                }
                let row = &batch_full[i * d..i * d + d];
                let mut best = 0usize;
                let mut best_ip = f32::NEG_INFINITY;
                for &(_, c) in row_scores.iter().take(k) {
                    let ip = dot_fn(row, &centroids[c * d..c * d + d], d);
                    if ip > best_ip {
                        best_ip = ip;
                        best = c;
                    }
                }
                best as u16
            },
        )
        .collect();
    out
}

/// Three-stage o-means assignment: coarse cells → fine 64-d → full-d refine.
#[allow(clippy::too_many_arguments)]
pub fn assign_centroids_omeans_batch(
    batch_full: &[f32],
    bsz: usize,
    d: usize,
    centroids: &[f32],
    centroids_mrl: &[f32],
    nlist: usize,
    coarse: &OMeansCoarse,
    probe_cells: usize,
) -> Vec<u16> {
    assert_eq!(batch_full.len(), bsz * d);
    assert!(d >= MRL_CENTROID_DIMS);
    assert_eq!(centroids_mrl.len(), nlist * MRL_CENTROID_DIMS);
    assert_eq!(centroids.len(), nlist * d);
    assert!(coarse.is_valid(nlist));

    let n_coarse = coarse.n_coarse;
    let probe = probe_cells.clamp(1, n_coarse);
    let m_refine = ASSIGN_REFINE_M.min(nlist);
    let use_packed = coarse.members_mrl.len() == nlist * MRL_CENTROID_DIMS;

    let mut batch_mrl = vec![0.0f32; bsz * MRL_CENTROID_DIMS];
    for i in 0..bsz {
        batch_mrl[i * MRL_CENTROID_DIMS..(i + 1) * MRL_CENTROID_DIMS]
            .copy_from_slice(&batch_full[i * d..i * d + MRL_CENTROID_DIMS]);
    }

    // Stage A: [B × 64] × [64 × n_coarse]
    let mut cell_scores = vec![0.0f32; bsz * n_coarse];
    sgemm_mrl_scores(
        &batch_mrl,
        bsz,
        &coarse.coarse_centroids,
        n_coarse,
        &mut cell_scores,
    );

    let dot_fn = resolve_dot_full();
    let fine_cap = probe.saturating_mul(OMEANS_CENTROIDS_PER_CELL + 8);
    (0..bsz)
        .into_par_iter()
        .map_init(
            || {
                (
                    Vec::<(f32, usize)>::with_capacity(n_coarse),
                    Vec::<(f32, usize)>::with_capacity(fine_cap),
                )
            },
            |(cells, fine), i| {
                cells.clear();
                let cs_row = &cell_scores[i * n_coarse..(i + 1) * n_coarse];
                cells.extend((0..n_coarse).map(|c| (cs_row[c], c)));
                if probe < n_coarse {
                    cells.select_nth_unstable_by(probe, |a, b| b.0.total_cmp(&a.0));
                }
                cells.truncate(probe);

                // Stage B: score CSR-contiguous member MRL prefixes (gather-free,
                // sequential reads — faster than tiny 1×Mc SGEMMs at Mc≈128).
                let q_mrl = &batch_mrl[i * MRL_CENTROID_DIMS..(i + 1) * MRL_CENTROID_DIMS];
                fine.clear();
                for &(_, cell) in cells.iter() {
                    let members = coarse.cell_members(cell);
                    let n_mem = members.len();
                    if n_mem == 0 {
                        continue;
                    }
                    if use_packed {
                        let mem_mrl = coarse.cell_members_mrl(cell);
                        for (k, &cid) in members.iter().enumerate() {
                            let ip = dot_fn(
                                q_mrl,
                                &mem_mrl[k * MRL_CENTROID_DIMS..(k + 1) * MRL_CENTROID_DIMS],
                                MRL_CENTROID_DIMS,
                            );
                            fine.push((ip, cid as usize));
                        }
                    } else {
                        for &cid in members {
                            let c = cid as usize;
                            let ip = dot_fn(
                                q_mrl,
                                &centroids_mrl[c * MRL_CENTROID_DIMS..(c + 1) * MRL_CENTROID_DIMS],
                                MRL_CENTROID_DIMS,
                            );
                            fine.push((ip, c));
                        }
                    }
                }
                if fine.is_empty() {
                    return 0;
                }
                let k = m_refine.min(fine.len());
                if k < fine.len() {
                    fine.select_nth_unstable_by(k, |a, b| b.0.total_cmp(&a.0));
                }

                // Stage C: exact full-d refine.
                let row = &batch_full[i * d..i * d + d];
                let mut best = fine[0].1;
                let mut best_ip = f32::NEG_INFINITY;
                for &(_, c) in fine.iter().take(k) {
                    let ip = dot_fn(row, &centroids[c * d..c * d + d], d);
                    if ip > best_ip {
                        best_ip = ip;
                        best = c;
                    }
                }
                best as u16
            },
        )
        .collect()
}

#[allow(clippy::too_many_arguments)]
pub(super) fn assign_all_auto<'a, F>(
    rows: &F,
    n_rows: usize,
    d: usize,
    centroids: &[f32],
    centroids_mrl: &[f32],
    nlist: usize,
    omeans: Option<&OMeansCoarse>,
    probe_cells: usize,
) -> Vec<u16>
where
    F: Sync + Fn(usize) -> &'a [f32],
{
    let batch = ASSIGN_BATCH;
    let mut out = vec![0u16; n_rows];
    out.par_chunks_mut(batch)
        .enumerate()
        .for_each(|(chunk_i, chunk)| {
            let start = chunk_i * batch;
            let bsz = chunk.len();
            let mut batch_full = vec![0.0f32; bsz * d];
            for i in 0..bsz {
                let row = rows(start + i);
                batch_full[i * d..i * d + d].copy_from_slice(&row[..d]);
            }
            let assigns = assign_centroids_auto_batch(
                &batch_full,
                bsz,
                d,
                centroids,
                centroids_mrl,
                nlist,
                omeans,
                probe_cells,
            );
            chunk.copy_from_slice(&assigns);
        });
    out
}

/// Encode corpus rows packed by IVF assignment; stamp `coarse_cluster_id` + radius.
pub fn encode_ivf_packed<'a, F>(
    encoder: &dyn Encoder,
    rows: F,
    n_rows: usize,
    nlist: usize,
    cluster_dims: usize,
    seed: u64,
    default_source: u32,
) -> (Vec<PaxBlock64>, IvfIndex)
where
    F: Sync + Fn(usize) -> &'a [f32],
{
    encode_ivf_packed_with_opts(
        encoder,
        rows,
        n_rows,
        nlist,
        cluster_dims,
        seed,
        default_source,
        FitEmeansOpts::default(),
    )
}

/// Like [`encode_ivf_packed`], honoring caller-configured [`FitEmeansOpts`].
#[allow(clippy::too_many_arguments)]
pub fn encode_ivf_packed_with_opts<'a, F>(
    encoder: &dyn Encoder,
    rows: F,
    n_rows: usize,
    nlist: usize,
    cluster_dims: usize,
    seed: u64,
    default_source: u32,
    opts: FitEmeansOpts,
) -> (Vec<PaxBlock64>, IvfIndex)
where
    F: Sync + Fn(usize) -> &'a [f32],
{
    encode_ivf_packed_with_meta_and_opts(
        encoder,
        rows,
        n_rows,
        nlist,
        cluster_dims,
        seed,
        None,
        None,
        default_source,
        opts,
    )
}

/// Like [`encode_ivf_packed_with_opts`], preserving optional per-row `timestamps` and
/// `sources` (`source_mask`, e.g., `Text | Image | Audio`) inside encoded `PaxBlock64` headers.
#[allow(clippy::too_many_arguments)]
pub fn encode_ivf_packed_with_meta_and_opts<'a, F>(
    encoder: &dyn Encoder,
    rows: F,
    n_rows: usize,
    nlist: usize,
    cluster_dims: usize,
    seed: u64,
    timestamps: Option<&[u32]>,
    sources: Option<&[u32]>,
    default_source: u32,
    opts: FitEmeansOpts,
) -> (Vec<PaxBlock64>, IvfIndex)
where
    F: Sync + Fn(usize) -> &'a [f32],
{
    let row0 = rows(0);
    let d = cluster_dims
        .min(row0.len())
        .min(encoder.embed_dims())
        .max(1);
    assert!(
        d >= MRL_CENTROID_DIMS,
        "IVF cluster_dims {d} < mandatory MRL {MRL_CENTROID_DIMS}"
    );
    eprintln!("IVF e-means fit: nlist={nlist} dims={d} n_rows={n_rows} …");
    let fit = fit_emeans_assign_opts(&rows, n_rows, nlist, d, seed, opts);
    let nlist = fit.centroids.len() / d;
    let centroids = fit.centroids;
    let centroids_mrl = fit.centroids_mrl;
    let assign = fit.assignments;
    let pass1_secs = fit.pass1_secs;
    let omeans = fit.omeans;

    let mut buckets: Vec<Vec<u32>> = vec![Vec::new(); nlist];
    for (i, &c) in assign.iter().enumerate() {
        buckets[c as usize].push(i as u32);
    }

    // Parallelize per-cluster block encoding across Rayon workers, preserving exact cluster order.
    let per_cluster: Vec<(Vec<PaxBlock64>, Vec<u32>, f32, u64)> = buckets
        .par_iter()
        .enumerate()
        .map(|(c, bucket)| {
            let n_blk = bucket.len().div_ceil(VECTORS_PER_BLOCK);
            let mut c_blocks = Vec::with_capacity(n_blk);
            let mut c_perm = Vec::with_capacity(n_blk * VECTORS_PER_BLOCK);
            let mut max_r2 = 0.0f32;
            let mut c_active = 0u64;
            let cbase = c * d;
            let mut refs: Vec<&[f32]> = Vec::with_capacity(VECTORS_PER_BLOCK);
            let mut ts: Vec<u32> = Vec::with_capacity(VECTORS_PER_BLOCK);
            let mut src: Vec<u32> = Vec::with_capacity(VECTORS_PER_BLOCK);
            for chunk in bucket.chunks(VECTORS_PER_BLOCK) {
                refs.clear();
                ts.clear();
                src.clear();
                let mut slot_rows = [u32::MAX; VECTORS_PER_BLOCK];
                for (s, &ri) in chunk.iter().enumerate() {
                    let row = rows(ri as usize);
                    let mut r2 = 0.0f32;
                    for i in 0..d {
                        let diff = row[i] - centroids[cbase + i];
                        r2 += diff * diff;
                    }
                    max_r2 = max_r2.max(r2);
                    refs.push(row);
                    ts.push(
                        timestamps
                            .and_then(|v| v.get(ri as usize))
                            .copied()
                            .unwrap_or(ri),
                    );
                    src.push(
                        sources
                            .and_then(|v| v.get(ri as usize))
                            .copied()
                            .unwrap_or(default_source),
                    );
                    slot_rows[s] = ri;
                }
                let mut block = encoder.encode_block(&refs, &ts, &src);
                block.header.coarse_cluster_id = c as u16;
                let radius = max_r2.sqrt();
                block.header.reserved_a[0..4].copy_from_slice(&radius.to_le_bytes());
                block.recompute_crc();
                c_active += block.active_count() as u64;
                c_blocks.push(block);
                c_perm.extend_from_slice(&slot_rows);
            }
            (c_blocks, c_perm, max_r2.sqrt(), c_active)
        })
        .collect();

    let total_blocks: usize = per_cluster.iter().map(|(b, _, _, _)| b.len()).sum();
    let mut blocks = Vec::with_capacity(total_blocks);
    let mut row_perm: Vec<u32> = Vec::with_capacity(total_blocks * VECTORS_PER_BLOCK);
    let mut cluster_ranges = Vec::with_capacity(nlist);
    let mut cluster_radius = Vec::with_capacity(nlist);
    let mut active_sum = 0u64;
    for (c_blocks, c_perm, radius, c_active) in per_cluster {
        let start_block = blocks.len() as u32;
        blocks.extend(c_blocks);
        row_perm.extend(c_perm);
        cluster_ranges.push((start_block, blocks.len() as u32));
        cluster_radius.push(radius);
        active_sum += c_active;
    }
    let block_count = blocks.len() as u64;

    let active_per_block = if block_count > 0 {
        active_sum as f64 / block_count as f64
    } else {
        0.0
    };

    eprintln!(
        "IVF packed: {} blocks, nlist={nlist}, avg_blocks/cluster={:.1}, active/block={:.2}, pass1={:.1}s",
        blocks.len(),
        blocks.len() as f64 / nlist.max(1) as f64,
        active_per_block,
        pass1_secs
    );

    (
        blocks,
        IvfIndex {
            nlist,
            cluster_dims: d,
            centroids,
            centroids_mrl,
            cluster_ranges,
            row_perm,
            cluster_radius,
            pass1_secs,
            active_per_block,
            omeans,
            next_id: n_rows as u64,
        },
    )
}
