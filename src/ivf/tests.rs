use super::*;

#[test]
fn emeans_separates_two_blobs() {
    let mut data = Vec::new();
    for _ in 0..50 {
        let mut a = vec![0.0f32; 64];
        a[0] = 1.0;
        data.push(a);
        let mut b = vec![0.0f32; 64];
        b[1] = 1.0;
        data.push(b);
    }
    let fit = fit_emeans_assign(|i| data[i].as_slice(), data.len(), 2, 64, 3, 7);
    assert_eq!(fit.centroids.len(), 2 * 64);
    assert_eq!(fit.centroids_mrl.len(), 2 * 64);
    let c0 = fit.assignments.iter().filter(|&&c| c == 0).count();
    let c1 = fit.assignments.iter().filter(|&&c| c == 1).count();
    assert!(c0 > 20 && c1 > 20, "c0={c0} c1={c1}");
}

#[test]
fn assign_batch_prefers_matching_prefix() {
    let nlist = 4;
    let d = 64;
    let mut centroids = vec![0.0f32; nlist * d];
    for c in 0..nlist {
        centroids[c * d + c] = 1.0;
        l2_normalize_inplace(&mut centroids[c * d..c * d + d]);
    }
    let mrl = extract_mrl_prefixes(&centroids, nlist, d);
    let mut batch = vec![0.0f32; 2 * d];
    batch[0] = 1.0; // → cluster 0
    batch[d + 2] = 1.0; // → cluster 2
    let a = assign_centroids_mrl_batch(&batch, 2, d, &centroids, &mrl, nlist);
    assert_eq!(a[0], 0);
    assert_eq!(a[1], 2);
}

#[test]
fn select_clusters_twostage_returns_nprobe() {
    let nlist = 300;
    let d = 64;
    let mut centroids = vec![0.0f32; nlist * d];
    for c in 0..nlist {
        centroids[c * d] = (c as f32).sin();
        centroids[c * d + 1] = (c as f32).cos();
        l2_normalize_inplace(&mut centroids[c * d..c * d + d]);
    }
    let centroids_mrl = extract_mrl_prefixes(&centroids, nlist, d);
    let ivf = IvfIndex {
        nlist,
        cluster_dims: d,
        centroids,
        centroids_mrl,
        cluster_ranges: (0..nlist as u32).map(|i| (i, i + 1)).collect(),
        row_perm: (0..nlist as u32).collect(),
        cluster_radius: vec![0.0; nlist],
        pass1_secs: 0.0,
        active_per_block: 64.0,
        omeans: None,
        next_id: nlist as u64,
    };
    let mut q = vec![0.0f32; d];
    q[0] = 1.0;
    let sel = ivf.select_clusters(&q, 8);
    assert_eq!(sel.len(), 8);
}

#[test]
fn select_clusters_returns_nprobe() {
    let ivf = IvfIndex {
        nlist: 4,
        cluster_dims: 64,
        centroids: {
            let mut c = vec![0.0f32; 4 * 64];
            c[0] = 1.0;
            c[64 + 1] = 1.0;
            c[128] = -1.0;
            c[192 + 1] = -1.0;
            for i in 0..4 {
                l2_normalize_inplace(&mut c[i * 64..(i + 1) * 64]);
            }
            c
        },
        centroids_mrl: Vec::new(),
        cluster_ranges: vec![(0, 1), (1, 2), (2, 3), (3, 4)],
        row_perm: (0..4).collect(),
        cluster_radius: vec![0.0; 4],
        pass1_secs: 0.0,
        active_per_block: 1.0,
        omeans: None,
        next_id: 4,
    };
    let mut ivf = ivf;
    ivf.ensure_mrl_prefix();
    let mut q = vec![0.0f32; 64];
    q[0] = 0.9;
    q[1] = 0.1;
    let sel = ivf.select_clusters(&q, 2);
    assert_eq!(sel.len(), 2);
    assert_eq!(sel[0], 0);
}

#[test]
fn hyperparams_reasonable_for_1m_1024() {
    let (b, a) = emeans_hyperparams(1_000_000, 1024, 3);
    assert!(b >= 256, "B={b}");
    assert!(a > 0.0 && a <= 1.0, "alpha0={a}");
}

fn synthetic_centroids(nlist: usize, d: usize, seed: u64) -> (Vec<f32>, Vec<f32>) {
    // Hierarchical: n_coarse hubs + noisy children — matches o-means coarse geometry.
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let n_coarse = omeans_n_coarse(nlist);
    let mut hubs = vec![0.0f32; n_coarse * d];
    for c in 0..n_coarse {
        let base = c * d;
        for j in 0..d {
            hubs[base + j] = rng.gen::<f32>() * 2.0 - 1.0;
        }
        l2_normalize_inplace(&mut hubs[base..base + d]);
    }
    let mut centroids = vec![0.0f32; nlist * d];
    for c in 0..nlist {
        let hub = c % n_coarse;
        let base = c * d;
        let hbase = hub * d;
        for j in 0..d {
            centroids[base + j] = hubs[hbase + j] + 0.05 * (rng.gen::<f32>() * 2.0 - 1.0);
        }
        l2_normalize_inplace(&mut centroids[base..base + d]);
    }
    let mrl = extract_mrl_prefixes(&centroids, nlist, d);
    (centroids, mrl)
}

fn synthetic_queries_near_centroids(
    centroids: &[f32],
    nlist: usize,
    d: usize,
    n: usize,
    seed: u64,
) -> Vec<f32> {
    // Pass-2-like vectors: near some centroid (not uniform on the sphere).
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut out = vec![0.0f32; n * d];
    for i in 0..n {
        let c = rng.gen_range(0..nlist);
        let base = i * d;
        let cbase = c * d;
        for j in 0..d {
            out[base + j] = centroids[cbase + j] + 0.08 * (rng.gen::<f32>() * 2.0 - 1.0);
        }
        l2_normalize_inplace(&mut out[base..base + d]);
    }
    out
}

fn agreement_rate(flat: &[u16], omeans: &[u16]) -> f64 {
    assert_eq!(flat.len(), omeans.len());
    let agree = flat
        .iter()
        .zip(omeans.iter())
        .filter(|(a, b)| a == b)
        .count();
    agree as f64 / flat.len() as f64
}

#[test]
fn omeans_n_coarse_for_16384() {
    assert_eq!(omeans_n_coarse(16_384), 128);
    assert_eq!(omeans_n_coarse(4_096), 32);
    assert_eq!(omeans_n_coarse(2_000), 16);
}

#[test]
fn omeans_agreement_vs_flat_k4096() {
    let nlist = 4_096;
    let d = 768;
    let nq = 2_048;
    let (centroids, mrl) = synthetic_centroids(nlist, d, 11);
    let coarse = build_omeans_coarse(&mrl, nlist, 22);
    assert!(coarse.is_valid(nlist));
    let queries = synthetic_queries_near_centroids(&centroids, nlist, d, nq, 33);
    let flat = assign_centroids_mrl_batch(&queries, nq, d, &centroids, &mrl, nlist);
    let om = assign_centroids_omeans_batch(
        &queries,
        nq,
        d,
        &centroids,
        &mrl,
        nlist,
        &coarse,
        OMEANS_PROBE_CELLS,
    );
    let rate = agreement_rate(&flat, &om);
    assert!(
        rate >= 0.98,
        "o-means agreement {rate:.4} < 0.98 at k={nlist}"
    );
}

#[test]
fn omeans_agreement_vs_flat_k16384() {
    let nlist = 16_384;
    let d = 768;
    let nq = 2_048;
    let (centroids, mrl) = synthetic_centroids(nlist, d, 44);
    let coarse = build_omeans_coarse(&mrl, nlist, 55);
    assert_eq!(coarse.n_coarse, 128);
    let queries = synthetic_queries_near_centroids(&centroids, nlist, d, nq, 66);
    let flat = assign_centroids_mrl_batch(&queries, nq, d, &centroids, &mrl, nlist);
    let om = assign_centroids_omeans_batch(
        &queries,
        nq,
        d,
        &centroids,
        &mrl,
        nlist,
        &coarse,
        OMEANS_PROBE_CELLS,
    );
    let rate = agreement_rate(&flat, &om);
    assert!(
        rate >= 0.98,
        "o-means agreement {rate:.4} < 0.98 at k={nlist}"
    );
}

#[test]
fn omeans_threshold_keeps_flat_at_nlist_1024() {
    // nlist=1024 <= 2048 → auto path must stay flat MRL (bit-exact).
    let nlist = 1_024;
    let d = 64;
    let nq = 256;
    let (centroids, mrl) = synthetic_centroids(nlist, d, 77);
    let coarse = build_omeans_coarse(&mrl, nlist, 88);
    let queries = synthetic_queries_near_centroids(&centroids, nlist, d, nq, 99);
    let flat = assign_centroids_mrl_batch(&queries, nq, d, &centroids, &mrl, nlist);
    let auto = assign_centroids_auto_batch(
        &queries,
        nq,
        d,
        &centroids,
        &mrl,
        nlist,
        Some(&coarse),
        OMEANS_PROBE_CELLS,
    );
    assert_eq!(flat, auto);
}

#[test]
fn select_clusters_omeans_returns_nprobe() {
    let nlist = 4_096;
    let d = 64;
    let (centroids, centroids_mrl) = synthetic_centroids(nlist, d, 101);
    let omeans = Some(build_omeans_coarse(&centroids_mrl, nlist, 102));
    let ivf = IvfIndex {
        nlist,
        cluster_dims: d,
        centroids,
        centroids_mrl,
        cluster_ranges: (0..nlist as u32).map(|i| (i, i + 1)).collect(),
        row_perm: (0..nlist as u32).collect(),
        cluster_radius: vec![0.0; nlist],
        pass1_secs: 0.0,
        active_per_block: 64.0,
        omeans,
        next_id: nlist as u64,
    };
    assert!(ivf.uses_omeans());
    let mut q = vec![0.0f32; d];
    q[0] = 1.0;
    let sel = ivf.select_clusters(&q, 64);
    assert_eq!(sel.len(), 64);
}

#[test]
fn select_clusters_uses_cluster_dims_stride_for_prefix_query() {
    let nlist = 8;
    let cluster_dims = 256;
    let mut centroids = vec![0.0f32; nlist * cluster_dims];
    for c in 0..nlist {
        // Put distinct orthogonal unit spikes in dims 0..8 of each 256-d centroid.
        centroids[c * cluster_dims + c] = 1.0;
    }
    let centroids_mrl = extract_mrl_prefixes(&centroids, nlist, cluster_dims);
    let ivf = IvfIndex {
        nlist,
        cluster_dims,
        centroids,
        centroids_mrl,
        cluster_ranges: (0..nlist as u32).map(|i| (i, i + 1)).collect(),
        row_perm: (0..nlist as u32).collect(),
        cluster_radius: vec![0.0; nlist],
        pass1_secs: 0.0,
        active_per_block: 1.0,
        omeans: None,
        next_id: nlist as u64,
    };
    // Query with only 128 dims (< cluster_dims=256) matching centroid 5.
    let mut q = vec![0.0f32; 128];
    q[5] = 1.0;
    let sel = ivf.select_clusters(&q, 1);
    assert_eq!(sel, vec![5]);
}
