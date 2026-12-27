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
            LiveIvfIndex::create_bootstrap(dir.path(), unit_cfg(dims), eden.clone(), rot).unwrap();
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
        res.hits[0].0,
        3,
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
fn bootstrap_delta_rescoring_uses_exact_fp32_and_truncates_top_k() {
    let dir = tempdir().unwrap();
    let dims = 384;
    let eden = EdenFit::default_prefix(1);
    let mut cfg = unit_cfg(dims);
    cfg.stage2_rerank = true;
    cfg.stage2_top_k = 5;

    let mut live =
        LiveIvfIndex::create_bootstrap(dir.path(), cfg, eden, test_orthogonal(dims)).unwrap();
    assert!(live.stage2.is_none());
    assert_eq!(live.ivf.nlist, 0);

    // Insert 80 rows (1 sealed 64-row delta block + 16-row open delta block), including
    // fine-grained angular perturbations around query vector `q` that 4-bit prefix alone
    // cannot order exactly.
    let q = rand_emb(dims, 12_000);
    let mut corpus = Vec::with_capacity(80);
    for i in 0..76u64 {
        let e = rand_emb(dims, 12_100 + i);
        live.insert_vector(&e, i as u32, source::DOC).unwrap();
        corpus.push(e);
    }
    // Append 4 closely spaced high-similarity neighbors in the open partial delta block
    // whose differences live strictly in tail dimensions (dims 256..384).
    let tail_noise_a = rand_emb(dims, 12_901);
    let tail_noise_b = rand_emb(dims, 12_902);
    for &alpha in &[0.94_f32, 0.985, 0.96, 0.995] {
        let mut v = q.clone();
        for d in 256..dims {
            v[d] = alpha * q[d] + (1.0 - alpha) * (tail_noise_a[d] - tail_noise_b[d]) * 4.0;
        }
        let norm = v.iter().map(|&x| x * x).sum::<f32>().sqrt();
        for x in &mut v {
            *x /= norm;
        }
        live.insert_vector(&v, 99, source::DOC).unwrap();
        corpus.push(v);
    }
    live.sync_delta().unwrap();

    let mut expected: Vec<(usize, f32)> = corpus
        .iter()
        .enumerate()
        .map(|(id, emb)| (id, crate::embed::dot(&q, emb)))
        .collect();
    expected.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    let res = live.query_vector_scored(&q, 1, 80, 5).unwrap();
    assert_eq!(res.hits.len(), 5, "must truncate to stage2_top_k=5");
    assert!(res.stage2_ms >= 0.0);
    for (rank, &(got_id, got_sc)) in res.hits.iter().enumerate() {
        let (exp_id, exp_sc) = expected[rank];
        assert_eq!(got_id, exp_id, "rank {rank} id mismatch");
        assert!(
            (got_sc - exp_sc).abs() < 1e-5,
            "rank {rank} score {got_sc} != exact FP32 dot {exp_sc}"
        );
    }
}

#[test]
fn row_predicate_filters_across_ivf_and_delta_rows() {
    let dir = tempdir().unwrap();
    let dims = 384;
    let eden = EdenFit::default_prefix(1);
    let mut cfg = unit_cfg(dims);
    cfg.ivf_nlist = Some(16);
    cfg.ivf_nprobe = Some(16);
    cfg.stage2_rerank = true;
    cfg.stage2_dims = Some(dims);

    let mut live =
        LiveIvfIndex::create_bootstrap(dir.path(), cfg, eden, test_orthogonal(dims)).unwrap();
    let mut corpus = Vec::new();
    for i in 0..64u64 {
        let e = rand_emb(dims, 13_000 + i);
        live.insert_vector(&e, 100 + i as u32, source::DOC).unwrap();
        corpus.push(e);
    }
    live.build_ivf(16, 1).unwrap();

    // Add 70 delta rows (64 sealed + 6 open) so all 3 storage tiers are exercised.
    for i in 64..134u64 {
        let e = rand_emb(dims, 13_000 + i);
        live.insert_vector(&e, 100 + i as u32, source::DOC).unwrap();
        corpus.push(e);
    }

    // Query using non-matching row 0 with a small shortlist (16) and selective predicate
    // `id % 29 == 7 || id == 130` (matches IDs 7 & 36 in IVF, IDs 65, 94 & 123 in sealed
    // delta, and ID 130 in open delta).
    let q = &corpus[0];
    let pred = |id: usize| id % 29 == 7 || id == 130;
    let res = live
        .query_vector_scored_with_predicate(q, 16, 16, 10, BlockFilter::default(), Some(pred))
        .unwrap();
    assert_eq!(
        res.hits.len(),
        6,
        "all 6 matching rows across IVF + sealed delta + open delta must be returned"
    );
    let returned_ids: HashSet<usize> = res.hits.iter().map(|&(id, _)| id).collect();
    assert_eq!(returned_ids, HashSet::from([7, 36, 65, 94, 123, 130]));
    assert!(res.hits.windows(2).all(|w| w[0].1 >= w[1].1));

    // `predicate: None` must match `query_vector_scored_filtered` identically.
    let unfiltered = live
        .query_vector_scored_filtered(q, 16, 64, 10, BlockFilter::default())
        .unwrap();
    let none_pred = live
        .query_vector_scored_with_predicate(
            q,
            16,
            64,
            10,
            BlockFilter::default(),
            None::<fn(usize) -> bool>,
        )
        .unwrap();
    assert_eq!(unfiltered.hits, none_pred.hits);
}

#[test]
fn prerotated_query_matches_unrotated_query_and_diagnostics_roundtrip_json() {
    let dir = tempdir().unwrap();
    let dims = 384;
    let eden = EdenFit::default_prefix(1);
    let mut cfg = unit_cfg(dims);
    cfg.ivf_nlist = Some(16);
    cfg.ivf_nprobe = Some(16);
    cfg.stage2_rerank = true;
    cfg.stage2_dims = Some(256);

    let mut live =
        LiveIvfIndex::create_bootstrap(dir.path(), cfg, eden, test_orthogonal(dims)).unwrap();
    let mut corpus = Vec::new();
    for i in 0..80u64 {
        let e = rand_emb(dims, 14_000 + i);
        let src = if i % 2 == 0 {
            source::CODE
        } else {
            source::DOC
        };
        live.insert_vector(&e, 500 + i as u32, src).unwrap();
        corpus.push(e);
        if i == 63 {
            live.build_ivf(16, 1).unwrap();
        }
    }

    let q = &corpus[12];
    let q_rot = live.rotation.rotate_query(q);
    let filter = BlockFilter {
        time_lo: Some(500),
        time_hi: Some(590),
        source_mask: Some(source::CODE),
    };

    let unrot_none = live
        .query_vector_scored_with_predicate(q, 16, 64, 10, filter, None::<fn(usize) -> bool>)
        .unwrap();
    let prerot_none = live
        .query_prerotated_scored_with_predicate(
            &q_rot,
            16,
            64,
            10,
            filter,
            None::<fn(usize) -> bool>,
        )
        .unwrap();
    assert_eq!(unrot_none.hits, prerot_none.hits);

    let pred = |id: usize| (id & 3) == 0;
    let unrot_pred = live
        .query_vector_scored_with_predicate(q, 16, 64, 10, filter, Some(pred))
        .unwrap();
    let prerot_pred = live
        .query_prerotated_scored_with_predicate(&q_rot, 16, 64, 10, filter, Some(pred))
        .unwrap();
    assert_eq!(unrot_pred.hits, prerot_pred.hits);
    assert!(prerot_pred.hits.iter().all(|&(id, _)| (id & 3) == 0));

    // Dimension mismatch on pre-rotated query returns a clean error instead of panicking.
    assert!(live
        .query_prerotated_scored_with_predicate(
            &q_rot[..64],
            16,
            64,
            10,
            BlockFilter::default(),
            None::<fn(usize) -> bool>,
        )
        .is_err());

    // Verify `QueryDiagnostics` and `StageCeiling` serde_json round-trip.
    let mut exact: Vec<(usize, f32)> = corpus
        .iter()
        .enumerate()
        .map(|(id, e)| (id, crate::embed::dot(q, e)))
        .collect();
    exact.sort_by(|a, b| b.1.total_cmp(&a.1));
    let gt: Vec<usize> = exact.iter().take(10).map(|&(id, _)| id).collect();

    let diag = live
        .explain_query_vector(q, 16, 64, 10, BlockFilter::default(), Some(&gt))
        .unwrap();
    let json = serde_json::to_string(&diag).unwrap();
    let decoded: QueryDiagnostics = serde_json::from_str(&json).unwrap();
    assert_eq!(decoded.probed_clusters, diag.probed_clusters);
    assert_eq!(decoded.blocks_scanned, diag.blocks_scanned);
    assert_eq!(
        decoded.vectors_in_probed_clusters,
        diag.vectors_in_probed_clusters
    );
    assert_eq!(decoded.shortlist_ids, diag.shortlist_ids);
    assert_eq!(decoded.final_hits, diag.final_hits);
    let c_orig = diag.ceiling.unwrap();
    let c_dec = decoded.ceiling.unwrap();
    assert_eq!(c_dec.k, c_orig.k);
    assert_eq!(c_dec.bottleneck(), c_orig.bottleneck());
    assert!((c_dec.recall_at_k - c_orig.recall_at_k).abs() < 1e-12);
}
