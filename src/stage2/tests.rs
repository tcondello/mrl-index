use super::*;
use crate::block::EMBED_DIMS_768;

fn unit_vec(i: usize) -> Vec<f32> {
    let mut v = vec![0.0f32; EMBED_DIMS_768];
    v[i % EMBED_DIMS_768] = 1.0;
    v
}

#[test]
fn bit4_roundtrip_prefers_matching_row() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("s2.bin");
    let rows: Vec<Vec<f32>> = (0..8).map(unit_vec).collect();
    let store = Stage2Store::build_from_f32(
        &path,
        |i| rows[i].as_slice(),
        8,
        EMBED_DIMS_768,
        Stage2Bits::Bit4,
    )
    .unwrap();
    let q = unit_vec(3);
    let top = store
        .rerank_top_k(&q, &(0..8).collect::<Vec<_>>(), 1)
        .unwrap();
    assert_eq!(top[0].0, 3);
    assert!(top[0].1 > 0.5, "score={}", top[0].1);
}

#[test]
fn bit2_bytes_per_vec() {
    assert_eq!(Stage2Bits::Bit2.bytes_per_vec(768), 2 + 192);
    assert_eq!(Stage2Bits::Bit4.bytes_per_vec(768), 2 + 384);
    assert_eq!(Stage2Bits::Bit8.bytes_per_vec(768), 4 + 768);
}

#[test]
fn bit8_roundtrip_and_bit_exact_across_io_modes() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("s2_int8.bin");
    let rows: Vec<Vec<f32>> = (0..64)
        .map(|r| {
            (0..EMBED_DIMS_768)
                .map(|d| (((r * 31 + d * 17) % 1000) as f32 / 500.0) - 1.0)
                .collect()
        })
        .collect();
    Stage2Store::build_from_f32(
        &path,
        |i| rows[i].as_slice(),
        64,
        EMBED_DIMS_768,
        Stage2Bits::Bit8,
    )
    .unwrap();
    let q = &rows[19];
    let ids: Vec<usize> = (0..64).collect();
    let modes = [
        Stage2IoMode::Mmap,
        Stage2IoMode::MmapPrefault,
        Stage2IoMode::ParallelPread,
        Stage2IoMode::IoUring,
    ];
    let mut baselines: Option<Vec<(usize, f32)>> = None;
    for mode in modes {
        let store = Stage2Store::open_with_mode(&path, mode, 0).unwrap();
        assert_eq!(store.io_mode(), mode);
        assert_eq!(store.meta().bits, Stage2Bits::Bit8);
        assert_eq!(store.bytes_per_vec(), 772);
        let top = store.rerank_top_k(q, &ids, 16).unwrap();
        assert_eq!(top[0].0, 19, "self-match must rank #1 under {mode:?}");
        let exact_self: f32 = q.iter().map(|x| x * x).sum();
        assert!(
            (top[0].1 - exact_self).abs() / exact_self < 0.01,
            "bit8 score {} too far from exact {}",
            top[0].1,
            exact_self
        );
        if let Some(ref base) = baselines {
            assert_eq!(top.len(), base.len());
            for (a, b) in top.iter().zip(base.iter()) {
                assert_eq!(a.0, b.0, "id mismatch under {mode:?}");
                assert_eq!(
                    a.1.to_bits(),
                    b.1.to_bits(),
                    "score bits mismatch under {mode:?}: {} vs {}",
                    a.1,
                    b.1
                );
            }
        } else {
            baselines = Some(top);
        }
    }
}

#[test]
fn stage2_dims_512_int8_roundtrip_and_full_query_scoring() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("s2_int8_512.bin");
    let rows: Vec<Vec<f32>> = (0..32)
        .map(|r| {
            (0..EMBED_DIMS_768)
                .map(|d| {
                    if d < 512 {
                        (((r * 29 + d * 13) % 700) as f32 / 350.0) - 1.0
                    } else {
                        0.0
                    }
                })
                .collect()
        })
        .collect();
    Stage2Store::build_from_f32_with_dims(
        &path,
        |i| rows[i].as_slice(),
        32,
        EMBED_DIMS_768,
        Some(512),
        Stage2QuantMode::Full4Bit,
        Stage2Bits::Bit8,
    )
    .unwrap();

    let store = Stage2Store::open_with_mode(&path, Stage2IoMode::ParallelPread, 0).unwrap();
    assert_eq!(store.stage2_dims(), 512);
    assert_eq!(store.meta().stage2_dims, 512);
    assert_eq!(store.bytes_per_vec(), 516);
    let ids: Vec<usize> = (0..32).collect();
    // Pass full 768-d query; Stage2Store auto-slices &query[..512]
    let top = store.rerank_top_k(&rows[11], &ids, 5).unwrap();
    assert_eq!(top[0].0, 11);

    // Out-of-range stage2_dims must be rejected
    assert!(Stage2Store::build_from_f32_with_dims(
        dir.path().join("bad_lo.bin"),
        |i| rows[i].as_slice(),
        32,
        EMBED_DIMS_768,
        Some(32),
        Stage2QuantMode::Full4Bit,
        Stage2Bits::Bit8,
    )
    .is_err());
    assert!(Stage2Store::build_from_f32_with_dims(
        dir.path().join("bad_hi.bin"),
        |i| rows[i].as_slice(),
        32,
        EMBED_DIMS_768,
        Some(1024),
        Stage2QuantMode::Full4Bit,
        Stage2Bits::Bit8,
    )
    .is_err());
}

#[test]
fn fp16_store_roundtrip_prefers_matching_row() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("corpus.f16");
    let rows: Vec<Vec<f32>> = (0..16)
        .map(|r| {
            (0..EMBED_DIMS_768)
                .map(|d| (((r * 23 + d * 13) % 500) as f32 / 250.0) - 1.0)
                .collect()
        })
        .collect();
    let mut raw = Vec::with_capacity(16 * EMBED_DIMS_768 * 2);
    for row in &rows {
        for &x in row {
            raw.extend_from_slice(&f16::from_f32(x).to_le_bytes());
        }
    }
    std::fs::write(&path, &raw).unwrap();
    let store = Stage2Fp16Store::open(&path, EMBED_DIMS_768).unwrap();
    assert_eq!(store.n(), 16);
    assert_eq!(store.bytes_per_vec(), 1536);
    let ids: Vec<usize> = (0..16).collect();
    let top = store.rerank_top_k(&rows[7], &ids, 5).unwrap();
    assert_eq!(top[0].0, 7);
}

#[test]
fn open_roundtrip_meta() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("s2.bin");
    let rows: Vec<Vec<f32>> = (0..4).map(unit_vec).collect();
    Stage2Store::build_from_f32(
        &path,
        |i| rows[i].as_slice(),
        4,
        EMBED_DIMS_768,
        Stage2Bits::Bit4,
    )
    .unwrap();
    let store = Stage2Store::open(&path).unwrap();
    assert_eq!(store.meta().n, 4);
    assert_eq!(store.meta().bits, Stage2Bits::Bit4);
    assert_eq!(store.bytes_per_vec(), 386);
}

#[test]
fn bit_exact_scores_across_io_modes() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("s2.bin");
    let rows: Vec<Vec<f32>> = (0..64).map(unit_vec).collect();
    Stage2Store::build_from_f32(
        &path,
        |i| rows[i].as_slice(),
        64,
        EMBED_DIMS_768,
        Stage2Bits::Bit4,
    )
    .unwrap();
    let q = unit_vec(17);
    let ids: Vec<usize> = (0..64).collect();
    let modes = [
        Stage2IoMode::Mmap,
        Stage2IoMode::MmapPrefault,
        Stage2IoMode::ParallelPread,
        Stage2IoMode::IoUring,
    ];
    let mut baselines: Option<Vec<(usize, f32)>> = None;
    for mode in modes {
        let store = Stage2Store::open_with_mode(&path, mode, 0).unwrap();
        assert_eq!(store.io_mode(), mode);
        let top = store.rerank_top_k(&q, &ids, 16).unwrap();
        if let Some(ref base) = baselines {
            assert_eq!(top.len(), base.len());
            for (a, b) in top.iter().zip(base.iter()) {
                assert_eq!(a.0, b.0, "id mismatch under {mode:?}");
                assert_eq!(
                    a.1.to_bits(),
                    b.1.to_bits(),
                    "score bits mismatch under {mode:?}: {} vs {}",
                    a.1,
                    b.1
                );
            }
        } else {
            baselines = Some(top);
        }
    }
}

#[test]
fn auto_resolves_by_file_size() {
    assert_eq!(
        Stage2Store::resolve_mode(Stage2IoMode::Auto, 100, 2 << 30),
        Stage2IoMode::MmapPrefault
    );
    assert_eq!(
        Stage2Store::resolve_mode(Stage2IoMode::Auto, (2 << 30) + 1, 2 << 30),
        Stage2IoMode::ParallelPread
    );
}

#[test]
fn residual_bytes_per_vec() {
    assert_eq!(
        Stage2QuantMode::Residual4Bit.bytes_per_vec(768, Stage2Bits::Bit4),
        354
    );
    assert_eq!(
        Stage2QuantMode::Residual2Bit.bytes_per_vec(768, Stage2Bits::Bit2),
        178
    );
    assert!(Stage2QuantMode::Residual4Bit.bytes_per_vec(768, Stage2Bits::Bit4) <= 356);
}

#[test]
fn residual_bit_exact_across_io_modes() {
    for mode_q in [Stage2QuantMode::Residual4Bit, Stage2QuantMode::Residual2Bit] {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("s2_res.bin");
        let rows: Vec<Vec<f32>> = (0..64).map(unit_vec).collect();
        Stage2Store::build_from_f32_quant(
            &path,
            |i| rows[i].as_slice(),
            64,
            EMBED_DIMS_768,
            mode_q,
        )
        .unwrap();
        let q = unit_vec(17);
        let pairs: Vec<(usize, f32)> = (0..64).map(|i| (i, 0.123 * i as f32)).collect();
        let io_modes = [
            Stage2IoMode::Mmap,
            Stage2IoMode::MmapPrefault,
            Stage2IoMode::ParallelPread,
        ];
        let mut baselines: Option<Vec<(usize, f32)>> = None;
        for io in io_modes {
            let store = Stage2Store::open_with_mode(&path, io, 0).unwrap();
            assert_eq!(store.meta().quant_mode, mode_q);
            let top = store.rerank_top_k_with_prefix(&q, &pairs, 16).unwrap();
            if let Some(ref base) = baselines {
                assert_eq!(top.len(), base.len());
                for (a, b) in top.iter().zip(base.iter()) {
                    assert_eq!(a.0, b.0, "id mismatch {mode_q:?}/{io:?}");
                    assert_eq!(
                        a.1.to_bits(),
                        b.1.to_bits(),
                        "score bits mismatch {mode_q:?}/{io:?}"
                    );
                }
            } else {
                baselines = Some(top);
            }
        }
    }
}

#[test]
fn append_rows_overwrites_orphaned_trailing_bytes() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("s2_append_seek.bin");
    let rows: Vec<Vec<f32>> = (0..20).map(unit_vec).collect();
    Stage2Store::build_from_f32(
        &path,
        |i| rows[i].as_slice(),
        16,
        EMBED_DIMS_768,
        Stage2Bits::Bit8,
    )
    .unwrap();

    // Simulate a crash mid-append that left 200 garbage bytes past `64 + 16 * bpv`
    // without updating header `n`.
    {
        let mut f = OpenOptions::new().append(true).open(&path).unwrap();
        f.write_all(&[0xABu8; 200]).unwrap();
        f.sync_all().unwrap();
    }

    let mut store = Stage2Store::open(&path).unwrap();
    assert_eq!(store.meta().n, 16);
    store
        .append_rows(|i| rows[16 + i].as_slice(), 4, Stage2Bits::Bit8)
        .unwrap();
    assert_eq!(store.meta().n, 20);

    let expected_len = STAGE2_HEADER_BYTES as u64 + 20 * store.meta().bytes_per_vec as u64;
    assert_eq!(std::fs::metadata(&path).unwrap().len(), expected_len);

    // Every newly appended row must score ~1.0 against itself (no offset shift).
    for idx in 16..20 {
        let top = store
            .rerank_top_k(&rows[idx], &(0..20).collect::<Vec<_>>(), 1)
            .unwrap();
        assert_eq!(top[0].0, idx, "row {idx} misaligned after append");
        assert!(
            (top[0].1 - 1.0).abs() < 0.03,
            "row {idx} score={} expected ~1.0",
            top[0].1
        );
    }
}

#[test]
fn stage2_v3_page_aligned_zero_split_reads_and_parity() {
    let dir = tempfile::tempdir().unwrap();
    let path_builder = dir.path().join("s2_v3_build.bin");
    let path_writer = dir.path().join("s2_v3_writer.bin");
    let n = 40;
    let dims = STAGE2_V3_BIT8_512B_DIMS; // 508 dims + 4B header = exact 512 B/vec (8 per 4 KiB page)
    let rows: Vec<Vec<f32>> = (0..n + 8)
        .map(|i| {
            let mut v = unit_vec(i);
            v.truncate(dims);
            let norm: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-12);
            for x in &mut v {
                *x /= norm;
            }
            v
        })
        .collect();

    // Build via Stage2Store::build_from_f32_v3_aligned
    let store = Stage2Store::build_from_f32_v3_aligned(
        &path_builder,
        |i| rows[i].as_slice(),
        n,
        dims,
        Stage2QuantMode::Full4Bit,
        Stage2Bits::Bit8,
    )
    .unwrap();
    assert_eq!(store.meta().version, STAGE2_VERSION_V3);
    assert_eq!(store.meta().data_offset, STAGE2_V3_HEADER_BYTES);
    assert_eq!(store.meta().bytes_per_vec, 512);
    assert!(store.meta().is_page_aligned());

    // Verify zero rows cross a 4 KiB page boundary.
    for r in 0..n {
        let start = store.row_offset(r);
        let end = start + store.meta().bytes_per_vec as u64 - 1;
        assert_eq!(start / 4096, end / 4096, "row {r} crossed 4 KiB page");
    }

    // Build identical file via streaming Stage2Writer::create_v3_aligned
    let mut flat = Vec::with_capacity(n * dims);
    for row in &rows[..n] {
        flat.extend_from_slice(row);
    }
    let mut writer = Stage2Writer::create_v3_aligned(
        &path_writer,
        n,
        dims,
        Stage2QuantMode::Full4Bit,
        Stage2Bits::Bit8,
    )
    .unwrap();
    writer.write_batch(&flat, n, dims).unwrap();
    let wmeta = writer.finish().unwrap();
    assert_eq!(wmeta.version, STAGE2_VERSION_V3);
    assert_eq!(wmeta.bytes_per_vec, 512);
    assert_eq!(
        std::fs::read(&path_builder).unwrap(),
        std::fs::read(&path_writer).unwrap(),
        "Stage2Store and Stage2Writer v3 outputs must be byte-identical"
    );

    // Verify Mmap vs ParallelPread bit-exact parity
    let s_mmap = Stage2Store::open_with_mode(&path_builder, Stage2IoMode::Mmap, 0).unwrap();
    let s_pread =
        Stage2Store::open_with_mode(&path_builder, Stage2IoMode::ParallelPread, 0).unwrap();
    let ids: Vec<usize> = (0..n).collect();
    let q = &rows[7];
    let r_mmap = s_mmap.rerank_top_k(q, &ids, 10).unwrap();
    let r_pread = s_pread.rerank_top_k(q, &ids, 10).unwrap();
    assert_eq!(r_mmap[0].0, 7);
    assert!((r_mmap[0].1 - 1.0).abs() < 0.02);
    assert_eq!(r_mmap.len(), r_pread.len());
    for (a, b) in r_mmap.iter().zip(&r_pread) {
        assert_eq!(a.0, b.0);
        assert_eq!(a.1.to_bits(), b.1.to_bits());
    }

    // Verify append_rows preserves 4 KiB alignment and exact scoring
    let mut s_mut =
        Stage2Store::open_with_mode(&path_builder, Stage2IoMode::ParallelPread, 0).unwrap();
    s_mut
        .append_rows(|i| rows[n + i].as_slice(), 8, Stage2Bits::Bit8)
        .unwrap();
    assert_eq!(s_mut.meta().n, n + 8);
    assert_eq!(
        std::fs::metadata(&path_builder).unwrap().len(),
        STAGE2_V3_HEADER_BYTES as u64 + ((n + 8) * 512) as u64
    );
    let top_new = s_mut
        .rerank_top_k(&rows[n + 5], &(0..n + 8).collect::<Vec<_>>(), 1)
        .unwrap();
    assert_eq!(top_new[0].0, n + 5);
    assert!((top_new[0].1 - 1.0).abs() < 0.02);
}

#[test]
fn bit8_simd_matches_scalar_across_aligned_and_unaligned_dims() {
    for dims in [64usize, 256, 384, 508, 512, 640, 768, 773] {
        let q: Vec<f32> = (0..dims)
            .map(|i| (((i * 37 + 11) % 997) as f32 / 498.5) - 1.0)
            .collect();
        let codes: Vec<u8> = (0..dims).map(|i| ((i * 73 + 19) % 256) as u8).collect();
        let qsum: f32 = q.iter().copied().sum();
        let min_val = -0.35f32;
        let scale = 0.0028f32;

        let ref_dot = dot_f32_u8_scalar(&q, &codes);
        let ref_score = min_val * qsum + scale * ref_dot;
        let dispatched = score_bit8_with_qsum(&q, &codes, min_val, scale, qsum);
        let tol = 1e-5 * ref_score.abs().max(1.0);
        assert!(
            (dispatched - ref_score).abs() <= tol,
            "dims={dims}: dispatched={dispatched} ref={ref_score} diff={}",
            (dispatched - ref_score).abs()
        );

        #[cfg(target_arch = "x86_64")]
        {
            if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
                // SAFETY: The branch confirmed AVX2 and FMA support. `q` and `codes` are
                // initialized vectors of equal length `dims`, so every vector and scalar
                // read below `q.len()` is in bounds.
                let avx2 = unsafe { dot_f32_u8_avx2(&q, &codes) };
                let dtol = 1e-5 * ref_dot.abs().max(1.0);
                assert!(
                    (avx2 - ref_dot).abs() <= dtol,
                    "dims={dims}: avx2={avx2} scalar={ref_dot}"
                );
            }
            if is_x86_feature_detected!("avx512f") {
                // SAFETY: The branch confirmed AVX-512F support. `q` and `codes` are
                // initialized vectors of equal length `dims`, so every vector and scalar
                // read below `q.len()` is in bounds.
                let avx512 = unsafe { dot_f32_u8_avx512(&q, &codes) };
                let dtol = 1e-5 * ref_dot.abs().max(1.0);
                assert!(
                    (avx512 - ref_dot).abs() <= dtol,
                    "dims={dims}: avx512={avx512} scalar={ref_dot}"
                );
            }
        }
    }
}
