use super::*;
use crate::quantize::{encode_block, encode_block_with_fit};
use crate::StrataDepth;
use std::collections::HashSet;

fn l2_normalize(v: &mut [f32]) {
    let n = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-12);
    for x in v.iter_mut() {
        *x /= n;
    }
}

fn synth_rows(seed: u32, n: usize, dims: usize) -> Vec<Vec<f32>> {
    let mut rows = Vec::with_capacity(n);
    for i in 0..n {
        let mut v = vec![0.0f32; dims];
        for d in 0..dims {
            let x = ((seed
                .wrapping_mul(1103515245)
                .wrapping_add(12345)
                .wrapping_add((i as u32).wrapping_mul(9973))
                .wrapping_add((d as u32).wrapping_mul(7919)))
                % 10_007) as f32
                / 5003.5
                - 1.0;
            v[d] = x;
        }
        l2_normalize(&mut v);
        rows.push(v);
    }
    rows
}

fn synth_block(seed: u32, n: usize, dims: usize) -> (PaxBlock64, Vec<Vec<f32>>) {
    let rows = synth_rows(seed, n, dims);
    let refs: Vec<&[f32]> = rows.iter().map(|r| r.as_slice()).collect();
    let ts: Vec<u32> = (0..n as u32).collect();
    let src: Vec<u32> = vec![1; n];
    let block = encode_block(&refs, &ts, &src, dims);
    (block, rows)
}

#[test]
fn default_kernel_stages_narrow_monotonically() {
    let dims = 768;
    let (block, rows) = synth_block(42, 64, dims);
    let plan = QueryPlan::from_query(&rows[0], dims);
    let cfg = EngineConfig::default();
    let tau = -1.0f32; // keep almost everything so stages still run
    let mut state = BlockScanState::new(!block.header.tombstone_mask);
    let ctx = BlockScanCtx {
        block: &block,
        plan: &plan,
        scan: cfg.scan_config(),
        tau,
        alpha: cfg.cs_tolerance,
    };

    stage_prefix_ip_and_cs_split(&ctx, &mut state);
    let after_prefix = state.survivors.count_ones();
    assert!(after_prefix > 0);

    stage_rabitq_ip(&ctx, &mut state);
    stage_cs_tail(&ctx, &mut state);
    let after_s1 = state.survivors.count_ones();
    assert!(after_s1 <= after_prefix);

    let before_s4 = state.survivors;
    stage_s4_abs_budget(&ctx, &mut state);
    assert_eq!(state.survivors & !before_s4, 0); // only narrows
    let after_budget = state.survivors.count_ones();
    assert!(after_budget <= after_s1);

    stage_tail_fold_ip(&ctx, &mut state);
    assert!(state.survivors.count_ones() > 0);
}

#[test]
fn scan_blocks_deterministic_and_stats_consistent() {
    let dims = 768;
    let (block, rows) = synth_block(7, 32, dims);
    let plan = QueryPlan::from_query(&rows[3], dims);
    let cfg = EngineConfig {
        embed_dims: dims,
        shortlist_cand: 16,
        numa_sharding: false,
        ..EngineConfig::default()
    };

    let a = scan_blocks(&[block], &plan, &cfg, None, None);
    let b = scan_blocks(&[block], &plan, &cfg, None, None);
    assert_eq!(a.len(), b.len());
    for (x, y) in a.iter().zip(b.iter()) {
        assert_eq!(x.id, y.id);
        assert_eq!(x.score.to_bits(), y.score.to_bits());
    }

    let mut stats = ScanStats::default();
    let c = scan_blocks_stats(&[block], &plan, &cfg, None, None, Some(&mut stats));
    assert_eq!(a.len(), c.len());
    for (x, y) in a.iter().zip(c.iter()) {
        assert_eq!(x.id, y.id);
        assert_eq!(x.score.to_bits(), y.score.to_bits());
    }
    assert_eq!(stats.blocks, 1);
    assert!(stats.active_vecs >= 32);
    assert!(stats.after_prefix <= stats.active_vecs);
    assert!(stats.after_s1 <= stats.after_prefix);
    assert!(stats.after_s4_budget <= stats.after_s1);
    assert!(stats.pushed <= stats.after_s4_budget);
    // `pushed` counts survivors offered to the shortlist; capacity may truncate.
    assert!(c.len() <= cfg.shortlist_cand);
    assert!(c.len() as u64 <= stats.pushed);
}

#[test]
fn s4_abs_budget_is_positive_for_768d_query() {
    let mut q = vec![0.0f32; 768];
    for (i, x) in q.iter_mut().enumerate() {
        *x = ((i * 17) % 101) as f32 * 0.01 - 0.5;
    }
    l2_normalize(&mut q);
    let plan = QueryPlan::from_query(&q, 768);
    assert!(plan.has_tail_fold);
    assert!(plan.s4_abs_budget > 0.0);
    assert!(plan.q_mid_norm > 0.0);
    assert!(plan.q_tail_norm > 0.0);
    assert_eq!(plan.q_after_s1, plan.q_tail_norm);
}

#[test]
fn scan_blocks_into_matches_scan_blocks() {
    let dims = 768;
    let (block, rows) = synth_block(11, 64, dims);
    let plan = QueryPlan::from_query(&rows[1], dims);
    let cfg = EngineConfig {
        embed_dims: dims,
        shortlist_cand: 16,
        numa_sharding: false,
        ..EngineConfig::default()
    };

    let direct = scan_blocks(&[block], &plan, &cfg, None, None);
    let mut shortlist = Shortlist::new(cfg.shortlist_cand);
    scan_blocks_into(&[block], &plan, &cfg, &mut shortlist, None, None);
    let via_into = shortlist.into_sorted();
    assert_eq!(direct.len(), via_into.len());
    for (a, b) in direct.iter().zip(via_into.iter()) {
        assert_eq!(a.id, b.id);
        assert_eq!(a.score.to_bits(), b.score.to_bits());
    }
    assert!(!via_into.is_empty() || cfg.shortlist_cand == 0);
}

#[test]
fn strata_depth_gates_s4_scores() {
    let dims = 768;
    let (block, rows) = synth_block(99, 64, dims);
    let plan = QueryPlan::from_query(&rows[0], dims);

    let cfg_full = EngineConfig {
        embed_dims: dims,
        strata_depth: StrataDepth::Full64b,
        shortlist_cand: 64,
        numa_sharding: false,
        ..EngineConfig::default()
    };

    let mut cfg_l1 = cfg_full.clone();
    cfg_l1.strata_depth = StrataDepth::L1Rabitq;

    let full = scan_blocks(&[block], &plan, &cfg_full, None, None);
    let l1 = scan_blocks(&[block], &plan, &cfg_l1, None, None);
    assert!(!full.is_empty());
    assert_eq!(full.len(), l1.len());
    // Same survivor set order may differ if scores change; at least one
    // top hit score must differ when S4 contributes.
    let full_scores: Vec<u32> = full.iter().map(|h| h.score.to_bits()).collect();
    let l1_scores: Vec<u32> = l1.iter().map(|h| h.score.to_bits()).collect();
    assert_ne!(
        full_scores, l1_scores,
        "Full64b must apply S4; L1Rabitq must skip it"
    );
}

#[test]
fn avx2_fastscan_matches_scalar_within_lut_tol() {
    let dims = 768;
    let mut all_rows = Vec::new();
    let mut blocks = Vec::new();
    for seed in [1u32, 42, 99, 1234, 7777] {
        let rows = synth_rows(seed, 64, dims);
        all_rows.extend(rows.iter().cloned());
        let refs: Vec<&[f32]> = rows.iter().map(|r| r.as_slice()).collect();
        let ts: Vec<u32> = (0..64u32).collect();
        let src = vec![1u32; 64];
        // Fit on this block alone so encode/query share the mean.
        let fit = EdenFit::fit_prefix(rows.iter().map(|r| r.as_slice()), 4, seed as u64);
        let block = encode_block_with_fit(&refs, &ts, &src, dims, Some(&fit));
        blocks.push((block, fit, rows));
    }
    let _ = all_rows;

    let mut max_err = 0.0f32;
    let mut max_lut_scale = 0.0f32;
    for (block, fit, rows) in &blocks {
        let plan = QueryPlan::from_query_eden(&rows[0], dims, fit);
        assert!(plan.has_quant_lut);
        max_lut_scale = max_lut_scale.max(plan.lut_scale);

        let lut_ref = eden_prefix_code_dots_from_quant_lut(block, &plan);

        set_force_scalar_prefix_scan(true);
        let mut state_s = BlockScanState::new(!block.header.tombstone_mask);
        let ctx = BlockScanCtx {
            block,
            plan: &plan,
            scan: EngineConfig::default().scan_config(),
            tau: f32::NEG_INFINITY,
            alpha: 1.0,
        };
        stage_prefix_ip_and_cs_split_scalar(&ctx, &mut state_s);
        set_force_scalar_prefix_scan(false);

        let mut state_a = BlockScanState::new(!block.header.tombstone_mask);
        stage_prefix_ip_and_cs_split(&ctx, &mut state_a);

        for v in 0..VECTORS_PER_BLOCK {
            if block.is_tombstoned(v) {
                continue;
            }
            let scale = block.meta[v].scale_f32();
            let code_s = (state_s.scores[v] - plan.eden_mean_ip) / scale.max(1e-12);
            let err_lut = (lut_ref[v] - code_s).abs();
            max_err = max_err.max(err_lut);

            if avx2_prefix_fastscan_available() {
                // AVX2 must match the integer LUT reference bit-exactly on u16 sums
                // (dequant may differ by 1 ULP in f32).
                assert!(
                    (state_a.scores[v] - (plan.eden_mean_ip + scale * lut_ref[v])).abs()
                        < 1e-5 * (1.0 + state_a.scores[v].abs()),
                    "v={v} avx={} lut_ref_ip={}",
                    state_a.scores[v],
                    plan.eden_mean_ip + scale * lut_ref[v]
                );
            }
        }

        // Top-K ranking by prefix score: AVX2/LUT vs scalar f32.
        let mut order_s: Vec<usize> = (0..VECTORS_PER_BLOCK)
            .filter(|&v| !block.is_tombstoned(v))
            .collect();
        let mut order_a = order_s.clone();
        order_s.sort_by(|&a, &b| state_s.scores[b].total_cmp(&state_s.scores[a]));
        order_a.sort_by(|&a, &b| state_a.scores[b].total_cmp(&state_a.scores[a]));
        let k = 16;
        let set_s: HashSet<usize> = order_s.iter().take(k).copied().collect();
        let set_a: HashSet<usize> = order_a.iter().take(k).copied().collect();
        let inter = set_s.intersection(&set_a).count();
        assert!(
            inter >= k - 1,
            "top-{k} ranking drift too high: overlap={inter} (scalar vs fastscan/lut)"
        );
    }

    // Worst-case per-dim quant error ≤ 0.5·scale → 64 dims ≤ 32·scale
    // (LUT quantized to 0..=15 so u8 can hold 16-dim partials).
    let tol = max_lut_scale * 32.0 + 1e-4;
    assert!(
        max_err <= tol,
        "max |lut−f32| code_dot err {max_err} exceeds tol {tol} (scale={max_lut_scale})"
    );
}

#[test]
fn v2_full_fastscan_avx2_matches_scalar() {
    use crate::block::source;
    use crate::eden::EdenFit;
    use crate::quantize::encode_block_with_fit;
    use rand::{Rng, SeedableRng};
    use rand_chacha::ChaCha8Rng;

    let dims = 768usize;
    let mut rng = ChaCha8Rng::seed_from_u64(0x5632_FA57);
    let mut corpus = Vec::new();
    for _ in 0..128 {
        let mut v: Vec<f32> = (0..dims)
            .map(|d| rng.gen_range(-1.0f32..1.0) / (1.0 + 0.01 * d as f32).sqrt())
            .collect();
        let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-12);
        for x in &mut v {
            *x /= norm;
        }
        corpus.push(v);
    }
    let fit = EdenFit::fit_prefix(corpus.iter(), 4, 1);
    let refs0: Vec<&[f32]> = corpus[..64].iter().map(Vec::as_slice).collect();
    let refs1: Vec<&[f32]> = corpus[64..128].iter().map(Vec::as_slice).collect();
    let ts = [1u32; 64];
    let src = [source::DOC; 64];
    let blocks = [
        encode_block_with_fit(&refs0, &ts, &src, dims, Some(&fit)),
        encode_block_with_fit(&refs1, &ts, &src, dims, Some(&fit)),
    ];
    assert!(blocks[0].is_v2_fastscan());

    let cfg = EngineConfig {
        embed_dims: dims,
        shortlist_cand: 128,
        strata_depth: StrataDepth::Full64b,
        prefix_codec: PrefixCodec::EdenProd,
        temporal_filter_enable: false,
        ..EngineConfig::default()
    };

    for qi in 0..4 {
        let plan = QueryPlan::from_query_eden(&corpus[qi], dims, &fit);

        set_force_scalar_prefix_scan(true);
        let mut sl_scalar = Shortlist::new(128);
        for (bi, b) in blocks.iter().enumerate() {
            scan_block(b, bi as u32, &plan, &cfg, &mut sl_scalar, (None, None));
        }
        set_force_scalar_prefix_scan(false);

        let mut sl_avx = Shortlist::new(128);
        for (bi, b) in blocks.iter().enumerate() {
            scan_block(b, bi as u32, &plan, &cfg, &mut sl_avx, (None, None));
        }

        let hs = sl_scalar.into_sorted();
        let ha = sl_avx.into_sorted();
        assert_eq!(hs.len(), ha.len());
        for (a, b) in ha.iter().zip(hs.iter()) {
            assert_eq!(a.id, b.id, "qi={qi} id mismatch");
            assert!(
                (a.score - b.score).abs() < 1e-5 * (1.0 + b.score.abs()),
                "qi={qi} score mismatch: avx={} scalar={}",
                a.score,
                b.score
            );
            assert!(
                (a.prefix_ip - b.prefix_ip).abs() < 1e-5 * (1.0 + b.prefix_ip.abs()),
                "qi={qi} prefix_ip mismatch: avx={} scalar={}",
                a.prefix_ip,
                b.prefix_ip
            );
        }
    }
}
