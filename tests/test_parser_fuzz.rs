//! Deterministic mutation and property tests for untrusted index parsers.
//! These run on stable Rust as part of the normal test suite.

use std::collections::HashMap;
use std::fs;

use mrl_index::ivf::{load_ivf_meta, save_ivf_index, IvfIndex};
use mrl_index::metadata::{FilterExpr, MetadataDoc, MetadataIndex, MetadataValue};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;

fn fix_metadata_crc(bytes: &mut [u8]) {
    if bytes.len() >= 16 {
        let len = (bytes.len() - 16) as u32;
        bytes[8..12].copy_from_slice(&len.to_le_bytes());
        let crc = crc32fast::hash(&bytes[16..]);
        bytes[12..16].copy_from_slice(&crc.to_le_bytes());
    }
}

fn metadata_file(payload: &[u8]) -> Vec<u8> {
    let mut out = vec![0u8; 16];
    out[0..4].copy_from_slice(b"META");
    out[4..8].copy_from_slice(&1u32.to_le_bytes());
    out.extend_from_slice(payload);
    fix_metadata_crc(&mut out);
    out
}

fn words(values: &[u32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn sample(rng: &mut ChaCha8Rng, n: u32) -> (MetadataIndex, Vec<MetadataDoc>) {
    let mut idx = MetadataIndex::new();
    let mut docs = Vec::new();
    for id in 0..n {
        let mut d = MetadataDoc::new();
        d.insert(
            "tag".into(),
            MetadataValue::Str(format!("t{}", rng.gen_range(0..5))),
        );
        d.insert("num".into(), MetadataValue::Int(rng.gen_range(-20..20)));
        d.insert("flag".into(), MetadataValue::Bool(rng.gen_bool(0.5)));
        d.insert("u".into(), MetadataValue::U32(rng.gen_range(0..10)));
        idx.insert_doc(id, &d);
        docs.push(d);
    }
    (idx, docs)
}

#[test]
fn metadata_rejects_impossible_counts_and_lengths() {
    let cases = [
        words(&[u32::MAX]),
        words(&[1, u32::MAX]),
        words(&[1, 0, u32::MAX]),
        words(&[0, u32::MAX]),
        words(&[0, 1, 0, u32::MAX]),
        words(&[1, 0, 1, 0, u32::MAX]),
    ];
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("metadata.bin");
    for payload in cases {
        let bytes = metadata_file(&payload);
        fs::write(&path, &bytes).unwrap();
        let err = MetadataIndex::load(&path).expect_err("malformed metadata must fail");
        assert!(
            matches!(
                err.kind(),
                std::io::ErrorKind::InvalidData | std::io::ErrorKind::UnexpectedEof
            ),
            "{err}"
        );
    }

    // A valid empty index followed by extra bytes is rejected.
    assert!(MetadataIndex::from_bytes(&metadata_file(&words(&[0, 0]))).is_ok());
    assert!(MetadataIndex::from_bytes(&metadata_file(&words(&[0, 0, 7]))).is_err());
}

#[test]
fn mutated_metadata_never_panics() {
    let mut rng = ChaCha8Rng::seed_from_u64(0x5eed);
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("metadata.bin");
    let (mut idx, _) = sample(&mut rng, 40);
    idx.save(&path).unwrap();
    let valid = fs::read(&path).unwrap();

    for end in 0..valid.len() {
        assert!(MetadataIndex::from_bytes(&valid[..end]).is_err());
        let mut truncated = valid[..end].to_vec();
        fix_metadata_crc(&mut truncated);
        let _ = MetadataIndex::from_bytes(&truncated);
    }

    for _ in 0..3000 {
        let mut bytes = valid.clone();
        for _ in 0..rng.gen_range(1..5) {
            let pos = rng.gen_range(16..bytes.len());
            match rng.gen_range(0..3) {
                0 => bytes[pos] ^= 1 << rng.gen_range(0..8),
                1 => bytes[pos] = rng.gen(),
                _ => {
                    let end = (pos + 4).min(bytes.len());
                    for b in &mut bytes[pos..end] {
                        *b = 0xff;
                    }
                }
            }
        }
        fix_metadata_crc(&mut bytes);
        if let Ok(mut decoded) = MetadataIndex::from_bytes(&bytes) {
            decoded.save(&path).unwrap();
            let again = MetadataIndex::load(&path).unwrap();
            assert_eq!(decoded.categorical, again.categorical);
            assert_eq!(decoded.numeric_ranges, again.numeric_ranges);
        }
    }

    for _ in 0..500 {
        let len = rng.gen_range(0..256);
        let payload: Vec<u8> = (0..len).map(|_| rng.gen()).collect();
        let _ = MetadataIndex::from_bytes(&metadata_file(&payload));
    }
}

#[test]
fn metadata_roundtrip_filter_and_remap_properties() {
    let mut rng = ChaCha8Rng::seed_from_u64(42);
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("metadata.bin");
    for _ in 0..30 {
        let n = rng.gen_range(0..120);
        let (mut idx, docs) = sample(&mut rng, n);
        idx.save(&path).unwrap();
        let loaded = MetadataIndex::load(&path).unwrap();
        assert_eq!(idx.categorical, loaded.categorical);
        assert_eq!(idx.numeric_ranges, loaded.numeric_ranges);

        let lo = rng.gen_range(-20..20);
        let hi = rng.gen_range(lo..21);
        let tag = format!("t{}", rng.gen_range(0..5));
        let expr = FilterExpr::and(vec![
            FilterExpr::eq("tag", tag.as_str()),
            FilterExpr::range("num", Some(lo), Some(hi)),
        ]);
        let expected: Vec<u32> = docs
            .iter()
            .enumerate()
            .filter(|(_, d)| {
                let MetadataValue::Int(v) = d["num"] else {
                    unreachable!()
                };
                d["tag"] == MetadataValue::Str(tag.clone()) && v >= lo && v <= hi
            })
            .map(|(i, _)| i as u32)
            .collect();
        assert_eq!(
            loaded.evaluate(&expr, n).iter().collect::<Vec<_>>(),
            expected
        );

        let mapping: HashMap<u32, u32> = (0..n)
            .filter(|_| rng.gen_bool(0.7))
            .map(|i| (i, n - 1 - i))
            .collect();
        let remapped = loaded.remap_ids(&mapping);
        let mut expected_remapped: Vec<u32> = expected
            .iter()
            .filter_map(|i| mapping.get(i).copied())
            .collect();
        expected_remapped.sort_unstable();
        assert_eq!(
            remapped.evaluate(&expr, n).iter().collect::<Vec<_>>(),
            expected_remapped
        );
    }
}

#[test]
fn mutated_ivf_binary_and_legacy_json_never_panic() {
    let mut rng = ChaCha8Rng::seed_from_u64(7);
    let dir = tempfile::tempdir().unwrap();
    let ivf = IvfIndex::empty(192);
    save_ivf_index(dir.path(), &[], &ivf).unwrap();
    let bin = dir.path().join("ivf.bin");
    let valid = fs::read(&bin).unwrap();

    for _ in 0..1000 {
        let mut bytes = valid.clone();
        for _ in 0..rng.gen_range(1..4) {
            let pos = rng.gen_range(0..bytes.len());
            bytes[pos] = rng.gen();
        }
        if bytes.len() >= 64 {
            let crc = crc32fast::hash(&bytes[64..]);
            bytes[56..60].copy_from_slice(&crc.to_le_bytes());
        }
        fs::write(&bin, &bytes).unwrap();
        let _ = load_ivf_meta(dir.path());
    }

    fs::remove_file(&bin).unwrap();
    let json = serde_json::to_vec(&ivf).unwrap();
    let legacy = dir.path().join("ivf.json");
    for _ in 0..500 {
        let mut bytes = json.clone();
        let pos = rng.gen_range(0..bytes.len());
        bytes[pos] = rng.gen();
        fs::write(&legacy, &bytes).unwrap();
        let _ = load_ivf_meta(dir.path());
    }
}
