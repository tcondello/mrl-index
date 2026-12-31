# Changelog

All notable changes to `mrl-index` are documented in this file.

## [0.5.0] - 2026-12-31

### Added
- **Exact Single-Stage Roaring-Bitmap Metadata Filtering (`src/metadata.rs`, `src/scan/`, `src/live_ivf/`, `src/db.rs`, `python/`):** Composable `FilterExpr` (`Eq`, `In`, `Range`, `And`, `Or`, `Not`) intersected directly with `PaxBlock64`'s 64-bit active mask (`scan_block_masked`), physical-slot-aligned `metadata.bin` persistence with CRC32 verification, **3-regime selectivity-adaptive routing** (direct Stage-2 bypass, IVF bypass, masked IVF scan), zero RAM/latency overhead when unfiltered, Python `metadata`/`filter` bindings (supporting both dict and list syntax), and `filtered_bench.rs`.
- **Binary `ivf.bin` Sidecar & `mmap` `blocks.bin` (`src/ivf/`, `src/live_ivf/`):** Versioned `IVF1` binary sidecar with CRC32 verification (transparently falling back to legacy `ivf.json`) and `MAP_PRIVATE` copy-on-write `BlockSlab` for sub-20 ms index open.
- **Runtime-Dispatched AVX-512 Stage-2 `Int8` Kernel (`src/stage2/scoring.rs`):** 32-lane `dot_f32_u8_avx512` with 16-lane/scalar tails and hoisted `OnceLock` dispatch (`AVX-512 → AVX2+FMA → NEON → scalar`).
- **Recoverable Multi-File Commits & Open-Source Hardening (`src/commit.rs`, `src/file_io.rs`, `SECURITY.md`, `fuzz/`):** Journaled commits for `blocks.bin`, `ivf.bin`, and `metadata.bin` with parent-dir `fsync`, `mrl_index::prelude`, read-only `LiveIvfIndex` accessors, structured error variants, parser mutation/property tests, fuzz targets, MSRV `1.89`, Windows file I/O fallbacks + CI, macOS PR tests, and `cargo-audit` workflow.

### Security & Durability
- **Untrusted-Index Loader Hardening (`src/passage.rs`, `src/rotation.rs`, `src/stage2/`, `src/ivf/`, `src/metadata.rs`, `src/db.rs`):** Path confinement on `dict_file`, bounded pre-allocation checks across passage/rotation/Stage-2/IVF/metadata loaders, non-canonical Roaring bitmap normalization on load, cross-file shape validation, optional `PaxBlock64` CRC32 verification (`open_verified`), and read-only `PassageStore` fallback.
- **Delta WAL & Compaction Hardening (`src/delta.rs`, `src/live_ivf/`, `src/db.rs`):** Rejects truncated WAL headers, skips unnecessary WAL rewrites on clean reopen with parent-dir `fsync`, makes `compact_delta` rollback-safe, and returns `Ok(None)` from `MrlDatabase::fetch_text` for tombstoned IDs.

### Performance
- **Stage-2 Read Coalescing & Query Scratch (`src/stage2/`, `src/live_ivf/`, `src/scan/`):** Coalesces adjacent/near-adjacent Stage-2 `pread` rows (`<= 2` row gap, `<= 64 KiB` span), adds a zero-Rayon `1T` sequential fast path, propagates fallible `std::io::Result` instead of `.expect()` panics, hoists CPU feature detection via `OnceLock`, and reuses thread-local `QueryScratch` buffers without cloning `EngineConfig`.
- **Chunked `build_from_slice`, Lazy `O(1)` Reverse ID Map & Shadow Compaction (`src/builder.rs`, `src/live_ivf/`, `src/db.rs`):** Bounded-RAM chunked Pass-1/Pass-2 `build_from_slice`, lazily populated reverse ID map (`0 B` read-only Query RAM), and lock-free shadow background compaction in `ConcurrentMrlDatabase`.
- **Cached Delta Open Block & `O(1)` Lookup (`src/delta.rs`):** Lazily caches the encoded open `PaxBlock64` and indexes delta rows by `HashMap<u64, DeltaLoc>`.

### Fixed
- **Python Bindings & Packaging:** Updated `py_to_filter_expr` to accept both dict and list filter syntax (matching `README.md`), completed `python/mrl_index/__init__.pyi` stubs (`build_from_files`, `delete`, `compact`, `explain_search`), refreshed `python/README.md`, and updated yanked `serde` / `pin-project-lite` entries in `Cargo.lock`.

## [0.4.0] - 2026-12-24

### Added
- **Unified `MrlDatabase` Facade & `VectorEmbedder` Trait (`src/db.rs`):** Single ergonomic Rust API combining `LiveIvfIndex`, optional `FSST` `PassageStore`, and pluggable modality-agnostic embedders (`EmbedInput::{Text, ImageBytes, AudioPcm, VideoFrame, Custom}`).
- **Non-Blocking Background Compaction (`ConcurrentMrlDatabase` in `src/db.rs`):** Opt-in `parking_lot::RwLock`-backed concurrent wrapper with a background compaction worker so live `add()` / `add_batch()` / `add_input()` inserts return immediately without blocking on IVF compaction.
- **4 KiB Page-Aligned Stage-2 `v3` (`src/stage2.rs`):** Opt-in `STAGE2_VERSION_V3 = 3` (`4096`-byte header + power-of-two row stride, e.g., `508-d` `Int8` = exact `512 B/vec`, 8 vecs per 4 KiB page, `0.00%` split-page reads) with full backward compatibility for `v1`/`v2` files.
- **Multimodal & Cold-Start Primitives (`src/block.rs`, `src/passage.rs`, `src/rotation.rs`, `src/live_ivf.rs`):** Added `source::{IMAGE, AUDIO, VIDEO}` modality flags, `PassageStore::open_or_init_fsst()` / `sync_all()`, deterministic `OrthogonalRotation::cold_start_orthogonal()` / `fit_or_cold_start()`, row-ID predicate filtering (`query_vector_scored_with_predicate`, `query_prerotated_scored_with_predicate`), `DeltaBuffer::sync_wal()`, and pre-compaction bootstrap exact-FP32 delta rescoring.
- **Stage-Boundary Telemetry (`QueryDiagnostics`, `StageCeiling`, `explain_search`):** Serializable diagnostics reporting probed IVF clusters, blocks scanned, microsecond per-stage timings, `cluster_cov@k`, `shortlist_cov@k`, `recall@k`, `stage2_retention@k`, and bottleneck classification.
- **Omnidirectional Filtering (`BlockFilter`):** Active block-level `source_mask` and temporal `[time_lo, time_hi]` pruning across `LiveIvfIndex`, `IvfIndex`, `PaxBlock64`, and `RingBuffer`.
- **Feature-Gated Embedders (`--features embed-gemma`):** `Gemma2Embedder` moved behind an opt-in feature flag (included in `cli`) and implements `VectorEmbedder`.
- **Opt-In Per-Frame WAL Durability:** `EngineConfig::wal_sync_all` for strict `fsync` per WAL append/tombstone frame.
- **Python API Parity:** Exposed `delete()`, `compact()`, `time_lo`/`time_hi`/`source_mask` filters, and `explain_search()` in `mrl_index.MrlIndex`.
- **CI & Release Automation:** Added Python pytest CI job, macOS ARM64 (NEON) CI job, and tag-triggered PyPI (`maturin-action`) + `crates.io` release workflow.
- **Runnable Examples & Docs:** Added `examples/quickstart.rs`, `examples/streaming_build.rs`, `examples/custom_embedder.rs`, `CONTRIBUTING.md`, and `CHANGELOG.md`.

### Performance
- **Zero-Alloc `1T` IVF Scan & Stack Bitset (`src/ivf.rs`):** Eliminates per-query `seen` and `idxs` heap allocations on single-threaded queries.
- **Sequential CSR `o-means` Prefix Scoring (`src/ivf.rs`):** Uses contiguous `cell_members_mrl` for L1/L2-friendly Stage-B centroid scoring.
- **Peak Build RAM Cut (`src/builder.rs`):** Frees build-time slabs before reopening (`-0.27 GiB` peak build RAM on LAION-10M).
- **LBA-Sorted Passage Fetch (`src/db.rs`):** Batches cold-SSD passage reads via `PassageStore::fetch_many`.

### Fixed
- **Crash Safety & ID Alignment:** Persists monotonic `next_id` in `ivf.json`, prevents tombstoned max-ID reuse on reopen, makes `save_ivf_index` and `delta.wal` rewrites atomic (`*.tmp` + `sync_all` + `rename`), persists `save_main()` before clearing `delta.wal`, and uses explicit seek in `Stage2Store::append_rows`.
- **Cross-Tier Score Alignment:** Slices delta dot products to `stage2.meta().dims` when merging with truncated Stage-2 hits.
- **Non-768 & `> 768-d` Support:** Fixes centroid row stride on prefix queries, syncs `embed_dims` on `LiveIvfIndex::open`, and folds all tail blocks (`192..D`) for `1024-d`+ models.
- **Linux `io_uring` Safety:** Retries `reap_all_cqes` on `EAGAIN`/`EBUSY` and tears down poisoned thread-local rings on unrecoverable errors.

## [0.3.5] - 2026-12-08
- Zero-OOM streaming `IndexBuilder::build_from_files` (`f32`/`f16`, `tsv`/`jsonl`/`txt`).
- `PaxBlock64` v2 FastScan, mandatory `Q_init` SVD rotation, auto-rank `Int8` Stage-2 (`ParallelPread` + Linux `io_uring` lookahead), and `FSST` passage compression.
