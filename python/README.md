# mrl-index (Python Bindings)

Local-first bitplane-transposed vector, metadata, and text retrieval engine in Rust (`PaxBlock64` v2 `AVX2` / `AVX-512` / `NEON` FastScan + mandatory orthogonal SVD `Q_init` + auto-rank `Int8` Stage-2 `ParallelPread` + per-passage `FSST` compression + exact single-stage Roaring-bitmap metadata filtering + live WAL delta).

## Quick Start

```python
import numpy as np
from mrl_index import MrlIndex

vecs = np.random.randn(512, 768).astype(np.float32)
vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
texts = [f"Doc #{i}: local-first Matryoshka retrieval" for i in range(512)]
meta = [
    {"category": "rust" if i % 2 == 0 else "python", "year": 2024 + (i % 3)}
    for i in range(512)
]

# Build in-memory or stream directly from f16/f32 files via MrlIndex.build_from_files(...)
idx = MrlIndex.build("./my_index", vecs, texts=texts, metadata=meta)

ids, scores, hits = idx.search(
    vecs[6],
    k=5,
    filter={
        "and": [
            {"eq": {"field": "category", "value": "rust"}},
            {"range": {"field": "year", "min": 2025}},
        ]
    },
)
print(ids[0], scores[0], hits[0])

# Diagnostics, live WAL inserts, soft deletes, and compaction
diag = idx.explain_search(vecs[6], k=5)
new_ids = idx.add(vecs[:2], texts=["live doc 0", "live doc 1"], metadata=[{"category": "rust", "year": 2026}] * 2)
idx.delete(new_ids[0])
idx.compact()
```

## Streaming Multi-Million-Vector Builds

```python
idx = MrlIndex.build_from_files(
    "./enwiki_index",
    vectors_path="./corpus.f16bin",
    dims=768,
    dtype="f16",
    texts_path="./passages.tsv",
    texts_format="tsv",
)
```

For full benchmarks, architecture details, and Rust API documentation, see the [mrl-index repository](https://github.com/tcondello/mrl-index-rust-vector).
