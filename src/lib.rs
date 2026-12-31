//! **mrl-index** — local-first bitplane-transposed vector retrieval engine.
//!
//! Architecture (v3.5):
//! - 4 KB `PaxBlock64` v2 macro-blocks (`64 B/vec`) with pre-packed nibble FastScan layout
//! - Mandatory orthogonal SVD rotation (`Q_init`, `rotation.f32`) + IVF coarse routing
//! - Auto-rank `Int8` Stage-2 quantized refinement (`ParallelPread` default, `0 GiB` extra RAM)
//! - `FSST` byte-exact passage compression + append-only delta/ring buffer for 0 ms ingest visibility

//! # Public API
//!
//! Applications should start with [`MrlDatabase`], [`ConcurrentMrlDatabase`], or
//! [`IndexBuilder`]. The [`prelude`] module imports the commonly used types.
//! [`LiveIvfIndex`] is the lower-level vector index. Modules hidden from this documentation
//! are implementation details or legacy components retained for compatibility; they are not
//! part of the recommended application API.

#![allow(clippy::needless_range_loop)]
#![deny(clippy::undocumented_unsafe_blocks)]

pub mod block;
pub mod builder;
mod commit;
pub mod config;
pub mod db;
pub mod delta;
pub mod eden;
pub mod embed;
#[doc(hidden)]
pub mod encoder;
#[doc(hidden)]
pub mod engine;
pub(crate) mod file_io;
#[cfg(feature = "embed-gemma")]
pub mod gemma_embed;
#[doc(hidden)]
pub mod geometry;
pub mod ivf;
pub mod live_ivf;
#[doc(hidden)]
pub mod lowprec;
pub mod metadata;
pub mod passage;
#[doc(hidden)]
pub mod pipeline;
#[doc(hidden)]
pub mod quantize;
#[doc(hidden)]
pub mod rerank;
#[doc(hidden)]
pub mod ring;
#[doc(hidden)]
pub mod rotate;
pub mod rotation;
pub mod scan;
#[doc(hidden)]
pub mod segment;
pub mod stage2;

pub use block::{PaxBlock64, VectorId, BLOCK_BYTES, VECTORS_PER_BLOCK};
pub use builder::{BuildFromFilesOpts, BuiltIndex, IndexBuilder, StreamDtype, TextsFormat};
pub use config::{
    EngineConfig, MidCodec, PassageCompression, PrefixCodec, ScanConfig, SlabResidency,
    Stage2IoMode, StrataDepth,
};
pub use db::{
    ConcurrentMrlDatabase, DbError, EmbedInput, MrlDatabase, SearchHit, SearchOpts, SearchResult,
    VectorEmbedder,
};
pub use delta::{DeltaBuffer, DeltaError};
pub use embed::HashingEmbedder;
#[cfg(feature = "ablation")]
pub use encoder::EdenDualEncoder;
pub use encoder::{
    AugmentedEncoder, EdenPrefixEncoder, Encoder, FusedPackedEncoder, QuantizeEncoder,
};
#[doc(hidden)]
#[allow(deprecated)]
pub use engine::{EngineError, IndexEngine, QueryResult, QueryStats};
#[cfg(feature = "embed-gemma")]
pub use gemma_embed::{Gemma2Config, Gemma2Embedder, PrefixKVCache};
pub use geometry::SketchGeometry;
pub use ivf::{BlockSlab, IvfIndex};
pub use live_ivf::{
    CompactStats, LiveIvfError, LiveIvfIndex, QueryDiagnostics, QueryVectorResult,
    ScoredQueryResult, StageCeiling,
};
pub use metadata::{
    block_mask_u64, count_matching_blocks, iter_block_masks, FilterExpr, MetadataDoc,
    MetadataIndex, MetadataValue,
};
pub use passage::{
    OwnedPackedTokenBatch, PassageIndexEntry, PassageManifest, PassageRecord, PassageStore,
};
pub use pipeline::{QueryPipeline, ScanPhase};
pub use rerank::{Embedder, PackedTokenBatch, QuerySession, RerankHit, UnifiedEmbedder};
pub use rotation::{
    auto_stage2_dims_from_singular_values, auto_stage2_dims_from_variances, OrthogonalRotation,
    RotationMeta, AUTO_RANK_VARIANCE_THRESHOLD,
};
pub use scan::{
    avx2_prefix_fastscan_available, set_force_scalar_prefix_scan, BlockFilter, QueryPlan,
    ScanStats, ScoredHit, Shortlist,
};
pub use stage2::{
    stage2_v3_aligned_stride, Stage2Bits, Stage2Fp16Store, Stage2Meta, Stage2QuantMode,
    Stage2Store, STAGE2_V3_BIT8_512B_DIMS, STAGE2_V3_HEADER_BYTES, STAGE2_VERSION_V3,
};

/// Commonly used types for building, opening, and querying an index.
pub mod prelude {
    pub use crate::{
        ConcurrentMrlDatabase, DbError, EmbedInput, EngineConfig, FilterExpr, IndexBuilder,
        MetadataDoc, MetadataValue, MrlDatabase, SearchHit, SearchOpts, SearchResult,
        VectorEmbedder,
    };
}
