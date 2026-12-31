//! Opt-in Stage-2 NVMe / mmap quantized refinement.
//!
//! After the Pax shortlist (`shortlist_cand`, typically 1024), score packed
//! 2-bit or 4-bit 768-d codes from a contiguous file to narrow to
//! `stage2_top_k` (typically 128) before exact / JIT text rerank.
//!
//! Disabled by default (`EngineConfig::stage2_rerank = false`) so the base
//! 64 B/vec Pax index is unchanged when the feature is off.
//!
//! I/O residency is selected via [`crate::config::Stage2IoMode`]: mmap,
//! mmap+prefault, or parallel `pread` (no full-file mmap for >RAM files).

use std::fs::{File, OpenOptions};
use std::io::{Seek, Write};
use std::path::{Path, PathBuf};

use half::f16;
#[cfg(unix)]
use memmap2::{Advice, UncheckedAdvice};
use memmap2::{Mmap, MmapOptions};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::block::MRL_PREFIX_DIMS;
use crate::config::Stage2IoMode;

mod io;
#[cfg(target_os = "linux")]
#[allow(unused_imports)]
use io::fadvise_dontneed;
#[cfg(all(unix, not(target_os = "linux")))]
#[allow(unused_imports)]
use io::fadvise_dontneed;
#[cfg(not(unix))]
#[allow(unused_imports)]
use io::fadvise_dontneed;
#[cfg(target_os = "linux")]
#[allow(unused_imports)]
use io::iouring_with_worker;
#[cfg(target_os = "linux")]
#[allow(unused_imports)]
use io::libc_posix_fadvise;
#[allow(unused_imports)]
use io::prefault_mmap;
#[allow(unused_imports)]
use io::read_meta_from_file;
#[cfg(target_os = "linux")]
#[allow(unused_imports)]
use io::reap_all_cqes;
#[cfg(target_os = "linux")]
#[allow(unused_imports)]
pub(crate) use io::IoUringWave;
#[cfg(target_os = "linux")]
#[allow(unused_imports)]
use io::IoUringWorker;
#[cfg(target_os = "linux")]
#[allow(unused_imports)]
use io::IOURING_RING_DEPTH;
#[cfg(target_os = "linux")]
#[allow(unused_imports)]
use io::IOURING_WAVE_SIZE;
mod scoring;
#[cfg(target_arch = "x86_64")]
#[allow(unused_imports)]
use scoring::bit8_simd_kind;
#[allow(unused_imports)]
use scoring::coalesce_sorted_spans;
#[cfg(target_arch = "x86_64")]
#[allow(unused_imports)]
use scoring::dot_f32_u8_avx2;
#[cfg(target_arch = "x86_64")]
#[allow(unused_imports)]
use scoring::dot_f32_u8_avx512;
#[cfg(target_arch = "aarch64")]
#[allow(unused_imports)]
use scoring::dot_f32_u8_neon;
#[allow(unused_imports)]
use scoring::dot_f32_u8_scalar;
pub use scoring::encode_row;
#[allow(unused_imports)]
use scoring::score_bit2_with_qsum;
#[allow(unused_imports)]
use scoring::score_bit4_with_qsum;
#[allow(unused_imports)]
use scoring::score_bit8_with_qsum;
#[allow(unused_imports)]
use scoring::score_mmap_monomorphic;
#[allow(unused_imports)]
use scoring::score_pread_monomorphic;
#[allow(unused_imports)]
use scoring::score_pread_spans;
#[cfg(target_arch = "x86_64")]
#[allow(unused_imports)]
use scoring::Bit8SimdKind;
#[allow(unused_imports)]
use scoring::ReadSpan;
#[allow(unused_imports)]
use scoring::COALESCE_MAX_GAP_ROWS;
#[allow(unused_imports)]
use scoring::COALESCE_MAX_SPAN_BYTES;
mod fp16;
pub use fp16::stage2_overhead_bytes;

mod store_query;
pub use fp16::stage2_overhead_bytes_bits;
pub use fp16::Stage2Fp16Store;

pub const STAGE2_MAGIC: u32 = u32::from_le_bytes(*b"S2QR");
/// On-disk version for 4 KiB page-aligned Stage-2 files (`data_offset = 4096`, power-of-two row stride).
pub const STAGE2_VERSION_V3: u32 = 3;
/// On-disk version for residual quant modes (`quant_mode` in header bytes 28..32).
pub const STAGE2_VERSION: u32 = 2;
pub const STAGE2_VERSION_LEGACY: u32 = 1;
pub const STAGE2_HEADER_BYTES: usize = 64;
/// Header size for `v3` page-aligned Stage-2 files (row 0 begins at byte offset 4096).
pub const STAGE2_V3_HEADER_BYTES: usize = 4096;
/// Recommended `Bit8` dimension count for exact `512 B/vec` v3 rows (`4 B` header + `508 × u8` = `512 B`,
/// fitting 8 vectors per 4 KiB page with `0.00%` split-page reads and zero padding waste).
pub const STAGE2_V3_BIT8_512B_DIMS: usize = 508;

/// Compute the 4 KiB page-aligned row stride for a `v3` Stage-2 row of `raw_bpv` encoded bytes.
///
/// Any `raw_bpv <= 4096` rounds up to a power-of-two in `[64, 4096]` (an exact divisor of 4096),
/// guaranteeing every row lies inside a single 4 KiB page (`0.00%` split-page reads).
#[inline]
pub fn stage2_v3_aligned_stride(raw_bpv: usize) -> usize {
    if raw_bpv <= 4096 {
        raw_bpv.next_power_of_two().max(64)
    } else {
        raw_bpv.div_ceil(4096) * 4096
    }
}

fn default_stage2_data_offset() -> usize {
    STAGE2_HEADER_BYTES
}

fn default_stage2_version() -> u32 {
    STAGE2_VERSION
}

/// Which dimensions Stage-2 quantizes (full 768 vs residual tail only).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum Stage2QuantMode {
    /// Non-residual full-dims layout (`0..stage2_dims`): supports 2-, 4-, or 8-bit codes
    /// selected by `Stage2Bits` (header version 1 for legacy 4-bit, version 2 for 2-/8-bit).
    /// Variant name kept as `Full4Bit` for serde and API compatibility.
    #[default]
    Full4Bit,
    /// 4-bit on dims `64..dims` only (~354 B/vec @768).
    Residual4Bit,
    /// 2-bit on dims `64..dims` only (~178 B/vec @768).
    Residual2Bit,
}

impl Stage2QuantMode {
    pub fn as_u32(self) -> u32 {
        match self {
            Self::Full4Bit => 0,
            Self::Residual4Bit => 1,
            Self::Residual2Bit => 2,
        }
    }

    pub fn from_u32(v: u32) -> Option<Self> {
        match v {
            0 => Some(Self::Full4Bit),
            1 => Some(Self::Residual4Bit),
            2 => Some(Self::Residual2Bit),
            _ => None,
        }
    }

    pub fn residual_encoding(self) -> bool {
        matches!(self, Self::Residual4Bit | Self::Residual2Bit)
    }

    pub fn bits(self) -> Stage2Bits {
        match self {
            Self::Full4Bit | Self::Residual4Bit => Stage2Bits::Bit4,
            Self::Residual2Bit => Stage2Bits::Bit2,
        }
    }

    pub fn residual_dims(self, full_dims: usize) -> usize {
        debug_assert!(full_dims >= MRL_PREFIX_DIMS);
        if self.residual_encoding() {
            full_dims - MRL_PREFIX_DIMS
        } else {
            full_dims
        }
    }

    /// Bytes per vector when `bits` is the on-disk code width from the header.
    pub fn bytes_per_vec(self, dims: usize, bits: Stage2Bits) -> usize {
        if self.residual_encoding() {
            bits.header_bytes() + bits.code_bytes(self.residual_dims(dims))
        } else {
            bits.bytes_per_vec(dims)
        }
    }

    /// Infer mode from legacy v1 header (`bits` + `bytes_per_vec`).
    pub fn from_legacy_header(bits: Stage2Bits, dims: usize, bytes_per_vec: usize) -> Self {
        let res4 = Self::Residual4Bit.bytes_per_vec(dims, Stage2Bits::Bit4);
        let res2 = Self::Residual2Bit.bytes_per_vec(dims, Stage2Bits::Bit2);
        if bytes_per_vec == res4 {
            Self::Residual4Bit
        } else if bytes_per_vec == res2 {
            Self::Residual2Bit
        } else {
            let _ = bits;
            Self::Full4Bit
        }
    }
}

/// Bits per dimension for Stage-2 codes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Stage2Bits {
    Bit2 = 2,
    Bit4 = 4,
    /// 8-bit per-row affine quantization: `f16(min) + f16(scale) + dims × u8` (`dims + 4` B/vec).
    Bit8 = 8,
}

impl Stage2Bits {
    pub fn from_u8(v: u8) -> Option<Self> {
        match v {
            2 => Some(Self::Bit2),
            4 => Some(Self::Bit4),
            8 => Some(Self::Bit8),
            _ => None,
        }
    }

    pub fn as_u8(self) -> u8 {
        self as u8
    }

    /// Per-row scale/offset header bytes (`2` for symmetric Bit2/Bit4, `4` for affine Bit8).
    pub fn header_bytes(self) -> usize {
        match self {
            Self::Bit2 | Self::Bit4 => 2,
            Self::Bit8 => 4,
        }
    }

    /// Packed code bytes (excluding per-row header).
    pub fn code_bytes(self, dims: usize) -> usize {
        match self {
            Self::Bit2 => (dims * 2).div_ceil(8),
            Self::Bit4 => (dims * 4).div_ceil(8),
            Self::Bit8 => dims,
        }
    }

    /// Total on-disk bytes per vector (header + packed codes).
    pub fn bytes_per_vec(self, dims: usize) -> usize {
        self.header_bytes() + self.code_bytes(dims)
    }

    /// Symmetric abs-max level count half-range (codes centered around mid).
    fn half_levels(self) -> f32 {
        match self {
            Self::Bit2 => 1.5,   // codes 0..3 → -1.5..1.5
            Self::Bit4 => 7.5,   // codes 0..15 → -7.5..7.5
            Self::Bit8 => 127.5, // unused by affine Bit8; kept for completeness
        }
    }

    fn max_code(self) -> u8 {
        match self {
            Self::Bit2 => 3,
            Self::Bit4 => 15,
            Self::Bit8 => 255,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Stage2Meta {
    pub n: usize,
    /// Encoded/scored dimensions (equals `stage2_dims`; may be `< embed_dims` when truncated).
    pub dims: usize,
    /// Explicit Stage-2 dimensions persisted in v2/v3 header bytes `32..36` (same as `dims`).
    /// Legacy v1 headers (`Full4Bit + Bit4`) omit bytes `28..36` and infer `stage2_dims = dims`.
    #[serde(default)]
    pub stage2_dims: usize,
    pub bits: Stage2Bits,
    pub quant_mode: Stage2QuantMode,
    /// On-disk row stride in bytes (equals encoded byte length for v1/v2, or power-of-two
    /// 4 KiB-aligned stride for v3).
    pub bytes_per_vec: usize,
    /// Byte offset where row 0 begins (`64` for v1/v2, `4096` for v3).
    #[serde(default = "default_stage2_data_offset")]
    pub data_offset: usize,
    /// On-disk format version (`1`, `2`, or `3`).
    #[serde(default = "default_stage2_version")]
    pub version: u32,
    /// Always corpus-row major for bench remapped ids.
    pub ordering: String,
}

impl Stage2Meta {
    pub fn for_quant_mode(n: usize, dims: usize, quant_mode: Stage2QuantMode) -> Self {
        Self::for_quant_mode_bits(n, dims, quant_mode, quant_mode.bits())
    }

    pub fn for_quant_mode_bits(
        n: usize,
        dims: usize,
        quant_mode: Stage2QuantMode,
        bits: Stage2Bits,
    ) -> Self {
        let version = if quant_mode.residual_encoding() || bits != Stage2Bits::Bit4 {
            STAGE2_VERSION
        } else {
            STAGE2_VERSION_LEGACY
        };
        Self {
            n,
            dims,
            stage2_dims: dims,
            bits,
            quant_mode,
            bytes_per_vec: quant_mode.bytes_per_vec(dims, bits),
            data_offset: STAGE2_HEADER_BYTES,
            version,
            ordering: "corpus_row".into(),
        }
    }

    /// Metadata for a 4 KiB page-aligned `v3` Stage-2 file (`data_offset = 4096`,
    /// power-of-two row stride dividing 4096 with `0.00%` split-page reads).
    pub fn for_v3_aligned(
        n: usize,
        dims: usize,
        quant_mode: Stage2QuantMode,
        bits: Stage2Bits,
    ) -> Self {
        let raw_bpv = quant_mode.bytes_per_vec(dims, bits);
        Self {
            n,
            dims,
            stage2_dims: dims,
            bits,
            quant_mode,
            bytes_per_vec: stage2_v3_aligned_stride(raw_bpv),
            data_offset: STAGE2_V3_HEADER_BYTES,
            version: STAGE2_VERSION_V3,
            ordering: "corpus_row".into(),
        }
    }

    /// Returns `true` when row 0 starts on a 4 KiB page boundary and no row crosses a 4 KiB page.
    #[inline]
    pub fn is_page_aligned(&self) -> bool {
        self.data_offset.is_multiple_of(4096)
            && self.bytes_per_vec > 0
            && (4096usize.is_multiple_of(self.bytes_per_vec)
                || self.bytes_per_vec.is_multiple_of(4096))
    }

    pub fn for_bits(n: usize, dims: usize, bits: Stage2Bits) -> Self {
        Self::for_quant_mode_bits(n, dims, Stage2QuantMode::Full4Bit, bits)
    }
}

enum Stage2Backing {
    Mmap(Mmap),
    /// ParallelPread: keep a seekable fd; no full-file mmap.
    File(File),
}

/// Stage-2 code slab with configurable I/O residency.
pub struct Stage2Store {
    backing: Stage2Backing,
    meta: Stage2Meta,
    path: PathBuf,
    /// Resolved mode (`Auto` never stored — always concrete).
    io_mode: Stage2IoMode,
    file_bytes: u64,
}

/// Streaming sequential writer for Stage-2 quantized files (for multi-million-vector builds
/// where the full corpus is never materialized in RAM).
pub struct Stage2Writer {
    writer: std::io::BufWriter<File>,
    meta: Stage2Meta,
    written: usize,
}

impl Stage2Writer {
    /// Create a new Stage-2 file at `path` sized for `total_n` rows of `stage2_dims` dims.
    pub fn create(
        path: impl AsRef<Path>,
        total_n: usize,
        stage2_dims: usize,
        quant_mode: Stage2QuantMode,
        bits: Stage2Bits,
    ) -> std::io::Result<Self> {
        let path = path.as_ref();
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let meta = Stage2Meta::for_quant_mode_bits(total_n, stage2_dims, quant_mode, bits);
        let file = File::create(path)?;
        let mut writer = std::io::BufWriter::with_capacity(8 * 1024 * 1024, file);
        let mut header = [0u8; STAGE2_HEADER_BYTES];
        header[0..4].copy_from_slice(&STAGE2_MAGIC.to_le_bytes());
        let version = if quant_mode.residual_encoding() {
            STAGE2_VERSION
        } else if bits == Stage2Bits::Bit4 {
            STAGE2_VERSION_LEGACY
        } else {
            STAGE2_VERSION
        };
        header[4..8].copy_from_slice(&version.to_le_bytes());
        header[8..16].copy_from_slice(&(total_n as u64).to_le_bytes());
        header[16..20].copy_from_slice(&(stage2_dims as u32).to_le_bytes());
        header[20..24].copy_from_slice(&(bits.as_u8() as u32).to_le_bytes());
        header[24..28].copy_from_slice(&(meta.bytes_per_vec as u32).to_le_bytes());
        if version >= STAGE2_VERSION {
            header[28..32].copy_from_slice(&quant_mode.as_u32().to_le_bytes());
            header[32..36].copy_from_slice(&(stage2_dims as u32).to_le_bytes());
        }
        writer.write_all(&header)?;
        Ok(Self {
            writer,
            meta,
            written: 0,
        })
    }

    /// Create a new 4 KiB page-aligned `v3` Stage-2 file at `path` (`data_offset = 4096`,
    /// power-of-two row stride dividing 4096 so zero rows cross a 4 KiB page boundary).
    pub fn create_v3_aligned(
        path: impl AsRef<Path>,
        total_n: usize,
        stage2_dims: usize,
        quant_mode: Stage2QuantMode,
        bits: Stage2Bits,
    ) -> std::io::Result<Self> {
        let path = path.as_ref();
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let meta = Stage2Meta::for_v3_aligned(total_n, stage2_dims, quant_mode, bits);
        let file = File::create(path)?;
        let mut writer = std::io::BufWriter::with_capacity(8 * 1024 * 1024, file);
        let mut header = vec![0u8; STAGE2_V3_HEADER_BYTES];
        header[0..4].copy_from_slice(&STAGE2_MAGIC.to_le_bytes());
        header[4..8].copy_from_slice(&STAGE2_VERSION_V3.to_le_bytes());
        header[8..16].copy_from_slice(&(total_n as u64).to_le_bytes());
        header[16..20].copy_from_slice(&(stage2_dims as u32).to_le_bytes());
        header[20..24].copy_from_slice(&(bits.as_u8() as u32).to_le_bytes());
        header[24..28].copy_from_slice(&(meta.bytes_per_vec as u32).to_le_bytes());
        header[28..32].copy_from_slice(&quant_mode.as_u32().to_le_bytes());
        header[32..36].copy_from_slice(&(stage2_dims as u32).to_le_bytes());
        header[36..40].copy_from_slice(&(STAGE2_V3_HEADER_BYTES as u32).to_le_bytes());
        writer.write_all(&header)?;
        Ok(Self {
            writer,
            meta,
            written: 0,
        })
    }

    pub fn meta(&self) -> &Stage2Meta {
        &self.meta
    }

    /// Encode a contiguous batch of `n_rows` vectors (stride `full_dims`, using leading
    /// `meta.dims`) in parallel via Rayon and append to disk.
    pub fn write_batch(
        &mut self,
        rows_f32: &[f32],
        n_rows: usize,
        full_dims: usize,
    ) -> std::io::Result<()> {
        let dims = self.meta.dims;
        let bpv = self.meta.bytes_per_vec;
        let qm = self.meta.quant_mode;
        let bits = self.meta.bits;
        let raw_bpv = qm.bytes_per_vec(dims, bits);
        assert!(
            full_dims >= dims,
            "full_dims ({full_dims}) < stage2_dims ({dims})"
        );
        assert_eq!(rows_f32.len(), n_rows * full_dims);
        let mut encoded = vec![0u8; n_rows * bpv];
        encoded
            .par_chunks_mut(bpv)
            .enumerate()
            .for_each(|(i, dst)| {
                let row = &rows_f32[i * full_dims..i * full_dims + dims];
                encode_row(row, qm, bits, dims, &mut dst[..raw_bpv]);
            });
        self.writer.write_all(&encoded)?;
        self.written += n_rows;
        Ok(())
    }

    /// Flush, sync, and verify exact row count.
    pub fn finish(mut self) -> std::io::Result<Stage2Meta> {
        self.writer.flush()?;
        self.writer.get_ref().sync_all()?;
        if self.written != self.meta.n {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!(
                    "Stage2Writer wrote {} rows, expected {}",
                    self.written, self.meta.n
                ),
            ));
        }
        Ok(self.meta)
    }
}

impl Stage2Store {
    pub fn meta(&self) -> &Stage2Meta {
        &self.meta
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn bytes_per_vec(&self) -> usize {
        self.meta.bytes_per_vec
    }

    /// Number of leading dimensions encoded and scored by this Stage-2 store.
    pub fn stage2_dims(&self) -> usize {
        self.meta.stage2_dims
    }

    pub fn io_mode(&self) -> Stage2IoMode {
        self.io_mode
    }

    pub fn file_bytes(&self) -> u64 {
        self.file_bytes
    }

    /// Resolve [`Stage2IoMode::Auto`] against `file_bytes` / RAM budget.
    pub fn resolve_mode(
        requested: Stage2IoMode,
        file_bytes: u64,
        auto_mmap_bytes: u64,
    ) -> Stage2IoMode {
        match requested {
            Stage2IoMode::Auto => {
                if file_bytes <= auto_mmap_bytes {
                    Stage2IoMode::MmapPrefault
                } else {
                    Stage2IoMode::ParallelPread
                }
            }
            other => other,
        }
    }

    pub fn advise_random(&self) {
        #[cfg(unix)]
        if let Stage2Backing::Mmap(mmap) = &self.backing {
            let _ = mmap.advise(Advice::Random);
        }
    }

    /// Build contiguous Stage-2 file from fp32 rows (corpus-row order).
    pub fn build_from_f32<'a, F>(
        path: impl AsRef<Path>,
        rows: F,
        n: usize,
        dims: usize,
        bits: Stage2Bits,
    ) -> std::io::Result<Self>
    where
        F: Fn(usize) -> &'a [f32],
    {
        Self::build_from_f32_quant_bits(path, rows, n, dims, Stage2QuantMode::Full4Bit, bits)
    }

    /// Build contiguous Stage-2 file with an explicit quantization layout.
    pub fn build_from_f32_quant<'a, F>(
        path: impl AsRef<Path>,
        rows: F,
        n: usize,
        dims: usize,
        quant_mode: Stage2QuantMode,
    ) -> std::io::Result<Self>
    where
        F: Fn(usize) -> &'a [f32],
    {
        Self::build_from_f32_quant_bits(path, rows, n, dims, quant_mode, quant_mode.bits())
    }

    /// Build contiguous Stage-2 file encoding only the leading `stage2_dims` (`None` → `full_dims`).
    ///
    /// Validates `64 <= eff_dims <= full_dims` and persists `eff_dims` in header bytes `32..36`.
    pub fn build_from_f32_with_dims<'a, F>(
        path: impl AsRef<Path>,
        rows: F,
        n: usize,
        full_dims: usize,
        stage2_dims: Option<usize>,
        quant_mode: Stage2QuantMode,
        bits: Stage2Bits,
    ) -> std::io::Result<Self>
    where
        F: Fn(usize) -> &'a [f32],
    {
        let eff_dims = stage2_dims.unwrap_or(full_dims);
        if eff_dims < 64 || eff_dims > full_dims {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                format!("stage2_dims ({eff_dims}) must be in [64, full_dims ({full_dims})]"),
            ));
        }
        Self::build_from_f32_quant_bits(
            path,
            |i| &rows(i)[..eff_dims],
            n,
            eff_dims,
            quant_mode,
            bits,
        )
    }

    pub fn build_from_f32_quant_bits<'a, F>(
        path: impl AsRef<Path>,
        rows: F,
        n: usize,
        dims: usize,
        quant_mode: Stage2QuantMode,
        bits: Stage2Bits,
    ) -> std::io::Result<Self>
    where
        F: Fn(usize) -> &'a [f32],
    {
        let path = path.as_ref();
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let meta = Stage2Meta::for_quant_mode_bits(n, dims, quant_mode, bits);
        let mut file = File::create(path)?;
        let mut header = [0u8; STAGE2_HEADER_BYTES];
        header[0..4].copy_from_slice(&STAGE2_MAGIC.to_le_bytes());
        let version = if quant_mode.residual_encoding() {
            STAGE2_VERSION
        } else if bits == Stage2Bits::Bit4 {
            STAGE2_VERSION_LEGACY
        } else {
            STAGE2_VERSION
        };
        header[4..8].copy_from_slice(&version.to_le_bytes());
        header[8..16].copy_from_slice(&(n as u64).to_le_bytes());
        header[16..20].copy_from_slice(&(dims as u32).to_le_bytes());
        header[20..24].copy_from_slice(&(bits.as_u8() as u32).to_le_bytes());
        header[24..28].copy_from_slice(&(meta.bytes_per_vec as u32).to_le_bytes());
        if version >= STAGE2_VERSION {
            header[28..32].copy_from_slice(&quant_mode.as_u32().to_le_bytes());
            header[32..36].copy_from_slice(&(dims as u32).to_le_bytes());
        }
        file.write_all(&header)?;

        let mut buf = vec![0u8; meta.bytes_per_vec];
        let progress = (n / 20).max(1);
        for i in 0..n {
            encode_row(rows(i), quant_mode, bits, dims, &mut buf);
            file.write_all(&buf)?;
            if (i + 1) % progress == 0 || i + 1 == n {
                eprintln!(
                    "  stage2 encode {}/{} ({:.0}%)",
                    i + 1,
                    n,
                    100.0 * (i + 1) as f64 / n as f64
                );
            }
        }
        file.sync_all()?;
        drop(file);
        Self::open(path)
    }

    /// Build a 4 KiB page-aligned `v3` Stage-2 file (`data_offset = 4096`, power-of-two row stride
    /// dividing 4096, `0.00%` split-page reads).
    ///
    /// For zero-waste `512 B/vec` (`8` vectors per 4 KiB page) with `Bit8`, pass
    /// `dims = STAGE2_V3_BIT8_512B_DIMS` (`508`).
    pub fn build_from_f32_v3_aligned<'a, F>(
        path: impl AsRef<Path>,
        rows: F,
        n: usize,
        dims: usize,
        quant_mode: Stage2QuantMode,
        bits: Stage2Bits,
    ) -> std::io::Result<Self>
    where
        F: Fn(usize) -> &'a [f32],
    {
        let path = path.as_ref();
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let meta = Stage2Meta::for_v3_aligned(n, dims, quant_mode, bits);
        let raw_bpv = quant_mode.bytes_per_vec(dims, bits);
        let mut file = File::create(path)?;
        let mut header = vec![0u8; STAGE2_V3_HEADER_BYTES];
        header[0..4].copy_from_slice(&STAGE2_MAGIC.to_le_bytes());
        header[4..8].copy_from_slice(&STAGE2_VERSION_V3.to_le_bytes());
        header[8..16].copy_from_slice(&(n as u64).to_le_bytes());
        header[16..20].copy_from_slice(&(dims as u32).to_le_bytes());
        header[20..24].copy_from_slice(&(bits.as_u8() as u32).to_le_bytes());
        header[24..28].copy_from_slice(&(meta.bytes_per_vec as u32).to_le_bytes());
        header[28..32].copy_from_slice(&quant_mode.as_u32().to_le_bytes());
        header[32..36].copy_from_slice(&(dims as u32).to_le_bytes());
        header[36..40].copy_from_slice(&(STAGE2_V3_HEADER_BYTES as u32).to_le_bytes());
        file.write_all(&header)?;

        let mut buf = vec![0u8; meta.bytes_per_vec];
        for i in 0..n {
            buf[raw_bpv..].fill(0);
            encode_row(
                &rows(i)[..dims],
                quant_mode,
                bits,
                dims,
                &mut buf[..raw_bpv],
            );
            file.write_all(&buf)?;
        }
        file.sync_all()?;
        drop(file);
        Self::open(path)
    }

    /// Open with default [`Stage2IoMode::Auto`] and 2 GiB Auto budget.
    pub fn open(path: impl AsRef<Path>) -> std::io::Result<Self> {
        Self::open_with_mode(path, Stage2IoMode::Auto, 2 * 1024 * 1024 * 1024)
    }

    /// Open Stage-2 with an explicit I/O mode (and Auto mmap size budget).
    pub fn open_with_mode(
        path: impl AsRef<Path>,
        requested: Stage2IoMode,
        auto_mmap_bytes: u64,
    ) -> std::io::Result<Self> {
        let path = path.as_ref().to_path_buf();
        let file = File::open(&path)?;
        let file_bytes = file.metadata()?.len();
        let meta = read_meta_from_file(&file, file_bytes)?;
        let io_mode = Self::resolve_mode(requested, file_bytes, auto_mmap_bytes);

        let backing = match io_mode {
            Stage2IoMode::ParallelPread | Stage2IoMode::IoUring => Stage2Backing::File(file),
            Stage2IoMode::Mmap | Stage2IoMode::MmapPrefault => {
                // SAFETY: The file is mapped read-only after its header and length have been
                // validated. The only writer through this store is `append_rows`, which takes
                // `&mut self` and replaces the mapping afterwards; other users must likewise
                // leave the underlying file unmodified and untruncated while it is mapped.
                let mmap = unsafe { MmapOptions::new().map(&file)? };
                drop(file);
                if io_mode == Stage2IoMode::MmapPrefault {
                    prefault_mmap(&mmap)?;
                } else {
                    #[cfg(unix)]
                    let _ = mmap.advise(Advice::Random);
                }
                Stage2Backing::Mmap(mmap)
            }
            Stage2IoMode::Auto => unreachable!("resolve_mode never returns Auto"),
        };

        Ok(Self {
            backing,
            meta,
            path,
            io_mode,
            file_bytes,
        })
    }

    /// Drop Stage-2 pages from the page cache (cold-start benches).
    ///
    /// Returns [`std::io::ErrorKind::Unsupported`] on non-Unix platforms.
    pub fn drop_page_cache(&self) -> std::io::Result<()> {
        match &self.backing {
            Stage2Backing::Mmap(mmap) => {
                #[cfg(unix)]
                {
                    // SAFETY: This is a read-only shared file mapping created by `MmapOptions::map`.
                    // Discarding its pages does not unmap the address range, and subsequent accesses
                    // reload the same bytes from the underlying file, which is assumed immutable
                    // while mapped.
                    let _ = unsafe { mmap.unchecked_advise(UncheckedAdvice::DontNeed) };
                }
                #[cfg(not(unix))]
                let _ = mmap;
                // Also advise via a fresh fd for kernel page-cache eviction.
                Self::drop_page_cache_path(&self.path)?;
                Ok(())
            }
            Stage2Backing::File(file) => fadvise_dontneed(file),
        }
    }

    /// Also drop via a fresh fd (useful after mmap-backed open).
    ///
    /// Returns [`std::io::ErrorKind::Unsupported`] on non-Unix platforms.
    pub fn drop_page_cache_path(path: impl AsRef<Path>) -> std::io::Result<()> {
        let file = File::open(path)?;
        fadvise_dontneed(&file)
    }
}

#[cfg(test)]
mod tests;
