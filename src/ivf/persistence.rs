//! Store and load IVF blocks and routing tables.

use super::*;

/// Backing storage for packed [`PaxBlock64`] blocks: either an owned heap `Vec` or a
/// `MAP_PRIVATE` copy-on-write memory mapping over `blocks.bin`.
///
/// Using `MAP_PRIVATE` (`MmapOptions::map_copy`) makes `open()` sub-millisecond with zero
/// upfront heap copy, respects [`SlabResidency`] (`MADV_WILLNEED` vs lazy paging), and ensures
/// in-memory `tombstone_mask` flips never mutate `blocks.bin` on disk outside atomic compaction.
pub enum BlockSlab {
    Owned(Vec<PaxBlock64>),
    MmapCopy { mmap: memmap2::MmapMut, len: usize },
}

impl Clone for BlockSlab {
    /// Clone into owned storage so rollback-safe staging never aliases a live `MAP_PRIVATE` slab.
    fn clone(&self) -> Self {
        Self::Owned(self.deref().to_vec())
    }
}

impl std::fmt::Debug for BlockSlab {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Owned(v) => f.debug_tuple("BlockSlab::Owned").field(&v.len()).finish(),
            Self::MmapCopy { len, .. } => f.debug_tuple("BlockSlab::MmapCopy").field(len).finish(),
        }
    }
}

impl BlockSlab {
    pub fn empty() -> Self {
        Self::Owned(Vec::new())
    }

    pub fn is_mmap(&self) -> bool {
        matches!(self, Self::MmapCopy { .. })
    }

    pub fn push(&mut self, block: PaxBlock64) {
        self.make_owned().push(block);
    }

    /// Ensure backing storage is an owned `Vec<PaxBlock64>` (used during compaction repack).
    pub fn make_owned(&mut self) -> &mut Vec<PaxBlock64> {
        if !matches!(self, Self::Owned(_)) {
            let owned = self.deref().to_vec();
            *self = Self::Owned(owned);
        }
        match self {
            Self::Owned(v) => v,
            Self::MmapCopy { .. } => unreachable!(),
        }
    }

    /// Map `blocks.bin` with `MAP_PRIVATE` copy-on-write semantics and apply `residency` advice.
    pub fn open_mmap(path: impl AsRef<Path>, residency: SlabResidency) -> std::io::Result<Self> {
        let path = path.as_ref();
        let file = File::open(path)?;
        let size = file.metadata()?.len() as usize;
        if !size.is_multiple_of(BLOCK_BYTES) {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("blocks.bin size {size} not multiple of {BLOCK_BYTES}"),
            ));
        }
        let n = size / BLOCK_BYTES;
        if n == 0 {
            return Ok(Self::Owned(Vec::new()));
        }
        // SAFETY: `blocks.bin` is only replaced atomically via temp+rename (never truncated in
        // place while open), and `map_copy` uses `MAP_PRIVATE` copy-on-write so in-memory
        // tombstone writes never modify the underlying file.
        let mmap = unsafe { memmap2::MmapOptions::new().map_copy(&file)? };
        if !(mmap.as_ptr() as usize).is_multiple_of(std::mem::align_of::<PaxBlock64>()) {
            let mut blocks = vec![PaxBlock64::zeroed(); n];
            bytemuck::cast_slice_mut::<PaxBlock64, u8>(&mut blocks).copy_from_slice(&mmap);
            return Ok(Self::Owned(blocks));
        }
        #[cfg(unix)]
        match residency {
            SlabResidency::RamLocked | SlabResidency::MmapWillneed => {
                let _ = mmap.advise(memmap2::Advice::WillNeed);
            }
            SlabResidency::DirectNvme => {
                let _ = mmap.advise(memmap2::Advice::Random);
            }
        }
        #[cfg(not(unix))]
        let _ = residency;
        Ok(Self::MmapCopy { mmap, len: n })
    }
}

impl From<Vec<PaxBlock64>> for BlockSlab {
    fn from(v: Vec<PaxBlock64>) -> Self {
        Self::Owned(v)
    }
}

impl Deref for BlockSlab {
    type Target = [PaxBlock64];

    #[inline]
    fn deref(&self) -> &[PaxBlock64] {
        match self {
            Self::Owned(v) => v.as_slice(),
            Self::MmapCopy { mmap, len } => {
                assert!(
                    *len <= mmap.len() / BLOCK_BYTES
                        && (mmap.as_ptr() as usize)
                            .is_multiple_of(std::mem::align_of::<PaxBlock64>()),
                    "invalid mapped BlockSlab length or alignment"
                );
                // SAFETY: The checks above ensure that `mmap` contains at least `len` complete
                // `PaxBlock64` values and is aligned for that type. `PaxBlock64` is `Pod`, so
                // every initialized byte pattern is valid, and the returned slice borrows the
                // mapping.
                unsafe { std::slice::from_raw_parts(mmap.as_ptr() as *const PaxBlock64, *len) }
            }
        }
    }
}

impl DerefMut for BlockSlab {
    #[inline]
    fn deref_mut(&mut self) -> &mut [PaxBlock64] {
        match self {
            Self::Owned(v) => v.as_mut_slice(),
            Self::MmapCopy { mmap, len } => {
                assert!(
                    *len <= mmap.len() / BLOCK_BYTES
                        && (mmap.as_ptr() as usize)
                            .is_multiple_of(std::mem::align_of::<PaxBlock64>()),
                    "invalid mapped BlockSlab length or alignment"
                );
                // SAFETY: The checks above ensure that `mmap` contains at least `len` complete
                // `PaxBlock64` values and is aligned for that type. `PaxBlock64` is `Pod`, so
                // every initialized byte pattern is valid. `&mut self` gives exclusive access to
                // the writable mapping for the lifetime of the returned slice.
                unsafe {
                    std::slice::from_raw_parts_mut(mmap.as_mut_ptr() as *mut PaxBlock64, *len)
                }
            }
        }
    }
}

pub(super) const IVF_BIN_MAGIC: [u8; 4] = *b"IVF1";
pub(super) const IVF_BIN_VERSION: u32 = 1;
pub(super) const IVF_BIN_HEADER_BYTES: usize = 64;
pub(super) const IVF_FLAG_HAS_MRL: u32 = 1 << 0;
pub(super) const IVF_FLAG_HAS_OMEANS: u32 = 1 << 1;
pub(super) const IVF_FLAG_OMEANS_HAS_MEMBERS_MRL: u32 = 1 << 2;
pub(super) const IVF_MAX_DIMS: usize = 16_384;
pub(super) const IVF_MAX_NLIST: usize = 1_048_576;

pub(super) fn encode_ivf_bin(ivf: &IvfIndex) -> std::io::Result<Vec<u8>> {
    let has_mrl = ivf.nlist > 0 && ivf.centroids_mrl.len() == ivf.nlist * MRL_CENTROID_DIMS;
    let omeans_ref = ivf.omeans.as_ref().filter(|o| o.is_valid(ivf.nlist));
    let omeans_has_members_mrl =
        omeans_ref.is_some_and(|o| o.members_mrl.len() == ivf.nlist * MRL_CENTROID_DIMS);
    let mut flags = 0u32;
    if has_mrl {
        flags |= IVF_FLAG_HAS_MRL;
    }
    if omeans_ref.is_some() {
        flags |= IVF_FLAG_HAS_OMEANS;
    }
    if omeans_has_members_mrl {
        flags |= IVF_FLAG_OMEANS_HAS_MEMBERS_MRL;
    }
    let n_coarse = omeans_ref.map_or(0u32, |o| o.n_coarse as u32);

    let mut payload = Vec::new();
    payload.extend_from_slice(bytemuck::cast_slice(&ivf.centroids));
    if has_mrl {
        payload.extend_from_slice(bytemuck::cast_slice(&ivf.centroids_mrl));
    }
    for &(lo, hi) in &ivf.cluster_ranges {
        payload.extend_from_slice(&lo.to_le_bytes());
        payload.extend_from_slice(&hi.to_le_bytes());
    }
    payload.extend_from_slice(bytemuck::cast_slice(&ivf.row_perm));
    payload.extend_from_slice(bytemuck::cast_slice(&ivf.cluster_radius));
    if let Some(o) = omeans_ref {
        payload.extend_from_slice(bytemuck::cast_slice(&o.coarse_centroids));
        payload.extend_from_slice(bytemuck::cast_slice(&o.cell_offsets));
        payload.extend_from_slice(bytemuck::cast_slice(&o.cell_members));
        if omeans_has_members_mrl {
            payload.extend_from_slice(bytemuck::cast_slice(&o.members_mrl));
        }
    }

    let crc = crc32fast::hash(&payload);
    let mut out = Vec::with_capacity(IVF_BIN_HEADER_BYTES + payload.len());
    let mut hdr = [0u8; IVF_BIN_HEADER_BYTES];
    hdr[0..4].copy_from_slice(&IVF_BIN_MAGIC);
    hdr[4..8].copy_from_slice(&IVF_BIN_VERSION.to_le_bytes());
    hdr[8..12].copy_from_slice(&(ivf.nlist as u32).to_le_bytes());
    hdr[12..16].copy_from_slice(&(ivf.cluster_dims as u32).to_le_bytes());
    hdr[16..24].copy_from_slice(&(ivf.row_perm.len() as u64).to_le_bytes());
    hdr[24..32].copy_from_slice(&ivf.next_id.to_le_bytes());
    hdr[32..40].copy_from_slice(&ivf.pass1_secs.to_le_bytes());
    hdr[40..48].copy_from_slice(&ivf.active_per_block.to_le_bytes());
    hdr[48..52].copy_from_slice(&flags.to_le_bytes());
    hdr[52..56].copy_from_slice(&n_coarse.to_le_bytes());
    hdr[56..60].copy_from_slice(&crc.to_le_bytes());
    out.extend_from_slice(&hdr);
    out.extend_from_slice(&payload);
    Ok(out)
}

pub(super) fn decode_ivf_bin(path: &Path) -> std::io::Result<IvfIndex> {
    let bad = |msg: String| std::io::Error::new(std::io::ErrorKind::InvalidData, msg);
    let mut f = File::open(path)?;
    let file_len = f.metadata()?.len();
    if file_len < IVF_BIN_HEADER_BYTES as u64 {
        return Err(bad(format!(
            "truncated ivf.bin: {file_len} bytes < {IVF_BIN_HEADER_BYTES}"
        )));
    }
    let mut hdr = [0u8; IVF_BIN_HEADER_BYTES];
    f.read_exact(&mut hdr)?;
    if hdr[0..4] != IVF_BIN_MAGIC {
        return Err(bad("bad ivf.bin magic (expected IVF1)".into()));
    }
    let version = u32::from_le_bytes(hdr[4..8].try_into().unwrap());
    if version != IVF_BIN_VERSION {
        return Err(bad(format!("unsupported ivf.bin version {version}")));
    }
    let nlist = u32::from_le_bytes(hdr[8..12].try_into().unwrap()) as usize;
    let cluster_dims = u32::from_le_bytes(hdr[12..16].try_into().unwrap()) as usize;
    let row_perm_len = u64::from_le_bytes(hdr[16..24].try_into().unwrap()) as usize;
    let next_id = u64::from_le_bytes(hdr[24..32].try_into().unwrap());
    let pass1_secs = f64::from_le_bytes(hdr[32..40].try_into().unwrap());
    let active_per_block = f64::from_le_bytes(hdr[40..48].try_into().unwrap());
    let flags = u32::from_le_bytes(hdr[48..52].try_into().unwrap());
    let n_coarse = u32::from_le_bytes(hdr[52..56].try_into().unwrap()) as usize;
    let expected_crc = u32::from_le_bytes(hdr[56..60].try_into().unwrap());

    if nlist > IVF_MAX_NLIST || cluster_dims > IVF_MAX_DIMS {
        return Err(bad(format!(
            "ivf.bin dims/nlist out of bounds (nlist={nlist}, cluster_dims={cluster_dims})"
        )));
    }
    let has_mrl = (flags & IVF_FLAG_HAS_MRL) != 0;
    let has_omeans = (flags & IVF_FLAG_HAS_OMEANS) != 0;
    let omeans_has_members_mrl = (flags & IVF_FLAG_OMEANS_HAS_MEMBERS_MRL) != 0;

    // Checked exact byte-size calculation BEFORE allocating any payload buffer.
    let mut need: u64 = 0;
    let add = |acc: &mut u64, count: usize, elem: usize| -> std::io::Result<()> {
        let bytes = (count as u64)
            .checked_mul(elem as u64)
            .ok_or_else(|| bad("ivf.bin section size overflow".into()))?;
        *acc = acc
            .checked_add(bytes)
            .ok_or_else(|| bad("ivf.bin total size overflow".into()))?;
        Ok(())
    };
    let centroids_elems = nlist
        .checked_mul(cluster_dims)
        .ok_or_else(|| bad("ivf.bin centroids overflow".into()))?;
    add(&mut need, centroids_elems, 4)?;
    let mrl_elems = if has_mrl {
        nlist
            .checked_mul(MRL_CENTROID_DIMS)
            .ok_or_else(|| bad("ivf.bin centroids_mrl overflow".into()))?
    } else {
        0
    };
    add(&mut need, mrl_elems, 4)?;
    add(&mut need, nlist, 8)?;
    add(&mut need, row_perm_len, 4)?;
    add(&mut need, nlist, 4)?;
    if has_omeans {
        if n_coarse == 0 || n_coarse > IVF_MAX_NLIST {
            return Err(bad(format!("ivf.bin invalid n_coarse {n_coarse}")));
        }
        let cc_elems = n_coarse
            .checked_mul(MRL_CENTROID_DIMS)
            .ok_or_else(|| bad("ivf.bin coarse_centroids overflow".into()))?;
        add(&mut need, cc_elems, 4)?;
        add(&mut need, n_coarse + 1, 4)?;
        add(&mut need, nlist, 2)?;
        if omeans_has_members_mrl {
            let mm_elems = nlist
                .checked_mul(MRL_CENTROID_DIMS)
                .ok_or_else(|| bad("ivf.bin members_mrl overflow".into()))?;
            add(&mut need, mm_elems, 4)?;
        }
    }
    let expected_file_len = (IVF_BIN_HEADER_BYTES as u64)
        .checked_add(need)
        .ok_or_else(|| bad("ivf.bin file length overflow".into()))?;
    if file_len != expected_file_len {
        return Err(bad(format!(
            "ivf.bin size mismatch: file_len={file_len} != expected={expected_file_len}"
        )));
    }

    let mut payload = vec![0u8; need as usize];
    f.read_exact(&mut payload)?;
    let actual_crc = crc32fast::hash(&payload);
    if actual_crc != expected_crc {
        return Err(bad(format!(
            "ivf.bin CRC32 mismatch: got {actual_crc:#x}, expected {expected_crc:#x}"
        )));
    }

    let mut pos = 0usize;
    let take_f32 = |pos: &mut usize, count: usize| -> Vec<f32> {
        let bytes = &payload[*pos..*pos + count * 4];
        *pos += count * 4;
        let mut out = vec![0.0_f32; count];
        bytemuck::cast_slice_mut::<f32, u8>(&mut out).copy_from_slice(bytes);
        out
    };
    let take_u32 = |pos: &mut usize, count: usize| -> Vec<u32> {
        let bytes = &payload[*pos..*pos + count * 4];
        *pos += count * 4;
        let mut out = vec![0u32; count];
        bytemuck::cast_slice_mut::<u32, u8>(&mut out).copy_from_slice(bytes);
        out
    };
    let take_u16 = |pos: &mut usize, count: usize| -> Vec<u16> {
        let bytes = &payload[*pos..*pos + count * 2];
        *pos += count * 2;
        let mut out = vec![0u16; count];
        bytemuck::cast_slice_mut::<u16, u8>(&mut out).copy_from_slice(bytes);
        out
    };

    let centroids = take_f32(&mut pos, centroids_elems);
    let centroids_mrl = if has_mrl {
        take_f32(&mut pos, mrl_elems)
    } else {
        Vec::new()
    };
    let ranges_flat = take_u32(&mut pos, nlist * 2);
    let cluster_ranges: Vec<(u32, u32)> = (0..ranges_flat.len() / 2)
        .map(|i| (ranges_flat[i * 2], ranges_flat[i * 2 + 1]))
        .collect();
    let row_perm = take_u32(&mut pos, row_perm_len);
    let cluster_radius = take_f32(&mut pos, nlist);
    let omeans = if has_omeans {
        let coarse_centroids = take_f32(&mut pos, n_coarse * MRL_CENTROID_DIMS);
        let cell_offsets = take_u32(&mut pos, n_coarse + 1);
        let cell_members = take_u16(&mut pos, nlist);
        let members_mrl = if omeans_has_members_mrl {
            take_f32(&mut pos, nlist * MRL_CENTROID_DIMS)
        } else {
            Vec::new()
        };
        Some(OMeansCoarse {
            n_coarse,
            coarse_centroids,
            cell_offsets,
            cell_members,
            members_mrl,
        })
    } else {
        None
    };

    Ok(IvfIndex {
        nlist,
        cluster_dims,
        centroids,
        centroids_mrl,
        cluster_ranges,
        row_perm,
        cluster_radius,
        pass1_secs,
        active_per_block,
        omeans,
        next_id,
    })
}

/// Persist IVF slab + binary routing table atomically under `dir` (`blocks.bin` + `ivf.bin`).
///
/// Both files are committed through a recovery journal. If the process stops during the
/// commit, the next load completes or discards the whole commit.
pub fn save_ivf_index(
    dir: impl AsRef<Path>,
    blocks: &[PaxBlock64],
    ivf: &IvfIndex,
) -> std::io::Result<()> {
    save_ivf_with_metadata(
        dir.as_ref(),
        blocks,
        ivf,
        crate::commit::MetadataChange::Keep,
    )
}

pub(crate) fn save_ivf_with_metadata(
    dir: &Path,
    blocks: &[PaxBlock64],
    ivf: &IvfIndex,
    metadata: crate::commit::MetadataChange<'_>,
) -> std::io::Result<()> {
    let bin_bytes = encode_ivf_bin(ivf)?;
    crate::commit::commit_ivf(dir, blocks, &bin_bytes, metadata)
}

pub(crate) fn prepare_ivf_with_metadata(
    dir: &Path,
    blocks: &[PaxBlock64],
    ivf: &IvfIndex,
    metadata: crate::commit::MetadataChange<'_>,
) -> std::io::Result<crate::commit::PreparedCommit> {
    let bin_bytes = encode_ivf_bin(ivf)?;
    crate::commit::PreparedCommit::new(dir, blocks, &bin_bytes, metadata)
}

pub(crate) fn encoded_ivf(ivf: &IvfIndex) -> std::io::Result<Vec<u8>> {
    encode_ivf_bin(ivf)
}

/// Load `IvfIndex` routing metadata preferentially from binary `ivf.bin`, falling back to
/// legacy `ivf.json` for 100% compatibility with `v0.4.0` indexes.
pub fn load_ivf_meta(dir: impl AsRef<Path>) -> std::io::Result<IvfIndex> {
    let dir = dir.as_ref();
    crate::commit::recover(dir)?;
    let bin_path = dir.join("ivf.bin");
    let ivf = if bin_path.is_file() {
        decode_ivf_bin(&bin_path)?
    } else {
        let meta = fs::read_to_string(dir.join("ivf.json"))?;
        serde_json::from_str(&meta)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?
    };
    // Prefix repair happens only after cross-file validation in the slab loaders.
    // `load_ivf_meta` still repairs a missing prefix so direct metadata callers keep
    // the previous `ensure_mrl_prefix` behavior, without panicking on bad dims.
    let mut ivf = ivf;
    ivf.try_ensure_mrl_prefix()?;
    ivf.ensure_omeans(1);
    Ok(ivf)
}

pub(super) fn decode_ivf_meta_raw(dir: &Path) -> std::io::Result<IvfIndex> {
    let bin_path = dir.join("ivf.bin");
    if bin_path.is_file() {
        decode_ivf_bin(&bin_path)
    } else {
        let meta = fs::read_to_string(dir.join("ivf.json"))?;
        serde_json::from_str(&meta)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))
    }
}

pub(super) fn finish_loaded_ivf(mut ivf: IvfIndex, n_blocks: usize) -> std::io::Result<IvfIndex> {
    ivf.validate_against_blocks(n_blocks)?;
    ivf.try_ensure_mrl_prefix()?;
    ivf.ensure_omeans(1);
    Ok(ivf)
}

pub(super) fn verify_block_crcs(blocks: &[PaxBlock64]) -> std::io::Result<()> {
    if let Some(bad_idx) = blocks
        .par_iter()
        .enumerate()
        .find_map_first(|(i, b)| (!b.verify_crc()).then_some(i))
    {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("corrupt PaxBlock64 CRC32 at block {bad_idx}"),
        ));
    }
    Ok(())
}

/// Load IVF slab via `MAP_PRIVATE` mmap (`blocks.bin`) + binary `ivf.bin` (with `ivf.json` fallback).
pub fn load_ivf_index_mmap(
    dir: impl AsRef<Path>,
    residency: SlabResidency,
) -> std::io::Result<(BlockSlab, IvfIndex)> {
    load_ivf_index_mmap_verified(dir, residency, false)
}

/// Like [`load_ivf_index_mmap`], optionally verifying every `PaxBlock64` CRC32 checksum.
/// Cross-file validation from untrusted-index hardening applies to both `ivf.bin` and `ivf.json`.
pub fn load_ivf_index_mmap_verified(
    dir: impl AsRef<Path>,
    residency: SlabResidency,
    verify_crcs: bool,
) -> std::io::Result<(BlockSlab, IvfIndex)> {
    let dir = dir.as_ref();
    crate::commit::recover(dir)?;
    let blocks = BlockSlab::open_mmap(dir.join("blocks.bin"), residency)?;
    if blocks.first().is_some_and(|b| !b.is_v2_fastscan()) {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "legacy v1 PaxBlock64 slab detected (missing BLOCK_FLAG_V2_FASTSCAN); rebuild index for v2 FastScan",
        ));
    }
    if verify_crcs {
        verify_block_crcs(&blocks)?;
    }
    let mut ivf = finish_loaded_ivf(decode_ivf_meta_raw(dir)?, blocks.len())?;
    if ivf.active_per_block == 0.0 && !blocks.is_empty() {
        let active: u64 = blocks.iter().map(|b| b.active_count() as u64).sum();
        ivf.active_per_block = active as f64 / blocks.len() as f64;
    }
    Ok((blocks, ivf))
}

/// Load IVF slab + routing table previously written by [`save_ivf_index`] into an owned `Vec`.
pub fn load_ivf_index(dir: impl AsRef<Path>) -> std::io::Result<(Vec<PaxBlock64>, IvfIndex)> {
    load_ivf_index_verified(dir, false)
}

/// Like [`load_ivf_index`], optionally verifying every `PaxBlock64` CRC32 checksum in parallel
/// when `verify_crcs` is `true` (recommended when opening downloaded/untrusted indexes).
pub fn load_ivf_index_verified(
    dir: impl AsRef<Path>,
    verify_crcs: bool,
) -> std::io::Result<(Vec<PaxBlock64>, IvfIndex)> {
    let dir = dir.as_ref();
    crate::commit::recover(dir)?;
    let meta = fs::metadata(dir.join("blocks.bin"))?;
    let size = meta.len() as usize;
    if !size.is_multiple_of(BLOCK_BYTES) {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("blocks.bin size {size} not multiple of {BLOCK_BYTES}"),
        ));
    }
    let n = size / BLOCK_BYTES;
    let mut blocks = vec![PaxBlock64::zeroed(); n];
    {
        let dst: &mut [u8] = bytemuck::cast_slice_mut(&mut blocks);
        File::open(dir.join("blocks.bin"))?.read_exact(dst)?;
    }
    if blocks.first().is_some_and(|b| !b.is_v2_fastscan()) {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "legacy v1 PaxBlock64 slab detected (missing BLOCK_FLAG_V2_FASTSCAN); rebuild index for v2 FastScan",
        ));
    }
    if verify_crcs {
        verify_block_crcs(&blocks)?;
    }
    let mut ivf = finish_loaded_ivf(decode_ivf_meta_raw(dir)?, blocks.len())?;
    if ivf.active_per_block == 0.0 && !blocks.is_empty() {
        let active: u64 = blocks.iter().map(|b| b.active_count() as u64).sum();
        ivf.active_per_block = active as f64 / blocks.len() as f64;
    }
    Ok((blocks, ivf))
}
