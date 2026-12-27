//! FP16 Stage-2 storage and overhead calculations.

use super::*;

/// Direct raw-`f16` Stage-2 reranker backed by a headerless corpus file
/// (`n × dims × 2` bytes of little-endian `f16`, e.g. `corpus.f16`).
///
/// Uses `ParallelPread` (sorted-ID `pread` via `rayon`) for `0 GiB` extra RAM.
pub struct Stage2Fp16Store {
    pub(super) file: File,
    pub(super) n: usize,
    pub(super) dims: usize,
    pub(super) bytes_per_vec: usize,
    pub(super) file_bytes: u64,
}

impl Stage2Fp16Store {
    pub fn open(path: impl AsRef<Path>, dims: usize) -> std::io::Result<Self> {
        let file = File::open(path.as_ref())?;
        let file_bytes = file.metadata()?.len();
        let bytes_per_vec = dims * 2;
        if bytes_per_vec == 0 || !file_bytes.is_multiple_of(bytes_per_vec as u64) {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("raw f16 size {file_bytes} not a multiple of {bytes_per_vec}"),
            ));
        }
        let n = (file_bytes / bytes_per_vec as u64) as usize;
        Ok(Self {
            file,
            n,
            dims,
            bytes_per_vec,
            file_bytes,
        })
    }

    pub fn n(&self) -> usize {
        self.n
    }

    pub fn dims(&self) -> usize {
        self.dims
    }

    pub fn bytes_per_vec(&self) -> usize {
        self.bytes_per_vec
    }

    pub fn file_bytes(&self) -> u64 {
        self.file_bytes
    }

    pub fn drop_page_cache(&self) -> std::io::Result<()> {
        fadvise_dontneed(&self.file)
    }

    /// Score `ids` via sorted-ID parallel `pread` against raw `f16` rows and return top-`k`.
    pub fn rerank_top_k(
        &self,
        query: &[f32],
        ids: &[usize],
        k: usize,
    ) -> std::io::Result<Vec<(usize, f32)>> {
        use crate::file_io::FileExt;
        let k = k.min(ids.len()).max(1);
        let bpv = self.bytes_per_vec;
        let dims = self.dims;
        let n = self.n;
        let mut order: Vec<usize> = ids.iter().copied().filter(|&id| id < n).collect();
        order.sort_unstable();
        let mut scored: Vec<(usize, f32)> = if rayon::current_num_threads() <= 1 {
            let mut buf = vec![0u8; bpv];
            let mut out = Vec::with_capacity(order.len());
            for id in order {
                self.file.read_exact_at(&mut buf, id as u64 * bpv as u64)?;
                let mut dot = 0.0f32;
                for d in 0..dims {
                    let bits = u16::from_le_bytes([buf[d * 2], buf[d * 2 + 1]]);
                    dot += query[d] * f16::from_bits(bits).to_f32();
                }
                out.push((id, dot));
            }
            out
        } else {
            order
                .par_iter()
                .map_init(
                    || vec![0u8; bpv],
                    |buf, &id| -> std::io::Result<(usize, f32)> {
                        self.file.read_exact_at(buf, id as u64 * bpv as u64)?;
                        let mut dot = 0.0f32;
                        for d in 0..dims {
                            let bits = u16::from_le_bytes([buf[d * 2], buf[d * 2 + 1]]);
                            dot += query[d] * f16::from_bits(bits).to_f32();
                        }
                        Ok((id, dot))
                    },
                )
                .collect::<std::io::Result<Vec<_>>>()?
        };
        if scored.len() > k {
            scored.select_nth_unstable_by(k, |a, b| b.1.total_cmp(&a.1));
            scored.truncate(k);
        }
        scored.sort_by(|a, b| b.1.total_cmp(&a.1));
        Ok(scored)
    }
}

/// Disk overhead helpers for reports.
pub fn stage2_overhead_bytes(n: usize, quant_mode: Stage2QuantMode, dims: usize) -> (usize, f64) {
    let bpv = quant_mode.bytes_per_vec(dims, quant_mode.bits());
    let total = STAGE2_HEADER_BYTES + n * bpv;
    (bpv, total as f64 / (1024.0 * 1024.0))
}

pub fn stage2_overhead_bytes_bits(n: usize, bits: Stage2Bits, dims: usize) -> (usize, f64) {
    let bpv = bits.bytes_per_vec(dims);
    let total = STAGE2_HEADER_BYTES + n * bpv;
    (bpv, total as f64 / (1024.0 * 1024.0))
}
