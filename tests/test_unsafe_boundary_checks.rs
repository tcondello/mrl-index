#![deny(clippy::undocumented_unsafe_blocks)]

use std::ops::{Deref, DerefMut};
use std::panic::{catch_unwind, AssertUnwindSafe};

use mrl_index::ivf::{assign_centroids_mrl_batch, BlockSlab};
use mrl_index::rotation::OrthogonalRotation;

#[test]
fn mapped_slab_rejects_invalid_length_and_allows_valid_access() {
    let mmap = memmap2::MmapMut::map_anon(4096).unwrap();
    assert!((mmap.as_ptr() as usize).is_multiple_of(std::mem::align_of::<mrl_index::PaxBlock64>()));
    let mut valid = BlockSlab::MmapCopy { mmap, len: 1 };
    assert_eq!(valid.deref().len(), 1);
    valid.deref_mut()[0].header.min_timestamp = 42;
    assert_eq!(valid.deref()[0].header.min_timestamp, 42);

    let mmap = memmap2::MmapMut::map_anon(4096).unwrap();
    let mut invalid = BlockSlab::MmapCopy { mmap, len: 2 };
    assert!(catch_unwind(AssertUnwindSafe(|| invalid.deref().len())).is_err());
    assert!(catch_unwind(AssertUnwindSafe(|| invalid.deref_mut().len())).is_err());
}

#[test]
fn rotation_rejects_overflowing_dimensions() {
    let big = 1usize << (usize::BITS / 2);
    assert!(OrthogonalRotation::from_row_major(big, big, Vec::new()).is_err());
    assert!(OrthogonalRotation::fit_svd_from_sample(&[], big, big).is_err());

    let rot = OrthogonalRotation::from_row_major(2, 2, vec![1.0, 0.0, 0.0, 1.0]).unwrap();
    let mut out = [0.0; 2];
    rot.rotate_query_into(&[3.0, 4.0], &mut out);
    assert_eq!(out, [3.0, 4.0]);
    assert_eq!(rot.rotate_batch(&[3.0, 4.0], 1), vec![3.0, 4.0]);

    let huge = 1usize << (usize::BITS - 1);
    assert!(catch_unwind(AssertUnwindSafe(|| {
        rot.rotate_batch_into(&[], huge, &mut []);
    }))
    .is_err());
}

#[test]
fn centroid_assignment_rejects_overflowing_dimensions() {
    let batch = vec![0.0; 2 * 64];
    let huge = 1usize << (usize::BITS - 1);
    let result = catch_unwind(|| assign_centroids_mrl_batch(&batch, 2, 64, &[], &[], huge));
    assert!(result.is_err());
}

#[cfg(feature = "embed-gemma")]
#[test]
fn gemma_gemm_checks_bounds_and_supports_strided_views() {
    use mrl_index::gemma_embed::{gemm_nt_f32, gemm_strided_f32};

    let a = [1.0, 2.0, 3.0, 4.0];
    let b = [5.0, 6.0];
    let mut c = [0.0; 2];
    gemm_nt_f32(&a, &b, &mut c, 2, 1, 2);
    assert_eq!(c, [17.0, 39.0]);

    assert!(catch_unwind(|| {
        let mut out = [0.0; 1];
        gemm_nt_f32(&[1.0], &[1.0, 1.0], &mut out, 1, 1, 2);
    })
    .is_err());

    // The final row of each strided view ends immediately after its used elements.
    let a = [1.0, 2.0, 0.0, 3.0, 4.0];
    let b = [1.0, 0.0, 0.0, 0.0, 1.0];
    let mut out = [0.0; 4];
    gemm_strided_f32(true, 2, 2, 2, 1.0, &a, 3, &b, 3, 0.0, &mut out, 2);
    assert_eq!(out, [1.0, 2.0, 3.0, 4.0]);

    let mut strided_out = [0.0; 5];
    gemm_strided_f32(false, 2, 2, 2, 1.0, &a, 3, &b, 3, 0.0, &mut strided_out, 3);
    assert_eq!(strided_out, [1.0, 2.0, 0.0, 3.0, 4.0]);

    assert!(catch_unwind(|| {
        let mut out = [0.0; 1];
        gemm_strided_f32(false, 2, 2, 2, 1.0, &a, 3, &b, 3, 0.0, &mut out, 2);
    })
    .is_err());
    assert!(catch_unwind(|| {
        let mut out = [0.0; 4];
        gemm_strided_f32(false, 2, 2, 2, 1.0, &a, 3, &b, 3, 0.0, &mut out, 1);
    })
    .is_err());
}
