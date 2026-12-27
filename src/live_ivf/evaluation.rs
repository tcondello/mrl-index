//! Evaluate recall of the live IVF index.

use super::*;

/// Eval ANN recall for [`LiveIvfIndex`] against neighbor lists.
///
/// Matches the retrieval-bench protocol: Stage-2 refine then exact fp32 IP
/// rerank over corpus rows.
pub fn eval_live_ivf_recall(
    live: &LiveIvfIndex,
    queries: impl Fn(usize) -> Vec<f32>,
    corpus: impl Fn(usize) -> Vec<f32>,
    neighbors: &[Vec<usize>],
    n_queries: usize,
    nprobe: usize,
    shortlist: usize,
) -> (f64, f64, f64, f64) {
    let mut r10 = 0.0;
    let mut r100 = 0.0;
    let mut scan = 0.0;
    let mut s2 = 0.0;
    for qi in 0..n_queries {
        let q = queries(qi);
        let res = live.query_vector(&q, nprobe, shortlist).expect("query");
        let mut ranked: Vec<(usize, f32)> = res
            .ids
            .iter()
            .copied()
            .map(|i| {
                let row = corpus(i);
                (i, crate::embed::dot(&q, &row))
            })
            .collect();
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
        let ids: Vec<usize> = ranked.into_iter().map(|(i, _)| i).collect();
        let truth10: HashSet<usize> = neighbors[qi].iter().take(10).copied().collect();
        let truth100: HashSet<usize> = neighbors[qi].iter().take(100).copied().collect();
        r10 += recall_at(&truth10, &ids, 10);
        r100 += recall_at(&truth100, &ids, 100);
        scan += res.scan_ms;
        s2 += res.stage2_ms;
    }
    let n = n_queries as f64;
    (r10 / n, r100 / n, scan / n, s2 / n)
}

pub(super) fn recall_at(truth: &HashSet<usize>, pred: &[usize], k: usize) -> f64 {
    if truth.is_empty() {
        return 1.0;
    }
    let denom = k.min(truth.len()) as f64;
    pred.iter().take(k).filter(|id| truth.contains(id)).count() as f64 / denom
}
