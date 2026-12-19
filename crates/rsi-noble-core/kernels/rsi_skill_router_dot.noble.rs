/// @pre readable_const 0 16
/// @pre readable_const 1 64
/// @pre arg_bounds 2 1 4
/// @pre arg_bounds 3 0 1048576
/// @post ret >= -1
pub fn rsi_skill_router_dot(query: &[u8], centroids: &[u8], n_clusters: u64, threshold: u64) -> i64 {
    let mut best_cluster: i64 = -1i64;
    let mut best_score: u64 = 0u64;
    for c in 0..n_clusters {
        let base: u64 = (c & 3u64) << 4u64;
        let mut dot: u64 = 0u64;
        for d in 0..16u64 {
            let qv: u64 = query[d & 15u64] as u64;
            let cv: u64 = centroids[(base.wrapping_add(d)) & 63u64] as u64;
            dot = dot.wrapping_add(qv.wrapping_mul(cv));
        }
        if dot >= threshold {
            if best_cluster < 0i64 {
                best_cluster = c as i64;
                best_score = dot;
            } else if dot > best_score {
                best_cluster = c as i64;
                best_score = dot;
            }
        }
    }
    return best_cluster;
}
