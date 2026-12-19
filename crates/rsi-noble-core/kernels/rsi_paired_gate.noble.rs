/// @pre writable_const 0 32
/// @pre readable_const 1 64
/// @pre arg_bounds 2 1 64
/// @pre arg_bounds 3 0 100
/// @post ret >= 0
/// @ct public(out, n, ceiling_pct) secret(pairs)
pub fn rsi_paired_gate(out: &mut [u8], pairs: &[u8], n: u64, ceiling_pct: u64) -> i64 {
    let mut wins: u64 = 0u64;
    let mut losses: u64 = 0u64;
    let mut g0_pass: u64 = 0u64;
    let mut g1_pass: u64 = 0u64;
    for i in 0..n {
        let byte_v: u64 = pairs[i & 63u64] as u64;
        let g0: u64 = byte_v & 1u64;
        let g1: u64 = (byte_v >> 1u64) & 1u64;
        wins = wins.wrapping_add((1u64 ^ g0) & g1);
        losses = losses.wrapping_add(g0 & (1u64 ^ g1));
        g0_pass = g0_pass.wrapping_add(g0);
        g1_pass = g1_pass.wrapping_add(g1);
    }
    write_u64_le(out, 0u64, wins);
    write_u64_le(out, 8u64, losses);
    write_u64_le(out, 16u64, g0_pass);
    write_u64_le(out, 24u64, g1_pass);
    let strict_gain: u64 = (losses.wrapping_sub(wins) >> 63u64) & 1u64;
    let non_neg: u64 = 1u64 ^ ((wins.wrapping_sub(losses) >> 63u64) & 1u64);
    let lhs: u64 = g0_pass.wrapping_mul(100u64);
    let rhs: u64 = n.wrapping_mul(ceiling_pct);
    let at_ceiling: u64 = 1u64 ^ ((lhs.wrapping_sub(rhs) >> 63u64) & 1u64);
    let admit: u64 = strict_gain | (non_neg & at_ceiling);
    return admit as i64;
}
