/// @pre readable_const 0 128
/// @pre arg_bounds 1 0 128
/// @pre arg_bounds 2 1 255
pub fn rsi_evidence_tlv_crc(io: &[u8], len: u64, mul: u64) -> i64 {
    let mut off: u64 = 0u64;
    let mut acc: u64 = 1u64;
    let mut done: u64 = 0u64;
    let mut failed: u64 = 0u64;
    for _step in 0..32u64 {
        if done == 0u64 {
            if off >= len {
                done = 1u64;
            } else if off.wrapping_add(2u64) > len {
                done = 1u64;
                failed = 1u64;
            } else {
                let tag: u64 = io[off & 127u64] as u64;
                let rlen: u64 = io[(off.wrapping_add(1u64)) & 127u64] as u64;
                if tag == 255u64 {
                    done = 1u64;
                } else {
                    off = off.wrapping_add(2u64);
                    if off.wrapping_add(rlen) > len {
                        done = 1u64;
                        failed = 1u64;
                    } else {
                        let rlen_b: u64 = rlen & 127u64;
                        for j in 0..rlen_b {
                            let b: u64 = (io[(off.wrapping_add(j)) & 127u64] as u64) ^ tag;
                            acc = acc.wrapping_mul(mul).wrapping_add(b);
                        }
                        off = off.wrapping_add(rlen);
                    }
                }
            }
        }
    }
    let mut out_val: i64 = (acc & 2147483647u64) as i64;
    if failed != 0u64 {
        out_val = -1i64;
    }
    return out_val;
}
