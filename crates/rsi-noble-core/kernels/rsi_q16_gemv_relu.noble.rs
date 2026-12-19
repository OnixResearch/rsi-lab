/// @pre writable_const 0 32
/// @pre readable_const 1 64
/// @pre arg_bounds 2 1 4
/// @pre arg_bounds 3 0 65536
/// @post ret >= 0
pub fn rsi_q16_gemv_relu(out: &mut [u8], io: &[u8], rows: u64, scale_q16: u64) -> i64 {
    let mut total: i64 = 0i64;
    let scale_i: i64 = scale_q16 as i64;
    for r in 0..rows {
        let mut dot: i64 = 0i64;
        let row_byte_base: u64 = 16u64.wrapping_add((r & 3u64) << 3u64);
        for c in 0..16u64 {
            let ab: u64 = io[c & 15u64] as u64;
            let mut a_val: i64 = ab as i64;
            if ab >= 128u64 {
                a_val = a_val.wrapping_sub(256i64);
            }
            let pbyte: u64 = io[(row_byte_base.wrapping_add(c >> 1u64)) & 63u64] as u64;
            let mut nib: u64 = pbyte & 15u64;
            if (c & 1u64) != 0u64 {
                nib = (pbyte >> 4u64) & 15u64;
            }
            let mut w_val: i64 = nib as i64;
            if nib >= 8u64 {
                w_val = w_val.wrapping_sub(16i64);
            }
            dot = dot.wrapping_add(a_val.wrapping_mul(w_val));
        }
        let scaled: i64 = dot.wrapping_mul(scale_i);
        let lsr: u64 = (scaled as u64) >> 16u64;
        let mut res: i64 = lsr as i64;
        if scaled < 0i64 {
            res = (lsr | 0xFFFF_0000_0000_0000u64) as i64;
        }
        if res < 0i64 {
            res = 0i64;
        }
        write_u64_le(out, (r & 3u64) << 3u64, res as u64);
        total = total.wrapping_add(res);
    }
    return total;
}
