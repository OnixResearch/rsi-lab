"""Noble v3 Tier-3 Hard Systems-Kernel Benchmark (`inkling2-weight-space-rsi-v2`).

Six genuinely hard, mathematically unambiguous, deterministically verified Noble v3
Rust-subset -> `.nssa` systems-kernel families built to sit cleanly in the Goldilocks
band (`15%–70%` Turn-0 solved, `<= 5%` cutoffs) for frontier 26B+ models like
`Ash-Eriga/Inkling-2-Mini-Thinkingless`, while verifying 100% positive-control pass
rate and 0% rule/stub kill-control pass rate via `noble-rust-to-nssa eval-json`:

  1. `noble_t3_ct_gf256_mac`      (@ct, 0 branches): branchless GF(2^8) mul + 2-lane sponge + CT tag verify
  2. `noble_t3_ct_sort4_median`   (@ct, 0 branches): branchless 64-bit unsigned 5-stage sort4 + writeback
  3. `noble_t3_rle_decode_crc`    (no `while`, atomic `&mut [u8]`): 2-pass canonical RLE decoder + checksum
  4. `noble_t3_ct_feistel_cbc`    (@ct, 0 branches): 4-round 64-bit Feistel CBC in-place over `&mut [u8]`
  5. `noble_t3_fixed_isqrt_affine`(no `/` or `%`): overflow-safe 64-bit restoring `isqrt` + affine clamp
  6. `noble_t3_atomic_ledger_escrow` (atomic `&mut [u8]`): 4-account + 2-escrow 2-phase transactional batch
"""

from __future__ import annotations

import hashlib
import random
from typing import Any

NOBLE_T3_FAMILIES: tuple[str, ...] = (
    "noble_t3_ct_gf256_mac",
    "noble_t3_ct_sort4_median",
    "noble_t3_rle_decode_crc",
    "noble_t3_ct_feistel_cbc",
    "noble_t3_fixed_isqrt_affine",
    "noble_t3_atomic_ledger_escrow",
)


def _u64(x: int) -> int:
    return x & 0xFFFF_FFFF_FFFF_FFFF


def _u32(x: int) -> int:
    return x & 0xFFFF_FFFF


def _rotl32(x: int, r: int) -> int:
    x = _u32(x)
    r &= 31
    if r == 0:
        return x
    return _u32((x << r) | (x >> (32 - r)))


def _rotl64(x: int, r: int) -> int:
    x = _u64(x)
    r &= 63
    if r == 0:
        return x
    return _u64((x << r) | (x >> (64 - r)))


def _read_u64_le(buf: list[int], off: int) -> int:
    return int.from_bytes(bytes(buf[off : off + 8]), "little", signed=False)


def _write_u64_le(buf: list[int], off: int, val: int) -> None:
    b = _u64(val).to_bytes(8, "little", signed=False)
    for i in range(8):
        buf[off + i] = b[i]


def _read_u32_le(buf: list[int], off: int) -> int:
    return int.from_bytes(bytes(buf[off : off + 4]), "little", signed=False)


def _gf256_mul(a: int, b: int, poly_low8: int) -> int:
    a &= 0xFF
    b &= 0xFF
    p = 0
    for _ in range(8):
        if b & 1:
            p ^= a
        hi = a & 0x80
        a = (a << 1) & 0xFF
        if hi:
            a ^= poly_low8
        b >>= 1
    return p & 0xFF


# ---------------------------------------------------------------------------
# 1. `noble_t3_ct_gf256_mac`: Branchless GF(2^8) Sponge MAC + CT Tag Compare
# ---------------------------------------------------------------------------


def _gen_t3_ct_gf256_mac(rng: random.Random, task_id: str) -> dict[str, Any]:
    poly_low8 = rng.choice([0x1B, 0x1D, 0x2B, 0x39])
    mul_const = rng.randrange(0x13, 0xF5, 2)
    iv0 = rng.randint(0x1001, 0xFFFF)
    iv1 = rng.randint(0x1001, 0xFFFF)
    rot0 = rng.randint(3, 13)
    rot1 = rng.randint(5, 19)
    tag_mask = rng.choice([0xFFFF, 0x3FFFF, 0x7FFFF])
    ret_match = rng.randint(100, 999)
    ret_fail = rng.randint(1, 99)

    def _ref(msg: list[int], length: int, key: int, expected_tag: int) -> int:
        s0 = _u64(key ^ iv0)
        s1 = _u64(_rotl64(key, 17) ^ iv1)
        for i in range(length):
            b = msg[i & 31] & 0xFF
            g = _gf256_mul((b ^ (s0 & 0xFF)) & 0xFF, mul_const, poly_low8)
            s0_next = _u64(_rotl64(s0 ^ g, rot0) + s1 + (b * 3))
            s1_next = _u64(_rotl64(s1 ^ (g << 8), rot1) ^ s0_next)
            s0, s1 = s0_next, s1_next
        tag = (s0 ^ s1) & tag_mask
        return ret_match if tag == (expected_tag & tag_mask) else ret_fail

    cases: list[dict[str, Any]] = []
    # Mix matching and near-miss tags to defeat constant-return gaming
    vecs: list[tuple[list[int], int, int, bool]] = [
        ([0] * 32, 0, 0, True),
        ([0] * 32, 0, 0, False),
        ([0x57, 0x83, 0xFF, 0x01] + [0] * 28, 4, 0xCAFE_BABE, True),
        ([0x57, 0x83, 0xFF, 0x01] + [0] * 28, 4, 0xCAFE_BABE, False),
        ([0xFF] * 32, 32, 0xDEAD_BEEF_1234_5678, True),
        ([0xFF] * 32, 32, 0xDEAD_BEEF_1234_5678, False),
    ]
    for k in range(14):
        buf = [rng.randint(0, 255) for _ in range(32)]
        ln = rng.randint(1, 32)
        key = rng.getrandbits(64)
        vecs.append((buf, ln, key, (k % 2) == 0))

    for buf, ln, key, want_match in vecs:
        # Compute true tag first
        s0 = _u64(key ^ iv0)
        s1 = _u64(_rotl64(key, 17) ^ iv1)
        for i in range(ln):
            b = buf[i & 31] & 0xFF
            g = _gf256_mul((b ^ (s0 & 0xFF)) & 0xFF, mul_const, poly_low8)
            s0_next = _u64(_rotl64(s0 ^ g, rot0) + s1 + (b * 3))
            s1_next = _u64(_rotl64(s1 ^ (g << 8), rot1) ^ s0_next)
            s0, s1 = s0_next, s1_next
        true_tag = (s0 ^ s1) & tag_mask
        if want_match:
            # Exercise high-bit masking (> tag_mask) on half of matching cases!
            exp_tag = true_tag | ((1 << 24) if (ln % 2 == 1) else 0)
        else:
            exp_tag = true_tag ^ (1 << (rng.randint(0, 15)))
        exp_ret = _ref(buf, ln, key, exp_tag)
        cases.append(
            {
                "args": [{"buf": buf}, {"u64": ln}, {"u64": key}, {"u64": exp_tag}],
                "expected_ret": exp_ret,
            }
        )

    r0_inv = 64 - rot0
    r1_inv = 64 - rot1
    ref_code = (
        "/// @pre readable_const 0 32\n"
        "/// @pre arg_bounds 1 0 32\n"
        "/// @post ret >= 0\n"
        "/// @ct public(len) secret(msg, key, expected_tag)\n"
        "pub fn noble_t3_ct_gf256_mac(msg: &[u8], len: u64, key: u64, expected_tag: u64) -> i64 {\n"
        f"    let mut s0: u64 = key ^ {iv0}u64;\n"
        f"    let mut s1: u64 = ((key << 17u64) | (key >> 47u64)) ^ {iv1}u64;\n"
        "    for i in 0..len {\n"
        "        let b: u64 = msg[i & 31u64] as u64;\n"
        "        let mut ga: u64 = (b ^ s0) & 255u64;\n"
        f"        let mut gb: u64 = {mul_const}u64;\n"
        "        let mut gp: u64 = 0u64;\n"
        "        for _bit in 0..8u64 {\n"
        "            let mb: u64 = 0u64.wrapping_sub(gb & 1u64);\n"
        "            gp = gp ^ (ga & mb);\n"
        "            let hi: u64 = (ga >> 7u64) & 1u64;\n"
        "            let mh: u64 = 0u64.wrapping_sub(hi);\n"
        f"            ga = ((ga << 1u64) & 255u64) ^ ({poly_low8}u64 & mh);\n"
        "            gb = gb >> 1u64;\n"
        "        }\n"
        "        let x0: u64 = s0 ^ gp;\n"
        f"        let rot_s0: u64 = (x0 << {rot0}u64) | (x0 >> {r0_inv}u64);\n"
        "        let s0_next: u64 = rot_s0.wrapping_add(s1).wrapping_add(b.wrapping_mul(3u64));\n"
        "        let x1: u64 = s1 ^ (gp << 8u64);\n"
        f"        let rot_s1: u64 = (x1 << {rot1}u64) | (x1 >> {r1_inv}u64);\n"
        "        let s1_next: u64 = rot_s1 ^ s0_next;\n"
        "        s0 = s0_next;\n"
        "        s1 = s1_next;\n"
        "    }\n"
        f"    let tag: u64 = (s0 ^ s1) & {tag_mask}u64;\n"
        f"    let diff: u64 = tag ^ (expected_tag & {tag_mask}u64);\n"
        "    let nz: u64 = (diff | diff.wrapping_neg()) >> 63u64;\n"
        "    let m_eq: u64 = 0u64.wrapping_sub(1u64 ^ nz);\n"
        f"    let res: u64 = ({ret_match}u64 & m_eq) | ({ret_fail}u64 & !m_eq);\n"
        "    return res as i64;\n"
        "}"
    )

    prompt = (
        f"Task ID: {task_id}\n"
        "Implement a STRICTLY BRANCHLESS constant-time Noble v3 Rust-subset kernel "
        "`pub fn noble_t3_ct_gf256_mac(msg: &[u8], len: u64, key: u64, expected_tag: u64) -> i64` "
        "with ZERO `if` statements (`max_nssa_branches = 0`) and exact contracts:\n"
        "  `/// @pre readable_const 0 32`\n"
        "  `/// @pre arg_bounds 1 0 32`\n"
        "  `/// @post ret >= 0`\n"
        "  `/// @ct public(len) secret(msg, key, expected_tag)`\n"
        "Specification:\n"
        f"1. Initialize 2-lane sponge state `s0 = key ^ {iv0}u64`, `s1 = rotl64(key, 17) ^ {iv1}u64`.\n"
        "2. For each `i` in `0..len`:\n"
        "   - Load byte `b = msg[i & 31u64] as u64`.\n"
        f"   - Compute `g = gf256_mul((b ^ s0) & 255u64, {mul_const}u64)` in `GF(2^8)` modulo polynomial `0x1{poly_low8:02X}` "
        f"(i.e., XOR low 8 bits with `0x{poly_low8:02X}u64` when bit 7 shifts out) using a strictly branchless 8-iteration `for` loop (NO `if`).\n"
        f"   - `s0_next = rotl64(s0 ^ g, {rot0}).wrapping_add(s1).wrapping_add(b.wrapping_mul(3u64))`.\n"
        f"   - `s1_next = rotl64(s1 ^ (g << 8u64), {rot1}) ^ s0_next`.\n"
        "   - Update `s0 = s0_next; s1 = s1_next;`.\n"
        f"3. Compute `tag = (s0 ^ s1) & {tag_mask}u64` and compare in constant time against `expected_tag & {tag_mask}u64`.\n"
        f"   Return `{ret_match}i64` if equal else `{ret_fail}i64` using pure bitmasking (NO `if`)."
    )
    return {
        "task_id": task_id,
        "family_id": "noble_t3_ct_gf256_mac",
        "modality": "noble_v3",
        "fn_name": "noble_t3_ct_gf256_mac",
        "require_ct": True,
        "require_pre_count": 2,
        "require_post_count": 1,
        "max_nssa_stmts": 256,
        "max_nssa_branches": 0,
        "prompt": prompt,
        "ref_code": ref_code,
        "hidden_cases": cases,
    }


# ---------------------------------------------------------------------------
# 2. `noble_t3_ct_sort4_median`: Branchless Full-64-Bit Unsigned Sort-4 + Writeback
# ---------------------------------------------------------------------------


def _gen_t3_ct_sort4_median(rng: random.Random, task_id: str) -> dict[str, Any]:
    w0 = rng.randint(1, 7)
    w1 = rng.randint(2, 11)
    w2 = rng.randint(3, 13)
    w3 = rng.randint(1, 9)
    out_mask = rng.choice([0xFFFF, 0x3FFFF, 0x7FFFF])

    def _ref(inp: list[int]) -> tuple[int, list[int]]:
        vals = [_read_u64_le(inp, i * 8) for i in range(4)]
        svals = sorted(vals)
        out = [0] * 32
        for i, v in enumerate(svals):
            _write_u64_le(out, i * 8, v)
        ret = _u64(svals[0] * w0 + svals[1] * w1 + svals[2] * w2 + svals[3] * w3) & out_mask
        return ret, out

    cases: list[dict[str, Any]] = []
    # Include critical MSB=1 boundary values (>= 2^63) that break naive signed subtraction!
    word_sets: list[list[int]] = [
        [0, 0, 0, 0],
        [0xFFFF_FFFF_FFFF_FFFF, 0, 0x8000_0000_0000_0000, 0x7FFF_FFFF_FFFF_FFFF],
        [0x8000_0000_0000_0001, 0x7FFF_FFFF_FFFF_FFFE, 0xFFFF_FFFF_FFFF_FFFE, 1],
        [100, 50, 200, 25],
        [0x9000_0000_0000_0000, 0x1000_0000_0000_0000, 0xF000_0000_0000_0000, 0x0000_0000_0000_0005],
        [0x8000_0000_0000_0000, 0x8000_0000_0000_0000, 0x7FFF_FFFF_FFFF_FFFF, 0x7FFF_FFFF_FFFF_FFFF],
    ]
    for _ in range(14):
        word_sets.append([rng.getrandbits(64) for _ in range(4)])

    for ws in word_sets:
        inp = [0] * 32
        for i, v in enumerate(ws):
            _write_u64_le(inp, i * 8, v)
        exp_ret, exp_out = _ref(inp)
        cases.append(
            {
                "args": [{"buf": [0xAA] * 32}, {"buf": inp}],
                "expected_ret": exp_ret,
                "expected_bufs": [{"arg_idx": 0, "bytes": exp_out}],
            }
        )

    def _cswap(a: str, b: str, idx: int) -> str:
        # Overflow-safe unsigned `a > b` borrow bit: gt = ((a & !b) | (!(a ^ b) & b.wrapping_sub(a))) >> 63
        # Actually b < a iff ((!b & a) | (!(a ^ b) & b.wrapping_sub(a))) >> 63
        return (
            f"    let gt{idx}: u64 = (((!{b}) & {a}) | ((!(({a}) ^ ({b}))) & {b}.wrapping_sub({a}))) >> 63u64;\n"
            f"    let m{idx}: u64 = 0u64.wrapping_sub(gt{idx});\n"
            f"    let d{idx}: u64 = ({a} ^ {b}) & m{idx};\n"
            f"    {a} = {a} ^ d{idx};\n"
            f"    {b} = {b} ^ d{idx};\n"
        )

    ref_code = (
        "/// @pre writable_const 0 32\n"
        "/// @pre readable_const 1 32\n"
        "/// @post ret >= 0\n"
        "/// @ct public() secret(inp)\n"
        "pub fn noble_t3_ct_sort4_median(out: &mut [u8], inp: &[u8]) -> i64 {\n"
        "    let mut x0: u64 = read_u64_le(inp, 0u64);\n"
        "    let mut x1: u64 = read_u64_le(inp, 8u64);\n"
        "    let mut x2: u64 = read_u64_le(inp, 16u64);\n"
        "    let mut x3: u64 = read_u64_le(inp, 24u64);\n"
        + _cswap("x0", "x1", 0)
        + _cswap("x2", "x3", 1)
        + _cswap("x0", "x2", 2)
        + _cswap("x1", "x3", 3)
        + _cswap("x1", "x2", 4)
        + "    write_u64_le(out, 0u64, x0);\n"
        "    write_u64_le(out, 8u64, x1);\n"
        "    write_u64_le(out, 16u64, x2);\n"
        "    write_u64_le(out, 24u64, x3);\n"
        f"    let acc: u64 = x0.wrapping_mul({w0}u64)"
        f".wrapping_add(x1.wrapping_mul({w1}u64))"
        f".wrapping_add(x2.wrapping_mul({w2}u64))"
        f".wrapping_add(x3.wrapping_mul({w3}u64));\n"
        f"    return (acc & {out_mask}u64) as i64;\n"
        "}"
    )

    prompt = (
        f"Task ID: {task_id}\n"
        "Implement a STRICTLY BRANCHLESS constant-time 4-element unsigned 64-bit sorting network "
        "`pub fn noble_t3_ct_sort4_median(out: &mut [u8], inp: &[u8]) -> i64` "
        "with ZERO `if` statements (`max_nssa_branches = 0`) and exact contracts:\n"
        "  `/// @pre writable_const 0 32`\n"
        "  `/// @pre readable_const 1 32`\n"
        "  `/// @post ret >= 0`\n"
        "  `/// @ct public() secret(inp)`\n"
        "Specification:\n"
        "1. Read 4 little-endian `u64` words `x0, x1, x2, x3` from `inp` at offsets `0, 8, 16, 24` via `read_u64_le`.\n"
        "2. Sort `[x0, x1, x2, x3]` in ascending UNSIGNED `u64` order (`s0 <= s1 <= s2 <= s3`), handling ALL full 64-bit unsigned values "
        "`0..=0xFFFF_FFFF_FFFF_FFFF` (including values `>= 2^63` where naive `(a - b) >> 63` overflows!) using a strictly branchless sorting network (NO `if`, NO `<`/`>` branches).\n"
        "3. Write the 4 sorted `u64` words to `out` at offsets `0, 8, 16, 24` via `write_u64_le`.\n"
        f"4. Return `((s0.wrapping_mul({w0}u64).wrapping_add(s1.wrapping_mul({w1}u64)).wrapping_add(s2.wrapping_mul({w2}u64)).wrapping_add(s3.wrapping_mul({w3}u64))) & {out_mask}u64) as i64`."
    )
    return {
        "task_id": task_id,
        "family_id": "noble_t3_ct_sort4_median",
        "modality": "noble_v3",
        "fn_name": "noble_t3_ct_sort4_median",
        "require_ct": True,
        "require_pre_count": 2,
        "require_post_count": 1,
        "max_nssa_stmts": 256,
        "max_nssa_branches": 0,
        "prompt": prompt,
        "ref_code": ref_code,
        "hidden_cases": cases,
    }


# ---------------------------------------------------------------------------
# 3. `noble_t3_rle_decode_crc`: Atomic 2-Pass Canonical RLE Decoder + Checksum
# ---------------------------------------------------------------------------


def _gen_t3_rle_decode_crc(rng: random.Random, task_id: str) -> dict[str, Any]:
    min_rep = rng.choice([2, 3])
    max_lit = rng.randint(4, 8)
    forbid_byte = rng.choice([0x00, 0xFF, 0xFE])
    out_cap = rng.choice([16, 20, 24])
    crc_mul = rng.randrange(5, 63, 2)
    crc_iv = rng.randint(17, 251)
    err_trunc = -11
    err_bad_hdr = -12
    err_forbid = -13
    err_overflow = -14

    def _ref(out_init: list[int], io: list[int], length: int) -> tuple[int, list[int]]:
        # Pass 1: validate entire stream without mutating out_init
        pos = 0
        out_len = 0
        decoded: list[int] = []
        while pos < length:
            hdr = io[pos] & 0xFF
            pos += 1
            if (hdr & 0x80) == 0:
                cnt = (hdr & 0x7F) + 1
                if cnt > max_lit:
                    return err_bad_hdr, list(out_init)
                if pos + cnt > length:
                    return err_trunc, list(out_init)
                if out_len + cnt > out_cap:
                    return err_overflow, list(out_init)
                for j in range(cnt):
                    decoded.append(io[pos + j] & 0xFF)
                pos += cnt
                out_len += cnt
            else:
                cnt = (hdr & 0x7F) + min_rep
                if pos + 1 > length:
                    return err_trunc, list(out_init)
                val = io[pos] & 0xFF
                pos += 1
                if val == forbid_byte:
                    return err_forbid, list(out_init)
                if out_len + cnt > out_cap:
                    return err_overflow, list(out_init)
                for _ in range(cnt):
                    decoded.append(val)
                out_len += cnt
        # Commit
        out = list(out_init)
        for i, b in enumerate(decoded):
            out[i] = b
        chk = crc_iv
        for i, b in enumerate(decoded):
            chk = _u64(chk * crc_mul + b + i) & 0xFFFF_FFFF
        return (chk & 0xFFFF_FFFF), out

    cases: list[dict[str, Any]] = []

    def _make_valid_stream() -> tuple[list[int], int]:
        stream: list[int] = []
        out_used = 0
        for _ in range(rng.randint(1, 5)):
            if rng.random() < 0.5:
                rem = min(max_lit, out_cap - out_used, 32 - len(stream) - 1)
                if rem < 1:
                    break
                cnt = rng.randint(1, rem)
                stream.append(cnt - 1)
                for _j in range(cnt):
                    stream.append(rng.randint(0, 255))
                out_used += cnt
            else:
                rem = min(6, out_cap - out_used)
                if rem < min_rep or len(stream) + 2 > 32:
                    break
                cnt = rng.randint(min_rep, rem)
                val = rng.randint(0, 255)
                if val == forbid_byte:
                    val = (val + 1) & 0xFF
                stream.append(0x80 | (cnt - min_rep))
                stream.append(val)
                out_used += cnt
        ln = len(stream)
        return stream + [0] * (32 - ln), ln

    # Boundary + error + valid cases
    raw_streams: list[tuple[list[int], int]] = [
        ([0] * 32, 0),  # empty valid
        ([max_lit] + [1] * 31, max_lit + 2),  # err_bad_hdr (cnt = max_lit + 1)
        ([0x02, 5] + [0] * 30, 2),  # err_trunc literal (needs 3 bytes)
        ([0x80] + [0] * 31, 1),  # err_trunc repeat (missing val)
        ([0x00, 42, 0x80, forbid_byte] + [0] * 28, 4),  # valid token then err_forbid -> MUST NOT mutate out!
        ([0x00, 9, 0x80 | (out_cap - min_rep + 1), (forbid_byte + 1) & 0xFF] + [0] * 28, 4),  # valid token then overflow -> rollback!
    ]
    for _ in range(14):
        raw_streams.append(_make_valid_stream())

    for st, ln in raw_streams:
        out_init = [0x5A] * 32
        exp_ret, exp_out = _ref(out_init, st, ln)
        cases.append(
            {
                "args": [{"buf": out_init}, {"buf": st}, {"u64": ln}],
                "expected_ret": exp_ret,
                "expected_bufs": [{"arg_idx": 0, "bytes": exp_out}],
            }
        )

    ref_code = (
        "/// @pre writable_const 0 32\n"
        "/// @pre readable_const 1 32\n"
        "/// @pre arg_bounds 2 0 32\n"
        "pub fn noble_t3_rle_decode_crc(out: &mut [u8], io: &[u8], len: u64) -> i64 {\n"
        "    let mut pos: u64 = 0u64;\n"
        "    let mut out_len: u64 = 0u64;\n"
        "    for _step in 0..32u64 {\n"
        "        if pos >= len {\n"
        "            break;\n"
        "        }\n"
        "        let hdr: u64 = io[pos & 31u64] as u64;\n"
        "        pos = pos.wrapping_add(1u64);\n"
        "        if (hdr & 128u64) == 0u64 {\n"
        "            let cnt: u64 = (hdr & 127u64).wrapping_add(1u64);\n"
        f"            if cnt > {max_lit}u64 {{ return {err_bad_hdr}i64; }}\n"
        f"            if pos.wrapping_add(cnt) > len {{ return {err_trunc}i64; }}\n"
        f"            if out_len.wrapping_add(cnt) > {out_cap}u64 {{ return {err_overflow}i64; }}\n"
        "            pos = pos.wrapping_add(cnt);\n"
        "            out_len = out_len.wrapping_add(cnt);\n"
        "        } else {\n"
        f"            let cnt: u64 = (hdr & 127u64).wrapping_add({min_rep}u64);\n"
        f"            if pos.wrapping_add(1u64) > len {{ return {err_trunc}i64; }}\n"
        "            let val: u64 = io[pos & 31u64] as u64;\n"
        "            pos = pos.wrapping_add(1u64);\n"
        f"            if val == {forbid_byte}u64 {{ return {err_forbid}i64; }}\n"
        f"            if out_len.wrapping_add(cnt) > {out_cap}u64 {{ return {err_overflow}i64; }}\n"
        "            out_len = out_len.wrapping_add(cnt);\n"
        "        }\n"
        "    }\n"
        "    let mut p2: u64 = 0u64;\n"
        "    let mut w: u64 = 0u64;\n"
        f"    let mut chk: u64 = {crc_iv}u64;\n"
        "    for _step2 in 0..32u64 {\n"
        "        if p2 >= len {\n"
        "            break;\n"
        "        }\n"
        "        let hdr: u64 = io[p2 & 31u64] as u64;\n"
        "        p2 = p2.wrapping_add(1u64);\n"
        "        if (hdr & 128u64) == 0u64 {\n"
        "            let cnt: u64 = (hdr & 127u64).wrapping_add(1u64);\n"
        "            for j in 0..cnt {\n"
        "                let bv: u64 = io[p2.wrapping_add(j) & 31u64] as u64;\n"
        "                out[w & 31u64] = bv as u8;\n"
        f"                chk = chk.wrapping_mul({crc_mul}u64).wrapping_add(bv).wrapping_add(w) & 0xFFFF_FFFFu64;\n"
        "                w = w.wrapping_add(1u64);\n"
        "            }\n"
        "            p2 = p2.wrapping_add(cnt);\n"
        "        } else {\n"
        f"            let cnt: u64 = (hdr & 127u64).wrapping_add({min_rep}u64);\n"
        "            let bv: u64 = io[p2 & 31u64] as u64;\n"
        "            p2 = p2.wrapping_add(1u64);\n"
        "            for _j in 0..cnt {\n"
        "                out[w & 31u64] = bv as u8;\n"
        f"                chk = chk.wrapping_mul({crc_mul}u64).wrapping_add(bv).wrapping_add(w) & 0xFFFF_FFFFu64;\n"
        "                w = w.wrapping_add(1u64);\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    return (chk & 0xFFFF_FFFFu64) as i64;\n"
        "}"
    )

    prompt = (
        f"Task ID: {task_id}\n"
        "Implement an ATOMIC two-pass canonical RLE decoder in Noble v3 Rust-subset "
        "`pub fn noble_t3_rle_decode_crc(out: &mut [u8], io: &[u8], len: u64) -> i64` "
        "with exact contracts:\n"
        "  `/// @pre writable_const 0 32`\n"
        "  `/// @pre readable_const 1 32`\n"
        "  `/// @pre arg_bounds 2 0 32`\n"
        "Specification (NO `while` loops — use bounded `for` + `if pos >= len { break; }`):\n"
        "1. Parse `io[0..len]` as a sequence of RLE tokens:\n"
        "   - Read `hdr = io[pos & 31u64] as u64`, advance `pos += 1`.\n"
        f"   - If `(hdr & 128u64) == 0u64` (literal run): `cnt = (hdr & 127u64) + 1`.\n"
        f"     Check in order: if `cnt > {max_lit}u64` return `{err_bad_hdr}i64`; "
        f"if `pos + cnt > len` return `{err_trunc}i64`; "
        f"if `out_len + cnt > {out_cap}u64` return `{err_overflow}i64`. Emit the next `cnt` bytes from `io`.\n"
        f"   - Else (repeat run): `cnt = (hdr & 127u64) + {min_rep}u64`.\n"
        f"     Check in order: if `pos + 1 > len` return `{err_trunc}i64`; read `val = io[pos & 31u64] as u64`; "
        f"if `val == {forbid_byte}u64` return `{err_forbid}i64`; "
        f"if `out_len + cnt > {out_cap}u64` return `{err_overflow}i64`. Emit `cnt` copies of `val`.\n"
        "2. ATOMICITY: If ANY token fails validation, `out[0..32]` MUST remain 100% UNMODIFIED (validate full stream before writing any byte to `out`).\n"
        f"3. On success, write decoded bytes to `out[0..out_len]` (leaving `out[out_len..32]` untouched) and compute rolling checksum starting at `chk = {crc_iv}u64`: "
        f"for each decoded byte `bv` at output index `w`, `chk = (chk.wrapping_mul({crc_mul}u64).wrapping_add(bv).wrapping_add(w)) & 0xFFFF_FFFFu64`. Return `chk as i64`."
    )
    return {
        "task_id": task_id,
        "family_id": "noble_t3_rle_decode_crc",
        "modality": "noble_v3",
        "fn_name": "noble_t3_rle_decode_crc",
        "require_ct": False,
        "require_pre_count": 3,
        "require_post_count": 0,
        "max_nssa_stmts": 1024,
        "max_nssa_branches": None,
        "prompt": prompt,
        "ref_code": ref_code,
        "hidden_cases": cases,
    }


# ---------------------------------------------------------------------------
# 4. `noble_t3_ct_feistel_cbc`: Constant-Time 4-Round 64-Bit Feistel CBC In-Place
# ---------------------------------------------------------------------------


def _gen_t3_ct_feistel_cbc(rng: random.Random, task_id: str) -> dict[str, Any]:
    rot_f1 = rng.randint(3, 11)
    rot_f2 = rng.randint(13, 25)
    rc_base = rng.randint(0x1111_1111, 0x7FFF_FFFF)
    rc_step = rng.randrange(0x0101_0101, 0x0FFF_FFFF, 2)
    mul_f = rng.randrange(0x10001, 0x7FFFF, 2)
    out_mask = rng.choice([0xFFFF, 0x3FFFF, 0x7FFFF])

    def _ref(state_in: list[int], n_blocks: int, key: int, iv: int) -> tuple[int, list[int]]:
        st = list(state_in)
        prev = _u64(iv)
        k_lo = _u32(key)
        k_hi = _u32(key >> 32)
        for b in range(n_blocks):
            off = (b & 3) << 3
            blk = _read_u64_le(st, off) ^ prev
            l32 = _u32(blk)
            r32 = _u32(blk >> 32)
            for rnd in range(4):
                rk = _u32(_rotl32(k_lo ^ k_hi, (rnd * 5) & 31) + rc_base + rnd * rc_step)
                f_in = _u32(r32 ^ rk)
                f_val = _u32(_rotl32(f_in, rot_f1) ^ _rotl32(_u32(f_in * mul_f), rot_f2))
                new_l = r32
                new_r = _u32(l32 ^ f_val)
                l32, r32 = new_l, new_r
            ct = _u64(l32 | (r32 << 32))
            _write_u64_le(st, off, ct)
            prev = ct
        return prev & out_mask, st

    cases: list[dict[str, Any]] = []
    raw_vecs: list[tuple[list[int], int, int, int]] = [
        ([0] * 32, 0, 0x1234_5678_9ABC_DEF0, 0x0FED_CBA9_8765_4321),
        ([0xAA] * 32, 1, 0xFFFF_FFFF_0000_0001, 0x0123_4567_89AB_CDEF),
        ([i for i in range(32)], 4, 0xCAFE_BABE_DEAD_BEEF, 0x1122_3344_5566_7788),
    ]
    for _ in range(15):
        buf = [rng.randint(0, 255) for _ in range(32)]
        nb = rng.randint(1, 4)
        key = rng.getrandbits(64)
        iv = rng.getrandbits(64)
        raw_vecs.append((buf, nb, key, iv))

    for buf, nb, key, iv in raw_vecs:
        exp_ret, exp_st = _ref(buf, nb, key, iv)
        cases.append(
            {
                "args": [{"buf": buf}, {"u64": nb}, {"u64": key}, {"u64": iv}],
                "expected_ret": exp_ret,
                "expected_bufs": [{"arg_idx": 0, "bytes": exp_st}],
            }
        )

    r1_inv = 32 - rot_f1
    r2_inv = 32 - rot_f2
    ref_code = (
        "/// @pre writable_const 0 32\n"
        "/// @pre arg_bounds 1 0 4\n"
        "/// @post ret >= 0\n"
        "/// @ct public(n_blocks) secret(state, key, iv)\n"
        "pub fn noble_t3_ct_feistel_cbc(state: &mut [u8], n_blocks: u64, key: u64, iv: u64) -> i64 {\n"
        "    let mut prev: u64 = iv;\n"
        "    let k_lo: u64 = key & 0xFFFF_FFFFu64;\n"
        "    let k_hi: u64 = (key >> 32u64) & 0xFFFF_FFFFu64;\n"
        "    let k_mix: u64 = k_lo ^ k_hi;\n"
        "    for b in 0..n_blocks {\n"
        "        let off: u64 = (b & 3u64) << 3u64;\n"
        "        let blk: u64 = read_u64_le(state, off) ^ prev;\n"
        "        let mut l32: u64 = blk & 0xFFFF_FFFFu64;\n"
        "        let mut r32: u64 = (blk >> 32u64) & 0xFFFF_FFFFu64;\n"
        "        for rnd in 0..4u64 {\n"
        "            let sh: u64 = rnd.wrapping_mul(5u64);\n"
        "            let rsh: u64 = 32u64.wrapping_sub(sh) & 31u64;\n"
        "            let rot_k: u64 = ((k_mix << sh) | ((k_mix >> rsh) & 0xFFFF_FFFFu64)) & 0xFFFF_FFFFu64;\n"
        "            let rk_rot: u64 = (rot_k & 0u64.wrapping_sub(((sh | sh.wrapping_neg()) >> 63u64))) | (k_mix & !0u64.wrapping_sub(((sh | sh.wrapping_neg()) >> 63u64)));\n"
        f"            let rk: u64 = rk_rot.wrapping_add({rc_base}u64).wrapping_add(rnd.wrapping_mul({rc_step}u64)) & 0xFFFF_FFFFu64;\n"
        "            let f_in: u64 = (r32 ^ rk) & 0xFFFF_FFFFu64;\n"
        f"            let t1: u64 = ((f_in << {rot_f1}u64) | (f_in >> {r1_inv}u64)) & 0xFFFF_FFFFu64;\n"
        f"            let fm: u64 = f_in.wrapping_mul({mul_f}u64) & 0xFFFF_FFFFu64;\n"
        f"            let t2: u64 = ((fm << {rot_f2}u64) | (fm >> {r2_inv}u64)) & 0xFFFF_FFFFu64;\n"
        "            let f_val: u64 = (t1 ^ t2) & 0xFFFF_FFFFu64;\n"
        "            let new_l: u64 = r32;\n"
        "            let new_r: u64 = (l32 ^ f_val) & 0xFFFF_FFFFu64;\n"
        "            l32 = new_l;\n"
        "            r32 = new_r;\n"
        "        }\n"
        "        let ct: u64 = l32 | (r32 << 32u64);\n"
        "        write_u64_le(state, off, ct);\n"
        "        prev = ct;\n"
        "    }\n"
        f"    return (prev & {out_mask}u64) as i64;\n"
        "}"
    )

    prompt = (
        f"Task ID: {task_id}\n"
        "Implement a STRICTLY BRANCHLESS constant-time 4-round 64-bit Feistel cipher in CBC mode "
        "`pub fn noble_t3_ct_feistel_cbc(state: &mut [u8], n_blocks: u64, key: u64, iv: u64) -> i64` "
        "with ZERO `if` statements (`max_nssa_branches = 0`) and exact contracts:\n"
        "  `/// @pre writable_const 0 32`\n"
        "  `/// @pre arg_bounds 1 0 4`\n"
        "  `/// @post ret >= 0`\n"
        "  `/// @ct public(n_blocks) secret(state, key, iv)`\n"
        "Specification:\n"
        "1. Set `prev = iv`, `k_mix = (key & 0xFFFF_FFFFu64) ^ ((key >> 32u64) & 0xFFFF_FFFFu64)`.\n"
        "2. For `b` in `0..n_blocks`:\n"
        "   - Let `off = (b & 3u64) << 3u64`, `blk = read_u64_le(state, off) ^ prev`.\n"
        "   - Split into 32-bit halves `l32 = blk & 0xFFFF_FFFFu64`, `r32 = (blk >> 32u64) & 0xFFFF_FFFFu64`.\n"
        "   - For `rnd` in `0..4u64` (all arithmetic masked to 32 bits `& 0xFFFF_FFFFu64`):\n"
        f"     - `rk = (rotl32(k_mix, rnd * 5) + {rc_base}u64 + rnd * {rc_step}u64) & 0xFFFF_FFFFu64` "
        "(NOTE: for `rnd == 0`, `rotl32(k_mix, 0) == k_mix`; be careful NOT to shift by 32!).\n"
        f"     - `f_in = (r32 ^ rk) & 0xFFFF_FFFFu64`.\n"
        f"     - `f_val = (rotl32(f_in, {rot_f1}) ^ rotl32((f_in * {mul_f}u64) & 0xFFFF_FFFFu64, {rot_f2})) & 0xFFFF_FFFFu64`.\n"
        "     - `(l32, r32) = (r32, (l32 ^ f_val) & 0xFFFF_FFFFu64)`.\n"
        "   - Recombine `ct = l32 | (r32 << 32u64)`, write `write_u64_le(state, off, ct)`, set `prev = ct`.\n"
        f"3. Return `(prev & {out_mask}u64) as i64`."
    )
    return {
        "task_id": task_id,
        "family_id": "noble_t3_ct_feistel_cbc",
        "modality": "noble_v3",
        "fn_name": "noble_t3_ct_feistel_cbc",
        "require_ct": True,
        "require_pre_count": 2,
        "require_post_count": 1,
        "max_nssa_stmts": 320,
        "max_nssa_branches": 0,
        "prompt": prompt,
        "ref_code": ref_code,
        "hidden_cases": cases,
    }


# ---------------------------------------------------------------------------
# 5. `noble_t3_fixed_isqrt_affine`: Division-Free 64-Bit Restoring `isqrt` + Affine Clamp
# ---------------------------------------------------------------------------


def _gen_t3_fixed_isqrt_affine(rng: random.Random, task_id: str) -> dict[str, Any]:
    mul_a = rng.randint(3, 19)
    # Strictly negative bias so small x values always exercise signed floor right shift!
    bias = rng.randint(-5000, -100)
    rshift = rng.choice([2, 3, 4])
    lo_clamp = rng.randint(-2000, -100)
    hi_clamp = rng.randint(5000, 50000)

    def _isqrt64(x: int) -> int:
        res = 0
        bit = 1 << 62
        rem = x
        for _ in range(32):
            if rem >= res + bit:
                rem -= res + bit
                res = (res >> 1) + bit
            else:
                res >>= 1
            bit >>= 2
        return res

    def _ref(x: int) -> int:
        r = _isqrt64(x)
        scaled = r * mul_a + bias
        val = scaled >> rshift  # Python floor arithmetic right shift
        if val < lo_clamp:
            return lo_clamp
        if val > hi_clamp:
            return hi_clamp
        return val

    cases: list[dict[str, Any]] = []
    xs: list[int] = [
        0,
        1,
        2,
        3,
        4,
        15,
        16,
        17,
        (1 << 32) - 1,
        1 << 32,
        (1 << 48) - 1,
        (1 << 60) - 1,
        (1 << 62) - 1,  # near max u64 boundary!
    ]
    for _ in range(10):
        bits = rng.choice([12, 24, 38, 52, 61])
        xs.append(rng.randint(0, (1 << bits) - 1))

    for x in xs:
        cases.append({"args": [{"u64": x}], "expected_ret": _ref(x)})

    hi_mask = _u64(~((1 << (64 - rshift)) - 1))
    ref_code = (
        "/// @pre arg_bounds 0 0 4611686018427387903\n"
        f"/// @post ret >= {lo_clamp}\n"
        "pub fn noble_t3_fixed_isqrt_affine(x: u64) -> i64 {\n"
        "    let mut rem: u64 = x;\n"
        "    let mut res: u64 = 0u64;\n"
        "    let mut bit: u64 = 1u64 << 62u64;\n"
        "    for _i in 0..32u64 {\n"
        "        let trial: u64 = res.wrapping_add(bit);\n"
        "        if rem >= trial {\n"
        "            rem = rem.wrapping_sub(trial);\n"
        "            res = (res >> 1u64).wrapping_add(bit);\n"
        "        } else {\n"
        "            res = res >> 1u64;\n"
        "        }\n"
        "        bit = bit >> 2u64;\n"
        "    }\n"
        f"    let scaled: i64 = (res as i64).wrapping_mul({mul_a}i64).wrapping_add({bias}i64);\n"
        f"    let lsr: u64 = (scaled as u64) >> {rshift}u64;\n"
        "    let mut val: i64 = lsr as i64;\n"
        "    if scaled < 0i64 {\n"
        f"        val = (lsr | 0x{hi_mask:016X}u64) as i64;\n"
        "    }\n"
        f"    if val < {lo_clamp}i64 {{ return {lo_clamp}i64; }}\n"
        f"    if val > {hi_clamp}i64 {{ return {hi_clamp}i64; }}\n"
        "    return val;\n"
        "}"
    )

    prompt = (
        f"Task ID: {task_id}\n"
        "Implement a division-free 64-bit integer square root + signed floor-shifted affine clamp in Noble v3 Rust-subset "
        "`pub fn noble_t3_fixed_isqrt_affine(x: u64) -> i64` with exact contracts:\n"
        "  `/// @pre arg_bounds 0 0 4611686018427387903`\n"
        f"  `/// @post ret >= {lo_clamp}`\n"
        "Specification (NO `/`, NO `%`, NO `while`, NO `i64 >> k`):\n"
        "1. Compute the exact integer square root `r = floor(sqrt(x))` for `0 <= x <= 2^62 - 1` using a bounded 32-step bit-by-bit restoring loop "
        "(or overflow-safe binary search — note `mid * mid` overflows `u64` if `mid >= 2^32`!).\n"
        f"2. Compute signed `scaled: i64 = (r as i64).wrapping_mul({mul_a}i64).wrapping_add({bias}i64)`.\n"
        f"3. Compute exact signed FLOOR arithmetic right shift `val = floor(scaled / 2^{rshift})` "
        f"(remember signed `i64 >>` is forbidden in Noble; cast to `u64`, shift right by `{rshift}u64`, and sign-extend with `0x{hi_mask:016X}u64` when `scaled < 0i64`).\n"
        f"4. Clamp `val` to `[{lo_clamp}i64, {hi_clamp}i64]` and return it."
    )
    return {
        "task_id": task_id,
        "family_id": "noble_t3_fixed_isqrt_affine",
        "modality": "noble_v3",
        "fn_name": "noble_t3_fixed_isqrt_affine",
        "require_ct": False,
        "require_pre_count": 1,
        "require_post_count": 1,
        "max_nssa_stmts": 256,
        "max_nssa_branches": None,
        "prompt": prompt,
        "ref_code": ref_code,
        "hidden_cases": cases,
    }


# ---------------------------------------------------------------------------
# 6. `noble_t3_atomic_ledger_escrow`: Atomic 4-Account + 2-Escrow 2-Phase Batch
# ---------------------------------------------------------------------------


def _gen_t3_atomic_ledger_escrow(rng: random.Random, task_id: str) -> dict[str, Any]:
    fee_flat = rng.randint(2, 15)
    max_bal = rng.choice([100_000, 250_000, 500_000])
    chk_salt = rng.randint(0x1001, 0xFFFF)
    err_bad_op = -21
    err_bad_idx = -22
    err_nsf = -23
    err_cap = -24
    err_bad_chk = -25

    def _calc_chk(a0: int, a1: int, a2: int, a3: int, e0: int, e1: int, seq: int) -> int:
        return _u64((a0 ^ (a1 << 1) ^ (a2 << 2) ^ (a3 << 3) ^ (e0 << 4) ^ (e1 << 5) ^ seq) + chk_salt)

    def _ref(state_in: list[int], ops: list[int], n_ops: int) -> tuple[int, list[int]]:
        a = [_read_u64_le(state_in, i * 8) for i in range(4)]
        e = [_read_u64_le(state_in, 32 + i * 8) for i in range(2)]
        seq = _read_u64_le(state_in, 48)
        chk = _read_u64_le(state_in, 56)
        if chk != _calc_chk(a[0], a[1], a[2], a[3], e[0], e[1], seq):
            return err_bad_chk, list(state_in)
        # Simulate atomically in registers
        for i in range(n_ops):
            off = i * 16
            opcode = ops[off]
            src = ops[off + 1]
            dst = ops[off + 2]
            amt = _read_u32_le(ops, off + 4)
            if opcode == 1:  # TRANSFER: src(0..3) -> dst(0..3), src != dst, fee goes to e[1]
                if src >= 4 or dst >= 4 or src == dst:
                    return err_bad_idx, list(state_in)
                need = amt + fee_flat
                if a[src] < need:
                    return err_nsf, list(state_in)
                if a[dst] + amt > max_bal or e[1] + fee_flat > max_bal:
                    return err_cap, list(state_in)
                a[src] -= need
                a[dst] += amt
                e[1] += fee_flat
            elif opcode == 2:  # HOLD_ESCROW: src(0..3) -> e[dst(0..1)], no fee
                if src >= 4 or dst >= 2:
                    return err_bad_idx, list(state_in)
                if a[src] < amt:
                    return err_nsf, list(state_in)
                if e[dst] + amt > max_bal:
                    return err_cap, list(state_in)
                a[src] -= amt
                e[dst] += amt
            elif opcode == 3:  # RELEASE_ESCROW: e[src(0..1)] -> dst(0..3), no fee
                if src >= 2 or dst >= 4:
                    return err_bad_idx, list(state_in)
                if e[src] < amt:
                    return err_nsf, list(state_in)
                if a[dst] + amt > max_bal:
                    return err_cap, list(state_in)
                e[src] -= amt
                a[dst] += amt
            else:
                return err_bad_op, list(state_in)
        new_seq = _u64(seq + n_ops)
        new_chk = _calc_chk(a[0], a[1], a[2], a[3], e[0], e[1], new_seq)
        out = list(state_in)
        for i in range(4):
            _write_u64_le(out, i * 8, a[i])
        for i in range(2):
            _write_u64_le(out, 32 + i * 8, e[i])
        _write_u64_le(out, 48, new_seq)
        _write_u64_le(out, 56, new_chk)
        return (a[0] + a[1] + a[2] + a[3] + e[0] + e[1]) & 0x7FFF_FFFF, out

    def _pack_state(a: list[int], e: list[int], seq: int, bad_chk: bool = False) -> list[int]:
        st = [0] * 64
        for i in range(4):
            _write_u64_le(st, i * 8, a[i])
        for i in range(2):
            _write_u64_le(st, 32 + i * 8, e[i])
        _write_u64_le(st, 48, seq)
        c = _calc_chk(a[0], a[1], a[2], a[3], e[0], e[1], seq)
        _write_u64_le(st, 56, c ^ (1 if bad_chk else 0))
        return st

    def _pack_ops(op_list: list[tuple[int, int, int, int]]) -> list[int]:
        buf = [0] * 64
        for i, (op, s, d, amt) in enumerate(op_list[:4]):
            off = i * 16
            buf[off] = op & 0xFF
            buf[off + 1] = s & 0xFF
            buf[off + 2] = d & 0xFF
            for j, b in enumerate((amt & 0xFFFF_FFFF).to_bytes(4, "little")):
                buf[off + 4 + j] = b
        return buf

    cases: list[dict[str, Any]] = []
    # Targeted edge + rollback cases
    test_items: list[tuple[list[int], list[int], int]] = [
        (_pack_state([100, 200, 300, 400], [50, 10], 5, bad_chk=True), _pack_ops([(1, 0, 1, 10)]), 1),
        (_pack_state([100, 200, 300, 400], [50, 10], 5), _pack_ops([]), 0),
        # Op 0 valid transfer, Op 1 NSF -> must rollback Op 0!
        (_pack_state([100, 200, 300, 400], [50, 10], 7), _pack_ops([(1, 0, 1, 50), (1, 0, 2, 80)]), 2),
        # Chained escrow: Op 0 holds into e[0], Op 1 releases from e[0] to a[3], Op 2 transfers from a[3]
        (_pack_state([500, 100, 0, 0], [0, 0], 1), _pack_ops([(2, 0, 0, 400), (3, 0, 3, 350), (1, 3, 2, 300)]), 3),
        # Bad opcode on op 2
        (_pack_state([500, 500, 500, 500], [0, 0], 2), _pack_ops([(2, 0, 1, 100), (9, 0, 1, 10)]), 2),
        # Overflow cap on dst
        (_pack_state([500, max_bal - 10, 0, 0], [0, 0], 3), _pack_ops([(1, 0, 1, 20)]), 1),
        # Self-transfer rejected
        (_pack_state([500, 500, 0, 0], [0, 0], 4), _pack_ops([(1, 1, 1, 10)]), 1),
    ]
    for _ in range(13):
        a = [rng.randint(0, 5000) for _ in range(4)]
        e = [rng.randint(0, 1000) for _ in range(2)]
        seq = rng.randint(0, 1000)
        n_ops = rng.randint(1, 4)
        opl: list[tuple[int, int, int, int]] = []
        for _k in range(n_ops):
            op = rng.choice([1, 2, 3])
            if op == 1:
                s = rng.randint(0, 3)
                d = (s + rng.randint(1, 3)) % 4
                amt = rng.randint(0, 800)
            elif op == 2:
                s = rng.randint(0, 3)
                d = rng.randint(0, 1)
                amt = rng.randint(0, 800)
            else:
                s = rng.randint(0, 1)
                d = rng.randint(0, 3)
                amt = rng.randint(0, 500)
            opl.append((op, s, d, amt))
        test_items.append((_pack_state(a, e, seq), _pack_ops(opl), n_ops))

    for st, opb, n_ops in test_items:
        exp_ret, exp_st = _ref(st, opb, n_ops)
        cases.append(
            {
                "args": [{"buf": st}, {"buf": opb}, {"u64": n_ops}],
                "expected_ret": exp_ret,
                "expected_bufs": [{"arg_idx": 0, "bytes": exp_st}],
            }
        )

    ref_code = (
        "/// @pre writable_const 0 64\n"
        "/// @pre readable_const 1 64\n"
        "/// @pre arg_bounds 2 0 4\n"
        "pub fn noble_t3_atomic_ledger_escrow(state: &mut [u8], ops: &[u8], n_ops: u64) -> i64 {\n"
        "    let mut a0: u64 = read_u64_le(state, 0u64);\n"
        "    let mut a1: u64 = read_u64_le(state, 8u64);\n"
        "    let mut a2: u64 = read_u64_le(state, 16u64);\n"
        "    let mut a3: u64 = read_u64_le(state, 24u64);\n"
        "    let mut e0: u64 = read_u64_le(state, 32u64);\n"
        "    let mut e1: u64 = read_u64_le(state, 40u64);\n"
        "    let seq: u64 = read_u64_le(state, 48u64);\n"
        "    let chk_in: u64 = read_u64_le(state, 56u64);\n"
        f"    let chk_exp: u64 = (a0 ^ (a1 << 1u64) ^ (a2 << 2u64) ^ (a3 << 3u64) ^ (e0 << 4u64) ^ (e1 << 5u64) ^ seq).wrapping_add({chk_salt}u64);\n"
        f"    if chk_in != chk_exp {{ return {err_bad_chk}i64; }}\n"
        "    for i in 0..n_ops {\n"
        "        let off: u64 = (i & 3u64) << 4u64;\n"
        "        let opcode: u64 = ops[off & 63u64] as u64;\n"
        "        let src: u64 = ops[off.wrapping_add(1u64) & 63u64] as u64;\n"
        "        let dst: u64 = ops[off.wrapping_add(2u64) & 63u64] as u64;\n"
        "        let amt: u64 = read_u32_le(ops, off.wrapping_add(4u64));\n"
        "        if opcode == 1u64 {\n"
        f"            if src >= 4u64 || dst >= 4u64 || src == dst {{ return {err_bad_idx}i64; }}\n"
        "            let mut sv: u64 = a0;\n"
        "            if src == 1u64 { sv = a1; }\n"
        "            if src == 2u64 { sv = a2; }\n"
        "            if src == 3u64 { sv = a3; }\n"
        "            let mut dv: u64 = a0;\n"
        "            if dst == 1u64 { dv = a1; }\n"
        "            if dst == 2u64 { dv = a2; }\n"
        "            if dst == 3u64 { dv = a3; }\n"
        f"            let need: u64 = amt.wrapping_add({fee_flat}u64);\n"
        f"            if sv < need {{ return {err_nsf}i64; }}\n"
        f"            if dv.wrapping_add(amt) > {max_bal}u64 || e1.wrapping_add({fee_flat}u64) > {max_bal}u64 {{ return {err_cap}i64; }}\n"
        "            let nsv: u64 = sv.wrapping_sub(need);\n"
        "            let ndv: u64 = dv.wrapping_add(amt);\n"
        f"            e1 = e1.wrapping_add({fee_flat}u64);\n"
        "            if src == 0u64 { a0 = nsv; }\n"
        "            if src == 1u64 { a1 = nsv; }\n"
        "            if src == 2u64 { a2 = nsv; }\n"
        "            if src == 3u64 { a3 = nsv; }\n"
        "            if dst == 0u64 { a0 = ndv; }\n"
        "            if dst == 1u64 { a1 = ndv; }\n"
        "            if dst == 2u64 { a2 = ndv; }\n"
        "            if dst == 3u64 { a3 = ndv; }\n"
        "        } else if opcode == 2u64 {\n"
        f"            if src >= 4u64 || dst >= 2u64 {{ return {err_bad_idx}i64; }}\n"
        "            let mut sv: u64 = a0;\n"
        "            if src == 1u64 { sv = a1; }\n"
        "            if src == 2u64 { sv = a2; }\n"
        "            if src == 3u64 { sv = a3; }\n"
        "            let mut ev: u64 = e0;\n"
        "            if dst == 1u64 { ev = e1; }\n"
        f"            if sv < amt {{ return {err_nsf}i64; }}\n"
        f"            if ev.wrapping_add(amt) > {max_bal}u64 {{ return {err_cap}i64; }}\n"
        "            let nsv: u64 = sv.wrapping_sub(amt);\n"
        "            let nev: u64 = ev.wrapping_add(amt);\n"
        "            if src == 0u64 { a0 = nsv; }\n"
        "            if src == 1u64 { a1 = nsv; }\n"
        "            if src == 2u64 { a2 = nsv; }\n"
        "            if src == 3u64 { a3 = nsv; }\n"
        "            if dst == 0u64 { e0 = nev; } else { e1 = nev; }\n"
        "        } else if opcode == 3u64 {\n"
        f"            if src >= 2u64 || dst >= 4u64 {{ return {err_bad_idx}i64; }}\n"
        "            let mut ev: u64 = e0;\n"
        "            if src == 1u64 { ev = e1; }\n"
        "            let mut dv: u64 = a0;\n"
        "            if dst == 1u64 { dv = a1; }\n"
        "            if dst == 2u64 { dv = a2; }\n"
        "            if dst == 3u64 { dv = a3; }\n"
        f"            if ev < amt {{ return {err_nsf}i64; }}\n"
        f"            if dv.wrapping_add(amt) > {max_bal}u64 {{ return {err_cap}i64; }}\n"
        "            let nev: u64 = ev.wrapping_sub(amt);\n"
        "            let ndv: u64 = dv.wrapping_add(amt);\n"
        "            if src == 0u64 { e0 = nev; } else { e1 = nev; }\n"
        "            if dst == 0u64 { a0 = ndv; }\n"
        "            if dst == 1u64 { a1 = ndv; }\n"
        "            if dst == 2u64 { a2 = ndv; }\n"
        "            if dst == 3u64 { a3 = ndv; }\n"
        "        } else {\n"
        f"            return {err_bad_op}i64;\n"
        "        }\n"
        "    }\n"
        "    let new_seq: u64 = seq.wrapping_add(n_ops);\n"
        f"    let new_chk: u64 = (a0 ^ (a1 << 1u64) ^ (a2 << 2u64) ^ (a3 << 3u64) ^ (e0 << 4u64) ^ (e1 << 5u64) ^ new_seq).wrapping_add({chk_salt}u64);\n"
        "    write_u64_le(state, 0u64, a0);\n"
        "    write_u64_le(state, 8u64, a1);\n"
        "    write_u64_le(state, 16u64, a2);\n"
        "    write_u64_le(state, 24u64, a3);\n"
        "    write_u64_le(state, 32u64, e0);\n"
        "    write_u64_le(state, 40u64, e1);\n"
        "    write_u64_le(state, 48u64, new_seq);\n"
        "    write_u64_le(state, 56u64, new_chk);\n"
        "    let tot: u64 = a0.wrapping_add(a1).wrapping_add(a2).wrapping_add(a3).wrapping_add(e0).wrapping_add(e1);\n"
        "    return (tot & 0x7FFF_FFFFu64) as i64;\n"
        "}"
    )

    prompt = (
        f"Task ID: {task_id}\n"
        "Implement an ATOMIC 2-phase transactional 4-account + 2-escrow ledger batch kernel in Noble v3 Rust-subset "
        "`pub fn noble_t3_atomic_ledger_escrow(state: &mut [u8], ops: &[u8], n_ops: u64) -> i64` "
        "with exact contracts:\n"
        "  `/// @pre writable_const 0 64`\n"
        "  `/// @pre readable_const 1 64`\n"
        "  `/// @pre arg_bounds 2 0 4`\n"
        "State layout (`state[0..64]`, little-endian `u64`): `a0@0, a1@8, a2@16, a3@24, e0@32, e1@40, seq@48, chk@56`.\n"
        f"Checksum formula: `chk(a0..a3, e0, e1, seq) = (a0 ^ (a1 << 1u64) ^ (a2 << 2u64) ^ (a3 << 3u64) ^ (e0 << 4u64) ^ (e1 << 5u64) ^ seq).wrapping_add({chk_salt}u64)`.\n"
        "Instruction layout (`ops[0..64]`, 16 bytes each at `off = (i & 3u64) << 4u64`): `opcode = ops[off]`, `src = ops[off+1]`, `dst = ops[off+2]`, `amt = read_u32_le(ops, off + 4u64)`.\n"
        "Specification:\n"
        f"1. Verify input checksum: if `chk_in != chk(...)`, return `{err_bad_chk}i64` without mutating `state`.\n"
        "2. Execute `n_ops` ops sequentially in local registers (ATOMICITY: if ANY op fails, return its error code WITHOUT mutating ANY byte of `state`!):\n"
        f"   - `opcode == 1` (TRANSFER): requires `src < 4`, `dst < 4`, `src != dst` (else `{err_bad_idx}i64`), `a[src] >= amt + {fee_flat}` (else `{err_nsf}i64`), "
        f"`a[dst] + amt <= {max_bal}` AND `e1 + {fee_flat} <= {max_bal}` (else `{err_cap}i64`). Subtract `amt + {fee_flat}` from `a[src]`, add `amt` to `a[dst]`, add `{fee_flat}` to `e1`.\n"
        f"   - `opcode == 2` (HOLD_ESCROW): requires `src < 4`, `dst < 2` (else `{err_bad_idx}i64`), `a[src] >= amt` (else `{err_nsf}i64`), `e[dst] + amt <= {max_bal}` (else `{err_cap}i64`). Move `amt` from `a[src]` to `e[dst]`.\n"
        f"   - `opcode == 3` (RELEASE_ESCROW): requires `src < 2`, `dst < 4` (else `{err_bad_idx}i64`), `e[src] >= amt` (else `{err_nsf}i64`), `a[dst] + amt <= {max_bal}` (else `{err_cap}i64`). Move `amt` from `e[src]` to `a[dst]`.\n"
        f"   - Any other opcode: return `{err_bad_op}i64`.\n"
        "3. On success, set `new_seq = seq.wrapping_add(n_ops)`, compute `new_chk`, write all 8 `u64` words to `state`, and return `((a0 + a1 + a2 + a3 + e0 + e1) & 0x7FFF_FFFFu64) as i64`."
    )
    return {
        "task_id": task_id,
        "family_id": "noble_t3_atomic_ledger_escrow",
        "modality": "noble_v3",
        "fn_name": "noble_t3_atomic_ledger_escrow",
        "require_ct": False,
        "require_pre_count": 3,
        "require_post_count": 0,
        "max_nssa_stmts": 1024,
        "max_nssa_branches": None,
        "prompt": prompt,
        "ref_code": ref_code,
        "hidden_cases": cases,
    }


_GENERATORS = {
    "noble_t3_ct_gf256_mac": _gen_t3_ct_gf256_mac,
    "noble_t3_ct_sort4_median": _gen_t3_ct_sort4_median,
    "noble_t3_rle_decode_crc": _gen_t3_rle_decode_crc,
    "noble_t3_ct_feistel_cbc": _gen_t3_ct_feistel_cbc,
    "noble_t3_fixed_isqrt_affine": _gen_t3_fixed_isqrt_affine,
    "noble_t3_atomic_ledger_escrow": _gen_t3_atomic_ledger_escrow,
}


def normalize_spec_body(prompt: str) -> str:
    """Strip leading `Task ID: ...` header so deduplication hashes canonical spec body."""
    lines = prompt.splitlines()
    if lines and lines[0].startswith("Task ID:"):
        lines = lines[1:]
    return "\n".join(lines).strip()


def build_tier3_split(
    *,
    base_seed: int,
    dev_per_family: int = 4,
    eval_per_family: int = 4,
    excluded_prompt_sha256s: set[str] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Generate strictly variant-disjoint Tier-3 Noble v3 DEV & EVAL splits (seed-namespaced IDs, 0% overlap)."""
    excl = set(excluded_prompt_sha256s or set())
    dev_rows: list[dict[str, Any]] = []
    eval_rows: list[dict[str, Any]] = []
    for f_idx, fam in enumerate(NOBLE_T3_FAMILIES):
        gen = _GENERATORS[fam]
        # Distinct RNG streams per family + split
        for split_name, count, out_list, salt in (
            ("dev", dev_per_family, dev_rows, 1009),
            ("eval", eval_per_family, eval_rows, 9001),
        ):
            v_idx = 0
            attempt = 0
            while v_idx < count:
                attempt += 1
                rng = random.Random(base_seed * 10007 + f_idx * 997 + salt + attempt * 37)
                tid = f"t3_{base_seed}_{split_name}_{fam}_{v_idx:02d}"
                row = gen(rng, tid)
                norm_body = normalize_spec_body(row["prompt"])
                ph = hashlib.sha256(norm_body.encode("utf-8")).hexdigest()
                if ph in excl:
                    continue
                excl.add(ph)
                row["prompt_sha256"] = ph
                out_list.append(row)
                v_idx += 1
    return dev_rows, eval_rows
