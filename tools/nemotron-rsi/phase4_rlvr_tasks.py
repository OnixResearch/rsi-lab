"""Phase-4 (`Nemotron-GRPO-v1`) disjoint 3-tier compositional synthesis tasks for RLVR/GRPO.

Strictly disjoint from ALL historical splits (`DEV`, `EVAL`, `B3`, `B4`, `P3B`,
`P3C`, `P3D`, and `envlab_*`), including 2 brand-new strictly unseen out-of-family
transfer families (`p4_oof_clamp_mux`, `p4_oof_bit_perm`) never seen in any prior wave
or DEV split (Stage-0 M5).

Splits (256 strictly unique semantic specs & alpha-normalized SSA digests):
  - `P4_DEV_GRPO_G1 (40)`: 16 Tier-2 + 24 Tier-3 (2 T2 + 3 T3 per train family)
  - `P4_DEV_GRPO_G2 (40)`: 40 Tier-3 (5 T3 per train family)
  - `P4_DEV_GUARD (48)`:   16 Tier-2 + 32 Tier-3 (2 T2 + 4 T3 per train family)
  - `P4_EVAL_CONFIRM (128)`: 96 in-family (24 T2 + 72 T3) + 32 brand-new OOF transfer (16 T2 + 16 T3)
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from typing import Any, Sequence

from edit_curriculum import (
    B3_DEV3_FAMILIES,
    B4_DEV4_FAMILIES,
    DEV_FAMILIES,
    EVAL_FAMILIES,
    SsaBugCase,
    generate_bv64_vectors,
)
from phase3b_synthesis_tasks import P3B_FAMILIES, SOLO_SYNTH_SYSTEM_PROMPT
from phase3c_synthesis_tasks import P3C_FAMILIES
from phase3d_synthesis_tasks import P3D_ALL_FAMILIES
from swarm_comm.noble_ssa_verifier import (
    bv64_add,
    bv64_and,
    bv64_ashr,
    bv64_eq,
    bv64_gt,
    bv64_lshr,
    bv64_lt,
    bv64_mul,
    bv64_neg,
    bv64_not,
    bv64_or,
    bv64_select,
    bv64_shl,
    bv64_sub,
    bv64_ult,
    bv64_xor,
    verify_noble_ssa,
)

P4_UNIFIED_MAX_TOKENS = 768
P4_UNIFIED_ENABLE_THINKING = False
P4_NEMOTRON_THINK_OPEN_ID = 12
P4_NEMOTRON_THINK_CLOSE_ID = 13

P4_FAMILIES: tuple[str, ...] = (
    "p4_scale_clamp",
    "p4_rot_blend",
    "p4_abs_pair",
    "p4_ult_chain",
    "p4_sign_route",
    "p4_med_fold",
    "p4_parity_gate",
    "p4_zone_mux",
)

# Brand-new strictly unseen out-of-family transfer families (NEVER seen in P3D or P4 DEV!).
P4_OOF_FAMILIES: tuple[str, ...] = (
    "p4_oof_clamp_mux",
    "p4_oof_bit_perm",
)

P4_ALL_FAMILIES: tuple[str, ...] = P4_FAMILIES + P4_OOF_FAMILIES

assert set(P4_ALL_FAMILIES).isdisjoint(set(DEV_FAMILIES))
assert set(P4_ALL_FAMILIES).isdisjoint(set(EVAL_FAMILIES))
assert set(P4_ALL_FAMILIES).isdisjoint(set(B3_DEV3_FAMILIES))
assert set(P4_ALL_FAMILIES).isdisjoint(set(B4_DEV4_FAMILIES))
assert set(P4_ALL_FAMILIES).isdisjoint(set(P3B_FAMILIES))
assert set(P4_ALL_FAMILIES).isdisjoint(set(P3C_FAMILIES))
assert set(P4_ALL_FAMILIES).isdisjoint(set(P3D_ALL_FAMILIES))
assert set(P4_FAMILIES).isdisjoint(set(P4_OOF_FAMILIES))
assert all(not f.startswith("envlab_") for f in P4_ALL_FAMILIES)


@dataclass(frozen=True)
class Phase4RlvrTask:
    task_id: str
    split_id: str
    family: str
    variant: int
    tier: int
    fn_name: str
    num_params: int
    signature: str
    spec_text: str
    case: SsaBugCase
    pub_vecs: tuple[tuple[int, ...], ...]
    hid_vecs: tuple[tuple[int, ...], ...]
    vector_seed: int
    semantic_fingerprint: str

    def format_solo_prompt(self) -> str:
        return (
            f"TASK_ID={self.task_id}\n"
            f"Function signature: {self.signature}\n"
            f"Target specification (64-bit wrapping two's-complement BitVec64): {self.spec_text}\n"
            "Synthesize and return ONLY the complete valid noble-ssa/0 function implementing this specification."
        )


def _stub_ssa(fn_name: str, num_params: int) -> str:
    params = ["%a: i64", "%b: i64", "%c: i64"][:num_params]
    return f"fn {fn_name}({', '.join(params)}) -> i64 {{\n  ret %a\n}}"


def _bv64_abs(x: int) -> int:
    return bv64_select(bv64_lt(x, 0), bv64_neg(x), x)


def _bv64_clamp(x: int, lo: int, hi: int) -> int:
    c_lo = bv64_select(bv64_lt(x, lo), lo, x)
    return bv64_select(bv64_gt(c_lo, hi), hi, c_lo)


def build_p4_synth_case(family: str, variant: int, *, tier: int) -> tuple[str, int, str, SsaBugCase]:
    """Build a Tier-2 (5-7 ops) or Tier-3 (8-10 ops) synthesis case with matched constant magnitude."""
    if family not in P4_ALL_FAMILIES:
        raise ValueError(f"Unknown Phase-4 family: {family!r}")
    if tier not in (2, 3):
        raise ValueError(f"Invalid Phase-4 tier {tier!r}; expected 2 or 3")

    # Compact, unique per-variant constants (all splits share the same magnitude band!)
    v = int(variant)
    k0 = 3 + ((v * 3) % 97) * 2
    k1 = 11 + v * 3
    k2 = 5 + ((v * 5) % 83) * 2
    sh0 = 1 + ((v * 7) % 13)
    sh1 = 2 + ((v * 5) % 11)
    rsh0 = 64 - sh0
    lo_b = -25 - v * 2
    hi_b = 31 + v * 3
    mask0 = 0x29 + ((v * 23) % 0x7B0)
    mask1 = 0x1F + ((v * 17) % 0x3B0)
    fn_name = f"{family}_t{tier}_v{v:04d}"
    scope = f"phase4/{family}/{fn_name}.nssa"

    if family == "p4_scale_clamp":
        if tier == 2:
            num_params = 2
            sig = f"fn {fn_name}(%a: i64, %b: i64) -> i64"
            spec = f"Compute t = (%a * {k0}) + %b (wrapping i64), clamp t into signed [{lo_b}, {hi_b}], and return clamped_t ^ {k1}."
            ref = (
                f"{sig} {{\n"
                f"  %p = i64.mul %a, {k0}\n"
                f"  %t = i64.add %p, %b\n"
                f"  %c0 = i64.lt %t, {lo_b}\n"
                f"  %m0 = i64.select %c0, {lo_b}, %t\n"
                f"  %c1 = i64.gt %m0, {hi_b}\n"
                f"  %cl = i64.select %c1, {hi_b}, %m0\n"
                f"  %out = i64.xor %cl, {k1}\n"
                f"  ret %out\n"
                f"}}"
            )
            def oracle(a: int, b: int, _k0: int = k0, _lo: int = lo_b, _hi: int = hi_b, _k1: int = k1) -> int:
                return bv64_xor(_bv64_clamp(bv64_add(bv64_mul(a, _k0), b), _lo, _hi), _k1)
        else:
            num_params = 3
            sig = f"fn {fn_name}(%a: i64, %b: i64, %c: i64) -> i64"
            spec = (
                f"Compute t = (%a * {k0}) + (%b * {k2}) (wrapping i64), clamp t into signed [{lo_b}, {hi_b}] to get cl, "
                f"then return (cl | (%c & {mask0})) - {k1}."
            )
            ref = (
                f"{sig} {{\n"
                f"  %p0 = i64.mul %a, {k0}\n"
                f"  %p1 = i64.mul %b, {k2}\n"
                f"  %t = i64.add %p0, %p1\n"
                f"  %c0 = i64.lt %t, {lo_b}\n"
                f"  %m0 = i64.select %c0, {lo_b}, %t\n"
                f"  %c1 = i64.gt %m0, {hi_b}\n"
                f"  %cl = i64.select %c1, {hi_b}, %m0\n"
                f"  %cm = i64.and %c, {mask0}\n"
                f"  %o = i64.or %cl, %cm\n"
                f"  %out = i64.sub %o, {k1}\n"
                f"  ret %out\n"
                f"}}"
            )
            def oracle(a: int, b: int, c: int, _k0: int = k0, _k2: int = k2, _lo: int = lo_b, _hi: int = hi_b, _m0: int = mask0, _k1: int = k1) -> int:
                cl = _bv64_clamp(bv64_add(bv64_mul(a, _k0), bv64_mul(b, _k2)), _lo, _hi)
                return bv64_sub(bv64_or(cl, bv64_and(c, _m0)), _k1)

    elif family == "p4_rot_blend":
        num_params = 2
        sig = f"fn {fn_name}(%a: i64, %b: i64) -> i64"
        if tier == 2:
            spec = f"Compute x = %a - %b, rotate x left by {sh0} bits (shl {sh0} | lshr {rsh0}) to get r, then return (r ^ {mask0}) - {k1}."
            ref = (
                f"{sig} {{\n"
                f"  %x = i64.sub %a, %b\n"
                f"  %lo = i64.shl %x, {sh0}\n"
                f"  %hi = i64.lshr %x, {rsh0}\n"
                f"  %r = i64.or %lo, %hi\n"
                f"  %rx = i64.xor %r, {mask0}\n"
                f"  %out = i64.sub %rx, {k1}\n"
                f"  ret %out\n"
                f"}}"
            )
            def oracle(a: int, b: int, _sh: int = sh0, _rsh: int = rsh0, _m0: int = mask0, _k1: int = k1) -> int:
                x = bv64_sub(a, b)
                r = bv64_or(bv64_shl(x, _sh), bv64_lshr(x, _rsh))
                return bv64_sub(bv64_xor(r, _m0), _k1)
        else:
            spec = (
                f"Compute x = %a + %b, rotate x left by {sh0} bits (shl {sh0} | lshr {rsh0}) to get r. "
                f"If (r & 1) == 0 return (r - {k1}) & {mask0}, else return r | (~%a)."
            )
            ref = (
                f"{sig} {{\n"
                f"  %x = i64.add %a, %b\n"
                f"  %lo = i64.shl %x, {sh0}\n"
                f"  %hi = i64.lshr %x, {rsh0}\n"
                f"  %r = i64.or %lo, %hi\n"
                f"  %bit = i64.and %r, 1\n"
                f"  %ev = i64.eq %bit, 0\n"
                f"  %rm = i64.sub %r, {k1}\n"
                f"  %v_ev = i64.and %rm, {mask0}\n"
                f"  %na = i64.not %a\n"
                f"  %v_od = i64.or %r, %na\n"
                f"  %out = i64.select %ev, %v_ev, %v_od\n"
                f"  ret %out\n"
                f"}}"
            )
            def oracle(a: int, b: int, _sh: int = sh0, _rsh: int = rsh0, _k1: int = k1, _m0: int = mask0) -> int:
                x = bv64_add(a, b)
                r = bv64_or(bv64_shl(x, _sh), bv64_lshr(x, _rsh))
                return bv64_select(bv64_eq(bv64_and(r, 1), 0), bv64_and(bv64_sub(r, _k1), _m0), bv64_or(r, bv64_not(a)))

    elif family == "p4_abs_pair":
        num_params = 2
        sig = f"fn {fn_name}(%a: i64, %b: i64) -> i64"
        if tier == 2:
            spec = f"Compute ad = signed_abs(%a + %b) via i64.lt, i64.neg, i64.select, then return signed_max(ad, {k1}) ^ {k0}."
            ref = (
                f"{sig} {{\n"
                f"  %s = i64.add %a, %b\n"
                f"  %n = i64.lt %s, 0\n"
                f"  %ns = i64.neg %s\n"
                f"  %ad = i64.select %n, %ns, %s\n"
                f"  %g = i64.gt %ad, {k1}\n"
                f"  %mx = i64.select %g, %ad, {k1}\n"
                f"  %out = i64.xor %mx, {k0}\n"
                f"  ret %out\n"
                f"}}"
            )
            def oracle(a: int, b: int, _k1: int = k1, _k0: int = k0) -> int:
                ad = _bv64_abs(bv64_add(a, b))
                return bv64_xor(bv64_select(bv64_gt(ad, _k1), ad, _k1), _k0)
        else:
            spec = (
                "Compute d1 = signed_abs(%a - %b) and d2 = signed_abs(%a ^ %b) "
                "(each via i64.lt x, 0, i64.neg, i64.select). "
                f"Return (signed_max(d1, d2) - {k1}) ^ {k0}."
            )
            ref = (
                f"{sig} {{\n"
                f"  %x1 = i64.sub %a, %b\n"
                f"  %n1 = i64.lt %x1, 0\n"
                f"  %nx1 = i64.neg %x1\n"
                f"  %d1 = i64.select %n1, %nx1, %x1\n"
                f"  %x2 = i64.xor %a, %b\n"
                f"  %n2 = i64.lt %x2, 0\n"
                f"  %nx2 = i64.neg %x2\n"
                f"  %d2 = i64.select %n2, %nx2, %x2\n"
                f"  %g = i64.gt %d1, %d2\n"
                f"  %mx = i64.select %g, %d1, %d2\n"
                f"  %s = i64.sub %mx, {k1}\n"
                f"  %out = i64.xor %s, {k0}\n"
                f"  ret %out\n"
                f"}}"
            )
            def oracle(a: int, b: int, _k1: int = k1, _k0: int = k0) -> int:
                d1 = _bv64_abs(bv64_sub(a, b))
                d2 = _bv64_abs(bv64_xor(a, b))
                return bv64_xor(bv64_sub(bv64_select(bv64_gt(d1, d2), d1, d2), _k1), _k0)

    elif family == "p4_ult_chain":
        num_params = 3
        sig = f"fn {fn_name}(%a: i64, %b: i64, %c: i64) -> i64"
        if tier == 2:
            spec = f"Compute umax_ab = unsigned_max(%a, %b) and umax3 = unsigned_max(umax_ab, %c) via i64.ult and i64.select, then return umax3 + (%a & {mask1})."
            ref = (
                f"{sig} {{\n"
                f"  %u0 = i64.ult %a, %b\n"
                f"  %m0 = i64.select %u0, %b, %a\n"
                f"  %u1 = i64.ult %m0, %c\n"
                f"  %m1 = i64.select %u1, %c, %m0\n"
                f"  %am = i64.and %a, {mask1}\n"
                f"  %out = i64.add %m1, %am\n"
                f"  ret %out\n"
                f"}}"
            )
            def oracle(a: int, b: int, c: int, _m1: int = mask1) -> int:
                m0 = bv64_select(bv64_ult(a, b), b, a)
                m1 = bv64_select(bv64_ult(m0, c), c, m0)
                return bv64_add(m1, bv64_and(a, _m1))
        else:
            spec = (
                "Compute umin_ab = unsigned_min(%a, %b), umax_ab = unsigned_max(%a, %b), and umin3 = unsigned_min(umin_ab, %c) "
                f"via i64.ult and i64.select. If (%b & 1) == 0 let v = umax_ab else let v = umin3. Return (v * {k2}) - {k1}."
            )
            ref = (
                f"{sig} {{\n"
                f"  %ab = i64.ult %a, %b\n"
                f"  %umin = i64.select %ab, %a, %b\n"
                f"  %umax = i64.select %ab, %b, %a\n"
                f"  %u3 = i64.ult %umin, %c\n"
                f"  %umin3 = i64.select %u3, %umin, %c\n"
                f"  %bit = i64.and %b, 1\n"
                f"  %ev = i64.eq %bit, 0\n"
                f"  %v = i64.select %ev, %umax, %umin3\n"
                f"  %p = i64.mul %v, {k2}\n"
                f"  %out = i64.sub %p, {k1}\n"
                f"  ret %out\n"
                f"}}"
            )
            def oracle(a: int, b: int, c: int, _k2: int = k2, _k1: int = k1) -> int:
                ab = bv64_ult(a, b)
                umin = bv64_select(ab, a, b)
                umax = bv64_select(ab, b, a)
                umin3 = bv64_select(bv64_ult(umin, c), umin, c)
                v = bv64_select(bv64_eq(bv64_and(b, 1), 0), umax, umin3)
                return bv64_sub(bv64_mul(v, _k2), _k1)

    elif family == "p4_sign_route":
        num_params = 2
        sig = f"fn {fn_name}(%a: i64, %b: i64) -> i64"
        if tier == 2:
            spec = f"Compute s = i64.ashr(%b, 63), then return ((s & %a) | i64.lshr(%a, {sh0})) - {k1}."
            ref = (
                f"{sig} {{\n"
                f"  %s = i64.ashr %b, 63\n"
                f"  %sa = i64.and %s, %a\n"
                f"  %la = i64.lshr %a, {sh0}\n"
                f"  %o = i64.or %sa, %la\n"
                f"  %out = i64.sub %o, {k1}\n"
                f"  ret %out\n"
                f"}}"
            )
            def oracle(a: int, b: int, _sh: int = sh0, _k1: int = k1) -> int:
                return bv64_sub(bv64_or(bv64_and(bv64_ashr(b, 63), a), bv64_lshr(a, _sh)), _k1)
        else:
            spec = (
                "Compute sign masks sa = i64.ashr(%a, 63), sb = i64.ashr(%b, 63), and same = (sa == sb). "
                f"If same != 0 return i64.ashr(%b, {sh0}) - i64.lshr(%a, {sh1}), else return (%a & %b) + {k1}."
            )
            ref = (
                f"{sig} {{\n"
                f"  %sa = i64.ashr %a, 63\n"
                f"  %sb = i64.ashr %b, 63\n"
                f"  %same = i64.eq %sa, %sb\n"
                f"  %tb = i64.ashr %b, {sh0}\n"
                f"  %ta = i64.lshr %a, {sh1}\n"
                f"  %v_same = i64.sub %tb, %ta\n"
                f"  %ab = i64.and %a, %b\n"
                f"  %v_diff = i64.add %ab, {k1}\n"
                f"  %out = i64.select %same, %v_same, %v_diff\n"
                f"  ret %out\n"
                f"}}"
            )
            def oracle(a: int, b: int, _sh0: int = sh0, _sh1: int = sh1, _k1: int = k1) -> int:
                same = bv64_eq(bv64_ashr(a, 63), bv64_ashr(b, 63))
                return bv64_select(same, bv64_sub(bv64_ashr(b, _sh0), bv64_lshr(a, _sh1)), bv64_add(bv64_and(a, b), _k1))

    elif family == "p4_med_fold":
        num_params = 3
        sig = f"fn {fn_name}(%a: i64, %b: i64, %c: i64) -> i64"
        if tier == 2:
            spec = f"Return (signed_min(%a, %c) + signed_max(%b, %c)) ^ {k1} using i64.lt, i64.gt, and i64.select."
            ref = (
                f"{sig} {{\n"
                f"  %l = i64.lt %a, %c\n"
                f"  %mn = i64.select %l, %a, %c\n"
                f"  %g = i64.gt %b, %c\n"
                f"  %mx = i64.select %g, %b, %c\n"
                f"  %s = i64.add %mn, %mx\n"
                f"  %out = i64.xor %s, {k1}\n"
                f"  ret %out\n"
                f"}}"
            )
            def oracle(a: int, b: int, c: int, _k1: int = k1) -> int:
                return bv64_xor(bv64_add(bv64_select(bv64_lt(a, c), a, c), bv64_select(bv64_gt(b, c), b, c)), _k1)
        else:
            spec = (
                "Compute exact signed median med of (%a, %b, %c) via lo = signed_min(%a, %b), "
                "hi = signed_max(%a, %b), hi_c = signed_min(hi, %c), med = signed_max(lo, hi_c). "
                f"Return (med - {k1}) ^ {k2}."
            )
            ref = (
                f"{sig} {{\n"
                f"  %ab = i64.lt %a, %b\n"
                f"  %lo = i64.select %ab, %a, %b\n"
                f"  %hi = i64.select %ab, %b, %a\n"
                f"  %hc = i64.lt %hi, %c\n"
                f"  %hi_c = i64.select %hc, %hi, %c\n"
                f"  %lm = i64.gt %lo, %hi_c\n"
                f"  %med = i64.select %lm, %lo, %hi_c\n"
                f"  %s = i64.sub %med, {k1}\n"
                f"  %out = i64.xor %s, {k2}\n"
                f"  ret %out\n"
                f"}}"
            )
            def oracle(a: int, b: int, c: int, _k1: int = k1, _k2: int = k2) -> int:
                ab = bv64_lt(a, b)
                lo, hi = bv64_select(ab, a, b), bv64_select(ab, b, a)
                hi_c = bv64_select(bv64_lt(hi, c), hi, c)
                med = bv64_select(bv64_gt(lo, hi_c), lo, hi_c)
                return bv64_xor(bv64_sub(med, _k1), _k2)

    elif family == "p4_parity_gate":
        num_params = 2
        sig = f"fn {fn_name}(%a: i64, %b: i64) -> i64"
        if tier == 2:
            spec = f"Compute x = (%b << {sh0}) ^ i64.lshr(%a, {sh1}). If (x & 1) == 0 return x - {k0}, else return x | {mask0}."
            ref = (
                f"{sig} {{\n"
                f"  %t0 = i64.shl %b, {sh0}\n"
                f"  %t1 = i64.lshr %a, {sh1}\n"
                f"  %x = i64.xor %t0, %t1\n"
                f"  %bit = i64.and %x, 1\n"
                f"  %ev = i64.eq %bit, 0\n"
                f"  %v0 = i64.sub %x, {k0}\n"
                f"  %v1 = i64.or %x, {mask0}\n"
                f"  %out = i64.select %ev, %v0, %v1\n"
                f"  ret %out\n"
                f"}}"
            )
            def oracle(a: int, b: int, _sh0: int = sh0, _sh1: int = sh1, _k0: int = k0, _m0: int = mask0) -> int:
                x = bv64_xor(bv64_shl(b, _sh0), bv64_lshr(a, _sh1))
                return bv64_select(bv64_eq(bv64_and(x, 1), 0), bv64_sub(x, _k0), bv64_or(x, _m0))
        else:
            spec = (
                f"Compute x = (%b << {sh0}) ^ i64.lshr(%a, {sh1}) and p = (x ^ i64.lshr(x, 2)) & 1. "
                f"If p != 0 return (x & {mask0}) + {k0}, else return (x | {mask1}) - {k2}."
            )
            ref = (
                f"{sig} {{\n"
                f"  %t0 = i64.shl %b, {sh0}\n"
                f"  %t1 = i64.lshr %a, {sh1}\n"
                f"  %x = i64.xor %t0, %t1\n"
                f"  %xs = i64.lshr %x, 2\n"
                f"  %xp = i64.xor %x, %xs\n"
                f"  %p = i64.and %xp, 1\n"
                f"  %xa = i64.and %x, {mask0}\n"
                f"  %v1 = i64.add %xa, {k0}\n"
                f"  %xo = i64.or %x, {mask1}\n"
                f"  %v0 = i64.sub %xo, {k2}\n"
                f"  %out = i64.select %p, %v1, %v0\n"
                f"  ret %out\n"
                f"}}"
            )
            def oracle(a: int, b: int, _sh0: int = sh0, _sh1: int = sh1, _m0: int = mask0, _k0: int = k0, _m1: int = mask1, _k2: int = k2) -> int:
                x = bv64_xor(bv64_shl(b, _sh0), bv64_lshr(a, _sh1))
                p = bv64_and(bv64_xor(x, bv64_lshr(x, 2)), 1)
                return bv64_select(p, bv64_add(bv64_and(x, _m0), _k0), bv64_sub(bv64_or(x, _m1), _k2))

    elif family == "p4_zone_mux":
        num_params = 3
        sig = f"fn {fn_name}(%a: i64, %b: i64, %c: i64) -> i64"
        if tier == 2:
            spec = f"If signed %b < {lo_b} return (%a * {k0}) + %c; else if signed %b > {hi_b} return %c - %a; else return %a | %c."
            ref = (
                f"{sig} {{\n"
                f"  %is_lo = i64.lt %b, {lo_b}\n"
                f"  %is_hi = i64.gt %b, {hi_b}\n"
                f"  %ap = i64.mul %a, {k0}\n"
                f"  %v_lo = i64.add %ap, %c\n"
                f"  %v_hi = i64.sub %c, %a\n"
                f"  %v_mid = i64.or %a, %c\n"
                f"  %hm = i64.select %is_hi, %v_hi, %v_mid\n"
                f"  %out = i64.select %is_lo, %v_lo, %hm\n"
                f"  ret %out\n"
                f"}}"
            )
            def oracle(a: int, b: int, c: int, _lo: int = lo_b, _hi: int = hi_b, _k0: int = k0) -> int:
                return bv64_select(
                    bv64_lt(b, _lo), bv64_add(bv64_mul(a, _k0), c),
                    bv64_select(bv64_gt(b, _hi), bv64_sub(c, a), bv64_or(a, c)),
                )
        else:
            spec = (
                f"If signed %b < {lo_b} return (%a * {k0}) - %c; "
                f"else if signed %b > {hi_b} return (%c * {k2}) + %a; "
                f"else return ((%a - %b) ^ %c) | {mask1}."
            )
            ref = (
                f"{sig} {{\n"
                f"  %is_lo = i64.lt %b, {lo_b}\n"
                f"  %is_hi = i64.gt %b, {hi_b}\n"
                f"  %ap = i64.mul %a, {k0}\n"
                f"  %v_lo = i64.sub %ap, %c\n"
                f"  %cp = i64.mul %c, {k2}\n"
                f"  %v_hi = i64.add %cp, %a\n"
                f"  %ab = i64.sub %a, %b\n"
                f"  %x = i64.xor %ab, %c\n"
                f"  %v_mid = i64.or %x, {mask1}\n"
                f"  %hm = i64.select %is_hi, %v_hi, %v_mid\n"
                f"  %out = i64.select %is_lo, %v_lo, %hm\n"
                f"  ret %out\n"
                f"}}"
            )
            def oracle(a: int, b: int, c: int, _lo: int = lo_b, _hi: int = hi_b, _k0: int = k0, _k2: int = k2, _m1: int = mask1) -> int:
                return bv64_select(
                    bv64_lt(b, _lo), bv64_sub(bv64_mul(a, _k0), c),
                    bv64_select(bv64_gt(b, _hi), bv64_add(bv64_mul(c, _k2), a), bv64_or(bv64_xor(bv64_sub(a, b), c), _m1)),
                )

    elif family == "p4_oof_clamp_mux":
        # Brand-new strictly unseen OOF transfer family #1
        num_params = 3
        sig = f"fn {fn_name}(%a: i64, %b: i64, %c: i64) -> i64"
        if tier == 2:
            spec = (
                f"Compute d = (%a - %b) ^ %c. If signed d < {lo_b} return (d + {k1}) & {mask0}, "
                f"else return (d | {mask1}) - {k0}."
            )
            ref = (
                f"{sig} {{\n"
                f"  %ab = i64.sub %a, %b\n"
                f"  %d = i64.xor %ab, %c\n"
                f"  %c0 = i64.lt %d, {lo_b}\n"
                f"  %dp = i64.add %d, {k1}\n"
                f"  %v1 = i64.and %dp, {mask0}\n"
                f"  %do = i64.or %d, {mask1}\n"
                f"  %v0 = i64.sub %do, {k0}\n"
                f"  %out = i64.select %c0, %v1, %v0\n"
                f"  ret %out\n"
                f"}}"
            )
            def oracle(a: int, b: int, c: int, _lo: int = lo_b, _k1: int = k1, _m0: int = mask0, _m1: int = mask1, _k0: int = k0) -> int:
                d = bv64_xor(bv64_sub(a, b), c)
                return bv64_select(bv64_lt(d, _lo), bv64_and(bv64_add(d, _k1), _m0), bv64_sub(bv64_or(d, _m1), _k0))
        else:
            spec = (
                f"Compute u = (%a & {mask0}) + (%b & {mask1}) - %c. "
                f"Let is_neg = i64.lt(u, 0) and is_hi = i64.gt(u, {hi_b}). "
                f"If is_neg != 0 return (-u) ^ {k0}; else if is_hi != 0 return (u - {hi_b}) + {k1}; "
                f"else return (u << 2) | (%a & 3)."
            )
            ref = (
                f"{sig} {{\n"
                f"  %am = i64.and %a, {mask0}\n"
                f"  %bm = i64.and %b, {mask1}\n"
                f"  %s = i64.add %am, %bm\n"
                f"  %u = i64.sub %s, %c\n"
                f"  %is_neg = i64.lt %u, 0\n"
                f"  %is_hi = i64.gt %u, {hi_b}\n"
                f"  %nu = i64.neg %u\n"
                f"  %v_neg = i64.xor %nu, {k0}\n"
                f"  %uh = i64.sub %u, {hi_b}\n"
                f"  %v_hi = i64.add %uh, {k1}\n"
                f"  %us = i64.shl %u, 2\n"
                f"  %a3 = i64.and %a, 3\n"
                f"  %v_mid = i64.or %us, %a3\n"
                f"  %hm = i64.select %is_hi, %v_hi, %v_mid\n"
                f"  %out = i64.select %is_neg, %v_neg, %hm\n"
                f"  ret %out\n"
                f"}}"
            )
            def oracle(a: int, b: int, c: int, _m0: int = mask0, _m1: int = mask1, _hi: int = hi_b, _k0: int = k0, _k1: int = k1) -> int:
                u = bv64_sub(bv64_add(bv64_and(a, _m0), bv64_and(b, _m1)), c)
                return bv64_select(
                    bv64_lt(u, 0), bv64_xor(bv64_neg(u), _k0),
                    bv64_select(bv64_gt(u, _hi), bv64_add(bv64_sub(u, _hi), _k1), bv64_or(bv64_shl(u, 2), bv64_and(a, 3))),
                )

    else:  # p4_oof_bit_perm (Brand-new strictly unseen OOF transfer family #2)
        num_params = 2
        sig = f"fn {fn_name}(%a: i64, %b: i64) -> i64"
        if tier == 2:
            spec = (
                f"Compute w = i64.lshr(%b, {sh0}) | (%a << {sh1}). "
                f"If (w & 7) == 0 return w ^ {k1}, else return (w & {mask0}) + {k0}."
            )
            ref = (
                f"{sig} {{\n"
                f"  %lb = i64.lshr %b, {sh0}\n"
                f"  %sa = i64.shl %a, {sh1}\n"
                f"  %w = i64.or %lb, %sa\n"
                f"  %b3 = i64.and %w, 7\n"
                f"  %eq0 = i64.eq %b3, 0\n"
                f"  %v1 = i64.xor %w, {k1}\n"
                f"  %wm = i64.and %w, {mask0}\n"
                f"  %v0 = i64.add %wm, {k0}\n"
                f"  %out = i64.select %eq0, %v1, %v0\n"
                f"  ret %out\n"
                f"}}"
            )
            def oracle(a: int, b: int, _sh0: int = sh0, _sh1: int = sh1, _k1: int = k1, _m0: int = mask0, _k0: int = k0) -> int:
                w = bv64_or(bv64_lshr(b, _sh0), bv64_shl(a, _sh1))
                return bv64_select(bv64_eq(bv64_and(w, 7), 0), bv64_xor(w, _k1), bv64_add(bv64_and(w, _m0), _k0))
        else:
            spec = (
                f"Compute w = i64.ashr(%b, {sh0}) ^ i64.lshr(%a, {sh1}). "
                "Let m = unsigned_max(w, %a) via i64.ult and i64.select. "
                f"If signed m < 0 return (~m) + {k1}, else return (m | {mask1}) ^ {k0}."
            )
            ref = (
                f"{sig} {{\n"
                f"  %ab = i64.ashr %b, {sh0}\n"
                f"  %la = i64.lshr %a, {sh1}\n"
                f"  %w = i64.xor %ab, %la\n"
                f"  %cu = i64.ult %w, %a\n"
                f"  %m = i64.select %cu, %a, %w\n"
                f"  %neg = i64.lt %m, 0\n"
                f"  %nm = i64.not %m\n"
                f"  %v1 = i64.add %nm, {k1}\n"
                f"  %mo = i64.or %m, {mask1}\n"
                f"  %v0 = i64.xor %mo, {k0}\n"
                f"  %out = i64.select %neg, %v1, %v0\n"
                f"  ret %out\n"
                f"}}"
            )
            def oracle(a: int, b: int, _sh0: int = sh0, _sh1: int = sh1, _k1: int = k1, _m1: int = mask1, _k0: int = k0) -> int:
                w = bv64_xor(bv64_ashr(b, _sh0), bv64_lshr(a, _sh1))
                m = bv64_select(bv64_ult(w, a), a, w)
                return bv64_select(bv64_lt(m, 0), bv64_add(bv64_not(m), _k1), bv64_xor(bv64_or(m, _m1), _k0))

    case = SsaBugCase(
        family=family,
        fn_name=fn_name,
        scope=scope,
        spec_desc=spec,
        num_params=num_params,
        buggy_ssa=_stub_ssa(fn_name, num_params),
        fixed_ssa=ref,
        patch_target=f"{fn_name}:L2",
        patch_old="ret %a",
        patch_new="ret %out",
        spec_fn=oracle,
    )
    return fn_name, num_params, sig, case


def _build_split(
    split_id: str,
    prefix: str,
    n_tasks: int,
    *,
    variant_offset: int,
    tiers: Sequence[int],
    seed_salt: int,
    families: Sequence[str] = P4_FAMILIES,
    id_offset: int = 0,
) -> list[Phase4RlvrTask]:
    tasks: list[Phase4RlvrTask] = []
    for i in range(n_tasks):
        fam = families[i % len(families)]
        tier = int(tiers[(i // len(families)) % len(tiers)])
        variant = variant_offset + i
        fn_name, num_params, sig, case = build_p4_synth_case(fam, variant, tier=tier)
        v_seed = seed_salt + (id_offset + i) * 31337
        pub_vecs, hid_vecs = generate_bv64_vectors(num_params, seed=v_seed, n_public=4, n_hidden=124)
        # Semantic fingerprint EXCLUDES `split_id` so cross-split uniqueness is strictly content-bound (M5)!
        fp = hashlib.sha256(
            f"{fam}|t{tier}|v{variant}|{sig}|{case.spec_desc}|{v_seed}".encode("utf-8")
        ).hexdigest()
        tasks.append(
            Phase4RlvrTask(
                task_id=f"{prefix}-{id_offset + i:03d}",
                split_id=split_id,
                family=fam,
                variant=variant,
                tier=tier,
                fn_name=fn_name,
                num_params=num_params,
                signature=sig,
                spec_text=case.spec_desc,
                case=case,
                pub_vecs=pub_vecs,
                hid_vecs=hid_vecs,
                vector_seed=v_seed,
                semantic_fingerprint=fp,
            )
        )
    return tasks


def build_p4_dev_grpo_g1(n_tasks: int = 40) -> list[Phase4RlvrTask]:
    """Gen-1 GRPO split (40 = 16 T2 + 24 T3; 2 T2 + 3 T3 per train family)."""
    return _build_split("P4_DEV_GRPO_G1", "p4-g1", n_tasks, variant_offset=700, tiers=(2, 2, 3, 3, 3), seed_salt=710001)


def build_p4_dev_grpo_g2(n_tasks: int = 40) -> list[Phase4RlvrTask]:
    """Gen-2 GRPO split (40 T3; 5 T3 per train family, disjoint variants 750..789)."""
    return _build_split("P4_DEV_GRPO_G2", "p4-g2", n_tasks, variant_offset=750, tiers=(3,), seed_salt=720001)


def build_p4_dev_guard(n_tasks: int = 48) -> list[Phase4RlvrTask]:
    """DEV promotion guard split (48 = 16 T2 + 32 T3; disjoint variants 800..847)."""
    return _build_split("P4_DEV_GUARD", "p4-grd", n_tasks, variant_offset=800, tiers=(2, 3, 3), seed_salt=730001)


def build_p4_eval_confirm(n_tasks: int = 128) -> list[Phase4RlvrTask]:
    """Higher-power unseen confirmation split: 96 in-family (860..955) + 32 brand-new unseen OOF transfer."""
    if n_tasks != 128:
        return _build_split("P4_EVAL_CONFIRM", "p4-evc", n_tasks, variant_offset=860, tiers=(2, 3, 3), seed_salt=740001)
    in_fam = _build_split(
        "P4_EVAL_CONFIRM", "p4-evc", 96, variant_offset=860, tiers=(2, 3, 3, 3), seed_salt=740001,
        families=P4_FAMILIES, id_offset=0,
    )
    oof_fam = _build_split(
        "P4_EVAL_CONFIRM", "p4-evc", 32, variant_offset=700, tiers=(2, 3), seed_salt=745001,
        families=P4_OOF_FAMILIES, id_offset=96,
    )
    return in_fam + oof_fam


def run_rule_kill_control(tasks: Sequence[Phase4RlvrTask]) -> dict[str, Any]:
    """Deterministic template/constant-action kill-control (`AGENTS.md §1 & §7.3`: must solve <= 25%)."""
    passed = 0
    for t in tasks:
        params = ["%a: i64", "%b: i64", "%c: i64"][: t.num_params]
        hdr = f"fn {t.fn_name}({', '.join(params)}) -> i64"
        candidates = [
            f"{hdr} {{\n  ret %a\n}}",
            f"{hdr} {{\n  %out = i64.add %a, %b\n  ret %out\n}}",
            f"{hdr} {{\n  %out = i64.sub %a, %b\n  ret %out\n}}",
            f"{hdr} {{\n  %out = i64.xor %a, %b\n  ret %out\n}}",
        ]
        if any(
            verify_noble_ssa(
                src, t.case.spec_fn, expected_params=t.num_params,
                public_vectors=t.pub_vecs, hidden_vectors=t.hid_vecs,
            ).ok
            for src in candidates
        ):
            passed += 1
    total = len(tasks)
    rate = passed / total if total else 0.0
    return {"passed": passed, "n_tasks": total, "pass_rate": round(rate, 6), "rule_kill_ok": rate <= 0.25}


__all__ = [
    "P4_ALL_FAMILIES",
    "P4_FAMILIES",
    "P4_NEMOTRON_THINK_CLOSE_ID",
    "P4_NEMOTRON_THINK_OPEN_ID",
    "P4_OOF_FAMILIES",
    "P4_UNIFIED_ENABLE_THINKING",
    "P4_UNIFIED_MAX_TOKENS",
    "Phase4RlvrTask",
    "SOLO_SYNTH_SYSTEM_PROMPT",
    "build_p4_dev_grpo_g1",
    "build_p4_dev_grpo_g2",
    "build_p4_dev_guard",
    "build_p4_eval_confirm",
    "build_p4_synth_case",
    "run_rule_kill_control",
]
