"""Phase-3d high-yield 3-tier compositional from-scratch `noble-ssa/0` synthesis tasks.

Calibrated directly to untouched public base `G0_raw` (`nemotron-3.5-lightning-30b-a3b-bf16`)
based on Phase-3c empirical measurements:
- 8 strictly disjoint families (`p3d_*`), assert-guarded against `DEV`, `EVAL`,
  `B3`, `B4`, `P3B`, `P3C`, and `envlab_*`.
- 3 calibrated tiers:
  * Tier-1 (3-4 ops): high-yield Gen-1 foundation primitives (`G0_raw` ~55-80%)
  * Tier-2 (5-7 ops): medium compositional primitives (`G0_raw` ~20-40%)
  * Tier-3 (8-10 ops): multi-idiom compositions at the `G0_raw` syntax/chaining
    cliff (`G0_raw` ~10-20% even with 4-round repair; syntax-clean `G1` ~50-75%).
- 368 strictly unique semantic specs and alpha-normalized reference SSA digests
  across `P3D_DEV_RSI_G1 (128)`, `P3D_DEV_RSI_G2 (96)`, `P3D_DEV_GUARD (48)`,
  and `P3D_EVAL_CONFIRM (96)`.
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
from phase3c_synthesis_tasks import (
    P3C_FAMILIES,
    P3C_UNIFIED_ENABLE_THINKING,
    P3C_UNIFIED_MAX_TOKENS,
)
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

P3D_UNIFIED_MAX_TOKENS = P3C_UNIFIED_MAX_TOKENS  # 768
P3D_UNIFIED_ENABLE_THINKING = P3C_UNIFIED_ENABLE_THINKING  # False

P3D_FAMILIES: tuple[str, ...] = (
    "p3d_linear_clamp",
    "p3d_bitrot_mix",
    "p3d_abs_delta",
    "p3d_unsigned_gate",
    "p3d_sign_mask",
    "p3d_order_select",
    "p3d_parity_shift",
    "p3d_branch_zone",
)

# Strictly held-out out-of-family transfer families (NEVER present in DEV_RSI_G1 or DEV_RSI_G2, MF7).
P3D_OOF_FAMILIES: tuple[str, ...] = (
    "p3d_oof_range_mux",
    "p3d_oof_bit_fold",
)

P3D_ALL_FAMILIES: tuple[str, ...] = P3D_FAMILIES + P3D_OOF_FAMILIES

assert set(P3D_ALL_FAMILIES).isdisjoint(set(DEV_FAMILIES))
assert set(P3D_ALL_FAMILIES).isdisjoint(set(EVAL_FAMILIES))
assert set(P3D_ALL_FAMILIES).isdisjoint(set(B3_DEV3_FAMILIES))
assert set(P3D_ALL_FAMILIES).isdisjoint(set(B4_DEV4_FAMILIES))
assert set(P3D_ALL_FAMILIES).isdisjoint(set(P3B_FAMILIES))
assert set(P3D_ALL_FAMILIES).isdisjoint(set(P3C_FAMILIES))
assert set(P3D_FAMILIES).isdisjoint(set(P3D_OOF_FAMILIES))
assert all(not f.startswith("envlab_") for f in P3D_ALL_FAMILIES)


@dataclass(frozen=True)
class Phase3dSynthTask:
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
    content_fingerprint: str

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


def build_p3d_synth_case(family: str, variant: int, *, tier: int) -> tuple[str, int, str, SsaBugCase]:
    """Build a Tier-1 (3-4 ops), Tier-2 (5-7 ops), or Tier-3 (8-10 ops) synthesis case."""
    if family not in P3D_ALL_FAMILIES:
        raise ValueError(f"Unknown Phase-3d family: {family!r}")
    if tier not in (1, 2, 3):
        raise ValueError(f"Invalid tier {tier!r}; expected 1, 2, or 3")

    k0 = 3 + variant * 2
    k1 = 17 + variant * 3
    k2 = 9 + variant * 2
    sh0 = 1 + ((variant * 5) % 13)
    sh1 = 2 + ((variant * 3) % 11)
    rsh0 = 64 - sh0
    lo_b = -31 - variant * 3
    hi_b = 43 + variant * 5
    mask0 = 0x37 + ((variant * 19) % 0x7C0)
    mask1 = 0x1D + ((variant * 11) % 0x3D0)
    fn_name = f"{family}_t{tier}_v{variant:03d}"
    scope = f"phase3d/{family}/{fn_name}.nssa"

    if family == "p3d_linear_clamp":
        if tier == 1:
            num_params = 2
            sig = f"fn {fn_name}(%a: i64, %b: i64) -> i64"
            spec = f"Compute t = (%a * {k0}) + %b (wrapping i64), then return signed max(t, {lo_b}) using i64.lt and i64.select."
            ref = (
                f"{sig} {{\n"
                f"  %v0 = i64.mul %a, {k0}\n"
                f"  %v1 = i64.add %v0, %b\n"
                f"  %c0 = i64.lt %v1, {lo_b}\n"
                f"  %out = i64.select %c0, {lo_b}, %v1\n"
                f"  ret %out\n"
                f"}}"
            )
            def oracle(a: int, b: int, _k0: int = k0, _lo: int = lo_b) -> int:
                t = bv64_add(bv64_mul(a, _k0), b)
                return bv64_select(bv64_lt(t, _lo), _lo, t)
        elif tier == 2:
            num_params = 2
            sig = f"fn {fn_name}(%a: i64, %b: i64) -> i64"
            spec = f"Compute t = (%a * {k0}) - %b (wrapping i64), clamp t into signed [{lo_b}, {hi_b}], and return clamped_t + {k1}."
            ref = (
                f"{sig} {{\n"
                f"  %v0 = i64.mul %a, {k0}\n"
                f"  %t = i64.sub %v0, %b\n"
                f"  %c_lo = i64.lt %t, {lo_b}\n"
                f"  %m0 = i64.select %c_lo, {lo_b}, %t\n"
                f"  %c_hi = i64.gt %m0, {hi_b}\n"
                f"  %cl = i64.select %c_hi, {hi_b}, %m0\n"
                f"  %out = i64.add %cl, {k1}\n"
                f"  ret %out\n"
                f"}}"
            )
            def oracle(a: int, b: int, _k0: int = k0, _lo: int = lo_b, _hi: int = hi_b, _k1: int = k1) -> int:
                return bv64_add(_bv64_clamp(bv64_sub(bv64_mul(a, _k0), b), _lo, _hi), _k1)
        else:
            num_params = 3
            sig = f"fn {fn_name}(%a: i64, %b: i64, %c: i64) -> i64"
            spec = (
                f"Compute t = (%a * {k0}) - (%b * {k2}) (wrapping i64), clamp t into signed [{lo_b}, {hi_b}] to get cl, "
                f"then return (cl ^ (%c & {mask0})) + {k1}."
            )
            ref = (
                f"{sig} {{\n"
                f"  %p0 = i64.mul %a, {k0}\n"
                f"  %p1 = i64.mul %b, {k2}\n"
                f"  %t = i64.sub %p0, %p1\n"
                f"  %c_lo = i64.lt %t, {lo_b}\n"
                f"  %m0 = i64.select %c_lo, {lo_b}, %t\n"
                f"  %c_hi = i64.gt %m0, {hi_b}\n"
                f"  %cl = i64.select %c_hi, {hi_b}, %m0\n"
                f"  %cm = i64.and %c, {mask0}\n"
                f"  %x = i64.xor %cl, %cm\n"
                f"  %out = i64.add %x, {k1}\n"
                f"  ret %out\n"
                f"}}"
            )
            def oracle(
                a: int, b: int, c: int,
                _k0: int = k0, _k2: int = k2, _lo: int = lo_b, _hi: int = hi_b, _m0: int = mask0, _k1: int = k1,
            ) -> int:
                cl = _bv64_clamp(bv64_sub(bv64_mul(a, _k0), bv64_mul(b, _k2)), _lo, _hi)
                return bv64_add(bv64_xor(cl, bv64_and(c, _m0)), _k1)

    elif family == "p3d_bitrot_mix":
        if tier == 1:
            num_params = 2
            sig = f"fn {fn_name}(%a: i64, %b: i64) -> i64"
            spec = f"Rotate %a left by {sh0} bits ((%a << {sh0}) | i64.lshr(%a, {rsh0})), then XOR with %b."
            ref = (
                f"{sig} {{\n"
                f"  %lo = i64.shl %a, {sh0}\n"
                f"  %hi = i64.lshr %a, {rsh0}\n"
                f"  %rot = i64.or %lo, %hi\n"
                f"  %out = i64.xor %rot, %b\n"
                f"  ret %out\n"
                f"}}"
            )
            def oracle(a: int, b: int, _sh: int = sh0, _rsh: int = rsh0) -> int:
                return bv64_xor(bv64_or(bv64_shl(a, _sh), bv64_lshr(a, _rsh)), b)
        elif tier == 2:
            num_params = 2
            sig = f"fn {fn_name}(%a: i64, %b: i64) -> i64"
            spec = (
                f"Compute x = %a ^ %b, rotate x left by {sh0} bits (shl {sh0} | lshr {rsh0}) to get r, "
                f"then return (r & {mask0}) + {k1}."
            )
            ref = (
                f"{sig} {{\n"
                f"  %x = i64.xor %a, %b\n"
                f"  %lo = i64.shl %x, {sh0}\n"
                f"  %hi = i64.lshr %x, {rsh0}\n"
                f"  %r = i64.or %lo, %hi\n"
                f"  %rm = i64.and %r, {mask0}\n"
                f"  %out = i64.add %rm, {k1}\n"
                f"  ret %out\n"
                f"}}"
            )
            def oracle(a: int, b: int, _sh: int = sh0, _rsh: int = rsh0, _m0: int = mask0, _k1: int = k1) -> int:
                x = bv64_xor(a, b)
                r = bv64_or(bv64_shl(x, _sh), bv64_lshr(x, _rsh))
                return bv64_add(bv64_and(r, _m0), _k1)
        else:
            num_params = 2
            sig = f"fn {fn_name}(%a: i64, %b: i64) -> i64"
            spec = (
                f"Compute x = %a - %b, rotate x left by {sh0} bits (shl {sh0} | lshr {rsh0}) to get r. "
                f"If (r & 1) == 0 return (r + {k1}) & {mask0}, else return r ^ (~%b)."
            )
            ref = (
                f"{sig} {{\n"
                f"  %x = i64.sub %a, %b\n"
                f"  %lo = i64.shl %x, {sh0}\n"
                f"  %hi = i64.lshr %x, {rsh0}\n"
                f"  %r = i64.or %lo, %hi\n"
                f"  %bit = i64.and %r, 1\n"
                f"  %ev = i64.eq %bit, 0\n"
                f"  %rp = i64.add %r, {k1}\n"
                f"  %v_ev = i64.and %rp, {mask0}\n"
                f"  %nb = i64.not %b\n"
                f"  %v_od = i64.xor %r, %nb\n"
                f"  %out = i64.select %ev, %v_ev, %v_od\n"
                f"  ret %out\n"
                f"}}"
            )
            def oracle(a: int, b: int, _sh: int = sh0, _rsh: int = rsh0, _k1: int = k1, _m0: int = mask0) -> int:
                x = bv64_sub(a, b)
                r = bv64_or(bv64_shl(x, _sh), bv64_lshr(x, _rsh))
                return bv64_select(bv64_eq(bv64_and(r, 1), 0), bv64_and(bv64_add(r, _k1), _m0), bv64_xor(r, bv64_not(b)))

    elif family == "p3d_abs_delta":
        if tier == 1:
            num_params = 2
            sig = f"fn {fn_name}(%a: i64, %b: i64) -> i64"
            spec = f"Compute d = %a - %b (wrapping i64), let ad = signed_abs(d) via i64.lt d, 0, i64.neg, i64.select, and return ad + {k0}."
            ref = (
                f"{sig} {{\n"
                f"  %d = i64.sub %a, %b\n"
                f"  %n = i64.lt %d, 0\n"
                f"  %nd = i64.neg %d\n"
                f"  %ad = i64.select %n, %nd, %d\n"
                f"  %out = i64.add %ad, {k0}\n"
                f"  ret %out\n"
                f"}}"
            )
            def oracle(a: int, b: int, _k0: int = k0) -> int:
                return bv64_add(_bv64_abs(bv64_sub(a, b)), _k0)
        elif tier == 2:
            num_params = 2
            sig = f"fn {fn_name}(%a: i64, %b: i64) -> i64"
            spec = (
                f"Compute ad = signed_abs(%a - %b) using i64.lt, i64.neg, i64.select, "
                f"then return signed_min(ad, {hi_b}) ^ {k1}."
            )
            ref = (
                f"{sig} {{\n"
                f"  %d = i64.sub %a, %b\n"
                f"  %n = i64.lt %d, 0\n"
                f"  %nd = i64.neg %d\n"
                f"  %ad = i64.select %n, %nd, %d\n"
                f"  %c = i64.lt %ad, {hi_b}\n"
                f"  %mn = i64.select %c, %ad, {hi_b}\n"
                f"  %out = i64.xor %mn, {k1}\n"
                f"  ret %out\n"
                f"}}"
            )
            def oracle(a: int, b: int, _hi: int = hi_b, _k1: int = k1) -> int:
                ad = _bv64_abs(bv64_sub(a, b))
                return bv64_xor(bv64_select(bv64_lt(ad, _hi), ad, _hi), _k1)
        else:
            num_params = 2
            sig = f"fn {fn_name}(%a: i64, %b: i64) -> i64"
            spec = (
                "Compute d1 = signed_abs(%a - %b) and d2 = signed_abs(%a + %b) "
                "(each via i64.lt x, 0, i64.neg, i64.select). "
                f"Return (signed_min(d1, d2) + {k1}) ^ {k0}."
            )
            ref = (
                f"{sig} {{\n"
                f"  %x1 = i64.sub %a, %b\n"
                f"  %n1 = i64.lt %x1, 0\n"
                f"  %nx1 = i64.neg %x1\n"
                f"  %d1 = i64.select %n1, %nx1, %x1\n"
                f"  %x2 = i64.add %a, %b\n"
                f"  %n2 = i64.lt %x2, 0\n"
                f"  %nx2 = i64.neg %x2\n"
                f"  %d2 = i64.select %n2, %nx2, %x2\n"
                f"  %c = i64.lt %d1, %d2\n"
                f"  %mn = i64.select %c, %d1, %d2\n"
                f"  %s = i64.add %mn, {k1}\n"
                f"  %out = i64.xor %s, {k0}\n"
                f"  ret %out\n"
                f"}}"
            )
            def oracle(a: int, b: int, _k1: int = k1, _k0: int = k0) -> int:
                d1 = _bv64_abs(bv64_sub(a, b))
                d2 = _bv64_abs(bv64_add(a, b))
                mn = bv64_select(bv64_lt(d1, d2), d1, d2)
                return bv64_xor(bv64_add(mn, _k1), _k0)

    elif family == "p3d_unsigned_gate":
        if tier == 1:
            num_params = 2
            sig = f"fn {fn_name}(%a: i64, %b: i64) -> i64"
            spec = f"Compute m = unsigned_min(%a, %b) using i64.ult and i64.select, then return m + {k1}."
            ref = (
                f"{sig} {{\n"
                f"  %u = i64.ult %a, %b\n"
                f"  %m = i64.select %u, %a, %b\n"
                f"  %out = i64.add %m, {k1}\n"
                f"  ret %out\n"
                f"}}"
            )
            def oracle(a: int, b: int, _k1: int = k1) -> int:
                return bv64_add(bv64_select(bv64_ult(a, b), a, b), _k1)
        elif tier == 2:
            num_params = 3
            sig = f"fn {fn_name}(%a: i64, %b: i64, %c: i64) -> i64"
            spec = (
                "Compute umin_ab = unsigned_min(%a, %b) and umin3 = unsigned_min(umin_ab, %c) "
                f"using i64.ult and i64.select, then return umin3 ^ (%c & {mask1})."
            )
            ref = (
                f"{sig} {{\n"
                f"  %u0 = i64.ult %a, %b\n"
                f"  %m0 = i64.select %u0, %a, %b\n"
                f"  %u1 = i64.ult %m0, %c\n"
                f"  %m1 = i64.select %u1, %m0, %c\n"
                f"  %cm = i64.and %c, {mask1}\n"
                f"  %out = i64.xor %m1, %cm\n"
                f"  ret %out\n"
                f"}}"
            )
            def oracle(a: int, b: int, c: int, _m1: int = mask1) -> int:
                m0 = bv64_select(bv64_ult(a, b), a, b)
                m1 = bv64_select(bv64_ult(m0, c), m0, c)
                return bv64_xor(m1, bv64_and(c, _m1))
        else:
            num_params = 3
            sig = f"fn {fn_name}(%a: i64, %b: i64, %c: i64) -> i64"
            spec = (
                "Compute umin_ab = unsigned_min(%a, %b), umax_ab = unsigned_max(%a, %b), "
                "and umax3 = unsigned_max(umax_ab, %c) using i64.ult and i64.select. "
                f"If (%c & 1) == 0 let v = umin_ab else let v = umax3. Return (v * {k0}) + {k1}."
            )
            ref = (
                f"{sig} {{\n"
                f"  %ab = i64.ult %a, %b\n"
                f"  %umin = i64.select %ab, %a, %b\n"
                f"  %umax = i64.select %ab, %b, %a\n"
                f"  %u3 = i64.ult %umax, %c\n"
                f"  %umax3 = i64.select %u3, %c, %umax\n"
                f"  %bit = i64.and %c, 1\n"
                f"  %ev = i64.eq %bit, 0\n"
                f"  %v = i64.select %ev, %umin, %umax3\n"
                f"  %p = i64.mul %v, {k0}\n"
                f"  %out = i64.add %p, {k1}\n"
                f"  ret %out\n"
                f"}}"
            )
            def oracle(a: int, b: int, c: int, _k0: int = k0, _k1: int = k1) -> int:
                ab = bv64_ult(a, b)
                umin = bv64_select(ab, a, b)
                umax = bv64_select(ab, b, a)
                umax3 = bv64_select(bv64_ult(umax, c), c, umax)
                v = bv64_select(bv64_eq(bv64_and(c, 1), 0), umin, umax3)
                return bv64_add(bv64_mul(v, _k0), _k1)

    elif family == "p3d_sign_mask":
        if tier == 1:
            num_params = 2
            sig = f"fn {fn_name}(%a: i64, %b: i64) -> i64"
            spec = f"Compute sign mask s = i64.ashr(%a, 63), then return (s & %b) + {k0}."
            ref = (
                f"{sig} {{\n"
                f"  %s = i64.ashr %a, 63\n"
                f"  %sb = i64.and %s, %b\n"
                f"  %out = i64.add %sb, {k0}\n"
                f"  ret %out\n"
                f"}}"
            )
            def oracle(a: int, b: int, _k0: int = k0) -> int:
                return bv64_add(bv64_and(bv64_ashr(a, 63), b), _k0)
        elif tier == 2:
            num_params = 2
            sig = f"fn {fn_name}(%a: i64, %b: i64) -> i64"
            spec = f"Compute s = i64.ashr(%a, 63), then return ((s & %b) ^ i64.lshr(%b, {sh0})) + {k1}."
            ref = (
                f"{sig} {{\n"
                f"  %s = i64.ashr %a, 63\n"
                f"  %sb = i64.and %s, %b\n"
                f"  %lb = i64.lshr %b, {sh0}\n"
                f"  %x = i64.xor %sb, %lb\n"
                f"  %out = i64.add %x, {k1}\n"
                f"  ret %out\n"
                f"}}"
            )
            def oracle(a: int, b: int, _sh: int = sh0, _k1: int = k1) -> int:
                return bv64_add(bv64_xor(bv64_and(bv64_ashr(a, 63), b), bv64_lshr(b, _sh)), _k1)
        else:
            num_params = 2
            sig = f"fn {fn_name}(%a: i64, %b: i64) -> i64"
            spec = (
                "Compute sign masks sa = i64.ashr(%a, 63), sb = i64.ashr(%b, 63), and same = (sa == sb). "
                f"If same != 0 return i64.ashr(%a, {sh0}) + i64.lshr(%b, {sh1}), "
                f"else return (%a ^ %b) - {k2}."
            )
            ref = (
                f"{sig} {{\n"
                f"  %sa = i64.ashr %a, 63\n"
                f"  %sb = i64.ashr %b, 63\n"
                f"  %same = i64.eq %sa, %sb\n"
                f"  %ta = i64.ashr %a, {sh0}\n"
                f"  %tb = i64.lshr %b, {sh1}\n"
                f"  %v_same = i64.add %ta, %tb\n"
                f"  %x = i64.xor %a, %b\n"
                f"  %v_diff = i64.sub %x, {k2}\n"
                f"  %out = i64.select %same, %v_same, %v_diff\n"
                f"  ret %out\n"
                f"}}"
            )
            def oracle(a: int, b: int, _sh0: int = sh0, _sh1: int = sh1, _k2: int = k2) -> int:
                same = bv64_eq(bv64_ashr(a, 63), bv64_ashr(b, 63))
                return bv64_select(
                    same,
                    bv64_add(bv64_ashr(a, _sh0), bv64_lshr(b, _sh1)),
                    bv64_sub(bv64_xor(a, b), _k2),
                )

    elif family == "p3d_order_select":
        if tier == 1:
            num_params = 2
            sig = f"fn {fn_name}(%a: i64, %b: i64) -> i64"
            spec = f"Return (signed_max(%a, %b) - signed_min(%a, %b)) ^ {k0} using i64.gt and i64.select."
            ref = (
                f"{sig} {{\n"
                f"  %g = i64.gt %a, %b\n"
                f"  %mx = i64.select %g, %a, %b\n"
                f"  %mn = i64.select %g, %b, %a\n"
                f"  %d = i64.sub %mx, %mn\n"
                f"  %out = i64.xor %d, {k0}\n"
                f"  ret %out\n"
                f"}}"
            )
            def oracle(a: int, b: int, _k0: int = k0) -> int:
                g = bv64_gt(a, b)
                return bv64_xor(bv64_sub(bv64_select(g, a, b), bv64_select(g, b, a)), _k0)
        elif tier == 2:
            num_params = 3
            sig = f"fn {fn_name}(%a: i64, %b: i64, %c: i64) -> i64"
            spec = (
                f"Return (signed_max(%a, %b) + signed_min(%b, %c)) - {k1} using i64.gt, i64.lt, and i64.select."
            )
            ref = (
                f"{sig} {{\n"
                f"  %g = i64.gt %a, %b\n"
                f"  %mx = i64.select %g, %a, %b\n"
                f"  %l = i64.lt %b, %c\n"
                f"  %mn = i64.select %l, %b, %c\n"
                f"  %s = i64.add %mx, %mn\n"
                f"  %out = i64.sub %s, {k1}\n"
                f"  ret %out\n"
                f"}}"
            )
            def oracle(a: int, b: int, c: int, _k1: int = k1) -> int:
                mx = bv64_select(bv64_gt(a, b), a, b)
                mn = bv64_select(bv64_lt(b, c), b, c)
                return bv64_sub(bv64_add(mx, mn), _k1)
        else:
            num_params = 3
            sig = f"fn {fn_name}(%a: i64, %b: i64, %c: i64) -> i64"
            spec = (
                "Compute exact signed median med of (%a, %b, %c) via lo = signed_min(%a, %b), "
                "hi = signed_max(%a, %b), hi_c = signed_min(hi, %c), med = signed_max(lo, hi_c). "
                f"Return (med + {k1}) ^ {k0}."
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
                f"  %s = i64.add %med, {k1}\n"
                f"  %out = i64.xor %s, {k0}\n"
                f"  ret %out\n"
                f"}}"
            )
            def oracle(a: int, b: int, c: int, _k1: int = k1, _k0: int = k0) -> int:
                ab = bv64_lt(a, b)
                lo = bv64_select(ab, a, b)
                hi = bv64_select(ab, b, a)
                hi_c = bv64_select(bv64_lt(hi, c), hi, c)
                med = bv64_select(bv64_gt(lo, hi_c), lo, hi_c)
                return bv64_xor(bv64_add(med, _k1), _k0)

    elif family == "p3d_parity_shift":
        if tier == 1:
            num_params = 2
            sig = f"fn {fn_name}(%a: i64, %b: i64) -> i64"
            spec = f"Compute ((%a << {sh0}) ^ i64.lshr(%b, {sh1})) | {mask1}."
            ref = (
                f"{sig} {{\n"
                f"  %t0 = i64.shl %a, {sh0}\n"
                f"  %t1 = i64.lshr %b, {sh1}\n"
                f"  %t2 = i64.xor %t0, %t1\n"
                f"  %out = i64.or %t2, {mask1}\n"
                f"  ret %out\n"
                f"}}"
            )
            def oracle(a: int, b: int, _sh0: int = sh0, _sh1: int = sh1, _m1: int = mask1) -> int:
                return bv64_or(bv64_xor(bv64_shl(a, _sh0), bv64_lshr(b, _sh1)), _m1)
        elif tier == 2:
            num_params = 2
            sig = f"fn {fn_name}(%a: i64, %b: i64) -> i64"
            spec = (
                f"Compute x = (%a << {sh0}) ^ i64.lshr(%b, {sh1}). "
                f"If (x & 1) == 0 return x + {k0}, else return x ^ {mask0}."
            )
            ref = (
                f"{sig} {{\n"
                f"  %t0 = i64.shl %a, {sh0}\n"
                f"  %t1 = i64.lshr %b, {sh1}\n"
                f"  %x = i64.xor %t0, %t1\n"
                f"  %bit = i64.and %x, 1\n"
                f"  %ev = i64.eq %bit, 0\n"
                f"  %v0 = i64.add %x, {k0}\n"
                f"  %v1 = i64.xor %x, {mask0}\n"
                f"  %out = i64.select %ev, %v0, %v1\n"
                f"  ret %out\n"
                f"}}"
            )
            def oracle(a: int, b: int, _sh0: int = sh0, _sh1: int = sh1, _k0: int = k0, _m0: int = mask0) -> int:
                x = bv64_xor(bv64_shl(a, _sh0), bv64_lshr(b, _sh1))
                return bv64_select(bv64_eq(bv64_and(x, 1), 0), bv64_add(x, _k0), bv64_xor(x, _m0))
        else:
            num_params = 2
            sig = f"fn {fn_name}(%a: i64, %b: i64) -> i64"
            spec = (
                f"Compute x = (%a << {sh0}) ^ i64.lshr(%b, {sh1}) and p = (x ^ i64.lshr(x, 1)) & 1. "
                f"If p != 0 return (x | {mask1}) + {k0}, else return (x & {mask0}) - {k2}."
            )
            ref = (
                f"{sig} {{\n"
                f"  %t0 = i64.shl %a, {sh0}\n"
                f"  %t1 = i64.lshr %b, {sh1}\n"
                f"  %x = i64.xor %t0, %t1\n"
                f"  %xs = i64.lshr %x, 1\n"
                f"  %xp = i64.xor %x, %xs\n"
                f"  %p = i64.and %xp, 1\n"
                f"  %xo = i64.or %x, {mask1}\n"
                f"  %v1 = i64.add %xo, {k0}\n"
                f"  %xa = i64.and %x, {mask0}\n"
                f"  %v0 = i64.sub %xa, {k2}\n"
                f"  %out = i64.select %p, %v1, %v0\n"
                f"  ret %out\n"
                f"}}"
            )
            def oracle(a: int, b: int, _sh0: int = sh0, _sh1: int = sh1, _m1: int = mask1, _k0: int = k0, _m0: int = mask0, _k2: int = k2) -> int:
                x = bv64_xor(bv64_shl(a, _sh0), bv64_lshr(b, _sh1))
                p = bv64_and(bv64_xor(x, bv64_lshr(x, 1)), 1)
                return bv64_select(p, bv64_add(bv64_or(x, _m1), _k0), bv64_sub(bv64_and(x, _m0), _k2))

    elif family == "p3d_oof_range_mux":
        num_params = 3
        sig = f"fn {fn_name}(%a: i64, %b: i64, %c: i64) -> i64"
        if tier == 2:
            spec = (
                f"Compute s = (%a + %b) - %c (wrapping i64). Let in_hi = i64.gt(s, {hi_b}). "
                f"If in_hi != 0 return (s & {mask0}) + {k0}, else return (s ^ %a) - {k1}."
            )
            ref = (
                f"{sig} {{\n"
                f"  %ab = i64.add %a, %b\n"
                f"  %s = i64.sub %ab, %c\n"
                f"  %c0 = i64.gt %s, {hi_b}\n"
                f"  %sm = i64.and %s, {mask0}\n"
                f"  %v1 = i64.add %sm, {k0}\n"
                f"  %sx = i64.xor %s, %a\n"
                f"  %v0 = i64.sub %sx, {k1}\n"
                f"  %out = i64.select %c0, %v1, %v0\n"
                f"  ret %out\n"
                f"}}"
            )
            def oracle(a: int, b: int, c: int, _hi: int = hi_b, _m0: int = mask0, _k0: int = k0, _k1: int = k1) -> int:
                s = bv64_sub(bv64_add(a, b), c)
                return bv64_select(bv64_gt(s, _hi), bv64_add(bv64_and(s, _m0), _k0), bv64_sub(bv64_xor(s, a), _k1))
        else:
            spec = (
                f"Compute d = (%a ^ %b) + %c (wrapping i64). Let is_neg = i64.lt(d, 0) and is_big = i64.gt(d, {hi_b}). "
                f"If is_neg != 0 return (-d) | {mask1}; else if is_big != 0 return (d - {hi_b}) ^ {k0}; "
                f"else return (d & {mask0}) + {k1}."
            )
            ref = (
                f"{sig} {{\n"
                f"  %ab = i64.xor %a, %b\n"
                f"  %d = i64.add %ab, %c\n"
                f"  %is_neg = i64.lt %d, 0\n"
                f"  %is_big = i64.gt %d, {hi_b}\n"
                f"  %nd = i64.neg %d\n"
                f"  %v_neg = i64.or %nd, {mask1}\n"
                f"  %dh = i64.sub %d, {hi_b}\n"
                f"  %v_big = i64.xor %dh, {k0}\n"
                f"  %dm = i64.and %d, {mask0}\n"
                f"  %v_mid = i64.add %dm, {k1}\n"
                f"  %bm = i64.select %is_big, %v_big, %v_mid\n"
                f"  %out = i64.select %is_neg, %v_neg, %bm\n"
                f"  ret %out\n"
                f"}}"
            )
            def oracle(a: int, b: int, c: int, _hi: int = hi_b, _m1: int = mask1, _k0: int = k0, _m0: int = mask0, _k1: int = k1) -> int:
                d = bv64_add(bv64_xor(a, b), c)
                return bv64_select(
                    bv64_lt(d, 0),
                    bv64_or(bv64_neg(d), _m1),
                    bv64_select(bv64_gt(d, _hi), bv64_xor(bv64_sub(d, _hi), _k0), bv64_add(bv64_and(d, _m0), _k1)),
                )

    elif family == "p3d_oof_bit_fold":
        num_params = 2
        sig = f"fn {fn_name}(%a: i64, %b: i64) -> i64"
        if tier == 2:
            spec = (
                f"Compute u = i64.lshr(%a, {sh0}) ^ (%b << {sh1}), let eq0 = i64.eq(u & 3, 0), "
                f"and return (u + {k0}) if eq0 != 0 else (u | {mask1})."
            )
            ref = (
                f"{sig} {{\n"
                f"  %la = i64.lshr %a, {sh0}\n"
                f"  %sb = i64.shl %b, {sh1}\n"
                f"  %u = i64.xor %la, %sb\n"
                f"  %b2 = i64.and %u, 3\n"
                f"  %eq0 = i64.eq %b2, 0\n"
                f"  %v1 = i64.add %u, {k0}\n"
                f"  %v0 = i64.or %u, {mask1}\n"
                f"  %out = i64.select %eq0, %v1, %v0\n"
                f"  ret %out\n"
                f"}}"
            )
            def oracle(a: int, b: int, _sh0: int = sh0, _sh1: int = sh1, _k0: int = k0, _m1: int = mask1) -> int:
                u = bv64_xor(bv64_lshr(a, _sh0), bv64_shl(b, _sh1))
                return bv64_select(bv64_eq(bv64_and(u, 3), 0), bv64_add(u, _k0), bv64_or(u, _m1))
        else:
            spec = (
                f"Compute u = i64.ashr(%a, {sh0}) + i64.lshr(%b, {sh1}). Let m = unsigned_min(u, %b) via i64.ult and i64.select. "
                f"If signed m < 0 return (~m) ^ {k1}, else return (m & {mask0}) + {k0}."
            )
            ref = (
                f"{sig} {{\n"
                f"  %aa = i64.ashr %a, {sh0}\n"
                f"  %lb = i64.lshr %b, {sh1}\n"
                f"  %u = i64.add %aa, %lb\n"
                f"  %c_u = i64.ult %u, %b\n"
                f"  %m = i64.select %c_u, %u, %b\n"
                f"  %neg = i64.lt %m, 0\n"
                f"  %nm = i64.not %m\n"
                f"  %v1 = i64.xor %nm, {k1}\n"
                f"  %mm = i64.and %m, {mask0}\n"
                f"  %v0 = i64.add %mm, {k0}\n"
                f"  %out = i64.select %neg, %v1, %v0\n"
                f"  ret %out\n"
                f"}}"
            )
            def oracle(a: int, b: int, _sh0: int = sh0, _sh1: int = sh1, _k1: int = k1, _m0: int = mask0, _k0: int = k0) -> int:
                u = bv64_add(bv64_ashr(a, _sh0), bv64_lshr(b, _sh1))
                m = bv64_select(bv64_ult(u, b), u, b)
                return bv64_select(bv64_lt(m, 0), bv64_xor(bv64_not(m), _k1), bv64_add(bv64_and(m, _m0), _k0))

    else:  # p3d_branch_zone
        if tier == 1:
            num_params = 3
            sig = f"fn {fn_name}(%a: i64, %b: i64, %c: i64) -> i64"
            spec = f"If signed %a < {lo_b} return %b + %c, else return (%b ^ %c) - {k0}."
            ref = (
                f"{sig} {{\n"
                f"  %c0 = i64.lt %a, {lo_b}\n"
                f"  %v0 = i64.add %b, %c\n"
                f"  %x = i64.xor %b, %c\n"
                f"  %v1 = i64.sub %x, {k0}\n"
                f"  %out = i64.select %c0, %v0, %v1\n"
                f"  ret %out\n"
                f"}}"
            )
            def oracle(a: int, b: int, c: int, _lo: int = lo_b, _k0: int = k0) -> int:
                return bv64_select(bv64_lt(a, _lo), bv64_add(b, c), bv64_sub(bv64_xor(b, c), _k0))
        elif tier == 2:
            num_params = 3
            sig = f"fn {fn_name}(%a: i64, %b: i64, %c: i64) -> i64"
            spec = (
                f"If signed %a < {lo_b} return (%b * {k0}) - %c; "
                f"else if signed %a > {hi_b} return %c + %b; "
                f"else return %a ^ %b."
            )
            ref = (
                f"{sig} {{\n"
                f"  %is_lo = i64.lt %a, {lo_b}\n"
                f"  %is_hi = i64.gt %a, {hi_b}\n"
                f"  %bp = i64.mul %b, {k0}\n"
                f"  %v_lo = i64.sub %bp, %c\n"
                f"  %v_hi = i64.add %c, %b\n"
                f"  %v_mid = i64.xor %a, %b\n"
                f"  %hm = i64.select %is_hi, %v_hi, %v_mid\n"
                f"  %out = i64.select %is_lo, %v_lo, %hm\n"
                f"  ret %out\n"
                f"}}"
            )
            def oracle(a: int, b: int, c: int, _lo: int = lo_b, _hi: int = hi_b, _k0: int = k0) -> int:
                return bv64_select(
                    bv64_lt(a, _lo),
                    bv64_sub(bv64_mul(b, _k0), c),
                    bv64_select(bv64_gt(a, _hi), bv64_add(c, b), bv64_xor(a, b)),
                )
        else:
            num_params = 3
            sig = f"fn {fn_name}(%a: i64, %b: i64, %c: i64) -> i64"
            spec = (
                f"If signed %a < {lo_b} return (%b * {k0}) + %c; "
                f"else if signed %a > {hi_b} return (%c * {k2}) - %b; "
                f"else return ((%a + %b) ^ %c) & {mask0}."
            )
            ref = (
                f"{sig} {{\n"
                f"  %is_lo = i64.lt %a, {lo_b}\n"
                f"  %is_hi = i64.gt %a, {hi_b}\n"
                f"  %bp = i64.mul %b, {k0}\n"
                f"  %v_lo = i64.add %bp, %c\n"
                f"  %cp = i64.mul %c, {k2}\n"
                f"  %v_hi = i64.sub %cp, %b\n"
                f"  %ab = i64.add %a, %b\n"
                f"  %x = i64.xor %ab, %c\n"
                f"  %v_mid = i64.and %x, {mask0}\n"
                f"  %hm = i64.select %is_hi, %v_hi, %v_mid\n"
                f"  %out = i64.select %is_lo, %v_lo, %hm\n"
                f"  ret %out\n"
                f"}}"
            )
            def oracle(
                a: int, b: int, c: int,
                _lo: int = lo_b, _hi: int = hi_b, _k0: int = k0, _k2: int = k2, _m0: int = mask0,
            ) -> int:
                return bv64_select(
                    bv64_lt(a, _lo),
                    bv64_add(bv64_mul(b, _k0), c),
                    bv64_select(bv64_gt(a, _hi), bv64_sub(bv64_mul(c, _k2), b), bv64_and(bv64_xor(bv64_add(a, b), c), _m0)),
                )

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
    families: Sequence[str] = P3D_FAMILIES,
    id_offset: int = 0,
) -> list[Phase3dSynthTask]:
    tasks: list[Phase3dSynthTask] = []
    for i in range(n_tasks):
        fam = families[i % len(families)]
        tier = int(tiers[(i // len(families)) % len(tiers)])
        variant = variant_offset + i
        fn_name, num_params, sig, case = build_p3d_synth_case(fam, variant, tier=tier)
        pub_vecs, hid_vecs = generate_bv64_vectors(
            num_params, seed=seed_salt + (id_offset + i) * 31337, n_public=4, n_hidden=124
        )
        fp = hashlib.sha256(
            f"{split_id}|{fam}|t{tier}|v{variant}|{sig}|{case.spec_desc}".encode("utf-8")
        ).hexdigest()
        tasks.append(
            Phase3dSynthTask(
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
                content_fingerprint=fp,
            )
        )
    return tasks


def build_p3d_dev_rsi_g1(n_tasks: int = 96) -> list[Phase3dSynthTask]:
    """High-yield Gen-1 split mined by untouched G0_raw: 48 Tier-1 + 48 Tier-2 (6+6 per family)."""
    return _build_split("P3D_DEV_RSI_G1", "p3d-g1", n_tasks, variant_offset=10, tiers=(1, 2), seed_salt=610001)


def build_p3d_dev_rsi_g2(n_tasks: int = 96) -> list[Phase3dSynthTask]:
    """Gen-2 split mined by G1 & matched G0_raw: 96 Tier-3 (12 per family)."""
    return _build_split("P3D_DEV_RSI_G2", "p3d-g2", n_tasks, variant_offset=110, tiers=(3,), seed_salt=620001)


def build_p3d_dev_guard(n_tasks: int = 48) -> list[Phase3dSynthTask]:
    """DEV promotion guard split: 16 Tier-2 + 32 Tier-3 (2+4 per family)."""
    return _build_split("P3D_DEV_GUARD", "p3d-grd", n_tasks, variant_offset=210, tiers=(2, 3, 3), seed_salt=630001)


def build_p3d_eval_confirm(n_tasks: int = 128) -> list[Phase3dSynthTask]:
    """Higher-power unseen confirmation split (N=128): 96 in-family (24 T2 + 72 T3) + 32 OOF-transfer (16 T2 + 16 T3)."""
    if n_tasks != 128:
        return _build_split("P3D_EVAL_CONFIRM", "p3d-evc", n_tasks, variant_offset=260, tiers=(2, 3, 3), seed_salt=640001)
    in_fam = _build_split(
        "P3D_EVAL_CONFIRM", "p3d-evc", 96, variant_offset=260, tiers=(2, 3, 3, 3), seed_salt=640001,
        families=P3D_FAMILIES, id_offset=0,
    )
    oof_fam = _build_split(
        "P3D_EVAL_CONFIRM", "p3d-evc", 32, variant_offset=50, tiers=(2, 3), seed_salt=645001,
        families=P3D_OOF_FAMILIES, id_offset=96,
    )
    return in_fam + oof_fam


def run_rule_kill_control(tasks: Sequence[Phase3dSynthTask]) -> dict[str, Any]:
    """Deterministic template/rule kill-control (`AGENTS.md §7.3`: must solve <= 25%)."""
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
                src,
                t.case.spec_fn,
                expected_params=t.num_params,
                public_vectors=t.pub_vecs,
                hidden_vectors=t.hid_vecs,
            ).ok
            for src in candidates
        ):
            passed += 1
    total = len(tasks)
    rate = passed / total if total else 0.0
    return {
        "passed": passed,
        "n_tasks": total,
        "pass_rate": round(rate, 6),
        "rule_kill_ok": rate <= 0.25,
    }


__all__ = [
    "P3D_ALL_FAMILIES",
    "P3D_FAMILIES",
    "P3D_OOF_FAMILIES",
    "P3D_UNIFIED_ENABLE_THINKING",
    "P3D_UNIFIED_MAX_TOKENS",
    "Phase3dSynthTask",
    "SOLO_SYNTH_SYSTEM_PROMPT",
    "build_p3d_dev_guard",
    "build_p3d_dev_rsi_g1",
    "build_p3d_dev_rsi_g2",
    "build_p3d_eval_confirm",
    "build_p3d_synth_case",
    "run_rule_kill_control",
]
