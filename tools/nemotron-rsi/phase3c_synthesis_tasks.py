"""Phase-3c 3-tier compositional from-scratch `noble-ssa/0` synthesis tasks.

Designed for untouched-base self-bootstrapping weight RSI (`G0_raw -> G1 -> G2`,
`teacher_calls = 0`) orchestrated via `workflows/nemotron-phase3c-base-rsi.ncl`:

- 8 strictly disjoint families (`p3c_*`), assert-guarded against `DEV`, `EVAL`,
  `B3`, `B4`, `P3B`, and `envlab_*` families.
- 3 progressive difficulty tiers per family:
  * Tier-1 (3-5 ops): foundational BitVec64 primitives
  * Tier-2 (7-11 ops): single-stage compositional idioms
  * Tier-3 (11-14 ops, 3-param): two-stage compositional idioms that defeat
    untouched `G0_raw` due to syntax/opcode drift + multi-step chaining, while
    becoming discoverable by `G1` after Gen-1 weight consolidation.
- Strictly non-repeating split-disjoint constants (240/240 unique semantic specs
  and alpha-normalized reference SSA digests across all 4 splits).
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

# Unified single-cap invariant (`AGENTS.md §7.2`): shared across EVERY phase/stage.
P3C_UNIFIED_MAX_TOKENS = 768
P3C_UNIFIED_ENABLE_THINKING = False

P3C_FAMILIES: tuple[str, ...] = (
    "p3c_affine_clamp",
    "p3c_rot_xor_blend",
    "p3c_abs_l1_fold",
    "p3c_umin_umax_mux",
    "p3c_sign_ashr_fold",
    "p3c_median_clamp",
    "p3c_shift_parity_mux",
    "p3c_piecewise_zone",
)

# Compile-time disjointness invariants against all historical & lockbox families.
assert set(P3C_FAMILIES).isdisjoint(set(DEV_FAMILIES))
assert set(P3C_FAMILIES).isdisjoint(set(EVAL_FAMILIES))
assert set(P3C_FAMILIES).isdisjoint(set(B3_DEV3_FAMILIES))
assert set(P3C_FAMILIES).isdisjoint(set(B4_DEV4_FAMILIES))
assert set(P3C_FAMILIES).isdisjoint(set(P3B_FAMILIES))
assert all(not f.startswith("envlab_") for f in P3C_FAMILIES)


@dataclass(frozen=True)
class Phase3cSynthTask:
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
        """From-scratch synthesis prompt matching `environment-lab` blind lockbox format."""
        return (
            f"TASK_ID={self.task_id}\n"
            f"Function signature: {self.signature}\n"
            f"Target specification (64-bit wrapping two's-complement BitVec64): {self.spec_text}\n"
            "Synthesize and return ONLY the complete valid noble-ssa/0 function implementing this specification."
        )


def _stub_ssa(fn_name: str, num_params: int) -> str:
    params = ["%a: i64", "%b: i64", "%c: i64"][:num_params]
    return f"fn {fn_name}({', '.join(params)}) -> i64 {{\n  ret %a\n}}"


def _bv64_clamp(x: int, lo: int, hi: int) -> int:
    c_lo = bv64_select(bv64_lt(x, lo), lo, x)
    return bv64_select(bv64_gt(c_lo, hi), hi, c_lo)


def _bv64_abs(x: int) -> int:
    return bv64_select(bv64_lt(x, 0), bv64_neg(x), x)


def build_p3c_synth_case(family: str, variant: int, *, tier: int) -> tuple[str, int, str, SsaBugCase]:
    """Build a Tier-1 (3-5 ops), Tier-2 (7-11 ops), or Tier-3 (11-14 ops) synthesis case."""
    if family not in P3C_FAMILIES:
        raise ValueError(f"Unknown Phase-3c family: {family!r}")
    if tier not in (1, 2, 3):
        raise ValueError(f"Invalid tier {tier!r}; expected 1, 2, or 3")

    # Strictly non-repeating split-disjoint constants derived from `variant`
    k0 = 5 + variant * 2
    k1 = 13 + variant * 3
    k2 = 7 + variant * 2
    k3 = 19 + variant * 5
    sh0 = 1 + ((variant * 3) % 13)
    sh1 = 2 + ((variant * 7) % 11)
    rsh0 = 64 - sh0
    rsh1 = 64 - sh1
    lo_b = -23 - variant * 3
    hi_b = 37 + variant * 5
    mask0 = 0x2F + ((variant * 17) % 0x7D0)
    mask1 = 0x1B + ((variant * 13) % 0x3E0)
    fn_name = f"{family}_t{tier}_v{variant:03d}"
    scope = f"phase3c/{family}/{fn_name}.nssa"

    if family == "p3c_affine_clamp":
        if tier == 1:
            num_params = 2
            sig = f"fn {fn_name}(%a: i64, %b: i64) -> i64"
            spec = (
                f"Compute t = (%a * {k0}) - %b (wrapping i64), then return signed min(t, {hi_b}) "
                "using i64.gt and i64.select."
            )
            ref = (
                f"{sig} {{\n"
                f"  %v0 = i64.mul %a, {k0}\n"
                f"  %v1 = i64.sub %v0, %b\n"
                f"  %c0 = i64.gt %v1, {hi_b}\n"
                f"  %out = i64.select %c0, {hi_b}, %v1\n"
                f"  ret %out\n"
                f"}}"
            )
            def oracle(a: int, b: int, _k0: int = k0, _hi: int = hi_b) -> int:
                t = bv64_sub(bv64_mul(a, _k0), b)
                return bv64_select(bv64_gt(t, _hi), _hi, t)
        elif tier == 2:
            num_params = 2
            sig = f"fn {fn_name}(%a: i64, %b: i64) -> i64"
            spec = (
                f"Compute t = (%a * {k0}) + (%b * {k2}) (wrapping i64), clamp t into signed range "
                f"[{lo_b}, {hi_b}], then XOR with (%b & {mask1})."
            )
            ref = (
                f"{sig} {{\n"
                f"  %p0 = i64.mul %a, {k0}\n"
                f"  %p1 = i64.mul %b, {k2}\n"
                f"  %t = i64.add %p0, %p1\n"
                f"  %is_lo = i64.lt %t, {lo_b}\n"
                f"  %c_lo = i64.select %is_lo, {lo_b}, %t\n"
                f"  %is_hi = i64.gt %c_lo, {hi_b}\n"
                f"  %cl = i64.select %is_hi, {hi_b}, %c_lo\n"
                f"  %m = i64.and %b, {mask1}\n"
                f"  %out = i64.xor %cl, %m\n"
                f"  ret %out\n"
                f"}}"
            )
            def oracle(
                a: int, b: int,
                _k0: int = k0, _k2: int = k2, _lo: int = lo_b, _hi: int = hi_b, _m1: int = mask1,
            ) -> int:
                t = bv64_add(bv64_mul(a, _k0), bv64_mul(b, _k2))
                return bv64_xor(_bv64_clamp(t, _lo, _hi), bv64_and(b, _m1))
        else:
            num_params = 3
            sig = f"fn {fn_name}(%a: i64, %b: i64, %c: i64) -> i64"
            spec = (
                f"Compute t = (%a * {k0}) - (%b * {k2}) (wrapping i64) and clamp t into signed [{lo_b}, {hi_b}] to get cl. "
                f"Compute m = (%c & {mask0}). If (%c & 1) == 0 return cl + m, else return (cl ^ m) - {k1}."
            )
            ref = (
                f"{sig} {{\n"
                f"  %p0 = i64.mul %a, {k0}\n"
                f"  %p1 = i64.mul %b, {k2}\n"
                f"  %t = i64.sub %p0, %p1\n"
                f"  %is_lo = i64.lt %t, {lo_b}\n"
                f"  %c_lo = i64.select %is_lo, {lo_b}, %t\n"
                f"  %is_hi = i64.gt %c_lo, {hi_b}\n"
                f"  %cl = i64.select %is_hi, {hi_b}, %c_lo\n"
                f"  %m = i64.and %c, {mask0}\n"
                f"  %bit = i64.and %c, 1\n"
                f"  %even = i64.eq %bit, 0\n"
                f"  %v_ev = i64.add %cl, %m\n"
                f"  %x_od = i64.xor %cl, %m\n"
                f"  %v_od = i64.sub %x_od, {k1}\n"
                f"  %out = i64.select %even, %v_ev, %v_od\n"
                f"  ret %out\n"
                f"}}"
            )
            def oracle(
                a: int, b: int, c: int,
                _k0: int = k0, _k2: int = k2, _lo: int = lo_b, _hi: int = hi_b, _m0: int = mask0, _k1: int = k1,
            ) -> int:
                cl = _bv64_clamp(bv64_sub(bv64_mul(a, _k0), bv64_mul(b, _k2)), _lo, _hi)
                m = bv64_and(c, _m0)
                return bv64_select(bv64_eq(bv64_and(c, 1), 0), bv64_add(cl, m), bv64_sub(bv64_xor(cl, m), _k1))

    elif family == "p3c_rot_xor_blend":
        if tier == 1:
            num_params = 2
            sig = f"fn {fn_name}(%a: i64, %b: i64) -> i64"
            spec = (
                f"Rotate %a left by {sh0} bits ((%a << {sh0}) | i64.lshr(%a, {rsh0})), "
                f"then add (%b & {mask0})."
            )
            ref = (
                f"{sig} {{\n"
                f"  %lo = i64.shl %a, {sh0}\n"
                f"  %hi = i64.lshr %a, {rsh0}\n"
                f"  %rot = i64.or %lo, %hi\n"
                f"  %bm = i64.and %b, {mask0}\n"
                f"  %out = i64.add %rot, %bm\n"
                f"  ret %out\n"
                f"}}"
            )
            def oracle(a: int, b: int, _sh: int = sh0, _rsh: int = rsh0, _m: int = mask0) -> int:
                return bv64_add(bv64_or(bv64_shl(a, _sh), bv64_lshr(a, _rsh)), bv64_and(b, _m))
        elif tier == 2:
            num_params = 2
            sig = f"fn {fn_name}(%a: i64, %b: i64) -> i64"
            spec = (
                f"Compute x = %a + %b, rotate x left by {sh0} bits via i64.shl({sh0}) and i64.lshr({rsh0}) "
                f"to get r. If (r & 1) == 0 return (r ^ {mask0}) + {k1}, else return (r | (~%a))."
            )
            ref = (
                f"{sig} {{\n"
                f"  %x = i64.add %a, %b\n"
                f"  %lo = i64.shl %x, {sh0}\n"
                f"  %hi = i64.lshr %x, {rsh0}\n"
                f"  %r = i64.or %lo, %hi\n"
                f"  %bit = i64.and %r, 1\n"
                f"  %ev = i64.eq %bit, 0\n"
                f"  %rx = i64.xor %r, {mask0}\n"
                f"  %v_ev = i64.add %rx, {k1}\n"
                f"  %na = i64.not %a\n"
                f"  %v_od = i64.or %r, %na\n"
                f"  %out = i64.select %ev, %v_ev, %v_od\n"
                f"  ret %out\n"
                f"}}"
            )
            def oracle(a: int, b: int, _sh: int = sh0, _rsh: int = rsh0, _m: int = mask0, _k1: int = k1) -> int:
                x = bv64_add(a, b)
                r = bv64_or(bv64_shl(x, _sh), bv64_lshr(x, _rsh))
                return bv64_select(bv64_eq(bv64_and(r, 1), 0), bv64_add(bv64_xor(r, _m), _k1), bv64_or(r, bv64_not(a)))
        else:
            num_params = 3
            sig = f"fn {fn_name}(%a: i64, %b: i64, %c: i64) -> i64"
            spec = (
                f"Rotate %a left by {sh0} bits (shl {sh0} | lshr {rsh0}) to get ra, and rotate %b left by {sh1} bits "
                f"(shl {sh1} | lshr {rsh1}) to get rb. Let x = (ra ^ rb) + (%c & {mask1}). "
                f"If signed x < 0 return (x ^ (~%c)) + {k1}, else return (x & {mask0}) | {k0}."
            )
            ref = (
                f"{sig} {{\n"
                f"  %a0 = i64.shl %a, {sh0}\n"
                f"  %a1 = i64.lshr %a, {rsh0}\n"
                f"  %ra = i64.or %a0, %a1\n"
                f"  %b0 = i64.shl %b, {sh1}\n"
                f"  %b1 = i64.lshr %b, {rsh1}\n"
                f"  %rb = i64.or %b0, %b1\n"
                f"  %xr = i64.xor %ra, %rb\n"
                f"  %cm = i64.and %c, {mask1}\n"
                f"  %x = i64.add %xr, %cm\n"
                f"  %neg = i64.lt %x, 0\n"
                f"  %nc = i64.not %c\n"
                f"  %xn = i64.xor %x, %nc\n"
                f"  %v_neg = i64.add %xn, {k1}\n"
                f"  %xm = i64.and %x, {mask0}\n"
                f"  %v_pos = i64.or %xm, {k0}\n"
                f"  %out = i64.select %neg, %v_neg, %v_pos\n"
                f"  ret %out\n"
                f"}}"
            )
            def oracle(
                a: int, b: int, c: int,
                _sh0: int = sh0, _rsh0: int = rsh0, _sh1: int = sh1, _rsh1: int = rsh1,
                _m1: int = mask1, _k1: int = k1, _m0: int = mask0, _k0: int = k0,
            ) -> int:
                ra = bv64_or(bv64_shl(a, _sh0), bv64_lshr(a, _rsh0))
                rb = bv64_or(bv64_shl(b, _sh1), bv64_lshr(b, _rsh1))
                x = bv64_add(bv64_xor(ra, rb), bv64_and(c, _m1))
                return bv64_select(
                    bv64_lt(x, 0),
                    bv64_add(bv64_xor(x, bv64_not(c)), _k1),
                    bv64_or(bv64_and(x, _m0), _k0),
                )

    elif family == "p3c_abs_l1_fold":
        if tier == 1:
            num_params = 2
            sig = f"fn {fn_name}(%a: i64, %b: i64) -> i64"
            spec = (
                f"Compute d = %a - %b (wrapping i64), let ad = signed_abs(d) using i64.lt d, 0, i64.neg, i64.select, "
                f"and return ad ^ {k1}."
            )
            ref = (
                f"{sig} {{\n"
                f"  %d = i64.sub %a, %b\n"
                f"  %n = i64.lt %d, 0\n"
                f"  %nd = i64.neg %d\n"
                f"  %ad = i64.select %n, %nd, %d\n"
                f"  %out = i64.xor %ad, {k1}\n"
                f"  ret %out\n"
                f"}}"
            )
            def oracle(a: int, b: int, _k1: int = k1) -> int:
                return bv64_xor(_bv64_abs(bv64_sub(a, b)), _k1)
        elif tier == 2:
            num_params = 2
            sig = f"fn {fn_name}(%a: i64, %b: i64) -> i64"
            spec = (
                "Compute ad = signed_abs(%a - %b) and sa = signed_abs(%a + %b) "
                "(each via i64.lt x, 0, i64.neg, i64.select). "
                f"Return signed_max(ad, sa) + {k0}."
            )
            ref = (
                f"{sig} {{\n"
                f"  %d = i64.sub %a, %b\n"
                f"  %dn = i64.lt %d, 0\n"
                f"  %dneg = i64.neg %d\n"
                f"  %ad = i64.select %dn, %dneg, %d\n"
                f"  %s = i64.add %a, %b\n"
                f"  %sn = i64.lt %s, 0\n"
                f"  %sneg = i64.neg %s\n"
                f"  %sa = i64.select %sn, %sneg, %s\n"
                f"  %g = i64.gt %ad, %sa\n"
                f"  %mx = i64.select %g, %ad, %sa\n"
                f"  %out = i64.add %mx, {k0}\n"
                f"  ret %out\n"
                f"}}"
            )
            def oracle(a: int, b: int, _k0: int = k0) -> int:
                ad = _bv64_abs(bv64_sub(a, b))
                sa = _bv64_abs(bv64_add(a, b))
                return bv64_add(bv64_select(bv64_gt(ad, sa), ad, sa), _k0)
        else:
            num_params = 3
            sig = f"fn {fn_name}(%a: i64, %b: i64, %c: i64) -> i64"
            spec = (
                "Compute d1 = signed_abs(%a - %b) and d2 = signed_abs(%b - %c) "
                "(each via i64.lt x, 0, i64.neg, i64.select). Let s = d1 + d2. "
                f"Return (signed_min(s, {hi_b}) + (%c & {mask1})) ^ {k0}."
            )
            ref = (
                f"{sig} {{\n"
                f"  %x1 = i64.sub %a, %b\n"
                f"  %n1 = i64.lt %x1, 0\n"
                f"  %nx1 = i64.neg %x1\n"
                f"  %d1 = i64.select %n1, %nx1, %x1\n"
                f"  %x2 = i64.sub %b, %c\n"
                f"  %n2 = i64.lt %x2, 0\n"
                f"  %nx2 = i64.neg %x2\n"
                f"  %d2 = i64.select %n2, %nx2, %x2\n"
                f"  %s = i64.add %d1, %d2\n"
                f"  %c0 = i64.lt %s, {hi_b}\n"
                f"  %mn = i64.select %c0, %s, {hi_b}\n"
                f"  %cm = i64.and %c, {mask1}\n"
                f"  %sm = i64.add %mn, %cm\n"
                f"  %out = i64.xor %sm, {k0}\n"
                f"  ret %out\n"
                f"}}"
            )
            def oracle(a: int, b: int, c: int, _hi: int = hi_b, _m1: int = mask1, _k0: int = k0) -> int:
                s = bv64_add(_bv64_abs(bv64_sub(a, b)), _bv64_abs(bv64_sub(b, c)))
                mn = bv64_select(bv64_lt(s, _hi), s, _hi)
                return bv64_xor(bv64_add(mn, bv64_and(c, _m1)), _k0)

    elif family == "p3c_umin_umax_mux":
        if tier == 1:
            num_params = 3
            sig = f"fn {fn_name}(%a: i64, %b: i64, %c: i64) -> i64"
            spec = (
                f"Compute m = unsigned maximum of %a and %b using i64.ult and i64.select, "
                f"then return m ^ (%c & {mask0})."
            )
            ref = (
                f"{sig} {{\n"
                f"  %u = i64.ult %a, %b\n"
                f"  %m = i64.select %u, %b, %a\n"
                f"  %cm = i64.and %c, {mask0}\n"
                f"  %out = i64.xor %m, %cm\n"
                f"  ret %out\n"
                f"}}"
            )
            def oracle(a: int, b: int, c: int, _m: int = mask0) -> int:
                m = bv64_select(bv64_ult(a, b), b, a)
                return bv64_xor(m, bv64_and(c, _m))
        elif tier == 2:
            num_params = 3
            sig = f"fn {fn_name}(%a: i64, %b: i64, %c: i64) -> i64"
            spec = (
                "Compute umin_ab = unsigned_min(%a, %b), umax_ab = unsigned_max(%a, %b), "
                "and umax3 = unsigned_max(umax_ab, %c) using i64.ult and i64.select. "
                f"If (%c & 1) == 0 let v = umax3 else let v = umin_ab. Return (v * {k0}) - {k1}."
            )
            ref = (
                f"{sig} {{\n"
                f"  %ab = i64.ult %a, %b\n"
                f"  %umin_ab = i64.select %ab, %a, %b\n"
                f"  %umax_ab = i64.select %ab, %b, %a\n"
                f"  %u3 = i64.ult %umax_ab, %c\n"
                f"  %umax3 = i64.select %u3, %c, %umax_ab\n"
                f"  %bit = i64.and %c, 1\n"
                f"  %ev = i64.eq %bit, 0\n"
                f"  %v = i64.select %ev, %umax3, %umin_ab\n"
                f"  %p = i64.mul %v, {k0}\n"
                f"  %out = i64.sub %p, {k1}\n"
                f"  ret %out\n"
                f"}}"
            )
            def oracle(a: int, b: int, c: int, _k0: int = k0, _k1: int = k1) -> int:
                ab = bv64_ult(a, b)
                umin_ab = bv64_select(ab, a, b)
                umax_ab = bv64_select(ab, b, a)
                umax3 = bv64_select(bv64_ult(umax_ab, c), c, umax_ab)
                v = bv64_select(bv64_eq(bv64_and(c, 1), 0), umax3, umin_ab)
                return bv64_sub(bv64_mul(v, _k0), _k1)
        else:
            num_params = 3
            sig = f"fn {fn_name}(%a: i64, %b: i64, %c: i64) -> i64"
            spec = (
                "Compute unsigned lo = umin(%a, %b), hi = umax(%a, %b) via i64.ult and i64.select. "
                "Then compute umin3 = umin(lo, %c), umax3 = umax(hi, %c), hi_c = umin(hi, %c), umid3 = umax(lo, hi_c). "
                f"Return ((umax3 - umin3) ^ (umid3 * {k2})) + {k1}."
            )
            ref = (
                f"{sig} {{\n"
                f"  %ab = i64.ult %a, %b\n"
                f"  %lo = i64.select %ab, %a, %b\n"
                f"  %hi = i64.select %ab, %b, %a\n"
                f"  %c_lo = i64.ult %lo, %c\n"
                f"  %umin3 = i64.select %c_lo, %lo, %c\n"
                f"  %c_hi = i64.ult %hi, %c\n"
                f"  %umax3 = i64.select %c_hi, %c, %hi\n"
                f"  %hi_c = i64.select %c_hi, %hi, %c\n"
                f"  %c_mid = i64.ult %lo, %hi_c\n"
                f"  %umid3 = i64.select %c_mid, %hi_c, %lo\n"
                f"  %span = i64.sub %umax3, %umin3\n"
                f"  %mp = i64.mul %umid3, {k2}\n"
                f"  %x = i64.xor %span, %mp\n"
                f"  %out = i64.add %x, {k1}\n"
                f"  ret %out\n"
                f"}}"
            )
            def oracle(a: int, b: int, c: int, _k2: int = k2, _k1: int = k1) -> int:
                ab = bv64_ult(a, b)
                lo = bv64_select(ab, a, b)
                hi = bv64_select(ab, b, a)
                umin3 = bv64_select(bv64_ult(lo, c), lo, c)
                c_hi = bv64_ult(hi, c)
                umax3 = bv64_select(c_hi, c, hi)
                hi_c = bv64_select(c_hi, hi, c)
                umid3 = bv64_select(bv64_ult(lo, hi_c), hi_c, lo)
                return bv64_add(bv64_xor(bv64_sub(umax3, umin3), bv64_mul(umid3, _k2)), _k1)

    elif family == "p3c_sign_ashr_fold":
        if tier == 1:
            num_params = 2
            sig = f"fn {fn_name}(%a: i64, %b: i64) -> i64"
            spec = (
                f"Compute sign mask s = i64.ashr(%b, 63), then return ((s & %a) ^ i64.lshr(%b, {sh0})) - {k0}."
            )
            ref = (
                f"{sig} {{\n"
                f"  %s = i64.ashr %b, 63\n"
                f"  %sa = i64.and %s, %a\n"
                f"  %lb = i64.lshr %b, {sh0}\n"
                f"  %x = i64.xor %sa, %lb\n"
                f"  %out = i64.sub %x, {k0}\n"
                f"  ret %out\n"
                f"}}"
            )
            def oracle(a: int, b: int, _sh: int = sh0, _k0: int = k0) -> int:
                s = bv64_ashr(b, 63)
                return bv64_sub(bv64_xor(bv64_and(s, a), bv64_lshr(b, _sh)), _k0)
        elif tier == 2:
            num_params = 2
            sig = f"fn {fn_name}(%a: i64, %b: i64) -> i64"
            spec = (
                "Compute sign masks sa = i64.ashr(%a, 63) and sb = i64.ashr(%b, 63), and same = (sa == sb). "
                f"If same != 0 return i64.ashr(%b, {sh0}) - i64.lshr(%a, {sh1}), "
                f"otherwise return (%a | %b) + {k1}."
            )
            ref = (
                f"{sig} {{\n"
                f"  %sa = i64.ashr %a, 63\n"
                f"  %sb = i64.ashr %b, 63\n"
                f"  %same = i64.eq %sa, %sb\n"
                f"  %tb = i64.ashr %b, {sh0}\n"
                f"  %ta = i64.lshr %a, {sh1}\n"
                f"  %v_same = i64.sub %tb, %ta\n"
                f"  %o = i64.or %a, %b\n"
                f"  %v_diff = i64.add %o, {k1}\n"
                f"  %out = i64.select %same, %v_same, %v_diff\n"
                f"  ret %out\n"
                f"}}"
            )
            def oracle(a: int, b: int, _sh0: int = sh0, _sh1: int = sh1, _k1: int = k1) -> int:
                same = bv64_eq(bv64_ashr(a, 63), bv64_ashr(b, 63))
                return bv64_select(
                    same,
                    bv64_sub(bv64_ashr(b, _sh0), bv64_lshr(a, _sh1)),
                    bv64_add(bv64_or(a, b), _k1),
                )
        else:
            num_params = 3
            sig = f"fn {fn_name}(%a: i64, %b: i64, %c: i64) -> i64"
            spec = (
                "Compute sign masks sa = i64.ashr(%a, 63), sb = i64.ashr(%b, 63), sc = i64.ashr(%c, 63). "
                "Let maj = (sa & sb) | (sb & sc) | (sa & sc). "
                f"If maj != 0 return (i64.ashr(%a, {sh0}) + i64.lshr(%b, {sh1})) ^ %c, "
                f"otherwise return ((%a & {mask0}) - (%b & {mask1})) + (%c * {k2})."
            )
            ref = (
                f"{sig} {{\n"
                f"  %sa = i64.ashr %a, 63\n"
                f"  %sb = i64.ashr %b, 63\n"
                f"  %sc = i64.ashr %c, 63\n"
                f"  %ab = i64.and %sa, %sb\n"
                f"  %bc = i64.and %sb, %sc\n"
                f"  %ac = i64.and %sa, %sc\n"
                f"  %m0 = i64.or %ab, %bc\n"
                f"  %maj = i64.or %m0, %ac\n"
                f"  %ta = i64.ashr %a, {sh0}\n"
                f"  %tb = i64.lshr %b, {sh1}\n"
                f"  %ts = i64.add %ta, %tb\n"
                f"  %v_maj = i64.xor %ts, %c\n"
                f"  %am = i64.and %a, {mask0}\n"
                f"  %bm = i64.and %b, {mask1}\n"
                f"  %dm = i64.sub %am, %bm\n"
                f"  %cp = i64.mul %c, {k2}\n"
                f"  %v_min = i64.add %dm, %cp\n"
                f"  %out = i64.select %maj, %v_maj, %v_min\n"
                f"  ret %out\n"
                f"}}"
            )
            def oracle(
                a: int, b: int, c: int,
                _sh0: int = sh0, _sh1: int = sh1, _m0: int = mask0, _m1: int = mask1, _k2: int = k2,
            ) -> int:
                sa, sb, sc = bv64_ashr(a, 63), bv64_ashr(b, 63), bv64_ashr(c, 63)
                maj = bv64_or(bv64_or(bv64_and(sa, sb), bv64_and(sb, sc)), bv64_and(sa, sc))
                v_maj = bv64_xor(bv64_add(bv64_ashr(a, _sh0), bv64_lshr(b, _sh1)), c)
                v_min = bv64_add(bv64_sub(bv64_and(a, _m0), bv64_and(b, _m1)), bv64_mul(c, _k2))
                return bv64_select(maj, v_maj, v_min)

    elif family == "p3c_median_clamp":
        if tier == 1:
            num_params = 3
            sig = f"fn {fn_name}(%a: i64, %b: i64, %c: i64) -> i64"
            spec = (
                f"Return (signed_max(%a, %c) - signed_min(%a, %b)) ^ {k0} using i64.gt, i64.lt, and i64.select."
            )
            ref = (
                f"{sig} {{\n"
                f"  %c0 = i64.gt %a, %c\n"
                f"  %mx = i64.select %c0, %a, %c\n"
                f"  %c1 = i64.lt %a, %b\n"
                f"  %mn = i64.select %c1, %a, %b\n"
                f"  %d = i64.sub %mx, %mn\n"
                f"  %out = i64.xor %d, {k0}\n"
                f"  ret %out\n"
                f"}}"
            )
            def oracle(a: int, b: int, c: int, _k0: int = k0) -> int:
                mx = bv64_select(bv64_gt(a, c), a, c)
                mn = bv64_select(bv64_lt(a, b), a, b)
                return bv64_xor(bv64_sub(mx, mn), _k0)
        elif tier == 2:
            num_params = 3
            sig = f"fn {fn_name}(%a: i64, %b: i64, %c: i64) -> i64"
            spec = (
                "Compute exact signed median med of (%a, %b, %c) via lo = signed_min(%a, %b), "
                "hi = signed_max(%a, %b), hi_c = signed_min(hi, %c), med = signed_max(lo, hi_c). "
                f"Return (med * {k2}) - {k1}."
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
                f"  %p = i64.mul %med, {k2}\n"
                f"  %out = i64.sub %p, {k1}\n"
                f"  ret %out\n"
                f"}}"
            )
            def oracle(a: int, b: int, c: int, _k2: int = k2, _k1: int = k1) -> int:
                ab = bv64_lt(a, b)
                lo = bv64_select(ab, a, b)
                hi = bv64_select(ab, b, a)
                hi_c = bv64_select(bv64_lt(hi, c), hi, c)
                med = bv64_select(bv64_gt(lo, hi_c), lo, hi_c)
                return bv64_sub(bv64_mul(med, _k2), _k1)
        else:
            num_params = 3
            sig = f"fn {fn_name}(%a: i64, %b: i64, %c: i64) -> i64"
            spec = (
                "Compute exact signed median med of (%a, %b, %c) via lo = signed_min(%a, %b), hi = signed_max(%a, %b), "
                "hi_c = signed_min(hi, %c), med = signed_max(lo, hi_c). "
                f"Let r = (med * {k0}) - (%a ^ %b). Clamp r into signed [{lo_b}, {hi_b}] and return clamped_r + {k1}."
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
                f"  %mp = i64.mul %med, {k0}\n"
                f"  %xab = i64.xor %a, %b\n"
                f"  %r = i64.sub %mp, %xab\n"
                f"  %is_lo = i64.lt %r, {lo_b}\n"
                f"  %c_lo = i64.select %is_lo, {lo_b}, %r\n"
                f"  %is_hi = i64.gt %c_lo, {hi_b}\n"
                f"  %cl = i64.select %is_hi, {hi_b}, %c_lo\n"
                f"  %out = i64.add %cl, {k1}\n"
                f"  ret %out\n"
                f"}}"
            )
            def oracle(
                a: int, b: int, c: int,
                _k0: int = k0, _lo: int = lo_b, _hi: int = hi_b, _k1: int = k1,
            ) -> int:
                ab = bv64_lt(a, b)
                lo = bv64_select(ab, a, b)
                hi = bv64_select(ab, b, a)
                hi_c = bv64_select(bv64_lt(hi, c), hi, c)
                med = bv64_select(bv64_gt(lo, hi_c), lo, hi_c)
                r = bv64_sub(bv64_mul(med, _k0), bv64_xor(a, b))
                return bv64_add(_bv64_clamp(r, _lo, _hi), _k1)

    elif family == "p3c_shift_parity_mux":
        if tier == 1:
            num_params = 2
            sig = f"fn {fn_name}(%a: i64, %b: i64) -> i64"
            spec = f"Compute ((%a << {sh0}) ^ i64.lshr(%b, {sh1})) & {mask0}."
            ref = (
                f"{sig} {{\n"
                f"  %t0 = i64.shl %a, {sh0}\n"
                f"  %t1 = i64.lshr %b, {sh1}\n"
                f"  %t2 = i64.xor %t0, %t1\n"
                f"  %out = i64.and %t2, {mask0}\n"
                f"  ret %out\n"
                f"}}"
            )
            def oracle(a: int, b: int, _sh0: int = sh0, _sh1: int = sh1, _m0: int = mask0) -> int:
                return bv64_and(bv64_xor(bv64_shl(a, _sh0), bv64_lshr(b, _sh1)), _m0)
        elif tier == 2:
            num_params = 2
            sig = f"fn {fn_name}(%a: i64, %b: i64) -> i64"
            spec = (
                f"Compute x = (%a << {sh0}) ^ i64.lshr(%b, {sh1}). Let p = (x ^ i64.lshr(x, 1)) & 1. "
                f"If p == 1 return (x | {mask1}) + {k0}, otherwise return (x & (~{mask1})) - {k2}."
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
                f"  %nm = i64.not {mask1}\n"
                f"  %xa = i64.and %x, %nm\n"
                f"  %v0 = i64.sub %xa, {k2}\n"
                f"  %out = i64.select %p, %v1, %v0\n"
                f"  ret %out\n"
                f"}}"
            )
            def oracle(a: int, b: int, _sh0: int = sh0, _sh1: int = sh1, _m1: int = mask1, _k0: int = k0, _k2: int = k2) -> int:
                x = bv64_xor(bv64_shl(a, _sh0), bv64_lshr(b, _sh1))
                p = bv64_and(bv64_xor(x, bv64_lshr(x, 1)), 1)
                return bv64_select(p, bv64_add(bv64_or(x, _m1), _k0), bv64_sub(bv64_and(x, bv64_not(_m1)), _k2))
        else:
            num_params = 3
            sig = f"fn {fn_name}(%a: i64, %b: i64, %c: i64) -> i64"
            spec = (
                f"Compute x = (%a << {sh0}) ^ i64.lshr(%b, {sh1}) ^ %c. "
                "Let p1 = (x ^ i64.lshr(x, 1)) & 1 and p2 = (x ^ i64.lshr(x, 2)) & 1. Let both = p1 & p2. "
                f"If both != 0 return (x | {mask1}) + {k1}, "
                f"else if p1 != 0 return (x & {mask0}) - {k2}, "
                f"else return (x ^ {mask1}) + (%a & {k0})."
            )
            ref = (
                f"{sig} {{\n"
                f"  %t0 = i64.shl %a, {sh0}\n"
                f"  %t1 = i64.lshr %b, {sh1}\n"
                f"  %t2 = i64.xor %t0, %t1\n"
                f"  %x = i64.xor %t2, %c\n"
                f"  %s1 = i64.lshr %x, 1\n"
                f"  %x1 = i64.xor %x, %s1\n"
                f"  %p1 = i64.and %x1, 1\n"
                f"  %s2 = i64.lshr %x, 2\n"
                f"  %x2 = i64.xor %x, %s2\n"
                f"  %p2 = i64.and %x2, 1\n"
                f"  %both = i64.and %p1, %p2\n"
                f"  %vo = i64.or %x, {mask1}\n"
                f"  %v_both = i64.add %vo, {k1}\n"
                f"  %va = i64.and %x, {mask0}\n"
                f"  %v_p1 = i64.sub %va, {k2}\n"
                f"  %vx = i64.xor %x, {mask1}\n"
                f"  %am = i64.and %a, {k0}\n"
                f"  %v_el = i64.add %vx, %am\n"
                f"  %m1 = i64.select %p1, %v_p1, %v_el\n"
                f"  %out = i64.select %both, %v_both, %m1\n"
                f"  ret %out\n"
                f"}}"
            )
            def oracle(
                a: int, b: int, c: int,
                _sh0: int = sh0, _sh1: int = sh1, _m1: int = mask1, _m0: int = mask0,
                _k1: int = k1, _k2: int = k2, _k0: int = k0,
            ) -> int:
                x = bv64_xor(bv64_xor(bv64_shl(a, _sh0), bv64_lshr(b, _sh1)), c)
                p1 = bv64_and(bv64_xor(x, bv64_lshr(x, 1)), 1)
                p2 = bv64_and(bv64_xor(x, bv64_lshr(x, 2)), 1)
                both = bv64_and(p1, p2)
                v_both = bv64_add(bv64_or(x, _m1), _k1)
                v_p1 = bv64_sub(bv64_and(x, _m0), _k2)
                v_el = bv64_add(bv64_xor(x, _m1), bv64_and(a, _k0))
                return bv64_select(both, v_both, bv64_select(p1, v_p1, v_el))

    else:  # p3c_piecewise_zone
        if tier == 1:
            num_params = 3
            sig = f"fn {fn_name}(%a: i64, %b: i64, %c: i64) -> i64"
            spec = (
                f"If signed %a < {lo_b} return %b - %c, otherwise return (%b ^ %c) + {k1}."
            )
            ref = (
                f"{sig} {{\n"
                f"  %is_lo = i64.lt %a, {lo_b}\n"
                f"  %v_lo = i64.sub %b, %c\n"
                f"  %bc = i64.xor %b, %c\n"
                f"  %v_hi = i64.add %bc, {k1}\n"
                f"  %out = i64.select %is_lo, %v_lo, %v_hi\n"
                f"  ret %out\n"
                f"}}"
            )
            def oracle(a: int, b: int, c: int, _lo: int = lo_b, _k1: int = k1) -> int:
                return bv64_select(bv64_lt(a, _lo), bv64_sub(b, c), bv64_add(bv64_xor(b, c), _k1))
        elif tier == 2:
            num_params = 3
            sig = f"fn {fn_name}(%a: i64, %b: i64, %c: i64) -> i64"
            spec = (
                f"If signed %a < {lo_b} return (%b * {k0}) + %c; "
                f"else if signed %a > {hi_b} return (%c * {k2}) - %b; "
                f"else return (%a - %b) ^ %c."
            )
            ref = (
                f"{sig} {{\n"
                f"  %is_lo = i64.lt %a, {lo_b}\n"
                f"  %is_hi = i64.gt %a, {hi_b}\n"
                f"  %bm = i64.mul %b, {k0}\n"
                f"  %v_lo = i64.add %bm, %c\n"
                f"  %cm = i64.mul %c, {k2}\n"
                f"  %v_hi = i64.sub %cm, %b\n"
                f"  %ab = i64.sub %a, %b\n"
                f"  %v_mid = i64.xor %ab, %c\n"
                f"  %hm = i64.select %is_hi, %v_hi, %v_mid\n"
                f"  %out = i64.select %is_lo, %v_lo, %hm\n"
                f"  ret %out\n"
                f"}}"
            )
            def oracle(
                a: int, b: int, c: int,
                _lo: int = lo_b, _hi: int = hi_b, _k0: int = k0, _k2: int = k2,
            ) -> int:
                v_lo = bv64_add(bv64_mul(b, _k0), c)
                v_hi = bv64_sub(bv64_mul(c, _k2), b)
                v_mid = bv64_xor(bv64_sub(a, b), c)
                return bv64_select(bv64_lt(a, _lo), v_lo, bv64_select(bv64_gt(a, _hi), v_hi, v_mid))
        else:
            num_params = 3
            sig = f"fn {fn_name}(%a: i64, %b: i64, %c: i64) -> i64"
            spec = (
                f"Compute d = (%a - %b) + (%c & {mask1}). "
                f"If signed d < {lo_b} return (-d) + {k3}; "
                f"else if signed d < 0 return (d * {k2}) ^ %b; "
                f"else if signed d > {hi_b} return (d - {hi_b}) | (%a & {mask1}); "
                f"else return (d + %c) & {mask0}."
            )
            ref = (
                f"{sig} {{\n"
                f"  %ab = i64.sub %a, %b\n"
                f"  %cm = i64.and %c, {mask1}\n"
                f"  %d = i64.add %ab, %cm\n"
                f"  %c_lo = i64.lt %d, {lo_b}\n"
                f"  %c_neg = i64.lt %d, 0\n"
                f"  %c_hi = i64.gt %d, {hi_b}\n"
                f"  %nd = i64.neg %d\n"
                f"  %v_lo = i64.add %nd, {k3}\n"
                f"  %dp = i64.mul %d, {k2}\n"
                f"  %v_neg = i64.xor %dp, %b\n"
                f"  %dh = i64.sub %d, {hi_b}\n"
                f"  %am = i64.and %a, {mask1}\n"
                f"  %v_hi = i64.or %dh, %am\n"
                f"  %dc = i64.add %d, %c\n"
                f"  %v_mid = i64.and %dc, {mask0}\n"
                f"  %r2 = i64.select %c_hi, %v_hi, %v_mid\n"
                f"  %r1 = i64.select %c_neg, %v_neg, %r2\n"
                f"  %out = i64.select %c_lo, %v_lo, %r1\n"
                f"  ret %out\n"
                f"}}"
            )
            def oracle(
                a: int, b: int, c: int,
                _m1: int = mask1, _lo: int = lo_b, _k3: int = k3, _k2: int = k2, _hi: int = hi_b, _m0: int = mask0,
            ) -> int:
                d = bv64_add(bv64_sub(a, b), bv64_and(c, _m1))
                v_lo = bv64_add(bv64_neg(d), _k3)
                v_neg = bv64_xor(bv64_mul(d, _k2), b)
                v_hi = bv64_or(bv64_sub(d, _hi), bv64_and(a, _m1))
                v_mid = bv64_and(bv64_add(d, c), _m0)
                return bv64_select(
                    bv64_lt(d, _lo), v_lo,
                    bv64_select(bv64_lt(d, 0), v_neg, bv64_select(bv64_gt(d, _hi), v_hi, v_mid)),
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
) -> list[Phase3cSynthTask]:
    tasks: list[Phase3cSynthTask] = []
    for i in range(n_tasks):
        fam = P3C_FAMILIES[i % len(P3C_FAMILIES)]
        tier = int(tiers[(i // len(P3C_FAMILIES)) % len(tiers)])
        variant = variant_offset + i
        fn_name, num_params, sig, case = build_p3c_synth_case(fam, variant, tier=tier)
        pub_vecs, hid_vecs = generate_bv64_vectors(
            num_params, seed=seed_salt + i * 31337, n_public=4, n_hidden=124
        )
        fp = hashlib.sha256(
            f"{split_id}|{fam}|t{tier}|v{variant}|{sig}|{case.spec_desc}".encode("utf-8")
        ).hexdigest()
        tasks.append(
            Phase3cSynthTask(
                task_id=f"{prefix}-{i:03d}",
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


def build_p3c_dev_rsi_g1(n_tasks: int = 64) -> list[Phase3cSynthTask]:
    """Gen-1 synthesis split mined by untouched G0_raw: 16 Tier-1 + 48 Tier-2."""
    return _build_split("P3C_DEV_RSI_G1", "p3c-g1", n_tasks, variant_offset=10, tiers=(1, 2, 2, 2), seed_salt=510001)


def build_p3c_dev_rsi_g2(n_tasks: int = 64) -> list[Phase3cSynthTask]:
    """Gen-2 synthesis split mined by G1 (and frozen G0_raw): 64 Tier-3 (8 per family)."""
    return _build_split("P3C_DEV_RSI_G2", "p3c-g2", n_tasks, variant_offset=200, tiers=(3,), seed_salt=520001)


def build_p3c_dev_guard(n_tasks: int = 48) -> list[Phase3cSynthTask]:
    """DEV promotion guard split: 8 Tier-1 + 24 Tier-2 + 16 Tier-3."""
    return _build_split(
        "P3C_DEV_GUARD", "p3c-grd", n_tasks, variant_offset=400, tiers=(1, 2, 2, 2, 3, 3), seed_salt=530001
    )


def build_p3c_eval_confirm(n_tasks: int = 64) -> list[Phase3cSynthTask]:
    """Unseen single-pass confirmation split: 16 Tier-1 + 24 Tier-2 + 24 Tier-3."""
    return _build_split(
        "P3C_EVAL_CONFIRM", "p3c-evc", n_tasks, variant_offset=600, tiers=(1, 1, 2, 2, 2, 3, 3, 3), seed_salt=540001
    )


def run_rule_kill_control(tasks: Sequence[Phase3cSynthTask]) -> dict[str, Any]:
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
    "P3C_FAMILIES",
    "P3C_UNIFIED_ENABLE_THINKING",
    "P3C_UNIFIED_MAX_TOKENS",
    "Phase3cSynthTask",
    "SOLO_SYNTH_SYSTEM_PROMPT",
    "build_p3c_dev_guard",
    "build_p3c_dev_rsi_g1",
    "build_p3c_dev_rsi_g2",
    "build_p3c_eval_confirm",
    "build_p3c_synth_case",
    "run_rule_kill_control",
]
