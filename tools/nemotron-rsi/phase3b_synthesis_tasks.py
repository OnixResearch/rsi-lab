#!/usr/bin/env python3
"""Phase-3b Compositional From-Scratch `noble-ssa/0` Synthesis RSI Task Splits.

Defines 8 brand-new multi-op BitVec64 synthesis families (`p3b_*`) strictly disjoint from:
- Phase-1 `DEV_FAMILIES` & `EVAL_FAMILIES` (`swarm_comm/curriculum.py`)
- Phase-1 `B3_DEV3_FAMILIES` & `B4_DEV4_FAMILIES` (`edit_curriculum.py`)
- Phase-3a `P3_FAMILIES` (`phase3_tasks.py`)
- External `environment-lab` lockbox families (`envlab_*`)

Key design upgrades over Phase-3a:
1. 100% FROM-SCRATCH SYNTHESIS prompt contract (matching `environment-lab`'s blind lockbox:
   function signature + natural-language BitVec64 specification, NO buggy starter code).
2. Compositional Tier-1 -> Tier-2 curriculum:
   - `DEV_RSI_G1` (64 tasks, Tier-1): 3-5 op foundation `noble-ssa/0` idioms.
   - `DEV_RSI_G2` (64 tasks, Tier-2): 6-10 op compositional combinations of Tier-1 idioms.
   - `DEV_GUARD`  (48 tasks): 24 Tier-1 + 24 Tier-2 unseen tasks.
   - `EVAL_CONFIRM` (64 tasks): 32 Tier-1 + 32 Tier-2 unseen tasks.
3. Ground-truth `reference_ssa` is used ONLY for unit-test positive controls and
   split-overlap verification — NEVER shown to any model during mining, training, or eval.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path
import sys
from typing import Any, Callable, Sequence

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from edit_curriculum import B3_DEV3_FAMILIES, B4_DEV4_FAMILIES  # noqa: E402
from phase3_tasks import P3_FAMILIES  # noqa: E402
from swarm_comm.curriculum import DEV_FAMILIES, EVAL_FAMILIES, SsaBugCase  # noqa: E402
from swarm_comm.noble_ssa_verifier import (  # noqa: E402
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
    generate_bv64_vectors,
    verify_noble_ssa,
)

SOLO_SYNTH_SYSTEM_PROMPT = (
    "You are a `noble-ssa/0` BitVec-64 compiler engineer. "
    "Synthesize and return ONLY the complete valid `noble-ssa/0` function "
    "(`fn <name>(...) -> i64 { ... ret %out }`). "
    "Valid opcodes (17 only): i64.add, i64.sub, i64.mul, i64.and, i64.or, i64.xor, "
    "i64.shl, i64.shr, i64.lshr, i64.ashr, i64.eq, i64.lt, i64.gt, i64.ult, "
    "i64.neg, i64.not, i64.select. "
    "There is NO i64.const opcode — use integer literals directly as operands "
    "(e.g. `%t0 = i64.add %a, 1`). "
    "Strict single-assignment SSA: define every %reg once before use. "
    "NO prose, NO <think> tags, NO extra explanation."
)

P3B_FAMILIES: tuple[str, ...] = (
    "p3b_clamp_affine",
    "p3b_rot_mask_mix",
    "p3b_branchless_abs_diff",
    "p3b_unsigned_mux_chain",
    "p3b_sign_bit_fold",
    "p3b_median_select",
    "p3b_shift_parity_xor",
    "p3b_range_piecewise",
)

# Import-time split disjointness invariants (compile-time style fail-closed guards)
assert set(P3B_FAMILIES).isdisjoint(set(DEV_FAMILIES))
assert set(P3B_FAMILIES).isdisjoint(set(EVAL_FAMILIES))
assert set(P3B_FAMILIES).isdisjoint(set(B3_DEV3_FAMILIES))
assert set(P3B_FAMILIES).isdisjoint(set(B4_DEV4_FAMILIES))
assert set(P3B_FAMILIES).isdisjoint(set(P3_FAMILIES))
assert all(not f.startswith("envlab_") for f in P3B_FAMILIES)


@dataclass(frozen=True)
class Phase3bSynthTask:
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


def build_p3b_synth_case(family: str, variant: int, *, tier: int = 1) -> tuple[str, int, str, SsaBugCase]:
    """Build a Tier-1 (foundation, 3-5 ops) or Tier-2 (compositional, 6-10 ops) synthesis case."""
    if family not in P3B_FAMILIES:
        raise ValueError(f"Unknown Phase-3b family: {family!r}")
    if tier not in (1, 2):
        raise ValueError(f"Invalid tier {tier!r}; expected 1 or 2")

    # Strictly non-repeating split-disjoint constants derived from `variant` so ZERO
    # two tasks across all 240 DEV_RSI_G1 / DEV_RSI_G2 / DEV_GUARD / EVAL_CONFIRM items
    # ever share the same (family, tier, spec_text) or alpha-normalized SSA!
    k0 = 3 + variant * 2
    k1 = 11 + variant * 3
    k2 = 5 + variant * 2
    sh0 = 1 + (variant % 13)
    sh1 = 2 + ((variant * 5) % 11)
    rsh0 = 64 - sh0
    lo_bound = -17 - variant * 3
    hi_bound = 29 + variant * 5
    mask0 = 0x1F + ((variant * 13) % 0x7E0)
    mask1 = 0x17 + ((variant * 11) % 0x3E0)
    fn_name = f"{family}_t{tier}_v{variant:03d}"
    scope = f"phase3b/{family}/{fn_name}.nssa"

    if family == "p3b_clamp_affine":
        num_params = 2
        sig = f"fn {fn_name}(%a: i64, %b: i64) -> i64"
        if tier == 1:
            # clamp(%a * k0 + %b, lo_bound) lower-clamped: max(%a * k0 + %b, lo_bound)
            spec = (
                f"Compute t = (%a * {k0}) + %b (wrapping i64), then return signed max(t, {lo_bound}) "
                "using i64.lt and i64.select."
            )
            ref = (
                f"{sig} {{\n"
                f"  %v0 = i64.mul %a, {k0}\n"
                f"  %v1 = i64.add %v0, %b\n"
                f"  %c0 = i64.lt %v1, {lo_bound}\n"
                f"  %out = i64.select %c0, {lo_bound}, %v1\n"
                f"  ret %out\n"
                f"}}"
            )
            def oracle(a: int, b: int, _k0: int = k0, _lo: int = lo_bound) -> int:
                t = bv64_add(bv64_mul(a, _k0), b)
                return bv64_select(bv64_lt(t, _lo), _lo, t)
        else:
            # Compositional: clamp((%a * k0) - (%b * k2), [lo_bound, hi_bound]) + (%a & mask1)
            spec = (
                f"Compute t = (%a * {k0}) - (%b * {k2}) (wrapping i64), clamp t into signed range "
                f"[{lo_bound}, {hi_bound}], then add (%a & {mask1}) to the clamped value."
            )
            ref = (
                f"{sig} {{\n"
                f"  %p0 = i64.mul %a, {k0}\n"
                f"  %p1 = i64.mul %b, {k2}\n"
                f"  %t = i64.sub %p0, %p1\n"
                f"  %is_lo = i64.lt %t, {lo_bound}\n"
                f"  %c_lo = i64.select %is_lo, {lo_bound}, %t\n"
                f"  %is_hi = i64.gt %c_lo, {hi_bound}\n"
                f"  %clamped = i64.select %is_hi, {hi_bound}, %c_lo\n"
                f"  %m = i64.and %a, {mask1}\n"
                f"  %out = i64.add %clamped, %m\n"
                f"  ret %out\n"
                f"}}"
            )
            def oracle(
                a: int, b: int,
                _k0: int = k0, _k2: int = k2, _lo: int = lo_bound, _hi: int = hi_bound, _m1: int = mask1,
            ) -> int:
                t = bv64_sub(bv64_mul(a, _k0), bv64_mul(b, _k2))
                c_lo = bv64_select(bv64_lt(t, _lo), _lo, t)
                clamped = bv64_select(bv64_gt(c_lo, _hi), _hi, c_lo)
                return bv64_add(clamped, bv64_and(a, _m1))

    elif family == "p3b_rot_mask_mix":
        num_params = 2
        sig = f"fn {fn_name}(%a: i64, %b: i64) -> i64"
        if tier == 1:
            # rotl64(%a, sh0) ^ (%b & mask0)
            spec = (
                f"Rotate %a left by {sh0} bits in 64-bit unsigned space "
                f"((%a << {sh0}) | lshr(%a, {rsh0})), then XOR with (%b & {mask0})."
            )
            ref = (
                f"{sig} {{\n"
                f"  %lo = i64.shl %a, {sh0}\n"
                f"  %hi = i64.lshr %a, {rsh0}\n"
                f"  %rot = i64.or %lo, %hi\n"
                f"  %bm = i64.and %b, {mask0}\n"
                f"  %out = i64.xor %rot, %bm\n"
                f"  ret %out\n"
                f"}}"
            )
            def oracle(a: int, b: int, _sh: int = sh0, _rsh: int = rsh0, _m: int = mask0) -> int:
                rot = bv64_or(bv64_shl(a, _sh), bv64_lshr(a, _rsh))
                return bv64_xor(rot, bv64_and(b, _m))
        else:
            # Compositional: r = rotl64(%a ^ %b, sh0); if (r & 1) == 0 -> (r + k1) & mask0 else (r ^ (~%b))
            spec = (
                f"Compute x = %a ^ %b, rotate x left by {sh0} bits using i64.shl and i64.lshr({rsh0}) "
                f"to get r. Let bit0 = r & 1. If bit0 == 0 return ((r + {k1}) & {mask0}), "
                "otherwise return (r ^ (~%b))."
            )
            ref = (
                f"{sig} {{\n"
                f"  %x = i64.xor %a, %b\n"
                f"  %lo = i64.shl %x, {sh0}\n"
                f"  %hi = i64.lshr %x, {rsh0}\n"
                f"  %r = i64.or %lo, %hi\n"
                f"  %bit0 = i64.and %r, 1\n"
                f"  %is_even = i64.eq %bit0, 0\n"
                f"  %rp = i64.add %r, {k1}\n"
                f"  %even_v = i64.and %rp, {mask0}\n"
                f"  %nb = i64.not %b\n"
                f"  %odd_v = i64.xor %r, %nb\n"
                f"  %out = i64.select %is_even, %even_v, %odd_v\n"
                f"  ret %out\n"
                f"}}"
            )
            def oracle(a: int, b: int, _sh: int = sh0, _rsh: int = rsh0, _k1: int = k1, _m: int = mask0) -> int:
                x = bv64_xor(a, b)
                r = bv64_or(bv64_shl(x, _sh), bv64_lshr(x, _rsh))
                is_even = bv64_eq(bv64_and(r, 1), 0)
                even_v = bv64_and(bv64_add(r, _k1), _m)
                odd_v = bv64_xor(r, bv64_not(b))
                return bv64_select(is_even, even_v, odd_v)

    elif family == "p3b_branchless_abs_diff":
        num_params = 2
        sig = f"fn {fn_name}(%a: i64, %b: i64) -> i64"
        if tier == 1:
            # abs(%a - %b) + k1 (wrapping i64, using signed lt 0 + neg + select)
            spec = (
                f"Compute d = %a - %b (wrapping i64). If signed d < 0 let ad = -d else ad = d. "
                f"Return ad + {k1}."
            )
            ref = (
                f"{sig} {{\n"
                f"  %d = i64.sub %a, %b\n"
                f"  %is_neg = i64.lt %d, 0\n"
                f"  %nd = i64.neg %d\n"
                f"  %ad = i64.select %is_neg, %nd, %d\n"
                f"  %out = i64.add %ad, {k1}\n"
                f"  ret %out\n"
                f"}}"
            )
            def oracle(a: int, b: int, _k1: int = k1) -> int:
                d = bv64_sub(a, b)
                ad = bv64_select(bv64_lt(d, 0), bv64_neg(d), d)
                return bv64_add(ad, _k1)
        else:
            # Compositional: ad = abs(%a - %b); sum_abs = abs(%a) + abs(%b); return min(ad, sum_abs) ^ k0
            spec = (
                "Compute ad = signed_abs(%a - %b), aa = signed_abs(%a), ab = signed_abs(%b) "
                "(each using i64.lt x, 0, i64.neg, i64.select). Let s = aa + ab. "
                f"Return signed_min(ad, s) ^ {k0}."
            )
            ref = (
                f"{sig} {{\n"
                f"  %d = i64.sub %a, %b\n"
                f"  %dn = i64.lt %d, 0\n"
                f"  %dneg = i64.neg %d\n"
                f"  %ad = i64.select %dn, %dneg, %d\n"
                f"  %an = i64.lt %a, 0\n"
                f"  %aneg = i64.neg %a\n"
                f"  %aa = i64.select %an, %aneg, %a\n"
                f"  %bn = i64.lt %b, 0\n"
                f"  %bneg = i64.neg %b\n"
                f"  %ab = i64.select %bn, %bneg, %b\n"
                f"  %s = i64.add %aa, %ab\n"
                f"  %c = i64.lt %ad, %s\n"
                f"  %mn = i64.select %c, %ad, %s\n"
                f"  %out = i64.xor %mn, {k0}\n"
                f"  ret %out\n"
                f"}}"
            )
            def oracle(a: int, b: int, _k0: int = k0) -> int:
                d = bv64_sub(a, b)
                ad = bv64_select(bv64_lt(d, 0), bv64_neg(d), d)
                aa = bv64_select(bv64_lt(a, 0), bv64_neg(a), a)
                ab = bv64_select(bv64_lt(b, 0), bv64_neg(b), b)
                s = bv64_add(aa, ab)
                mn = bv64_select(bv64_lt(ad, s), ad, s)
                return bv64_xor(mn, _k0)

    elif family == "p3b_unsigned_mux_chain":
        num_params = 3
        sig = f"fn {fn_name}(%a: i64, %b: i64, %c: i64) -> i64"
        if tier == 1:
            # unsigned_min(%a, %b) + (%c & mask0)
            spec = (
                f"Compute m = unsigned minimum of %a and %b using i64.ult and i64.select, "
                f"then return m + (%c & {mask0})."
            )
            ref = (
                f"{sig} {{\n"
                f"  %u = i64.ult %a, %b\n"
                f"  %m = i64.select %u, %a, %b\n"
                f"  %cm = i64.and %c, {mask0}\n"
                f"  %out = i64.add %m, %cm\n"
                f"  ret %out\n"
                f"}}"
            )
            def oracle(a: int, b: int, c: int, _m: int = mask0) -> int:
                m = bv64_select(bv64_ult(a, b), a, b)
                return bv64_add(m, bv64_and(c, _m))
        else:
            # Compositional: umin3(%a, %b, %c) vs umax2(%a, %b) selected by (%c & 1) == 0, then * k2 + k1
            spec = (
                "Compute umin_ab = unsigned_min(%a, %b), umax_ab = unsigned_max(%a, %b), "
                "and umin3 = unsigned_min(umin_ab, %c) using i64.ult and i64.select. "
                f"If (%c & 1) == 0 let v = umin3 else let v = umax_ab. Return (v * {k2}) + {k1}."
            )
            ref = (
                f"{sig} {{\n"
                f"  %ab = i64.ult %a, %b\n"
                f"  %umin_ab = i64.select %ab, %a, %b\n"
                f"  %umax_ab = i64.select %ab, %b, %a\n"
                f"  %c_lt = i64.ult %c, %umin_ab\n"
                f"  %umin3 = i64.select %c_lt, %c, %umin_ab\n"
                f"  %bit = i64.and %c, 1\n"
                f"  %even = i64.eq %bit, 0\n"
                f"  %v = i64.select %even, %umin3, %umax_ab\n"
                f"  %p = i64.mul %v, {k2}\n"
                f"  %out = i64.add %p, {k1}\n"
                f"  ret %out\n"
                f"}}"
            )
            def oracle(a: int, b: int, c: int, _k2: int = k2, _k1: int = k1) -> int:
                ab = bv64_ult(a, b)
                umin_ab = bv64_select(ab, a, b)
                umax_ab = bv64_select(ab, b, a)
                umin3 = bv64_select(bv64_ult(c, umin_ab), c, umin_ab)
                v = bv64_select(bv64_eq(bv64_and(c, 1), 0), umin3, umax_ab)
                return bv64_add(bv64_mul(v, _k2), _k1)

    elif family == "p3b_sign_bit_fold":
        num_params = 2
        sig = f"fn {fn_name}(%a: i64, %b: i64) -> i64"
        if tier == 1:
            # arithmetic sign mask: s = ashr(%a, 63); return ((s & %b) ^ lshr(%a, sh0)) + k1
            spec = (
                f"Compute sign mask s = i64.ashr(%a, 63), then return ((s & %b) ^ i64.lshr(%a, {sh0})) + {k1}."
            )
            ref = (
                f"{sig} {{\n"
                f"  %s = i64.ashr %a, 63\n"
                f"  %sb = i64.and %s, %b\n"
                f"  %la = i64.lshr %a, {sh0}\n"
                f"  %x = i64.xor %sb, %la\n"
                f"  %out = i64.add %x, {k1}\n"
                f"  ret %out\n"
                f"}}"
            )
            def oracle(a: int, b: int, _sh: int = sh0, _k1: int = k1) -> int:
                s = bv64_ashr(a, 63)
                return bv64_add(bv64_xor(bv64_and(s, b), bv64_lshr(a, _sh)), _k1)
        else:
            # Compositional: sa = ashr(%a, 63); sb = ashr(%b, 63); same_sign = (sa == sb);
            # branch_same = (ashr(%a, sh0) + lshr(%b, sh1)); branch_diff = (%a ^ %b) - k0
            spec = (
                "Compute sign masks sa = i64.ashr(%a, 63) and sb = i64.ashr(%b, 63), and same = (sa == sb). "
                f"If same != 0 return i64.ashr(%a, {sh0}) + i64.lshr(%b, {sh1}), "
                f"otherwise return (%a ^ %b) - {k0}."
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
                f"  %v_diff = i64.sub %x, {k0}\n"
                f"  %out = i64.select %same, %v_same, %v_diff\n"
                f"  ret %out\n"
                f"}}"
            )
            def oracle(a: int, b: int, _sh0: int = sh0, _sh1: int = sh1, _k0: int = k0) -> int:
                same = bv64_eq(bv64_ashr(a, 63), bv64_ashr(b, 63))
                v_same = bv64_add(bv64_ashr(a, _sh0), bv64_lshr(b, _sh1))
                v_diff = bv64_sub(bv64_xor(a, b), _k0)
                return bv64_select(same, v_same, v_diff)

    elif family == "p3b_median_select":
        num_params = 3
        sig = f"fn {fn_name}(%a: i64, %b: i64, %c: i64) -> i64"
        if tier == 1:
            # (signed max(%a, %b) - signed min(%b, %c)) + k0
            spec = (
                f"Return (signed_max(%a, %b) - signed_min(%b, %c)) + {k0} using i64.gt, i64.lt, and i64.select."
            )
            ref = (
                f"{sig} {{\n"
                f"  %c0 = i64.gt %a, %b\n"
                f"  %mx = i64.select %c0, %a, %b\n"
                f"  %c1 = i64.lt %b, %c\n"
                f"  %mn = i64.select %c1, %b, %c\n"
                f"  %d = i64.sub %mx, %mn\n"
                f"  %out = i64.add %d, {k0}\n"
                f"  ret %out\n"
                f"}}"
            )
            def oracle(a: int, b: int, c: int, _k0: int = k0) -> int:
                mx = bv64_select(bv64_gt(a, b), a, b)
                mn = bv64_select(bv64_lt(b, c), b, c)
                return bv64_add(bv64_sub(mx, mn), _k0)
        else:
            # Compositional: exact signed median of (%a, %b, %c), then + k1
            # median(a, b, c) = max(min(a, b), min(max(a, b), c))
            spec = (
                "Compute the exact signed 64-bit median of (%a, %b, %c) using "
                "lo = signed_min(%a, %b), hi = signed_max(%a, %b), hi_c = signed_min(hi, %c), "
                f"med = signed_max(lo, hi_c). Return med + {k1}."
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
                f"  %out = i64.add %med, {k1}\n"
                f"  ret %out\n"
                f"}}"
            )
            def oracle(a: int, b: int, c: int, _k1: int = k1) -> int:
                ab = bv64_lt(a, b)
                lo = bv64_select(ab, a, b)
                hi = bv64_select(ab, b, a)
                hi_c = bv64_select(bv64_lt(hi, c), hi, c)
                med = bv64_select(bv64_gt(lo, hi_c), lo, hi_c)
                return bv64_add(med, _k1)

    elif family == "p3b_shift_parity_xor":
        num_params = 2
        sig = f"fn {fn_name}(%a: i64, %b: i64) -> i64"
        if tier == 1:
            # ((%a << sh0) ^ (%b >> sh1 logical)) | mask1
            spec = (
                f"Compute ((%a << {sh0}) ^ i64.lshr(%b, {sh1})) | {mask1}."
            )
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
        else:
            # Compositional: x = (%a << sh0) ^ lshr(%b, sh1); p = (x ^ lshr(x, 1)) & 1;
            # if p == 1 return (x | mask1) + k0 else return (x & (~mask1)) - k2
            spec = (
                f"Compute x = (%a << {sh0}) ^ i64.lshr(%b, {sh1}), and two-bit parity p = (x ^ i64.lshr(x, 1)) & 1. "
                f"If p == 1 return (x | {mask1}) + {k0}, else return (x & ~({mask1})) - {k2}."
            )
            not_mask1 = (~mask1) & ((1 << 64) - 1)
            not_mask1_signed = not_mask1 - (1 << 64) if not_mask1 >= (1 << 63) else not_mask1
            ref = (
                f"{sig} {{\n"
                f"  %t0 = i64.shl %a, {sh0}\n"
                f"  %t1 = i64.lshr %b, {sh1}\n"
                f"  %x = i64.xor %t0, %t1\n"
                f"  %xr = i64.lshr %x, 1\n"
                f"  %xx = i64.xor %x, %xr\n"
                f"  %p = i64.and %xx, 1\n"
                f"  %v1a = i64.or %x, {mask1}\n"
                f"  %v1 = i64.add %v1a, {k0}\n"
                f"  %v0a = i64.and %x, {not_mask1_signed}\n"
                f"  %v0 = i64.sub %v0a, {k2}\n"
                f"  %out = i64.select %p, %v1, %v0\n"
                f"  ret %out\n"
                f"}}"
            )
            def oracle(
                a: int, b: int,
                _sh0: int = sh0, _sh1: int = sh1, _m1: int = mask1, _nm1: int = not_mask1_signed,
                _k0: int = k0, _k2: int = k2,
            ) -> int:
                x = bv64_xor(bv64_shl(a, _sh0), bv64_lshr(b, _sh1))
                p = bv64_and(bv64_xor(x, bv64_lshr(x, 1)), 1)
                v1 = bv64_add(bv64_or(x, _m1), _k0)
                v0 = bv64_sub(bv64_and(x, _nm1), _k2)
                return bv64_select(p, v1, v0)

    else:  # p3b_range_piecewise
        num_params = 3
        sig = f"fn {fn_name}(%a: i64, %b: i64, %c: i64) -> i64"
        if tier == 1:
            # if signed %a == %b -> %c * k0 else %c + %a
            spec = (
                f"If %a == %b return %c * {k0}, otherwise return %c + %a (wrapping i64)."
            )
            ref = (
                f"{sig} {{\n"
                f"  %eq = i64.eq %a, %b\n"
                f"  %v1 = i64.mul %c, {k0}\n"
                f"  %v0 = i64.add %c, %a\n"
                f"  %out = i64.select %eq, %v1, %v0\n"
                f"  ret %out\n"
                f"}}"
            )
            def oracle(a: int, b: int, c: int, _k0: int = k0) -> int:
                return bv64_select(bv64_eq(a, b), bv64_mul(c, _k0), bv64_add(c, a))
        else:
            # Compositional 3-way piecewise:
            # if signed %a < lo_bound -> (%b * k0) - %c
            # elif signed %a > hi_bound -> (%c * k2) + %b
            # else -> (%a + %b) ^ %c
            spec = (
                f"Compute a 3-way signed piecewise function of %a: "
                f"if signed %a < {lo_bound} return (%b * {k0}) - %c; "
                f"else if signed %a > {hi_bound} return (%c * {k2}) + %b; "
                "else return (%a + %b) ^ %c."
            )
            ref = (
                f"{sig} {{\n"
                f"  %is_lo = i64.lt %a, {lo_bound}\n"
                f"  %is_hi = i64.gt %a, {hi_bound}\n"
                f"  %bm = i64.mul %b, {k0}\n"
                f"  %v_lo = i64.sub %bm, %c\n"
                f"  %cm = i64.mul %c, {k2}\n"
                f"  %v_hi = i64.add %cm, %b\n"
                f"  %ab = i64.add %a, %b\n"
                f"  %v_mid = i64.xor %ab, %c\n"
                f"  %hi_or_mid = i64.select %is_hi, %v_hi, %v_mid\n"
                f"  %out = i64.select %is_lo, %v_lo, %hi_or_mid\n"
                f"  ret %out\n"
                f"}}"
            )
            def oracle(
                a: int, b: int, c: int,
                _lo: int = lo_bound, _hi: int = hi_bound, _k0: int = k0, _k2: int = k2,
            ) -> int:
                v_lo = bv64_sub(bv64_mul(b, _k0), c)
                v_hi = bv64_add(bv64_mul(c, _k2), b)
                v_mid = bv64_xor(bv64_add(a, b), c)
                hi_or_mid = bv64_select(bv64_gt(a, _hi), v_hi, v_mid)
                return bv64_select(bv64_lt(a, _lo), v_lo, hi_or_mid)

    buggy_stub = _stub_ssa(fn_name, num_params)
    case = SsaBugCase(
        family=family,
        fn_name=fn_name,
        scope=scope,
        spec_desc=spec,
        num_params=num_params,
        buggy_ssa=buggy_stub,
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
) -> list[Phase3bSynthTask]:
    tasks: list[Phase3bSynthTask] = []
    for i in range(n_tasks):
        fam = P3B_FAMILIES[i % len(P3B_FAMILIES)]
        # Cycle tiers across full 8-family blocks so EVERY family gets equal Tier-1 and Tier-2 tasks!
        tier = int(tiers[(i // len(P3B_FAMILIES)) % len(tiers)])
        variant = variant_offset + i
        fn_name, num_params, sig, case = build_p3b_synth_case(fam, variant, tier=tier)
        pub_vecs, hid_vecs = generate_bv64_vectors(
            num_params, seed=seed_salt + i * 31337, n_public=4, n_hidden=124
        )
        fp = hashlib.sha256(
            f"{split_id}|{fam}|t{tier}|v{variant}|{sig}|{case.spec_desc}".encode("utf-8")
        ).hexdigest()
        tasks.append(
            Phase3bSynthTask(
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


def build_p3b_dev_rsi_g1(n_tasks: int = 64) -> list[Phase3bSynthTask]:
    """Tier-1 foundation from-scratch synthesis split mined by G0*."""
    return _build_split("P3B_DEV_RSI_G1", "p3b-g1", n_tasks, variant_offset=10, tiers=(1,), seed_salt=410001)


def build_p3b_dev_rsi_g2(n_tasks: int = 64) -> list[Phase3bSynthTask]:
    """Tier-2 compositional from-scratch synthesis split mined by G1 (and G0* for frozen_G0_fork)."""
    return _build_split("P3B_DEV_RSI_G2", "p3b-g2", n_tasks, variant_offset=200, tiers=(2,), seed_salt=420001)


def build_p3b_dev_guard(n_tasks: int = 48) -> list[Phase3bSynthTask]:
    """Balanced Tier-1 + Tier-2 guard split (24 Tier-1 + 24 Tier-2)."""
    return _build_split("P3B_DEV_GUARD", "p3b-grd", n_tasks, variant_offset=400, tiers=(1, 2), seed_salt=430001)


def build_p3b_eval_confirm(n_tasks: int = 64) -> list[Phase3bSynthTask]:
    """Balanced Tier-1 + Tier-2 unseen confirmation split (32 Tier-1 + 32 Tier-2)."""
    return _build_split("P3B_EVAL_CONFIRM", "p3b-evc", n_tasks, variant_offset=600, tiers=(1, 2), seed_salt=440001)


def run_rule_kill_control(tasks: Sequence[Phase3bSynthTask]) -> dict[str, Any]:
    """Deterministic template/rule kill-control (`AGENTS.md §7.3`: must solve <= 25%).

    Tries simple heuristic one-liner SSA guesses (ret %a, add %a %b, sub %a %b, xor %a %b)
    without any spec parser or LLM.
    """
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
        ok = False
        for src in candidates:
            v = verify_noble_ssa(
                src,
                t.case.spec_fn,
                expected_params=t.num_params,
                public_vectors=t.pub_vecs,
                hidden_vectors=t.hid_vecs,
            )
            if v.ok:
                ok = True
                break
        if ok:
            passed += 1
    total = len(tasks)
    rate = passed / total if total else 0.0
    return {
        "passed": passed,
        "n_tasks": total,
        "pass_rate": round(rate, 6),
        "rule_kill_ok": rate <= 0.25,
    }
