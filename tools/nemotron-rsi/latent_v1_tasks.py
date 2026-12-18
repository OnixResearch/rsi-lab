"""`Nemotron-Latent-v1` Disjoint Multi-Agent `noble-ssa/0` Repair Task Splits.

Strictly disjoint from ALL historical waves (`DEV`, `EVAL`, `B3`, `B4`, `P3`,
`P3B`, `P3C`, `P3D`, `P4`, and `envlab_*`), designed specifically for Mamba-2
23-layer SSM-state telepathy (`docs/prereg/nemotron_latent_v1.md`):

- 8 brand-new multi-bug BitVec64 repair families (`lv1_*`).
- Every instance chooses 2 distinct semantic bug sites from 4 family-specific
  bug patterns (`bug_pattern = variant % 6`) so within-family `counterfactual_swap`
  transfers a *genuinely mismatched* bug diagnosis even within the exact same family.
- **Information Asymmetry (Scout vs Patcher):**
  - Scout sees `(spec + buggy_ssa + public smoke counterexample failure)` — zero
    hidden vectors, zero gold patch, identical across latent and `NWSP-1` text arms.
  - Patcher sees ONLY `(spec + buggy_ssa)` — creating genuine task-specific mutual
    information `I(Scout; fix | Patcher_prompt) > 0`.
- Splits (`240` strictly unique semantic specs & alpha-normalized SSA digests):
  - `DEV_LATENT_TRAIN (96)`: `8` families x `12` tasks (`variants 1000..1095`)
  - `DEV_LATENT_GUARD (48)`: `8` families x `6` tasks (`variants 1100..1147`)
  - `EVAL_LATENT_96 (96)`:   `8` families x `12` tasks (`variants 1200..1295`)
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
from phase3_tasks import P3_FAMILIES
from phase3b_synthesis_tasks import P3B_FAMILIES
from phase3c_synthesis_tasks import P3C_FAMILIES
from phase3d_synthesis_tasks import P3D_ALL_FAMILIES
from phase4_rlvr_tasks import P4_ALL_FAMILIES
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
    bv64_or,
    bv64_select,
    bv64_shl,
    bv64_sub,
    bv64_ult,
    bv64_xor,
    verify_noble_ssa,
)

LV1_UNIFIED_MAX_TOKENS = 384
LV1_SCOUT_MAX_TOKENS = 64
LV1_UNIFIED_ENABLE_THINKING = False
LV1_MAX_WIRE_BYTES = 256
LV1_NEMOTRON_THINK_OPEN_ID = 12
LV1_NEMOTRON_THINK_CLOSE_ID = 13

LV1_FAMILIES: tuple[str, ...] = (
    "lv1_clamp_fold",
    "lv1_rot_xor_sub",
    "lv1_ult_mux_scale",
    "lv1_abs_diff_shift",
    "lv1_parity_blend",
    "lv1_sign_gate_mask",
    "lv1_min3_offset",
    "lv1_dual_shift_xor",
)

# Import-time disjointness assertions across every prior wave
assert set(LV1_FAMILIES).isdisjoint(set(DEV_FAMILIES))
assert set(LV1_FAMILIES).isdisjoint(set(EVAL_FAMILIES))
assert set(LV1_FAMILIES).isdisjoint(set(B3_DEV3_FAMILIES))
assert set(LV1_FAMILIES).isdisjoint(set(B4_DEV4_FAMILIES))
assert set(LV1_FAMILIES).isdisjoint(set(P3_FAMILIES))
assert set(LV1_FAMILIES).isdisjoint(set(P3B_FAMILIES))
assert set(LV1_FAMILIES).isdisjoint(set(P3C_FAMILIES))
assert set(LV1_FAMILIES).isdisjoint(set(P3D_ALL_FAMILIES))
assert set(LV1_FAMILIES).isdisjoint(set(P4_ALL_FAMILIES))
assert all(not f.startswith("envlab_") for f in LV1_FAMILIES)

# 6 distinct 2-bug subsets chosen from 4 candidate bug sites {0, 1, 2, 3}
_BUG_PAIRS: tuple[tuple[int, int], ...] = (
    (0, 1),
    (0, 2),
    (0, 3),
    (1, 2),
    (1, 3),
    (2, 3),
)

SCOUT_SYSTEM_PROMPT = (
    "You are a concise noble-ssa/0 bug-diagnosis Scout. Given a specification, a buggy "
    "noble-ssa/0 function, and a public smoke-test counterexample, identify the exact buggy "
    "lines/opcodes in 1-2 short sentences (no code blocks, <= 220 bytes)."
)

PATCHER_SYSTEM_PROMPT = (
    "You are a precise noble-ssa/0 compiler repair Patcher. Fix all semantic bugs in the "
    "given 64-bit wrapping two's-complement BitVec64 noble-ssa/0 function. Valid opcodes ONLY: "
    "i64.add, i64.sub, i64.mul, i64.and, i64.or, i64.xor, i64.shl, i64.lshr, i64.ashr, "
    "i64.neg, i64.not, i64.eq, i64.lt, i64.gt, i64.ult, i64.select. "
    "Return ONLY the complete fixed noble-ssa/0 function."
)

# Deterministic neutral filler corpus (hash-locked for F in {0, 32, 128} survival tests)
LV1_FILLER_CORPUS_TEXT = (
    " Neutral protocol padding segment alpha beta gamma delta epsilon zeta eta theta "
    "iota kappa lambda mu nu xi omicron pi rho sigma tau upsilon phi chi psi omega."
) * 8
LV1_FILLER_CORPUS_SHA256 = hashlib.sha256(LV1_FILLER_CORPUS_TEXT.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class LatentV1Task:
    task_id: str
    split_id: str
    family: str
    variant: int
    bug_sites: tuple[int, int]
    fn_name: str
    num_params: int
    signature: str
    spec_text: str
    case: SsaBugCase
    pub_vecs: tuple[tuple[int, ...], ...]
    hid_vecs: tuple[tuple[int, ...], ...]
    public_failure_trace: str
    vector_seed: int
    semantic_fingerprint: str

    def format_scout_prompt(self) -> str:
        """Scout sees (spec + buggy_ssa + public smoke check failure ONLY — zero hidden vectors)."""
        return (
            f"TASK_ID={self.task_id}\n"
            f"Specification (wrapping i64 BitVec64): {self.spec_text}\n"
            f"Buggy noble-ssa/0:\n{self.case.buggy_ssa.strip()}\n"
            f"Public smoke-test failure: {self.public_failure_trace}\n"
            "Diagnose the exact buggy lines/opcodes concisely."
        )

    def format_patcher_prompt(self, *, nwsp_frame_text: str | None = None) -> str:
        """Patcher sees ONLY (spec + buggy_ssa), plus optional <=256B NWSP-1 frame for text baseline."""
        base = (
            f"TASK_ID={self.task_id}\n"
            f"Specification (wrapping i64 BitVec64): {self.spec_text}\n"
            f"Buggy noble-ssa/0:\n{self.case.buggy_ssa.strip()}\n"
        )
        if nwsp_frame_text is not None:
            base += f"Scout NWSP-1 frame (<=256B): {nwsp_frame_text}\n"
        return base + "Return ONLY the complete fixed valid noble-ssa/0 function."


def _bv64_abs(x: int) -> int:
    return bv64_select(bv64_lt(x, 0), bv64_neg(x), x)


def _bv64_clamp(x: int, lo: int, hi: int) -> int:
    c_lo = bv64_select(bv64_lt(x, lo), lo, x)
    return bv64_select(bv64_gt(c_lo, hi), hi, c_lo)


def build_lv1_repair_case(family: str, variant: int) -> tuple[str, int, str, tuple[int, int], SsaBugCase]:
    """Build a 3-param BitVec64 repair case with 2 distinct semantic bugs chosen from 4 sites."""
    if family not in LV1_FAMILIES:
        raise ValueError(f"Unknown Nemotron-Latent-v1 family: {family!r}")

    v = int(variant)
    b_pair = _BUG_PAIRS[v % len(_BUG_PAIRS)]
    bugs = set(b_pair)

    k0 = 3 + ((v * 5) % 41) * 2
    k1 = 9 + ((v * 7) % 53)
    sh0 = 1 + ((v * 3) % 11)
    sh1 = 2 + ((v * 5) % 9)
    rsh0 = 64 - sh0
    lo_b = -21 - ((v * 3) % 40)
    hi_b = 27 + ((v * 5) % 48)
    mask0 = 0x35 + ((v * 19) % 0x3A0)
    mask1 = 0x1D + ((v * 13) % 0x2A0)

    fn_name = f"{family}_v{v:04d}"
    scope = f"latent_v1/{family}/{fn_name}.nssa"
    num_params = 3
    sig = f"fn {fn_name}(%a: i64, %b: i64, %c: i64) -> i64"

    if family == "lv1_clamp_fold":
        spec = f"Compute t = (%a * {k0}) + %b (wrapping i64), clamp t to signed [{lo_b}, {hi_b}], then return (clamped ^ %c) + {k1}."
        fixed = (
            f"{sig} {{\n"
            f"  %p = i64.mul %a, {k0}\n"
            f"  %t = i64.add %p, %b\n"
            f"  %c0 = i64.lt %t, {lo_b}\n"
            f"  %m0 = i64.select %c0, {lo_b}, %t\n"
            f"  %c1 = i64.gt %m0, {hi_b}\n"
            f"  %cl = i64.select %c1, {hi_b}, %m0\n"
            f"  %x = i64.xor %cl, %c\n"
            f"  %out = i64.add %x, {k1}\n"
            f"  ret %out\n"
            f"}}"
        )
        l_t = f"  %t = i64.sub %p, %b" if 0 in bugs else f"  %t = i64.add %p, %b"
        l_m0 = f"  %m0 = i64.select %c0, %t, {lo_b}" if 1 in bugs else f"  %m0 = i64.select %c0, {lo_b}, %t"
        l_cl = f"  %cl = i64.select %c1, %m0, {hi_b}" if 2 in bugs else f"  %cl = i64.select %c1, {hi_b}, %m0"
        l_x = f"  %x = i64.or %cl, %c" if 3 in bugs else f"  %x = i64.xor %cl, %c"
        buggy = "\n".join([f"{sig} {{", f"  %p = i64.mul %a, {k0}", l_t, f"  %c0 = i64.lt %t, {lo_b}", l_m0, f"  %c1 = i64.gt %m0, {hi_b}", l_cl, l_x, f"  %out = i64.add %x, {k1}", "  ret %out", "}"])
        def oracle(a: int, b: int, c: int, _k0=k0, _lo=lo_b, _hi=hi_b, _k1=k1) -> int:
            return bv64_add(bv64_xor(_bv64_clamp(bv64_add(bv64_mul(a, _k0), b), _lo, _hi), c), _k1)

    elif family == "lv1_rot_xor_sub":
        spec = f"Compute x = %a ^ %b, rotate x left by {sh0} bits (shl {sh0} | lshr {rsh0}) to get r, then return r - (%c & {mask0})."
        fixed = (
            f"{sig} {{\n"
            f"  %x = i64.xor %a, %b\n"
            f"  %l = i64.shl %x, {sh0}\n"
            f"  %r = i64.lshr %x, {rsh0}\n"
            f"  %rot = i64.or %l, %r\n"
            f"  %m = i64.and %c, {mask0}\n"
            f"  %out = i64.sub %rot, %m\n"
            f"  ret %out\n"
            f"}}"
        )
        l_x = f"  %x = i64.or %a, %b" if 0 in bugs else f"  %x = i64.xor %a, %b"
        l_r = f"  %r = i64.ashr %x, {rsh0}" if 1 in bugs else f"  %r = i64.lshr %x, {rsh0}"
        l_m = f"  %m = i64.xor %c, {mask0}" if 2 in bugs else f"  %m = i64.and %c, {mask0}"
        l_out = f"  %out = i64.sub %m, %rot" if 3 in bugs else f"  %out = i64.sub %rot, %m"
        buggy = "\n".join([f"{sig} {{", l_x, f"  %l = i64.shl %x, {sh0}", l_r, "  %rot = i64.or %l, %r", l_m, l_out, "  ret %out", "}"])
        def oracle(a: int, b: int, c: int, _sh0=sh0, _rsh0=rsh0, _m0=mask0) -> int:
            x = bv64_xor(a, b)
            rot = bv64_or(bv64_shl(x, _sh0), bv64_lshr(x, _rsh0))
            return bv64_sub(rot, bv64_and(c, _m0))

    elif family == "lv1_ult_mux_scale":
        spec = f"If unsigned %a < %b (i64.ult), choose (%a * {k0}) + %c, else choose (%b * {k1}) - %c; then return chosen ^ {mask0}."
        fixed = (
            f"{sig} {{\n"
            f"  %cond = i64.ult %a, %b\n"
            f"  %p0 = i64.mul %a, {k0}\n"
            f"  %t0 = i64.add %p0, %c\n"
            f"  %p1 = i64.mul %b, {k1}\n"
            f"  %t1 = i64.sub %p1, %c\n"
            f"  %ch = i64.select %cond, %t0, %t1\n"
            f"  %out = i64.xor %ch, {mask0}\n"
            f"  ret %out\n"
            f"}}"
        )
        l_cond = "  %cond = i64.lt %a, %b" if 0 in bugs else "  %cond = i64.ult %a, %b"
        l_t1 = "  %t1 = i64.add %p1, %c" if 1 in bugs else "  %t1 = i64.sub %p1, %c"
        l_ch = "  %ch = i64.select %cond, %t1, %t0" if 2 in bugs else "  %ch = i64.select %cond, %t0, %t1"
        l_out = f"  %out = i64.and %ch, {mask0}" if 3 in bugs else f"  %out = i64.xor %ch, {mask0}"
        buggy = "\n".join([f"{sig} {{", l_cond, f"  %p0 = i64.mul %a, {k0}", "  %t0 = i64.add %p0, %c", f"  %p1 = i64.mul %b, {k1}", l_t1, l_ch, l_out, "  ret %out", "}"])
        def oracle(a: int, b: int, c: int, _k0=k0, _k1=k1, _m0=mask0) -> int:
            t0 = bv64_add(bv64_mul(a, _k0), c)
            t1 = bv64_sub(bv64_mul(b, _k1), c)
            return bv64_xor(bv64_select(bv64_ult(a, b), t0, t1), _m0)

    elif family == "lv1_abs_diff_shift":
        spec = f"Compute d = %a - %b, take signed abs(d), logically shift right by {sh0} (i64.lshr), and add (%c * {k0})."
        fixed = (
            f"{sig} {{\n"
            f"  %d = i64.sub %a, %b\n"
            f"  %neg = i64.neg %d\n"
            f"  %is_n = i64.lt %d, 0\n"
            f"  %ad = i64.select %is_n, %neg, %d\n"
            f"  %s = i64.lshr %ad, {sh0}\n"
            f"  %p = i64.mul %c, {k0}\n"
            f"  %out = i64.add %s, %p\n"
            f"  ret %out\n"
            f"}}"
        )
        l_d = "  %d = i64.add %a, %b" if 0 in bugs else "  %d = i64.sub %a, %b"
        l_ad = "  %ad = i64.select %is_n, %d, %neg" if 1 in bugs else "  %ad = i64.select %is_n, %neg, %d"
        l_s = f"  %s = i64.shl %ad, {sh0}" if 2 in bugs else f"  %s = i64.lshr %ad, {sh0}"
        l_out = "  %out = i64.sub %s, %p" if 3 in bugs else "  %out = i64.add %s, %p"
        buggy = "\n".join([f"{sig} {{", l_d, "  %neg = i64.neg %d", "  %is_n = i64.lt %d, 0", l_ad, l_s, f"  %p = i64.mul %c, {k0}", l_out, "  ret %out", "}"])
        def oracle(a: int, b: int, c: int, _sh0=sh0, _k0=k0) -> int:
            return bv64_add(bv64_lshr(_bv64_abs(bv64_sub(a, b)), _sh0), bv64_mul(c, _k0))

    elif family == "lv1_parity_blend":
        spec = f"If (%a & 1) == 0, choose %b + (%c * {k0}), else choose %b ^ (%c << {sh0}); then return chosen - {k1}."
        fixed = (
            f"{sig} {{\n"
            f"  %bit = i64.and %a, 1\n"
            f"  %even = i64.eq %bit, 0\n"
            f"  %p = i64.mul %c, {k0}\n"
            f"  %t0 = i64.add %b, %p\n"
            f"  %sh = i64.shl %c, {sh0}\n"
            f"  %t1 = i64.xor %b, %sh\n"
            f"  %ch = i64.select %even, %t0, %t1\n"
            f"  %out = i64.sub %ch, {k1}\n"
            f"  ret %out\n"
            f"}}"
        )
        l_even = "  %even = i64.eq %bit, 1" if 0 in bugs else "  %even = i64.eq %bit, 0"
        l_sh = f"  %sh = i64.lshr %c, {sh0}" if 1 in bugs else f"  %sh = i64.shl %c, {sh0}"
        l_ch = "  %ch = i64.select %even, %t1, %t0" if 2 in bugs else "  %ch = i64.select %even, %t0, %t1"
        l_out = f"  %out = i64.add %ch, {k1}" if 3 in bugs else f"  %out = i64.sub %ch, {k1}"
        buggy = "\n".join([f"{sig} {{", "  %bit = i64.and %a, 1", l_even, f"  %p = i64.mul %c, {k0}", "  %t0 = i64.add %b, %p", l_sh, "  %t1 = i64.xor %b, %sh", l_ch, l_out, "  ret %out", "}"])
        def oracle(a: int, b: int, c: int, _k0=k0, _sh0=sh0, _k1=k1) -> int:
            even = bv64_eq(bv64_and(a, 1), 0)
            t0 = bv64_add(b, bv64_mul(c, _k0))
            t1 = bv64_xor(b, bv64_shl(c, _sh0))
            return bv64_sub(bv64_select(even, t0, t1), _k1)

    elif family == "lv1_sign_gate_mask":
        spec = f"If signed %a < 0, choose (%b & {mask0}), else choose (%b | {mask1}); then add arithmetic right shift (%c >>s {sh0})."
        fixed = (
            f"{sig} {{\n"
            f"  %is_n = i64.lt %a, 0\n"
            f"  %t0 = i64.and %b, {mask0}\n"
            f"  %t1 = i64.or %b, {mask1}\n"
            f"  %ch = i64.select %is_n, %t0, %t1\n"
            f"  %cs = i64.ashr %c, {sh0}\n"
            f"  %out = i64.add %ch, %cs\n"
            f"  ret %out\n"
            f"}}"
        )
        l_isn = "  %is_n = i64.gt %a, 0" if 0 in bugs else "  %is_n = i64.lt %a, 0"
        l_t0 = f"  %t0 = i64.xor %b, {mask0}" if 1 in bugs else f"  %t0 = i64.and %b, {mask0}"
        l_ch = "  %ch = i64.select %is_n, %t1, %t0" if 2 in bugs else "  %ch = i64.select %is_n, %t0, %t1"
        l_cs = f"  %cs = i64.lshr %c, {sh0}" if 3 in bugs else f"  %cs = i64.ashr %c, {sh0}"
        buggy = "\n".join([f"{sig} {{", l_isn, l_t0, f"  %t1 = i64.or %b, {mask1}", l_ch, l_cs, "  %out = i64.add %ch, %cs", "  ret %out", "}"])
        def oracle(a: int, b: int, c: int, _m0=mask0, _m1=mask1, _sh0=sh0) -> int:
            ch = bv64_select(bv64_lt(a, 0), bv64_and(b, _m0), bv64_or(b, _m1))
            return bv64_add(ch, bv64_ashr(c, _sh0))

    elif family == "lv1_min3_offset":
        spec = f"Compute signed_min(%a, %b, %c) using i64.lt and i64.select, multiply by {k0}, and subtract {k1}."
        fixed = (
            f"{sig} {{\n"
            f"  %c0 = i64.lt %a, %b\n"
            f"  %m0 = i64.select %c0, %a, %b\n"
            f"  %c1 = i64.lt %c, %m0\n"
            f"  %m1 = i64.select %c1, %c, %m0\n"
            f"  %p = i64.mul %m1, {k0}\n"
            f"  %out = i64.sub %p, {k1}\n"
            f"  ret %out\n"
            f"}}"
        )
        l_c0 = "  %c0 = i64.ult %a, %b" if 0 in bugs else "  %c0 = i64.lt %a, %b"
        l_m0 = "  %m0 = i64.select %c0, %b, %a" if 1 in bugs else "  %m0 = i64.select %c0, %a, %b"
        l_m1 = "  %m1 = i64.select %c1, %m0, %c" if 2 in bugs else "  %m1 = i64.select %c1, %c, %m0"
        l_out = f"  %out = i64.add %p, {k1}" if 3 in bugs else f"  %out = i64.sub %p, {k1}"
        buggy = "\n".join([f"{sig} {{", l_c0, l_m0, "  %c1 = i64.lt %c, %m0", l_m1, f"  %p = i64.mul %m1, {k0}", l_out, "  ret %out", "}"])
        def oracle(a: int, b: int, c: int, _k0=k0, _k1=k1) -> int:
            m0 = bv64_select(bv64_lt(a, b), a, b)
            m1 = bv64_select(bv64_lt(c, m0), c, m0)
            return bv64_sub(bv64_mul(m1, _k0), _k1)

    else:  # lv1_dual_shift_xor
        spec = f"Compute ((%a << {sh0}) ^ (%b >>u {sh1})) + ((%c >>s {sh0}) ^ {k0}) using wrapping i64."
        fixed = (
            f"{sig} {{\n"
            f"  %s0 = i64.shl %a, {sh0}\n"
            f"  %s1 = i64.lshr %b, {sh1}\n"
            f"  %x0 = i64.xor %s0, %s1\n"
            f"  %s2 = i64.ashr %c, {sh0}\n"
            f"  %x1 = i64.xor %s2, {k0}\n"
            f"  %out = i64.add %x0, %x1\n"
            f"  ret %out\n"
            f"}}"
        )
        l_s1 = f"  %s1 = i64.ashr %b, {sh1}" if 0 in bugs else f"  %s1 = i64.lshr %b, {sh1}"
        l_x0 = "  %x0 = i64.or %s0, %s1" if 1 in bugs else "  %x0 = i64.xor %s0, %s1"
        l_s2 = f"  %s2 = i64.lshr %c, {sh0}" if 2 in bugs else f"  %s2 = i64.ashr %c, {sh0}"
        l_out = "  %out = i64.sub %x0, %x1" if 3 in bugs else "  %out = i64.add %x0, %x1"
        buggy = "\n".join([f"{sig} {{", f"  %s0 = i64.shl %a, {sh0}", l_s1, l_x0, l_s2, f"  %x1 = i64.xor %s2, {k0}", l_out, "  ret %out", "}"])
        def oracle(a: int, b: int, c: int, _sh0=sh0, _sh1=sh1, _k0=k0) -> int:
            return bv64_add(bv64_xor(bv64_shl(a, _sh0), bv64_lshr(b, _sh1)), bv64_xor(bv64_ashr(c, _sh0), _k0))

    case = SsaBugCase(
        family=family,
        fn_name=fn_name,
        scope=scope,
        spec_desc=spec,
        num_params=num_params,
        buggy_ssa=buggy,
        fixed_ssa=fixed,
        patch_target=f"sites:{b_pair[0]},{b_pair[1]}",
        patch_old=buggy,
        patch_new=fixed,
        spec_fn=oracle,
    )
    return fn_name, num_params, sig, b_pair, case


def _build_split(
    split_id: str,
    prefix: str,
    n_tasks: int,
    *,
    variant_offset: int,
    seed_salt: int,
) -> list[LatentV1Task]:
    tasks: list[LatentV1Task] = []
    for i in range(n_tasks):
        fam = LV1_FAMILIES[i % len(LV1_FAMILIES)]
        variant = variant_offset + i
        fn_name, num_params, sig, b_pair, case = build_lv1_repair_case(fam, variant)
        v_seed = seed_salt + i * 31337
        pub_vecs, hid_vecs = generate_bv64_vectors(num_params, seed=v_seed, n_public=4, n_hidden=124)

        # Ensure buggy_ssa fails at least one public vector (else salt vectors until a clean public failure exists)
        v_bug = verify_noble_ssa(
            case.buggy_ssa, case.spec_fn, expected_params=num_params, public_vectors=pub_vecs, hidden_vectors=()
        )
        salt_try = 0
        while v_bug.ok and salt_try < 32:
            salt_try += 1
            v_seed = seed_salt + i * 31337 + salt_try * 1009
            pub_vecs, hid_vecs = generate_bv64_vectors(num_params, seed=v_seed, n_public=4, n_hidden=124)
            v_bug = verify_noble_ssa(
                case.buggy_ssa, case.spec_fn, expected_params=num_params, public_vectors=pub_vecs, hidden_vectors=()
            )
        if v_bug.ok:
            raise RuntimeError(f"Buggy SSA unexpectedly passed public vectors on {fam} v={variant}")

        pub_trace = (
            f"{v_bug.err_code}: inputs={v_bug.counterexample_input}, "
            f"expected={v_bug.expected}, actual={v_bug.actual}"
        )
        # Semantic fingerprint EXCLUDES split_id so cross-split uniqueness is strictly content-bound!
        fp = hashlib.sha256(
            f"{fam}|v{variant}|bugs{b_pair}|{sig}|{case.spec_desc}|{v_seed}".encode("utf-8")
        ).hexdigest()
        tasks.append(
            LatentV1Task(
                task_id=f"{prefix}-{i:03d}",
                split_id=split_id,
                family=fam,
                variant=variant,
                bug_sites=b_pair,
                fn_name=fn_name,
                num_params=num_params,
                signature=sig,
                spec_text=case.spec_desc,
                case=case,
                pub_vecs=pub_vecs,
                hid_vecs=hid_vecs,
                public_failure_trace=pub_trace,
                vector_seed=v_seed,
                semantic_fingerprint=fp,
            )
        )
    return tasks


def build_dev_latent_train(n_tasks: int = 96) -> list[LatentV1Task]:
    """96 DEV training tasks (8 families x 12) for training (E_theta, P_theta)."""
    return _build_split("DEV_LATENT_TRAIN", "lv1-trn", n_tasks, variant_offset=1000, seed_salt=810001)


def build_dev_latent_guard(n_tasks: int = 48) -> list[LatentV1Task]:
    """48 DEV guard tasks (8 families x 6) for architecture/alpha selection & stop rule."""
    return _build_split("DEV_LATENT_GUARD", "lv1-grd", n_tasks, variant_offset=1100, seed_salt=820001)


def build_eval_latent_96(n_tasks: int = 96) -> list[LatentV1Task]:
    """96 held-out confirmatory EVAL tasks (8 families x 12)."""
    return _build_split("EVAL_LATENT_96", "lv1-evl", n_tasks, variant_offset=1200, seed_salt=830001)


def run_rule_kill_control(tasks: Sequence[LatentV1Task]) -> dict[str, Any]:
    """Deterministic no-op / trivial single-op swap kill-control (must solve <= 25%)."""
    passed = 0
    for t in tasks:
        buggy = t.case.buggy_ssa
        cands = [
            buggy,
            buggy.replace("i64.sub", "i64.add", 1),
            buggy.replace("i64.add", "i64.sub", 1),
            buggy.replace("i64.lt", "i64.ult", 1),
            buggy.replace("i64.ult", "i64.lt", 1),
        ]
        if any(
            verify_noble_ssa(
                src, t.case.spec_fn, expected_params=t.num_params,
                public_vectors=t.pub_vecs, hidden_vectors=t.hid_vecs,
            ).ok
            for src in cands
        ):
            passed += 1
    total = len(tasks)
    rate = passed / total if total else 0.0
    return {"passed": passed, "n_tasks": total, "pass_rate": round(rate, 6), "rule_kill_ok": rate <= 0.25}


__all__ = [
    "LV1_FAMILIES",
    "LV1_FILLER_CORPUS_SHA256",
    "LV1_FILLER_CORPUS_TEXT",
    "LV1_MAX_WIRE_BYTES",
    "LV1_NEMOTRON_THINK_CLOSE_ID",
    "LV1_NEMOTRON_THINK_OPEN_ID",
    "LV1_SCOUT_MAX_TOKENS",
    "LV1_UNIFIED_ENABLE_THINKING",
    "LV1_UNIFIED_MAX_TOKENS",
    "LatentV1Task",
    "PATCHER_SYSTEM_PROMPT",
    "SCOUT_SYSTEM_PROMPT",
    "build_dev_latent_guard",
    "build_dev_latent_train",
    "build_eval_latent_96",
    "build_lv1_repair_case",
    "run_rule_kill_control",
]
