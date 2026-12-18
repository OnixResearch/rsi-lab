"""Phase-5 (`Nemotron-Think-RLVR-v1`) disjoint structured `// PLAN` CoT synthesis tasks.

Strictly disjoint from ALL historical splits (`DEV`, `EVAL`, `B3`, `B4`, `P3B`, `P3C`,
`P3D`, `P4`, `LV1`, and `envlab_*`), including 2 brand-new strictly unseen out-of-family
transfer families (`p5_oof_median_xor`, `p5_oof_carry_mux`) never seen in any DEV split
or any prior wave.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import re
from typing import Any, Sequence

from edit_curriculum import (
    B3_DEV3_FAMILIES,
    B4_DEV4_FAMILIES,
    DEV_FAMILIES,
    EVAL_FAMILIES,
    SsaBugCase,
    generate_bv64_vectors,
)
from latent_v1_tasks import LV1_FAMILIES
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
    bv64_not,
    bv64_or,
    bv64_select,
    bv64_shl,
    bv64_sub,
    bv64_ult,
    bv64_xor,
    verify_noble_ssa,
)

# Unified single-cap decode contract across ALL Phase-5 stages (`<= 5%` truncation invariant).
P5_UNIFIED_MAX_TOKENS = 1024
P5_UNIFIED_ENABLE_THINKING = False
P5_NEMOTRON_THINK_OPEN_ID = 12
P5_NEMOTRON_THINK_CLOSE_ID = 13

PLAN_COT_SYSTEM_PROMPT = (
    "You are a `noble-ssa/0` BitVec-64 compiler engineer.\n"
    "Valid opcodes (17 ONLY): i64.add, i64.sub, i64.mul, i64.and, i64.or, i64.xor, "
    "i64.shl, i64.shr, i64.lshr, i64.ashr, i64.eq, i64.lt, i64.gt, i64.ult, i64.neg, i64.not, i64.select.\n"
    "Rules:\n"
    "- There is NO `i64.const` opcode — pass integer literals directly (e.g. `%t0 = i64.add %a, 1`).\n"
    "- Strict single-assignment SSA: define every `%reg` exactly once before use.\n"
    "- `i64.select %cond, %then, %else` selects `%then` when `%cond != 0`, else `%else`.\n"
    "- Use `i64.lt`/`i64.gt`/`i64.ashr` for signed ops and `i64.ult`/`i64.lshr` for unsigned ops.\n"
    "- All arithmetic wraps modulo 2^64; shift counts mask with `& 63`.\n"
    "Response format:\n"
    "1. First write a concise 3-5 line `//` reasoning plan decomposing the formula into exact `noble-ssa/0` ops and checking signed/unsigned ops and literals.\n"
    "2. Immediately emit the complete valid `fn <name>(...) -> i64 { ... ret %out }` function (with NO comments inside the function body)."
)

P5_FAMILIES: tuple[str, ...] = (
    "p5_affine_sat",
    "p5_bit_window",
    "p5_sign_fold",
    "p5_rot_mask_add",
    "p5_dual_clamp",
    "p5_unsigned_mux",
    "p5_parity_shift",
    "p5_tri_blend",
)

# Brand-new strictly unseen out-of-family transfer families (NEVER in any DEV split!).
P5_OOF_FAMILIES: tuple[str, ...] = (
    "p5_oof_median_xor",
    "p5_oof_carry_mux",
)

P5_ALL_FAMILIES: tuple[str, ...] = P5_FAMILIES + P5_OOF_FAMILIES

for _prior in (
    DEV_FAMILIES,
    EVAL_FAMILIES,
    B3_DEV3_FAMILIES,
    B4_DEV4_FAMILIES,
    P3B_FAMILIES,
    P3C_FAMILIES,
    P3D_ALL_FAMILIES,
    P4_ALL_FAMILIES,
    LV1_FAMILIES,
):
    assert set(P5_ALL_FAMILIES).isdisjoint(set(_prior))
assert set(P5_FAMILIES).isdisjoint(set(P5_OOF_FAMILIES))
assert all(not f.startswith("envlab_") for f in P5_ALL_FAMILIES)

_RE_CODE_FENCE = re.compile(r"```[A-Za-z0-9_+-]*\n(.*?)```", flags=re.DOTALL)
_RE_FN_BLOCK = re.compile(r"(fn\s+[A-Za-z_][A-Za-z0-9_]*\s*\([^)]*\)\s*->\s*i64\s*\{[^{}]*\})", flags=re.DOTALL)


def extract_plan_cot_ssa(raw: str) -> str:
    """Extract the final non-comment `fn <name>(...) -> i64 { ... }` block after `//` plan lines.

    Ignores any `//` comment-only lines (so signatures mentioned inside the `// PLAN` scratchpad
    can never shadow the actual emitted function) and selects the LAST complete function block.
    """
    text = raw
    fences = _RE_CODE_FENCE.findall(raw)
    if fences:
        # Prefer the last fenced block containing `fn `, else search full text
        fn_fences = [b for b in fences if "fn " in b]
        if fn_fences:
            text = fn_fences[-1]
    non_comment_lines = [ln for ln in text.splitlines() if not ln.lstrip().startswith("//")]
    cleaned = "\n".join(non_comment_lines)
    matches = _RE_FN_BLOCK.findall(cleaned)
    if matches:
        return matches[-1].strip() + "\n"
    return cleaned.strip() + ("\n" if cleaned.strip() else "")


@dataclass(frozen=True)
class Phase5ThinkTask:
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
            "Write your concise `//` reasoning plan (3-5 lines), then the complete valid `noble-ssa/0` function."
        )


def _stub_ssa(fn_name: str, num_params: int) -> str:
    params = ["%a: i64", "%b: i64", "%c: i64"][:num_params]
    return f"fn {fn_name}({', '.join(params)}) -> i64 {{\n  ret %a\n}}"


def _bv64_clamp(x: int, lo: int, hi: int) -> int:
    c_lo = bv64_select(bv64_lt(x, lo), lo, x)
    return bv64_select(bv64_gt(c_lo, hi), hi, c_lo)


def _bv64_abs(x: int) -> int:
    return bv64_select(bv64_lt(x, 0), bv64_neg(x), x)


def build_p5_synth_case(family: str, variant: int, *, tier: int) -> tuple[str, int, str, SsaBugCase]:
    """Build a Tier-2 (6-8 ops) or Tier-3 (9-12 ops) BitVec64 synthesis case."""
    if family not in P5_ALL_FAMILIES:
        raise ValueError(f"Unknown Phase-5 family: {family!r}")
    if tier not in (2, 3):
        raise ValueError(f"Invalid Phase-5 tier {tier!r}; expected 2 or 3")

    v = int(variant)
    k0 = 3 + ((v * 5) % 89) * 2
    k1 = 7 + ((v * 7) % 101) * 2
    k2 = 13 + v * 3
    sh0 = 1 + ((v * 5) % 15)
    sh1 = 2 + ((v * 7) % 13)
    rsh0 = 64 - sh0
    lo_b = -40 - v * 2
    hi_b = 45 + v * 3
    mask0 = 0x35 + ((v * 29) % 0x790)
    mask1 = 0x1D + ((v * 19) % 0x390)
    thr_u = 17 + v * 11
    fn_name = f"{family}_t{tier}_v{v:04d}"
    scope = f"phase5/{family}/{fn_name}.nssa"

    if family == "p5_affine_sat":
        if tier == 2:
            num_params = 2
            sig = f"fn {fn_name}(%a: i64, %b: i64) -> i64"
            spec = f"Compute d = (%a * {k0}) - (%b * {k1}) (wrapping i64), clamp d into signed [{lo_b}, {hi_b}], then add {k2}."
            ref = (
                f"{sig} {{\n"
                f"  %p0 = i64.mul %a, {k0}\n"
                f"  %p1 = i64.mul %b, {k1}\n"
                f"  %d = i64.sub %p0, %p1\n"
                f"  %c0 = i64.lt %d, {lo_b}\n"
                f"  %m0 = i64.select %c0, {lo_b}, %d\n"
                f"  %c1 = i64.gt %m0, {hi_b}\n"
                f"  %cl = i64.select %c1, {hi_b}, %m0\n"
                f"  %out = i64.add %cl, {k2}\n"
                f"  ret %out\n"
                f"}}"
            )
            def oracle(a: int, b: int, _k0: int = k0, _k1: int = k1, _lo: int = lo_b, _hi: int = hi_b, _k2: int = k2) -> int:
                return bv64_add(_bv64_clamp(bv64_sub(bv64_mul(a, _k0), bv64_mul(b, _k1)), _lo, _hi), _k2)
        else:
            num_params = 3
            sig = f"fn {fn_name}(%a: i64, %b: i64, %c: i64) -> i64"
            spec = (
                f"Compute d = (%a * {k0}) - (%b * {k1}) (wrapping i64), clamp d into signed [{lo_b}, {hi_b}] to get cl, "
                f"then return (cl ^ (%c & {mask0})) + {k2}."
            )
            ref = (
                f"{sig} {{\n"
                f"  %p0 = i64.mul %a, {k0}\n"
                f"  %p1 = i64.mul %b, {k1}\n"
                f"  %d = i64.sub %p0, %p1\n"
                f"  %c0 = i64.lt %d, {lo_b}\n"
                f"  %m0 = i64.select %c0, {lo_b}, %d\n"
                f"  %c1 = i64.gt %m0, {hi_b}\n"
                f"  %cl = i64.select %c1, {hi_b}, %m0\n"
                f"  %cm = i64.and %c, {mask0}\n"
                f"  %x = i64.xor %cl, %cm\n"
                f"  %out = i64.add %x, {k2}\n"
                f"  ret %out\n"
                f"}}"
            )
            def oracle(a: int, b: int, c: int, _k0: int = k0, _k1: int = k1, _lo: int = lo_b, _hi: int = hi_b, _m0: int = mask0, _k2: int = k2) -> int:
                cl = _bv64_clamp(bv64_sub(bv64_mul(a, _k0), bv64_mul(b, _k1)), _lo, _hi)
                return bv64_add(bv64_xor(cl, bv64_and(c, _m0)), _k2)

    elif family == "p5_bit_window":
        if tier == 2:
            num_params = 2
            sig = f"fn {fn_name}(%a: i64, %b: i64) -> i64"
            spec = (
                f"Extract w = (logical right shift %a by {sh0}) & {mask0}. "
                f"If signed %b < w, return w + {k2}; otherwise return (w ^ %b) - {k0}."
            )
            ref = (
                f"{sig} {{\n"
                f"  %s = i64.lshr %a, {sh0}\n"
                f"  %w = i64.and %s, {mask0}\n"
                f"  %cond = i64.lt %b, %w\n"
                f"  %t1 = i64.add %w, {k2}\n"
                f"  %x = i64.xor %w, %b\n"
                f"  %t2 = i64.sub %x, {k0}\n"
                f"  %out = i64.select %cond, %t1, %t2\n"
                f"  ret %out\n"
                f"}}"
            )
            def oracle(a: int, b: int, _sh0: int = sh0, _m0: int = mask0, _k2: int = k2, _k0: int = k0) -> int:
                w = bv64_and(bv64_lshr(a, _sh0), _m0)
                return bv64_select(bv64_lt(b, w), bv64_add(w, _k2), bv64_sub(bv64_xor(w, b), _k0))
        else:
            num_params = 3
            sig = f"fn {fn_name}(%a: i64, %b: i64, %c: i64) -> i64"
            spec = (
                f"Extract w0 = (lshr %a, {sh0}) & {mask0} and w1 = (lshr %b, {sh1}) & {mask1}. "
                f"If signed w0 > w1, return (w0 + %c) ^ {k2}; otherwise return (w1 - %c) | {k0}."
            )
            ref = (
                f"{sig} {{\n"
                f"  %s0 = i64.lshr %a, {sh0}\n"
                f"  %w0 = i64.and %s0, {mask0}\n"
                f"  %s1 = i64.lshr %b, {sh1}\n"
                f"  %w1 = i64.and %s1, {mask1}\n"
                f"  %cond = i64.gt %w0, %w1\n"
                f"  %a0 = i64.add %w0, %c\n"
                f"  %b0 = i64.xor %a0, {k2}\n"
                f"  %a1 = i64.sub %w1, %c\n"
                f"  %b1 = i64.or %a1, {k0}\n"
                f"  %out = i64.select %cond, %b0, %b1\n"
                f"  ret %out\n"
                f"}}"
            )
            def oracle(a: int, b: int, c: int, _sh0: int = sh0, _m0: int = mask0, _sh1: int = sh1, _m1: int = mask1, _k2: int = k2, _k0: int = k0) -> int:
                w0 = bv64_and(bv64_lshr(a, _sh0), _m0)
                w1 = bv64_and(bv64_lshr(b, _sh1), _m1)
                return bv64_select(bv64_gt(w0, w1), bv64_xor(bv64_add(w0, c), _k2), bv64_or(bv64_sub(w1, c), _k0))

    elif family == "p5_sign_fold":
        if tier == 2:
            num_params = 2
            sig = f"fn {fn_name}(%a: i64, %b: i64) -> i64"
            spec = (
                f"Let m = arithmetic right shift %a by 63 (all 1s if %a < 0 else 0). "
                f"Compute f = (%a ^ m) - m (wrapping abs) and return (f + (%b & {mask0})) ^ {k2}."
            )
            ref = (
                f"{sig} {{\n"
                f"  %m = i64.ashr %a, 63\n"
                f"  %x = i64.xor %a, %m\n"
                f"  %f = i64.sub %x, %m\n"
                f"  %bm = i64.and %b, {mask0}\n"
                f"  %s = i64.add %f, %bm\n"
                f"  %out = i64.xor %s, {k2}\n"
                f"  ret %out\n"
                f"}}"
            )
            def oracle(a: int, b: int, _m0: int = mask0, _k2: int = k2) -> int:
                m = bv64_ashr(a, 63)
                f = bv64_sub(bv64_xor(a, m), m)
                return bv64_xor(bv64_add(f, bv64_and(b, _m0)), _k2)
        else:
            num_params = 3
            sig = f"fn {fn_name}(%a: i64, %b: i64, %c: i64) -> i64"
            spec = (
                f"Let m = ashr(%a, 63), abs_a = (%a ^ m) - m. "
                f"If signed %b < 0, return (abs_a * {k0}) + (%c ^ {k2}); "
                f"otherwise return (abs_a - (%c & {mask0})) ^ {k1}."
            )
            ref = (
                f"{sig} {{\n"
                f"  %m = i64.ashr %a, 63\n"
                f"  %ax = i64.xor %a, %m\n"
                f"  %absa = i64.sub %ax, %m\n"
                f"  %negb = i64.lt %b, 0\n"
                f"  %p0 = i64.mul %absa, {k0}\n"
                f"  %cx = i64.xor %c, {k2}\n"
                f"  %br0 = i64.add %p0, %cx\n"
                f"  %cm = i64.and %c, {mask0}\n"
                f"  %d1 = i64.sub %absa, %cm\n"
                f"  %br1 = i64.xor %d1, {k1}\n"
                f"  %out = i64.select %negb, %br0, %br1\n"
                f"  ret %out\n"
                f"}}"
            )
            def oracle(a: int, b: int, c: int, _k0: int = k0, _k2: int = k2, _m0: int = mask0, _k1: int = k1) -> int:
                m = bv64_ashr(a, 63)
                absa = bv64_sub(bv64_xor(a, m), m)
                return bv64_select(
                    bv64_lt(b, 0),
                    bv64_add(bv64_mul(absa, _k0), bv64_xor(c, _k2)),
                    bv64_xor(bv64_sub(absa, bv64_and(c, _m0)), _k1),
                )

    elif family == "p5_rot_mask_add":
        if tier == 2:
            num_params = 2
            sig = f"fn {fn_name}(%a: i64, %b: i64) -> i64"
            spec = (
                f"Rotate %a left by {sh0} bits: rot = (%a << {sh0}) | lshr(%a, {rsh0}). "
                f"Return ((rot & {mask0}) * {k0}) + %b."
            )
            ref = (
                f"{sig} {{\n"
                f"  %l = i64.shl %a, {sh0}\n"
                f"  %r = i64.lshr %a, {rsh0}\n"
                f"  %rot = i64.or %l, %r\n"
                f"  %rm = i64.and %rot, {mask0}\n"
                f"  %p = i64.mul %rm, {k0}\n"
                f"  %out = i64.add %p, %b\n"
                f"  ret %out\n"
                f"}}"
            )
            def oracle(a: int, b: int, _sh0: int = sh0, _rsh0: int = rsh0, _m0: int = mask0, _k0: int = k0) -> int:
                rot = bv64_or(bv64_shl(a, _sh0), bv64_lshr(a, _rsh0))
                return bv64_add(bv64_mul(bv64_and(rot, _m0), _k0), b)
        else:
            num_params = 3
            sig = f"fn {fn_name}(%a: i64, %b: i64, %c: i64) -> i64"
            spec = (
                f"Rotate %a left by {sh0} bits: rot = (%a << {sh0}) | lshr(%a, {rsh0}). "
                f"Let m = (rot ^ %b) & {mask0}. If m == 0, return (~%c) + {k2}; else return (m * {k0}) - %c."
            )
            ref = (
                f"{sig} {{\n"
                f"  %l = i64.shl %a, {sh0}\n"
                f"  %r = i64.lshr %a, {rsh0}\n"
                f"  %rot = i64.or %l, %r\n"
                f"  %rx = i64.xor %rot, %b\n"
                f"  %m = i64.and %rx, {mask0}\n"
                f"  %z = i64.eq %m, 0\n"
                f"  %nc = i64.not %c\n"
                f"  %b0 = i64.add %nc, {k2}\n"
                f"  %p = i64.mul %m, {k0}\n"
                f"  %b1 = i64.sub %p, %c\n"
                f"  %out = i64.select %z, %b0, %b1\n"
                f"  ret %out\n"
                f"}}"
            )
            def oracle(a: int, b: int, c: int, _sh0: int = sh0, _rsh0: int = rsh0, _m0: int = mask0, _k2: int = k2, _k0: int = k0) -> int:
                rot = bv64_or(bv64_shl(a, _sh0), bv64_lshr(a, _rsh0))
                m = bv64_and(bv64_xor(rot, b), _m0)
                return bv64_select(bv64_eq(m, 0), bv64_add(bv64_not(c), _k2), bv64_sub(bv64_mul(m, _k0), c))

    elif family == "p5_dual_clamp":
        if tier == 2:
            num_params = 2
            sig = f"fn {fn_name}(%a: i64, %b: i64) -> i64"
            spec = (
                f"Clamp %a into signed [{lo_b}, {hi_b}] to get ca. "
                f"If signed ca > %b, return ca - %b; else return (%b - ca) ^ {k2}."
            )
            ref = (
                f"{sig} {{\n"
                f"  %c0 = i64.lt %a, {lo_b}\n"
                f"  %m0 = i64.select %c0, {lo_b}, %a\n"
                f"  %c1 = i64.gt %m0, {hi_b}\n"
                f"  %ca = i64.select %c1, {hi_b}, %m0\n"
                f"  %gt = i64.gt %ca, %b\n"
                f"  %d0 = i64.sub %ca, %b\n"
                f"  %d1 = i64.sub %b, %ca\n"
                f"  %x1 = i64.xor %d1, {k2}\n"
                f"  %out = i64.select %gt, %d0, %x1\n"
                f"  ret %out\n"
                f"}}"
            )
            def oracle(a: int, b: int, _lo: int = lo_b, _hi: int = hi_b, _k2: int = k2) -> int:
                ca = _bv64_clamp(a, _lo, _hi)
                return bv64_select(bv64_gt(ca, b), bv64_sub(ca, b), bv64_xor(bv64_sub(b, ca), _k2))
        else:
            num_params = 3
            sig = f"fn {fn_name}(%a: i64, %b: i64, %c: i64) -> i64"
            spec = (
                f"Clamp %a into signed [{lo_b}, {hi_b}] to get ca, and clamp %b into signed [{lo_b}, {hi_b}] to get cb. "
                f"Return (ca + cb) ^ (%c * {k0})."
            )
            ref = (
                f"{sig} {{\n"
                f"  %a0 = i64.lt %a, {lo_b}\n"
                f"  %am = i64.select %a0, {lo_b}, %a\n"
                f"  %a1 = i64.gt %am, {hi_b}\n"
                f"  %ca = i64.select %a1, {hi_b}, %am\n"
                f"  %b0 = i64.lt %b, {lo_b}\n"
                f"  %bm = i64.select %b0, {lo_b}, %b\n"
                f"  %b1 = i64.gt %bm, {hi_b}\n"
                f"  %cb = i64.select %b1, {hi_b}, %bm\n"
                f"  %s = i64.add %ca, %cb\n"
                f"  %pc = i64.mul %c, {k0}\n"
                f"  %out = i64.xor %s, %pc\n"
                f"  ret %out\n"
                f"}}"
            )
            def oracle(a: int, b: int, c: int, _lo: int = lo_b, _hi: int = hi_b, _k0: int = k0) -> int:
                return bv64_xor(bv64_add(_bv64_clamp(a, _lo, _hi), _bv64_clamp(b, _lo, _hi)), bv64_mul(c, _k0))

    elif family == "p5_unsigned_mux":
        if tier == 2:
            num_params = 2
            sig = f"fn {fn_name}(%a: i64, %b: i64) -> i64"
            spec = (
                f"If unsigned %a < unsigned {thr_u}, return (%a ^ %b) + {k2}; "
                f"otherwise return (lshr(%a, {sh0}) | (%b & {mask0})) - {k0}."
            )
            ref = (
                f"{sig} {{\n"
                f"  %u = i64.ult %a, {thr_u}\n"
                f"  %x = i64.xor %a, %b\n"
                f"  %b0 = i64.add %x, {k2}\n"
                f"  %sr = i64.lshr %a, {sh0}\n"
                f"  %bm = i64.and %b, {mask0}\n"
                f"  %bo = i64.or %sr, %bm\n"
                f"  %b1 = i64.sub %bo, {k0}\n"
                f"  %out = i64.select %u, %b0, %b1\n"
                f"  ret %out\n"
                f"}}"
            )
            def oracle(a: int, b: int, _thr: int = thr_u, _k2: int = k2, _sh0: int = sh0, _m0: int = mask0, _k0: int = k0) -> int:
                return bv64_select(
                    bv64_ult(a, _thr),
                    bv64_add(bv64_xor(a, b), _k2),
                    bv64_sub(bv64_or(bv64_lshr(a, _sh0), bv64_and(b, _m0)), _k0),
                )
        else:
            num_params = 3
            sig = f"fn {fn_name}(%a: i64, %b: i64, %c: i64) -> i64"
            spec = (
                f"Let u0 = ult(%a, %b) and u1 = ult(%b, %c) (both unsigned). "
                f"If (u0 ^ u1) != 0, return (%a + %c) * {k0}; otherwise return ((%a - %b) ^ %c) + {k2}."
            )
            ref = (
                f"{sig} {{\n"
                f"  %u0 = i64.ult %a, %b\n"
                f"  %u1 = i64.ult %b, %c\n"
                f"  %cond = i64.xor %u0, %u1\n"
                f"  %s0 = i64.add %a, %c\n"
                f"  %b0 = i64.mul %s0, {k0}\n"
                f"  %d1 = i64.sub %a, %b\n"
                f"  %x1 = i64.xor %d1, %c\n"
                f"  %b1 = i64.add %x1, {k2}\n"
                f"  %out = i64.select %cond, %b0, %b1\n"
                f"  ret %out\n"
                f"}}"
            )
            def oracle(a: int, b: int, c: int, _k0: int = k0, _k2: int = k2) -> int:
                cond = bv64_xor(bv64_ult(a, b), bv64_ult(b, c))
                return bv64_select(cond, bv64_mul(bv64_add(a, c), _k0), bv64_add(bv64_xor(bv64_sub(a, b), c), _k2))

    elif family == "p5_parity_shift":
        if tier == 2:
            num_params = 2
            sig = f"fn {fn_name}(%a: i64, %b: i64) -> i64"
            spec = (
                f"Let p = (%a ^ %b) & 1. If p != 0, return lshr(%a, {sh0}) + %b; "
                f"otherwise return ashr(%a, {sh1}) - %b."
            )
            ref = (
                f"{sig} {{\n"
                f"  %x = i64.xor %a, %b\n"
                f"  %p = i64.and %x, 1\n"
                f"  %s0 = i64.lshr %a, {sh0}\n"
                f"  %b0 = i64.add %s0, %b\n"
                f"  %s1 = i64.ashr %a, {sh1}\n"
                f"  %b1 = i64.sub %s1, %b\n"
                f"  %out = i64.select %p, %b0, %b1\n"
                f"  ret %out\n"
                f"}}"
            )
            def oracle(a: int, b: int, _sh0: int = sh0, _sh1: int = sh1) -> int:
                p = bv64_and(bv64_xor(a, b), 1)
                return bv64_select(p, bv64_add(bv64_lshr(a, _sh0), b), bv64_sub(bv64_ashr(a, _sh1), b))
        else:
            num_params = 3
            sig = f"fn {fn_name}(%a: i64, %b: i64, %c: i64) -> i64"
            spec = (
                f"Let p = ((%a + %b) ^ %c) & 1. "
                f"If p != 0, return (lshr(%a, {sh0}) ^ (%b & {mask0})) + %c; "
                f"otherwise return (ashr(%a, {sh1}) | (%c & {mask1})) - %b."
            )
            ref = (
                f"{sig} {{\n"
                f"  %ab = i64.add %a, %b\n"
                f"  %x = i64.xor %ab, %c\n"
                f"  %p = i64.and %x, 1\n"
                f"  %s0 = i64.lshr %a, {sh0}\n"
                f"  %bm = i64.and %b, {mask0}\n"
                f"  %x0 = i64.xor %s0, %bm\n"
                f"  %b0 = i64.add %x0, %c\n"
                f"  %s1 = i64.ashr %a, {sh1}\n"
                f"  %cm = i64.and %c, {mask1}\n"
                f"  %o1 = i64.or %s1, %cm\n"
                f"  %b1 = i64.sub %o1, %b\n"
                f"  %out = i64.select %p, %b0, %b1\n"
                f"  ret %out\n"
                f"}}"
            )
            def oracle(a: int, b: int, c: int, _sh0: int = sh0, _m0: int = mask0, _sh1: int = sh1, _m1: int = mask1) -> int:
                p = bv64_and(bv64_xor(bv64_add(a, b), c), 1)
                return bv64_select(
                    p,
                    bv64_add(bv64_xor(bv64_lshr(a, _sh0), bv64_and(b, _m0)), c),
                    bv64_sub(bv64_or(bv64_ashr(a, _sh1), bv64_and(c, _m1)), b),
                )

    elif family == "p5_tri_blend":
        if tier == 2:
            num_params = 3
            sig = f"fn {fn_name}(%a: i64, %b: i64, %c: i64) -> i64"
            spec = f"Return ((~%a) & %b) ^ ((-%c) * {k0}) + {k2} (with `^` applied before `+ {k2}`)."
            ref = (
                f"{sig} {{\n"
                f"  %na = i64.not %a\n"
                f"  %ab = i64.and %na, %b\n"
                f"  %nc = i64.neg %c\n"
                f"  %pc = i64.mul %nc, {k0}\n"
                f"  %x = i64.xor %ab, %pc\n"
                f"  %out = i64.add %x, {k2}\n"
                f"  ret %out\n"
                f"}}"
            )
            def oracle(a: int, b: int, c: int, _k0: int = k0, _k2: int = k2) -> int:
                return bv64_add(bv64_xor(bv64_and(bv64_not(a), b), bv64_mul(bv64_neg(c), _k0)), _k2)
        else:
            num_params = 3
            sig = f"fn {fn_name}(%a: i64, %b: i64, %c: i64) -> i64"
            spec = (
                f"Let t0 = (~%a) & %b and t1 = (-%c) * {k0}. "
                f"If signed t0 < t1, return (t1 - t0) ^ {k2}; otherwise return ((t0 | t1) << {sh0}) + {k1}."
            )
            ref = (
                f"{sig} {{\n"
                f"  %na = i64.not %a\n"
                f"  %t0 = i64.and %na, %b\n"
                f"  %nc = i64.neg %c\n"
                f"  %t1 = i64.mul %nc, {k0}\n"
                f"  %lt = i64.lt %t0, %t1\n"
                f"  %d0 = i64.sub %t1, %t0\n"
                f"  %b0 = i64.xor %d0, {k2}\n"
                f"  %o1 = i64.or %t0, %t1\n"
                f"  %s1 = i64.shl %o1, {sh0}\n"
                f"  %b1 = i64.add %s1, {k1}\n"
                f"  %out = i64.select %lt, %b0, %b1\n"
                f"  ret %out\n"
                f"}}"
            )
            def oracle(a: int, b: int, c: int, _k0: int = k0, _k2: int = k2, _sh0: int = sh0, _k1: int = k1) -> int:
                t0 = bv64_and(bv64_not(a), b)
                t1 = bv64_mul(bv64_neg(c), _k0)
                return bv64_select(
                    bv64_lt(t0, t1),
                    bv64_xor(bv64_sub(t1, t0), _k2),
                    bv64_add(bv64_shl(bv64_or(t0, t1), _sh0), _k1),
                )

    elif family == "p5_oof_median_xor":
        # Brand-new strictly unseen OOF family 1: signed median-of-3 + shift/xor
        if tier == 2:
            num_params = 3
            sig = f"fn {fn_name}(%a: i64, %b: i64, %c: i64) -> i64"
            spec = f"Compute the signed median med of (%a, %b, %c), then return (med ^ {k2}) + {k0}."
            ref = (
                f"{sig} {{\n"
                f"  %ab_lt = i64.lt %a, %b\n"
                f"  %lo_ab = i64.select %ab_lt, %a, %b\n"
                f"  %hi_ab = i64.select %ab_lt, %b, %a\n"
                f"  %c_lt_hi = i64.lt %c, %hi_ab\n"
                f"  %m1 = i64.select %c_lt_hi, %c, %hi_ab\n"
                f"  %lo_gt_m1 = i64.gt %lo_ab, %m1\n"
                f"  %med = i64.select %lo_gt_m1, %lo_ab, %m1\n"
                f"  %x = i64.xor %med, {k2}\n"
                f"  %out = i64.add %x, {k0}\n"
                f"  ret %out\n"
                f"}}"
            )
            def oracle(a: int, b: int, c: int, _k2: int = k2, _k0: int = k0) -> int:
                med = sorted((a, b, c))[1]
                return bv64_add(bv64_xor(med, _k2), _k0)
        else:
            num_params = 3
            sig = f"fn {fn_name}(%a: i64, %b: i64, %c: i64) -> i64"
            spec = (
                f"Compute the signed median med of (%a, %b, %c) and signed min mn of (%a, %b, %c). "
                f"Return ((med - mn) ^ {k2}) + lshr(med, {sh0})."
            )
            ref = (
                f"{sig} {{\n"
                f"  %ab_lt = i64.lt %a, %b\n"
                f"  %lo_ab = i64.select %ab_lt, %a, %b\n"
                f"  %hi_ab = i64.select %ab_lt, %b, %a\n"
                f"  %c_lt_hi = i64.lt %c, %hi_ab\n"
                f"  %m1 = i64.select %c_lt_hi, %c, %hi_ab\n"
                f"  %lo_gt_m1 = i64.gt %lo_ab, %m1\n"
                f"  %med = i64.select %lo_gt_m1, %lo_ab, %m1\n"
                f"  %c_lt_lo = i64.lt %c, %lo_ab\n"
                f"  %mn = i64.select %c_lt_lo, %c, %lo_ab\n"
                f"  %diff = i64.sub %med, %mn\n"
                f"  %x = i64.xor %diff, {k2}\n"
                f"  %sr = i64.lshr %med, {sh0}\n"
                f"  %out = i64.add %x, %sr\n"
                f"  ret %out\n"
                f"}}"
            )
            def oracle(a: int, b: int, c: int, _k2: int = k2, _sh0: int = sh0) -> int:
                s = sorted((a, b, c))
                med, mn = s[1], s[0]
                return bv64_add(bv64_xor(bv64_sub(med, mn), _k2), bv64_lshr(med, _sh0))

    elif family == "p5_oof_carry_mux":
        # Brand-new strictly unseen OOF family 2: unsigned wrapping carry predicate ult(a+b, a)
        if tier == 2:
            num_params = 2
            sig = f"fn {fn_name}(%a: i64, %b: i64) -> i64"
            spec = (
                f"Compute s = %a + %b (wrapping i64) and unsigned carry flag carry = ult(s, %a). "
                f"If carry != 0, return (s ^ {k2}) + {k0}; otherwise return (s & {mask0}) - {k1}."
            )
            ref = (
                f"{sig} {{\n"
                f"  %s = i64.add %a, %b\n"
                f"  %carry = i64.ult %s, %a\n"
                f"  %x0 = i64.xor %s, {k2}\n"
                f"  %b0 = i64.add %x0, {k0}\n"
                f"  %m1 = i64.and %s, {mask0}\n"
                f"  %b1 = i64.sub %m1, {k1}\n"
                f"  %out = i64.select %carry, %b0, %b1\n"
                f"  ret %out\n"
                f"}}"
            )
            def oracle(a: int, b: int, _k2: int = k2, _k0: int = k0, _m0: int = mask0, _k1: int = k1) -> int:
                s = bv64_add(a, b)
                carry = bv64_ult(s, a)
                return bv64_select(carry, bv64_add(bv64_xor(s, _k2), _k0), bv64_sub(bv64_and(s, _m0), _k1))
        else:
            num_params = 3
            sig = f"fn {fn_name}(%a: i64, %b: i64, %c: i64) -> i64"
            spec = (
                f"Compute s = %a + %b (wrapping i64), unsigned carry = ult(s, %a), and borrow = ult(%a, %b). "
                f"If (carry | borrow) != 0, return (s ^ %c) + {k2}; otherwise return ((s - %c) & {mask0}) * {k0}."
            )
            ref = (
                f"{sig} {{\n"
                f"  %s = i64.add %a, %b\n"
                f"  %carry = i64.ult %s, %a\n"
                f"  %borrow = i64.ult %a, %b\n"
                f"  %flag = i64.or %carry, %borrow\n"
                f"  %x0 = i64.xor %s, %c\n"
                f"  %b0 = i64.add %x0, {k2}\n"
                f"  %d1 = i64.sub %s, %c\n"
                f"  %m1 = i64.and %d1, {mask0}\n"
                f"  %b1 = i64.mul %m1, {k0}\n"
                f"  %out = i64.select %flag, %b0, %b1\n"
                f"  ret %out\n"
                f"}}"
            )
            def oracle(a: int, b: int, c: int, _k2: int = k2, _m0: int = mask0, _k0: int = k0) -> int:
                s = bv64_add(a, b)
                flag = bv64_or(bv64_ult(s, a), bv64_ult(a, b))
                return bv64_select(flag, bv64_add(bv64_xor(s, c), _k2), bv64_mul(bv64_and(bv64_sub(s, c), _m0), _k0))
    else:
        raise ValueError(f"Unhandled family: {family!r}")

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
    specs: Sequence[tuple[str, int, int]],
    *,
    seed_base: int,
) -> list[Phase5ThinkTask]:
    tasks: list[Phase5ThinkTask] = []
    for idx, (fam, tier, variant) in enumerate(specs):
        fn_name, num_params, sig, case = build_p5_synth_case(fam, variant, tier=tier)
        vseed = seed_base + idx * 1009 + variant * 31
        pub_vecs, hid_vecs = generate_bv64_vectors(num_params, seed=vseed, n_public=3, n_hidden=125)
        fp_raw = f"{fam}|t{tier}|v{variant}|{sig}|{case.spec_desc}"
        fp = hashlib.sha256(fp_raw.encode("utf-8")).hexdigest()
        tasks.append(
            Phase5ThinkTask(
                task_id=f"{prefix}-{idx:03d}",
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
                vector_seed=vseed,
                semantic_fingerprint=fp,
            )
        )
    return tasks


def build_p5_dev_grpo_g1(n: int = 32) -> list[Phase5ThinkTask]:
    """DEV Gen-1 RLVR rollout split (default 32: 16 T2 + 16 T3 across 8 `p5_*` families)."""
    if n % len(P5_FAMILIES) != 0:
        raise ValueError(f"n must be a multiple of {len(P5_FAMILIES)}, got {n}")
    per_fam = n // len(P5_FAMILIES)
    t2_per = max(1, per_fam // 2)
    t3_per = per_fam - t2_per
    specs: list[tuple[str, int, int]] = []
    for fi, fam in enumerate(P5_FAMILIES):
        for k in range(t2_per):
            specs.append((fam, 2, 100 + fi * 10 + k))
    for fi, fam in enumerate(P5_FAMILIES):
        for k in range(t3_per):
            specs.append((fam, 3, 200 + fi * 10 + k))
    return _build_split("P5_DEV_GRPO_G1", "p5-g1", specs, seed_base=51_000_000)


def build_p5_dev_grpo_g2(n: int = 32) -> list[Phase5ThinkTask]:
    """DEV Gen-2 harder Tier-3 RLVR rollout split (default 32: 4 T3 per train family)."""
    if n % len(P5_FAMILIES) != 0:
        raise ValueError(f"n must be a multiple of {len(P5_FAMILIES)}, got {n}")
    per_fam = n // len(P5_FAMILIES)
    specs: list[tuple[str, int, int]] = []
    for fi, fam in enumerate(P5_FAMILIES):
        for k in range(per_fam):
            specs.append((fam, 3, 300 + fi * 10 + k))
    return _build_split("P5_DEV_GRPO_G2", "p5-g2", specs, seed_base=52_000_000)


def build_p5_dev_guard(n: int = 32) -> list[Phase5ThinkTask]:
    """DEV Guard promotion split (default 32: 16 T2 + 16 T3 across 8 `p5_*` families)."""
    if n % len(P5_FAMILIES) != 0:
        raise ValueError(f"n must be a multiple of {len(P5_FAMILIES)}, got {n}")
    per_fam = n // len(P5_FAMILIES)
    t2_per = per_fam // 2
    t3_per = per_fam - t2_per
    specs: list[tuple[str, int, int]] = []
    for fi, fam in enumerate(P5_FAMILIES):
        for k in range(t2_per):
            specs.append((fam, 2, 400 + fi * 10 + k))
    for fi, fam in enumerate(P5_FAMILIES):
        for k in range(t3_per):
            specs.append((fam, 3, 500 + fi * 10 + k))
    return _build_split("P5_DEV_GUARD", "p5-guard", specs, seed_base=53_000_000)


def build_p5_eval_confirm(n: int = 96) -> list[Phase5ThinkTask]:
    """Sealed confirmatory EVAL split (default 96: 72 in-family + 24 brand-new unseen OOF)."""
    if n == 96:
        in_t2, in_t3, oof_t2, oof_t3 = 3, 6, 6, 6
    elif n == 128:
        in_t2, in_t3, oof_t2, oof_t3 = 3, 9, 8, 8
    else:
        raise ValueError(f"Supported P5_EVAL_CONFIRM sizes: 96 or 128, got {n}")
    specs: list[tuple[str, int, int]] = []
    for fi, fam in enumerate(P5_FAMILIES):
        for k in range(in_t2):
            specs.append((fam, 2, 600 + fi * 10 + k))
    for fi, fam in enumerate(P5_FAMILIES):
        for k in range(in_t3):
            specs.append((fam, 3, 700 + fi * 20 + k))
    for oi, fam in enumerate(P5_OOF_FAMILIES):
        for k in range(oof_t2):
            specs.append((fam, 2, 800 + oi * 20 + k))
        for k in range(oof_t3):
            specs.append((fam, 3, 900 + oi * 20 + k))
    return _build_split("P5_EVAL_CONFIRM", "p5-eval", specs, seed_base=54_000_000)


def run_rule_kill_control(tasks: Sequence[Phase5ThinkTask]) -> dict[str, Any]:
    """Deterministic stub / trivial-rewriter kill-control (must solve <= 25% of tasks)."""
    passed = 0
    for t in tasks:
        v = verify_noble_ssa(
            t.case.buggy_ssa,
            t.case.spec_fn,
            expected_params=t.num_params,
            public_vectors=t.pub_vecs,
            hidden_vectors=t.hid_vecs,
        )
        if v.ok:
            passed += 1
    n = len(tasks)
    rate = passed / float(n) if n else 0.0
    return {
        "n_tasks": n,
        "passed": passed,
        "pass_rate": round(rate, 6),
        "rule_kill_ok": rate <= 0.25,
    }
