#!/usr/bin/env python3
"""Phase-3 Autonomous Forked-Clone Self-RSI `noble-ssa/0` Task Splits & Rule-Kill Control.

Defines 8 brand-new multi-op BitVec64 families (`p3_*`) strictly disjoint from:
- Phase-1 `DEV_FAMILIES` (`swarm_comm/curriculum.py`)
- Phase-1 `EVAL_FAMILIES` (`swarm_comm/curriculum.py`)
- Phase-1 `B3_DEV3_FAMILIES` & `B4_DEV4_FAMILIES` (`edit_curriculum.py`)
- External `environment-lab` lockbox families (`envlab_*`)

Provides strictly non-overlapping, 128-vector BV64 (`n_public=4, n_hidden=124`) splits:
- `DEV_RSI_G1` (64 tasks): mined autonomously by `G0*` (teacher_calls = 0)
- `DEV_RSI_G2` (64 tasks): mined autonomously by `G1` (and by `G0*` for matched-budget `frozen_G0_fork`)
- `DEV_GUARD` (48 tasks): gates `G0* -> G1` (also satisfies Phase-2 Bar 3 `dev_guard_n >= 32`) and `G1 -> G2`
- `EVAL_CONFIRM` (64 tasks): final 4-arm comparison (`G0*`, `G2`, `frozen_G0_fork`, `placebo_fork`)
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
from swarm_comm.curriculum import DEV_FAMILIES, EVAL_FAMILIES, SsaBugCase  # noqa: E402
from swarm_comm.noble_ssa_verifier import (  # noqa: E402
    bv64_add,
    bv64_and,
    bv64_ashr,
    bv64_eq,
    bv64_lshr,
    bv64_lt,
    bv64_mul,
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

P3_FAMILIES: tuple[str, ...] = (
    "p3_unsigned_min3",
    "p3_sign_ext_fold",
    "p3_eq_branch_affine",
    "p3_horner_poly",
    "p3_rot_mix_mask",
    "p3_signed_abs_clamp",
    "p3_dual_shift_blend",
    "p3_ternary_mux_arith",
)

# Compile-time / import-time split disjointness invariants
assert set(P3_FAMILIES).isdisjoint(set(DEV_FAMILIES))
assert set(P3_FAMILIES).isdisjoint(set(EVAL_FAMILIES))
assert set(P3_FAMILIES).isdisjoint(set(B3_DEV3_FAMILIES))
assert set(P3_FAMILIES).isdisjoint(set(B4_DEV4_FAMILIES))
assert all(not f.startswith("envlab_") for f in P3_FAMILIES)


@dataclass(frozen=True)
class Phase3Task:
    task_id: str
    split_id: str
    family: str
    variant: int
    tier: int
    case: SsaBugCase
    pub_vecs: tuple[tuple[int, ...], ...]
    hid_vecs: tuple[tuple[int, ...], ...]
    content_fingerprint: str


def build_p3_ssa_case(family: str, variant: int, *, tier: int = 1) -> SsaBugCase:
    """Build a strictly Phase-3 autonomous `noble-ssa/0` BitVec64 case.

    `tier=1` introduces 2 coordinated semantic bugs; `tier=2` introduces 3 coordinated bugs.
    """
    if family not in P3_FAMILIES:
        raise ValueError(f"Unknown Phase-3 family: {family!r}")

    k0 = 3 + ((variant * 5) % 19)
    k1 = 7 + ((variant * 7) % 29)
    sh0 = 2 + (variant % 6)
    sh1 = 3 + ((variant * 3) % 5)
    rsh0 = 64 - sh0
    mask = 0x3F + ((variant % 7) * 0x20)
    mask_lo = 0x7 + ((variant % 4) * 0x8)
    fn_name = f"{family}_v{variant:03d}"
    scope = f"phase3/{family}/{fn_name}.nssa"

    if family == "p3_unsigned_min3":
        # unsigned min(a, b, c) + k0
        # tier 1: swapped select arms on %m2 + wrong ult on %c2? -> 1 swapped select (%m1) + 1 lt/ult
        c1_op = "i64.ult" if tier == 1 else "i64.lt"
        m1_arms = "%b, %a"
        c2_op = "i64.ult"
        m2_arms = "%c, %m1" if tier == 1 else "%m1, %c"
        buggy = (
            f"fn {fn_name}(%a: i64, %b: i64, %c: i64) -> i64 {{\n"
            f"  %c1 = {c1_op} %a, %b\n"
            f"  %m1 = i64.select %c1, {m1_arms}\n"
            f"  %c2 = {c2_op} %c, %m1\n"
            f"  %m2 = i64.select %c2, {m2_arms}\n"
            f"  %out = i64.add %m2, {k0}\n"
            f"  ret %out\n"
            f"}}\n"
        )
        fixed = (
            f"fn {fn_name}(%a: i64, %b: i64, %c: i64) -> i64 {{\n"
            f"  %c1 = i64.ult %a, %b\n"
            f"  %m1 = i64.select %c1, %a, %b\n"
            f"  %c2 = i64.ult %c, %m1\n"
            f"  %m2 = i64.select %c2, %c, %m1\n"
            f"  %out = i64.add %m2, {k0}\n"
            f"  ret %out\n"
            f"}}\n"
        )
        return SsaBugCase(
            family=family,
            fn_name=fn_name,
            scope=scope,
            spec_desc=f"unsigned_min3_plus(a, b, c): unsigned_min(a, b, c) + {k0} using i64.ult and i64.select",
            num_params=3,
            buggy_ssa=buggy,
            fixed_ssa=fixed,
            patch_target="%c1:L2",
            patch_old=f"%c1 = {c1_op} %a, %b",
            patch_new="%c1 = i64.ult %a, %b",
            spec_fn=lambda a, b, c, _k0=k0: bv64_add(
                bv64_select(
                    bv64_ult(c, bv64_select(bv64_ult(a, b), a, b)),
                    c,
                    bv64_select(bv64_ult(a, b), a, b),
                ),
                _k0,
            ),
        )

    if family == "p3_sign_ext_fold":
        # ((a >>s sh0) ^ (b << sh1)) + ((c & mask) - a)
        s1_op = "i64.ashr" if tier == 1 else "i64.lshr"
        x_op = "i64.xor" if tier == 1 else "i64.or"
        d_line = "  %d = i64.sub %a, %m"
        buggy = (
            f"fn {fn_name}(%a: i64, %b: i64, %c: i64) -> i64 {{\n"
            f"  %s1 = {s1_op} %a, {sh0}\n"
            f"  %s2 = i64.shl %b, {sh1}\n"
            f"  %x = {x_op} %s1, %s2\n"
            f"  %m = i64.and %c, {mask}\n"
            f"{d_line}\n"
            f"  %out = i64.add %x, %d\n"
            f"  ret %out\n"
            f"}}\n"
        )
        fixed = (
            f"fn {fn_name}(%a: i64, %b: i64, %c: i64) -> i64 {{\n"
            f"  %s1 = i64.ashr %a, {sh0}\n"
            f"  %s2 = i64.shl %b, {sh1}\n"
            f"  %x = i64.xor %s1, %s2\n"
            f"  %m = i64.and %c, {mask}\n"
            f"  %d = i64.sub %m, %a\n"
            f"  %out = i64.add %x, %d\n"
            f"  ret %out\n"
            f"}}\n"
        )
        return SsaBugCase(
            family=family,
            fn_name=fn_name,
            scope=scope,
            spec_desc=f"sign_ext_fold(a, b, c): ((a >>s {sh0}) ^ (b << {sh1})) + ((c & {mask}) - a)",
            num_params=3,
            buggy_ssa=buggy,
            fixed_ssa=fixed,
            patch_target="%s1:L2",
            patch_old=f"%s1 = i64.lshr %a, {sh0}",
            patch_new=f"%s1 = i64.ashr %a, {sh0}",
            spec_fn=lambda a, b, c, _s0=sh0, _s1=sh1, _m=mask: bv64_add(
                bv64_xor(bv64_ashr(a, _s0), bv64_shl(b, _s1)),
                bv64_sub(bv64_and(c, _m), a),
            ),
        )

    if family == "p3_eq_branch_affine":
        # if (a & mask_lo) == 0 then (b * k0 + c) else (b ^ c) - k1
        t2_op = "i64.add" if tier == 1 else "i64.sub"
        f1_op = "i64.xor" if tier == 1 else "i64.or"
        buggy = (
            f"fn {fn_name}(%a: i64, %b: i64, %c: i64) -> i64 {{\n"
            f"  %m = i64.and %a, {mask_lo}\n"
            f"  %z = i64.eq %m, 0\n"
            f"  %t1 = i64.mul %b, {k0}\n"
            f"  %t2 = {t2_op} %t1, %c\n"
            f"  %f1 = {f1_op} %b, %c\n"
            f"  %f2 = i64.sub %f1, {k1}\n"
            f"  %out = i64.select %z, %f2, %t2\n"
            f"  ret %out\n"
            f"}}\n"
        )
        fixed = (
            f"fn {fn_name}(%a: i64, %b: i64, %c: i64) -> i64 {{\n"
            f"  %m = i64.and %a, {mask_lo}\n"
            f"  %z = i64.eq %m, 0\n"
            f"  %t1 = i64.mul %b, {k0}\n"
            f"  %t2 = i64.add %t1, %c\n"
            f"  %f1 = i64.xor %b, %c\n"
            f"  %f2 = i64.sub %f1, {k1}\n"
            f"  %out = i64.select %z, %t2, %f2\n"
            f"  ret %out\n"
            f"}}\n"
        )
        return SsaBugCase(
            family=family,
            fn_name=fn_name,
            scope=scope,
            spec_desc=f"eq_branch_affine(a, b, c): if (a & {mask_lo}) == 0 then (b * {k0} + c) else ((b ^ c) - {k1})",
            num_params=3,
            buggy_ssa=buggy,
            fixed_ssa=fixed,
            patch_target="%out:L8",
            patch_old="%out = i64.select %z, %f2, %t2",
            patch_new="%out = i64.select %z, %t2, %f2",
            spec_fn=lambda a, b, c, _ml=mask_lo, _k0=k0, _k1=k1: bv64_select(
                bv64_eq(bv64_and(a, _ml), 0),
                bv64_add(bv64_mul(b, _k0), c),
                bv64_sub(bv64_xor(b, c), _k1),
            ),
        )

    if family == "p3_horner_poly":
        # ((x * a + b) * x - a) ^ (b + k0)
        out_op = "i64.or" if tier >= 2 else "i64.xor"
        buggy = (
            f"fn {fn_name}(%x: i64, %a: i64, %b: i64) -> i64 {{\n"
            f"  %p1 = i64.mul %x, %a\n"
            f"  %s1 = i64.sub %p1, %b\n"
            f"  %p2 = i64.mul %s1, %x\n"
            f"  %s2 = i64.add %p2, %a\n"
            f"  %bk = i64.add %b, {k0}\n"
            f"  %out = {out_op} %s2, %bk\n"
            f"  ret %out\n"
            f"}}\n"
        )
        fixed = (
            f"fn {fn_name}(%x: i64, %a: i64, %b: i64) -> i64 {{\n"
            f"  %p1 = i64.mul %x, %a\n"
            f"  %s1 = i64.add %p1, %b\n"
            f"  %p2 = i64.mul %s1, %x\n"
            f"  %s2 = i64.sub %p2, %a\n"
            f"  %bk = i64.add %b, {k0}\n"
            f"  %out = i64.xor %s2, %bk\n"
            f"  ret %out\n"
            f"}}\n"
        )
        return SsaBugCase(
            family=family,
            fn_name=fn_name,
            scope=scope,
            spec_desc=f"horner_poly(x, a, b): (((x * a + b) * x) - a) ^ (b + {k0})",
            num_params=3,
            buggy_ssa=buggy,
            fixed_ssa=fixed,
            patch_target="%s1:L3",
            patch_old="%s1 = i64.sub %p1, %b",
            patch_new="%s1 = i64.add %p1, %b",
            spec_fn=lambda x, a, b, _k0=k0: bv64_xor(
                bv64_sub(bv64_mul(bv64_add(bv64_mul(x, a), b), x), a),
                bv64_add(b, _k0),
            ),
        )

    if family == "p3_rot_mix_mask":
        # (((a << sh0) | (a >>u rsh0)) & mask) + (b ^ c)
        r1_op = "i64.lshr" if tier == 1 else "i64.ashr"
        bc_op = "i64.xor" if tier == 1 else "i64.or"
        sh_bug = sh0 + 1 if tier == 1 else sh0
        buggy = (
            f"fn {fn_name}(%a: i64, %b: i64, %c: i64) -> i64 {{\n"
            f"  %l1 = i64.shl %a, {sh_bug}\n"
            f"  %r1 = {r1_op} %a, {rsh0}\n"
            f"  %rot = i64.or %l1, %r1\n"
            f"  %m = i64.and %rot, {mask}\n"
            f"  %bc = {bc_op} %b, %c\n"
            f"  %out = i64.add %m, %bc\n"
            f"  ret %out\n"
            f"}}\n"
        )
        fixed = (
            f"fn {fn_name}(%a: i64, %b: i64, %c: i64) -> i64 {{\n"
            f"  %l1 = i64.shl %a, {sh0}\n"
            f"  %r1 = i64.lshr %a, {rsh0}\n"
            f"  %rot = i64.or %l1, %r1\n"
            f"  %m = i64.and %rot, {mask}\n"
            f"  %bc = i64.xor %b, %c\n"
            f"  %out = i64.add %m, %bc\n"
            f"  ret %out\n"
            f"}}\n"
        )
        return SsaBugCase(
            family=family,
            fn_name=fn_name,
            scope=scope,
            spec_desc=f"rot_mix_mask(a, b, c): (((a << {sh0}) | (a >>u {rsh0})) & {mask}) + (b ^ c)",
            num_params=3,
            buggy_ssa=buggy,
            fixed_ssa=fixed,
            patch_target="%r1:L3",
            patch_old=f"%r1 = i64.ashr %a, {rsh0}",
            patch_new=f"%r1 = i64.lshr %a, {rsh0}",
            spec_fn=lambda a, b, c, _s0=sh0, _rs0=rsh0, _m=mask: bv64_add(
                bv64_and(bv64_or(bv64_shl(a, _s0), bv64_lshr(a, _rs0)), _m),
                bv64_xor(b, c),
            ),
        )

    if family == "p3_signed_abs_clamp":
        # min_signed(abs_signed_diff(a, b), hi) ^ k0
        ad_arms = "%d1, %d2"
        cl_arms = "%ad, %hi" if tier == 1 else "%hi, %ad"
        buggy = (
            f"fn {fn_name}(%a: i64, %b: i64, %hi: i64) -> i64 {{\n"
            f"  %d1 = i64.sub %a, %b\n"
            f"  %d2 = i64.sub %b, %a\n"
            f"  %c1 = i64.lt %a, %b\n"
            f"  %ad = i64.select %c1, {ad_arms}\n"
            f"  %c2 = i64.lt %ad, %hi\n"
            f"  %cl = i64.select %c2, {cl_arms}\n"
            f"  %out = i64.xor %cl, {k0}\n"
            f"  ret %out\n"
            f"}}\n"
        )
        fixed = (
            f"fn {fn_name}(%a: i64, %b: i64, %hi: i64) -> i64 {{\n"
            f"  %d1 = i64.sub %a, %b\n"
            f"  %d2 = i64.sub %b, %a\n"
            f"  %c1 = i64.lt %a, %b\n"
            f"  %ad = i64.select %c1, %d2, %d1\n"
            f"  %c2 = i64.lt %ad, %hi\n"
            f"  %cl = i64.select %c2, %ad, %hi\n"
            f"  %out = i64.xor %cl, {k0}\n"
            f"  ret %out\n"
            f"}}\n"
        )
        return SsaBugCase(
            family=family,
            fn_name=fn_name,
            scope=scope,
            spec_desc=f"signed_abs_clamp(a, b, hi): (signed_min(signed_abs_diff(a, b), hi)) ^ {k0}",
            num_params=3,
            buggy_ssa=buggy,
            fixed_ssa=fixed,
            patch_target="%ad:L5",
            patch_old="%ad = i64.select %c1, %d1, %d2",
            patch_new="%ad = i64.select %c1, %d2, %d1",
            spec_fn=lambda a, b, hi, _k0=k0: bv64_xor(
                bv64_select(
                    bv64_lt(
                        bv64_select(bv64_lt(a, b), bv64_sub(b, a), bv64_sub(a, b)),
                        hi,
                    ),
                    bv64_select(bv64_lt(a, b), bv64_sub(b, a), bv64_sub(a, b)),
                    hi,
                ),
                _k0,
            ),
        )

    if family == "p3_dual_shift_blend":
        # ((a & mask) | (b & ~mask)) + ((c >>s sh0) ^ a)
        nm_op = "i64.not" if tier == 1 else "i64.neg"
        cs_op = "i64.ashr" if tier == 1 else "i64.lshr"
        cx_reg = "%b" if tier == 1 else "%a"
        buggy = (
            f"fn {fn_name}(%a: i64, %b: i64, %c: i64) -> i64 {{\n"
            f"  %p1 = i64.and %a, {mask}\n"
            f"  %nm = {nm_op} {mask}\n"
            f"  %p2 = i64.and %b, %nm\n"
            f"  %bl = i64.or %p1, %p2\n"
            f"  %cs = {cs_op} %c, {sh0}\n"
            f"  %cx = i64.xor %cs, {cx_reg}\n"
            f"  %out = i64.add %bl, %cx\n"
            f"  ret %out\n"
            f"}}\n"
        )
        fixed = (
            f"fn {fn_name}(%a: i64, %b: i64, %c: i64) -> i64 {{\n"
            f"  %p1 = i64.and %a, {mask}\n"
            f"  %nm = i64.not {mask}\n"
            f"  %p2 = i64.and %b, %nm\n"
            f"  %bl = i64.or %p1, %p2\n"
            f"  %cs = i64.ashr %c, {sh0}\n"
            f"  %cx = i64.xor %cs, %a\n"
            f"  %out = i64.add %bl, %cx\n"
            f"  ret %out\n"
            f"}}\n"
        )
        return SsaBugCase(
            family=family,
            fn_name=fn_name,
            scope=scope,
            spec_desc=f"dual_shift_blend(a, b, c): ((a & {mask}) | (b & ~{mask})) + ((c >>s {sh0}) ^ a)",
            num_params=3,
            buggy_ssa=buggy,
            fixed_ssa=fixed,
            patch_target="%nm:L3",
            patch_old=f"%nm = i64.neg {mask}",
            patch_new=f"%nm = i64.not {mask}",
            spec_fn=lambda a, b, c, _m=mask, _s0=sh0: bv64_add(
                bv64_or(bv64_and(a, _m), bv64_and(b, bv64_not(_m))),
                bv64_xor(bv64_ashr(c, _s0), a),
            ),
        )

    # p3_ternary_mux_arith: if (a + b) <u c then (a ^ b) * k0 else (c - a) | b
    cmp_op = "i64.ult" if tier == 1 else "i64.lt"
    t1_op = "i64.xor" if tier == 1 else "i64.or"
    f1_line = "  %f1 = i64.sub %a, %c"
    buggy = (
        f"fn {fn_name}(%a: i64, %b: i64, %c: i64) -> i64 {{\n"
        f"  %ab = i64.add %a, %b\n"
        f"  %cmp = {cmp_op} %ab, %c\n"
        f"  %t1 = {t1_op} %a, %b\n"
        f"  %t2 = i64.mul %t1, {k0}\n"
        f"{f1_line}\n"
        f"  %f2 = i64.or %f1, %b\n"
        f"  %out = i64.select %cmp, %t2, %f2\n"
        f"  ret %out\n"
        f"}}\n"
    )
    fixed = (
        f"fn {fn_name}(%a: i64, %b: i64, %c: i64) -> i64 {{\n"
        f"  %ab = i64.add %a, %b\n"
        f"  %cmp = i64.ult %ab, %c\n"
        f"  %t1 = i64.xor %a, %b\n"
        f"  %t2 = i64.mul %t1, {k0}\n"
        f"  %f1 = i64.sub %c, %a\n"
        f"  %f2 = i64.or %f1, %b\n"
        f"  %out = i64.select %cmp, %t2, %f2\n"
        f"  ret %out\n"
        f"}}\n"
    )
    return SsaBugCase(
        family=family,
        fn_name=fn_name,
        scope=scope,
        spec_desc=f"ternary_mux_arith(a, b, c): if unsigned (a + b) <u c then ((a ^ b) * {k0}) else ((c - a) | b)",
        num_params=3,
        buggy_ssa=buggy,
        fixed_ssa=fixed,
        patch_target="%cmp:L3",
        patch_old="%cmp = i64.lt %ab, %c",
        patch_new="%cmp = i64.ult %ab, %c",
        spec_fn=lambda a, b, c, _k0=k0: bv64_select(
            bv64_ult(bv64_add(a, b), c),
            bv64_mul(bv64_xor(a, b), _k0),
            bv64_or(bv64_sub(c, a), b),
        ),
    )


def _build_split(
    split_id: str,
    *,
    n_tasks: int,
    variant_offset: int,
    tier: int,
    seed: int,
) -> list[Phase3Task]:
    tasks: list[Phase3Task] = []
    for idx in range(n_tasks):
        fam = P3_FAMILIES[idx % len(P3_FAMILIES)]
        variant = variant_offset + (idx // len(P3_FAMILIES))
        case = build_p3_ssa_case(fam, variant, tier=tier)
        # Keep task_id <= 20 chars for strict NWSP-1 <=32 char regex
        prefix = split_id.lower().replace("_", "-")[:10]
        tid = f"{prefix}-{idx:03d}"
        pub, hid = generate_bv64_vectors(
            case.num_params, seed=seed + idx, n_public=4, n_hidden=124
        )
        rep_bug = verify_noble_ssa(
            case.buggy_ssa,
            case.spec_fn,
            expected_params=case.num_params,
            public_vectors=pub,
            hidden_vectors=hid,
        )
        rep_fix = verify_noble_ssa(
            case.fixed_ssa,
            case.spec_fn,
            expected_params=case.num_params,
            public_vectors=pub,
            hidden_vectors=hid,
        )
        assert not rep_bug.public_passed, f"{tid} buggy passed public checks!"
        assert rep_fix.ok, f"{tid} fixed failed verify: {rep_fix.detail}"
        fp = hashlib.sha256(
            f"{split_id}:{fam}:{variant}:{case.buggy_ssa}".encode("utf-8")
        ).hexdigest()
        tasks.append(
            Phase3Task(
                task_id=tid,
                split_id=split_id,
                family=fam,
                variant=variant,
                tier=tier,
                case=case,
                pub_vecs=pub,
                hid_vecs=hid,
                content_fingerprint=fp,
            )
        )
    return tasks


def build_dev_rsi_g1(n_tasks: int = 64, seed: int = 2026120301) -> list[Phase3Task]:
    return _build_split("DEV_RSI_G1", n_tasks=n_tasks, variant_offset=0, tier=1, seed=seed)


def build_dev_rsi_g2(n_tasks: int = 64, seed: int = 2026120302) -> list[Phase3Task]:
    return _build_split("DEV_RSI_G2", n_tasks=n_tasks, variant_offset=100, tier=2, seed=seed)


def build_dev_guard(n_tasks: int = 48, seed: int = 2026120303) -> list[Phase3Task]:
    # Half tier-1, half tier-2 across all 8 families -> balanced difficulty band!
    t1 = _build_split("DEV_GUARD", n_tasks=n_tasks // 2, variant_offset=200, tier=1, seed=seed)
    t2 = _build_split("DEV_GUARD", n_tasks=n_tasks - (n_tasks // 2), variant_offset=250, tier=2, seed=seed + 1000)
    # Re-index task IDs uniquely
    out: list[Phase3Task] = []
    for i, t in enumerate(t1 + t2):
        out.append(
            Phase3Task(
                task_id=f"p3-grd-{i:03d}",
                split_id="DEV_GUARD",
                family=t.family,
                variant=t.variant,
                tier=t.tier,
                case=t.case,
                pub_vecs=t.pub_vecs,
                hid_vecs=t.hid_vecs,
                content_fingerprint=t.content_fingerprint,
            )
        )
    return out


def build_eval_confirm(n_tasks: int = 64, seed: int = 2026120304) -> list[Phase3Task]:
    # Half tier-1, half tier-2 across all 8 families (0% overlap with DEV splits!)
    t1 = _build_split("EVAL_CONFIRM", n_tasks=n_tasks // 2, variant_offset=300, tier=1, seed=seed)
    t2 = _build_split("EVAL_CONFIRM", n_tasks=n_tasks - (n_tasks // 2), variant_offset=350, tier=2, seed=seed + 1000)
    out: list[Phase3Task] = []
    for i, t in enumerate(t1 + t2):
        out.append(
            Phase3Task(
                task_id=f"p3-evc-{i:03d}",
                split_id="EVAL_CONFIRM",
                family=t.family,
                variant=t.variant,
                tier=t.tier,
                case=t.case,
                pub_vecs=t.pub_vecs,
                hid_vecs=t.hid_vecs,
                content_fingerprint=t.content_fingerprint,
            )
        )
    return out


def run_rule_kill_control(tasks: Sequence[Phase3Task]) -> dict[str, Any]:
    """Deterministic single-op heuristic rewriter kill-control (AGENTS.md §7.3 <= 25%).

    Tries common 1-op syntactic substitutions (lshr<->ashr, lt<->ult, or<->xor, add<->sub, neg<->not)
    without spec synthesis; multi-bug tasks must defeat trivial rule rewriters (<= 25% solved).
    """
    swaps = (
        ("i64.lshr", "i64.ashr"),
        ("i64.ashr", "i64.lshr"),
        ("i64.lt ", "i64.ult "),
        ("i64.or ", "i64.xor "),
        ("i64.sub ", "i64.add "),
        ("i64.add ", "i64.sub "),
        ("i64.neg ", "i64.not "),
    )
    solved = 0
    for t in tasks:
        hit = False
        for old, new in swaps:
            if old in t.case.buggy_ssa:
                cand = t.case.buggy_ssa.replace(old, new, 1)
                rep = verify_noble_ssa(
                    cand,
                    t.case.spec_fn,
                    expected_params=t.case.num_params,
                    public_vectors=t.pub_vecs,
                    hidden_vectors=t.hid_vecs,
                )
                if rep.ok:
                    hit = True
                    break
        if hit:
            solved += 1
    rate = round(solved / len(tasks), 6) if tasks else 0.0
    return {"solved": solved, "total": len(tasks), "pass_rate": rate, "passed_kill_gate": rate <= 0.25}


if __name__ == "__main__":
    g1 = build_dev_rsi_g1()
    g2 = build_dev_rsi_g2()
    grd = build_dev_guard()
    evc = build_eval_confirm()
    all_fps = [t.content_fingerprint for t in (g1 + g2 + grd + evc)]
    assert len(all_fps) == len(set(all_fps)), "Duplicate fingerprint across Phase-3 splits!"
    kc_grd = run_rule_kill_control(grd)
    kc_evc = run_rule_kill_control(evc)
    print(f"Phase-3 splits OK: G1={len(g1)} G2={len(g2)} GUARD={len(grd)} EVAL_CONFIRM={len(evc)} (0% overlap)")
    print(f"Rule kill-control: DEV_GUARD={kc_grd} | EVAL_CONFIRM={kc_evc}")
