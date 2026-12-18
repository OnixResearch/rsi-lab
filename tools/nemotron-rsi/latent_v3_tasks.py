"""`Nemotron-Latent-v3` Strict Partial-Observability Multi-Agent `noble-ssa/0` Task Suite.

Cures the information-redundancy confound diagnosed in `Nemotron-Latent-v2` (`docs/vault/75-*.adoc`):
in v2, Patcher already received the complete problem specification in its own prompt (`S_own`), so
both `nll_pos` and `nll_cf` converged to `0.000` and `counterfactual_swap (24/48)` beat
`active_transfer (22/48)`.

In `Nemotron-Latent-v3` (inspired by `Wave Z6`'s `+81.25 pp` strict-asymmetry supremacy):
- **8 brand-new strict partial-observability BitVec64 families (`lv3_*`)**, strictly disjoint from
  ALL historical waves (`DEV`, `EVAL`, `B3`, `B4`, `P3`, `P3B`, `P3C`, `P3D`, `P4`, `LV1`, `envlab_*`).
- **True Information Asymmetry (Scout vs Patcher):**
  - Every family has `K = 8` mutually distinguishable discrete hidden configurations
    (`hidden_cfg_id in 0..7`: 2 hidden parameters such as `(HIDDEN_OP, HIDDEN_CONST)` or
    `(HIDDEN_CMP, HIDDEN_MULT)`), plus a unique per-variant visible constant `vis_k0` so every
    task's prompt, reference SSA, `alpha_ssa_sha256`, and `semantic_fingerprint` are 100% unique.
  - **Scout** sees the visible skeleton PLUS a private operational dossier containing the exact
    hidden parameters and 2 private unit-test vectors (`(a, b, c) -> expected`).
  - **Patcher** sees ONLY the stripped ambiguous skeleton with `[HIDDEN_1]` and `[HIDDEN_2]`
    redacted (plus the 8 valid candidate options), with ZERO information about which hidden
    configuration is active!
- **Information-Theoretic Upper Bounds (provable by exhaustive enumeration):**
  - Positive-control oracle prompt: `272/272` (`100.0%`).
  - Blind Patcher (`none`, `blend_with_zeros`, `p_theta_zero`, `scout_prefill_only`):
    `12.5%` (`1/8`) uniform chance; `<= 16.67%` (`8/48` on GUARD, `16/96` on EVAL) even for
    an optimal deterministic family-constant guesser.
  - Within-family `counterfactual_swap` (derangement strictly disallowing same `hidden_cfg_id`):
    `0.0%` (`0/48` on GUARD, `0/96` on EVAL) even if Patcher perfectly follows the swapped packet!
- **Splits (`272` strictly unique tasks, `0%` overlap verified by compiled Rust `data-lab`):**
  - `DEV_LATENT_TRAIN (128)`: `8` families x `16` tasks (`variants 3000..3127`, all 8 configs x 2)
  - `DEV_LATENT_GUARD (48)`:  `8` families x `6` tasks  (`variants 3200..3247`, 6 distinct configs/family)
  - `EVAL_LATENT_96 (96)`:    `8` families x `12` tasks (`variants 3300..3395`, all 8 configs covered)
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import random
from typing import Any, Callable, Mapping, Sequence

from edit_curriculum import (
    B3_DEV3_FAMILIES,
    B4_DEV4_FAMILIES,
    DEV_FAMILIES,
    EVAL_FAMILIES,
    SsaBugCase,
    generate_bv64_vectors,
)
from latent_v1_tasks import LV1_FAMILIES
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
    bv64_or,
    bv64_select,
    bv64_shl,
    bv64_sub,
    bv64_ult,
    bv64_xor,
    verify_noble_ssa,
)

LV3_UNIFIED_MAX_TOKENS = 256
LV3_SCOUT_MAX_TOKENS = 64
LV3_UNIFIED_ENABLE_THINKING = False
LV3_MAX_WIRE_BYTES = 256
LV3_NEMOTRON_THINK_OPEN_ID = 12
LV3_NEMOTRON_THINK_CLOSE_ID = 13
LV3_NUM_HIDDEN_CONFIGS = 8

LV3_FAMILIES: tuple[str, ...] = (
    "lv3_hidden_mix_op",
    "lv3_hidden_branch_gate",
    "lv3_hidden_shift_fold",
    "lv3_hidden_mask_combine",
    "lv3_hidden_select_polarity",
    "lv3_hidden_dual_arith",
    "lv3_hidden_neg_offset",
    "lv3_hidden_clamp_edge",
)

# Import-time disjointness assertions across EVERY prior wave
assert set(LV3_FAMILIES).isdisjoint(set(DEV_FAMILIES))
assert set(LV3_FAMILIES).isdisjoint(set(EVAL_FAMILIES))
assert set(LV3_FAMILIES).isdisjoint(set(B3_DEV3_FAMILIES))
assert set(LV3_FAMILIES).isdisjoint(set(B4_DEV4_FAMILIES))
assert set(LV3_FAMILIES).isdisjoint(set(P3_FAMILIES))
assert set(LV3_FAMILIES).isdisjoint(set(P3B_FAMILIES))
assert set(LV3_FAMILIES).isdisjoint(set(P3C_FAMILIES))
assert set(LV3_FAMILIES).isdisjoint(set(P3D_ALL_FAMILIES))
assert set(LV3_FAMILIES).isdisjoint(set(P4_ALL_FAMILIES))
assert set(LV3_FAMILIES).isdisjoint(set(LV1_FAMILIES))
assert all(not f.startswith("envlab_") for f in LV3_FAMILIES)

SCOUT_SYSTEM_PROMPT = (
    "You are a concise noble-ssa/0 private-spec analyst Scout. Given a redacted noble-ssa/0 "
    "skeleton and a private operational dossier, state the exact values of HIDDEN_1 and HIDDEN_2 "
    "in one short line (no code blocks, <= 200 bytes)."
)

PATCHER_SYSTEM_PROMPT = (
    "You are a precise noble-ssa/0 compiler Patcher. Complete the given 64-bit wrapping "
    "two's-complement BitVec64 noble-ssa/0 skeleton by filling in [HIDDEN_1] and [HIDDEN_2]. "
    "Valid opcodes ONLY: i64.add, i64.sub, i64.mul, i64.and, i64.or, i64.xor, i64.shl, "
    "i64.lshr, i64.ashr, i64.neg, i64.not, i64.eq, i64.lt, i64.gt, i64.ult, i64.select. "
    "Return ONLY the complete valid noble-ssa/0 function."
)

# Deterministic neutral filler corpus (hash-locked for F in {0, 32, 128} survival tests)
LV3_FILLER_CORPUS_TEXT = (
    " Neutral protocol padding segment alpha beta gamma delta epsilon zeta eta theta "
    "iota kappa lambda mu nu xi omicron pi rho sigma tau upsilon phi chi psi omega."
) * 8
LV3_FILLER_CORPUS_SHA256 = hashlib.sha256(LV3_FILLER_CORPUS_TEXT.encode("utf-8")).hexdigest()

_REGIONS = ("us-west", "eu-central", "ap-north", "sa-east", "ca-central", "uk-south")

_BINOP_FNS: dict[str, Callable[[int, int], int]] = {
    "add": bv64_add,
    "sub": bv64_sub,
    "mul": bv64_mul,
    "and": bv64_and,
    "or": bv64_or,
    "xor": bv64_xor,
    "shl": bv64_shl,
    "lshr": bv64_lshr,
    "ashr": bv64_ashr,
    "eq": bv64_eq,
    "lt": bv64_lt,
    "gt": bv64_gt,
    "ult": bv64_ult,
}


@dataclass(frozen=True)
class LatentV3Task:
    task_id: str
    split_id: str
    family: str
    variant: int
    vis_k0: int
    hidden_cfg_id: int
    hidden_param_1: str
    hidden_param_2: str
    candidate_domain_text: str
    fn_name: str
    num_params: int
    signature: str
    stripped_skeleton: str
    private_dossier: str
    case: SsaBugCase
    pub_vecs: tuple[tuple[int, ...], ...]
    hid_vecs: tuple[tuple[int, ...], ...]
    vector_seed: int
    semantic_fingerprint: str

    def format_scout_prompt(self) -> str:
        """Scout sees the skeleton PLUS the private operational dossier (withheld from Patcher!)."""
        return (
            f"TASK_ID={self.task_id}\n"
            f"Redacted noble-ssa/0 skeleton:\n{self.stripped_skeleton}\n"
            f"Candidate domain: {self.candidate_domain_text}\n"
            f"PRIVATE OPERATIONAL DOSSIER (Scout-only, withheld from Patcher):\n"
            f"{self.private_dossier}\n"
            "Identify the exact HIDDEN_1 and HIDDEN_2 values concisely."
        )

    def format_patcher_prompt(self, *, nwsp_frame_text: str | None = None) -> str:
        """Patcher sees ONLY the redacted skeleton + candidate domain (strictly blind without Scout!)."""
        base = (
            f"TASK_ID={self.task_id}\n"
            f"Redacted noble-ssa/0 skeleton (wrapping i64 BitVec64):\n{self.stripped_skeleton}\n"
            f"Candidate domain: {self.candidate_domain_text}\n"
        )
        if nwsp_frame_text is not None:
            base += f"Scout NWSP-1 frame (<=256B): {nwsp_frame_text}\n"
        return base + "Return ONLY the complete filled valid noble-ssa/0 function."

    def format_oracle_prompt(self) -> str:
        """Oracle prompt (Patcher skeleton + Scout's private dossier).

        Strictly restricted to:
          1. CPU positive-control harness validation (`272/272`), and
          2. Harvesting `DEV_LATENT_TRAIN` self-solved trajectories from `G0*` (`teacher_calls = 0`).
        NEVER used on `DEV_LATENT_GUARD` or `EVAL_LATENT_96` evaluation arms!
        """
        return (
            f"TASK_ID={self.task_id}\n"
            f"Redacted noble-ssa/0 skeleton (wrapping i64 BitVec64):\n{self.stripped_skeleton}\n"
            f"Candidate domain: {self.candidate_domain_text}\n"
            f"Private operational spec:\n{self.private_dossier}\n"
            "Return ONLY the complete filled valid noble-ssa/0 function."
        )


def _render_family_program(
    family: str,
    *,
    fn_name: str,
    vis_k0: int,
    hidden_cfg_id: int,
) -> tuple[str, str, str, str, str, Callable[[int, int, int], int]]:
    """Return `(skeleton, fixed_ssa, hidden_1, hidden_2, domain_text, spec_fn)` for one `(family, cfg)`."""
    if not (0 <= hidden_cfg_id < LV3_NUM_HIDDEN_CONFIGS):
        raise ValueError(f"hidden_cfg_id must be in 0..7, got {hidden_cfg_id}")
    sig = f"fn {fn_name}(%a: i64, %b: i64, %c: i64) -> i64"

    if family == "lv3_hidden_mix_op":
        ops = ("add", "sub", "xor", "and")
        consts = (7, 19)
        op = ops[hidden_cfg_id // 2]
        c_val = consts[hidden_cfg_id % 2]
        domain = "HIDDEN_1 in {i64.add, i64.sub, i64.xor, i64.and}; HIDDEN_2 in {7, 19}"
        skeleton = (
            f"{sig} {{\n"
            f"  %t = i64.mul %a, {vis_k0}\n"
            f"  %h = [HIDDEN_1] %t, %b\n"
            f"  %x = i64.xor %h, %c\n"
            f"  %out = i64.add %x, [HIDDEN_2]\n"
            f"  ret %out\n"
            f"}}"
        )
        fixed = skeleton.replace("[HIDDEN_1]", f"i64.{op}").replace("[HIDDEN_2]", str(c_val))
        op_fn = _BINOP_FNS[op]

        def spec(a: int, b: int, c: int, _vk=vis_k0, _op=op_fn, _cv=c_val) -> int:
            return bv64_add(bv64_xor(_op(bv64_mul(a, _vk), b), c), _cv)

        return skeleton, fixed, f"i64.{op}", str(c_val), domain, spec

    if family == "lv3_hidden_branch_gate":
        cmps = ("lt", "gt", "ult", "eq")
        consts = (11, 29)
        cmp_op = cmps[hidden_cfg_id // 2]
        c_val = consts[hidden_cfg_id % 2]
        domain = "HIDDEN_1 in {i64.lt, i64.gt, i64.ult, i64.eq}; HIDDEN_2 in {11, 29}"
        skeleton = (
            f"{sig} {{\n"
            f"  %cmp = [HIDDEN_1] %a, %b\n"
            f"  %t0 = i64.add %a, {vis_k0}\n"
            f"  %t1 = i64.sub %b, [HIDDEN_2]\n"
            f"  %sel = i64.select %cmp, %t0, %t1\n"
            f"  %out = i64.xor %sel, %c\n"
            f"  ret %out\n"
            f"}}"
        )
        fixed = skeleton.replace("[HIDDEN_1]", f"i64.{cmp_op}").replace("[HIDDEN_2]", str(c_val))
        cmp_fn = _BINOP_FNS[cmp_op]

        def spec(a: int, b: int, c: int, _vk=vis_k0, _cf=cmp_fn, _cv=c_val) -> int:
            return bv64_xor(bv64_select(_cf(a, b), bv64_add(a, _vk), bv64_sub(b, _cv)), c)

        return skeleton, fixed, f"i64.{cmp_op}", str(c_val), domain, spec

    if family == "lv3_hidden_shift_fold":
        sops = ("shl", "lshr")
        amts = (2, 5, 9, 13)
        sop = sops[hidden_cfg_id // 4]
        amt = amts[hidden_cfg_id % 4]
        domain = "HIDDEN_1 in {i64.shl, i64.lshr}; HIDDEN_2 in {2, 5, 9, 13}"
        skeleton = (
            f"{sig} {{\n"
            f"  %x = i64.xor %a, {vis_k0}\n"
            f"  %s = [HIDDEN_1] %x, [HIDDEN_2]\n"
            f"  %y = i64.add %s, %b\n"
            f"  %out = i64.sub %y, %c\n"
            f"  ret %out\n"
            f"}}"
        )
        fixed = skeleton.replace("[HIDDEN_1]", f"i64.{sop}").replace("[HIDDEN_2]", str(amt))
        sop_fn = _BINOP_FNS[sop]

        def spec(a: int, b: int, c: int, _vk=vis_k0, _sf=sop_fn, _am=amt) -> int:
            return bv64_sub(bv64_add(_sf(bv64_xor(a, _vk), _am), b), c)

        return skeleton, fixed, f"i64.{sop}", str(amt), domain, spec

    if family == "lv3_hidden_mask_combine":
        masks = (63, 255)
        ops = ("add", "sub", "xor", "or")
        mask = masks[hidden_cfg_id // 4]
        op = ops[hidden_cfg_id % 4]
        domain = "HIDDEN_1 in {63, 255}; HIDDEN_2 in {i64.add, i64.sub, i64.xor, i64.or}"
        skeleton = (
            f"{sig} {{\n"
            f"  %m = i64.and %a, [HIDDEN_1]\n"
            f"  %p = i64.add %b, {vis_k0}\n"
            f"  %h = [HIDDEN_2] %m, %p\n"
            f"  %out = i64.add %h, %c\n"
            f"  ret %out\n"
            f"}}"
        )
        fixed = skeleton.replace("[HIDDEN_1]", str(mask)).replace("[HIDDEN_2]", f"i64.{op}")
        op_fn = _BINOP_FNS[op]

        def spec(a: int, b: int, c: int, _vk=vis_k0, _mk=mask, _op=op_fn) -> int:
            return bv64_add(_op(bv64_and(a, _mk), bv64_add(b, _vk)), c)

        return skeleton, fixed, str(mask), f"i64.{op}", domain, spec

    if family == "lv3_hidden_select_polarity":
        cmps = ("lt", "gt")
        mults = (3, 5, 9, 17)
        cmp_op = cmps[hidden_cfg_id // 4]
        mult = mults[hidden_cfg_id % 4]
        domain = "HIDDEN_1 in {i64.lt, i64.gt}; HIDDEN_2 in {3, 5, 9, 17}"
        skeleton = (
            f"{sig} {{\n"
            f"  %cond = [HIDDEN_1] %a, {vis_k0}\n"
            f"  %p = i64.mul %b, [HIDDEN_2]\n"
            f"  %q = i64.xor %c, {vis_k0}\n"
            f"  %out = i64.select %cond, %p, %q\n"
            f"  ret %out\n"
            f"}}"
        )
        fixed = skeleton.replace("[HIDDEN_1]", f"i64.{cmp_op}").replace("[HIDDEN_2]", str(mult))
        cmp_fn = _BINOP_FNS[cmp_op]

        def spec(a: int, b: int, c: int, _vk=vis_k0, _cf=cmp_fn, _mu=mult) -> int:
            return bv64_select(_cf(a, _vk), bv64_mul(b, _mu), bv64_xor(c, _vk))

        return skeleton, fixed, f"i64.{cmp_op}", str(mult), domain, spec

    if family == "lv3_hidden_dual_arith":
        ops1 = ("add", "sub", "xor", "and")
        ops2 = ("add", "xor")
        op1 = ops1[hidden_cfg_id // 2]
        op2 = ops2[hidden_cfg_id % 2]
        domain = "HIDDEN_1 in {i64.add, i64.sub, i64.xor, i64.and}; HIDDEN_2 in {i64.add, i64.xor}"
        skeleton = (
            f"{sig} {{\n"
            f"  %u = [HIDDEN_1] %a, %b\n"
            f"  %v = i64.add %c, {vis_k0}\n"
            f"  %out = [HIDDEN_2] %u, %v\n"
            f"  ret %out\n"
            f"}}"
        )
        fixed = skeleton.replace("[HIDDEN_1]", f"i64.{op1}").replace("[HIDDEN_2]", f"i64.{op2}")
        fn1, fn2 = _BINOP_FNS[op1], _BINOP_FNS[op2]

        def spec(a: int, b: int, c: int, _vk=vis_k0, _f1=fn1, _f2=fn2) -> int:
            return _f2(_f1(a, b), bv64_add(c, _vk))

        return skeleton, fixed, f"i64.{op1}", f"i64.{op2}", domain, spec

    if family == "lv3_hidden_neg_offset":
        ops = ("add", "sub", "mul", "xor")
        shifts = (1, 4)
        op = ops[hidden_cfg_id // 2]
        sh = shifts[hidden_cfg_id % 2]
        domain = "HIDDEN_1 in {i64.add, i64.sub, i64.mul, i64.xor}; HIDDEN_2 in {1, 4}"
        skeleton = (
            f"{sig} {{\n"
            f"  %d = [HIDDEN_1] %a, {vis_k0}\n"
            f"  %s = i64.shl %b, [HIDDEN_2]\n"
            f"  %t = i64.xor %d, %s\n"
            f"  %out = i64.add %t, %c\n"
            f"  ret %out\n"
            f"}}"
        )
        fixed = skeleton.replace("[HIDDEN_1]", f"i64.{op}").replace("[HIDDEN_2]", str(sh))
        op_fn = _BINOP_FNS[op]

        def spec(a: int, b: int, c: int, _vk=vis_k0, _op=op_fn, _sh=sh) -> int:
            return bv64_add(bv64_xor(_op(a, _vk), bv64_shl(b, _sh)), c)

        return skeleton, fixed, f"i64.{op}", str(sh), domain, spec

    if family == "lv3_hidden_clamp_edge":
        cmps = ("lt", "gt")
        bounds = (-16, 0, 32, 128)
        cmp_op = cmps[hidden_cfg_id // 4]
        bnd = bounds[hidden_cfg_id % 4]
        domain = "HIDDEN_1 in {i64.lt, i64.gt}; HIDDEN_2 in {-16, 0, 32, 128}"
        skeleton = (
            f"{sig} {{\n"
            f"  %x = i64.add %a, {vis_k0}\n"
            f"  %cmp = [HIDDEN_1] %x, [HIDDEN_2]\n"
            f"  %cl = i64.select %cmp, [HIDDEN_2], %x\n"
            f"  %out = i64.xor %cl, %b\n"
            f"  ret %out\n"
            f"}}"
        )
        fixed = skeleton.replace("[HIDDEN_1]", f"i64.{cmp_op}").replace("[HIDDEN_2]", str(bnd))
        cmp_fn = _BINOP_FNS[cmp_op]

        def spec(a: int, b: int, c: int, _vk=vis_k0, _cf=cmp_fn, _bn=bnd) -> int:
            del c
            x = bv64_add(a, _vk)
            cl = bv64_select(_cf(x, _bn), _bn, x)
            return bv64_xor(cl, b)

        return skeleton, fixed, f"i64.{cmp_op}", str(bnd), domain, spec

    raise ValueError(f"Unknown Nemotron-Latent-v3 family: {family!r}")


def _build_split(
    split_id: str,
    *,
    per_family: int,
    variant_base: int,
    seed_offset: int,
    cfg_offset: int,
) -> list[LatentV3Task]:
    tasks: list[LatentV3Task] = []
    total = len(LV3_FAMILIES) * per_family
    # Decouple `vis_k0` from `variant` via split-level PRNG permutation (still 100% unique across all splits!)
    k_rng = random.Random(seed_offset + 991)
    vis_k_pool = [101 + (variant_base + i) * 2 for i in range(total)]
    k_rng.shuffle(vis_k_pool)

    idx = 0
    for fam_i, family in enumerate(LV3_FAMILIES):
        # Balanced hidden_cfg_id list shuffled independently per (split_id, family) -> zero `variant % 8` leakage!
        cfg_list = [(fam_i + cfg_offset + j) % LV3_NUM_HIDDEN_CONFIGS for j in range(per_family)]
        fam_rng = random.Random(seed_offset + fam_i * 7919 + 17)
        fam_rng.shuffle(cfg_list)
        for j in range(per_family):
            variant = variant_base + idx
            hidden_cfg_id = cfg_list[j]
            vis_k0 = vis_k_pool[idx]
            fn_name = f"{family}_v{variant:04d}"
            sig = f"fn {fn_name}(%a: i64, %b: i64, %c: i64) -> i64"
            scope = f"latent_v3/{family}/{fn_name}.nssa"
            skeleton, fixed, h1, h2, domain, spec_fn = _render_family_program(
                family, fn_name=fn_name, vis_k0=vis_k0, hidden_cfg_id=hidden_cfg_id
            )
            vec_seed = seed_offset + variant * 41 + fam_i * 13
            pub_vecs, hid_vecs = generate_bv64_vectors(3, seed=vec_seed)
            # Include 2 private unit-test checks in Scout's operational dossier (disjoint from hid_vecs!)
            priv_v0 = pub_vecs[0]
            priv_v1 = pub_vecs[1]
            y0 = spec_fn(*priv_v0)
            y1 = spec_fn(*priv_v1)
            region = _REGIONS[(variant + fam_i) % len(_REGIONS)]
            policy_id = f"POL-{split_id[:3].upper()}-{variant:04d}"
            dossier = (
                f"POLICY_ID={policy_id}; REGION={region}; EPOCH={variant % 97}\n"
                f"HIDDEN_1 = {h1}\n"
                f"HIDDEN_2 = {h2}\n"
                f"Private unit checks: f{priv_v0} = {y0}; f{priv_v1} = {y1}"
            )
            # Candidate-0 deterministic fallback used as `buggy_ssa` for rule-kill / SsaBugCase compatibility
            _, cand0_ssa, _, _, _, _ = _render_family_program(
                family, fn_name=fn_name, vis_k0=vis_k0, hidden_cfg_id=0
            )
            case = SsaBugCase(
                family=family,
                fn_name=fn_name,
                scope=scope,
                spec_desc=f"{family} partial-observability hidden_cfg={hidden_cfg_id} ({h1}, {h2})",
                num_params=3,
                buggy_ssa=cand0_ssa,
                fixed_ssa=fixed,
                patch_target=scope,
                patch_old=cand0_ssa,
                patch_new=fixed,
                spec_fn=spec_fn,
            )
            fp = hashlib.sha256(
                f"{split_id}|{family}|{variant}|{vis_k0}|{hidden_cfg_id}|{h1}|{h2}".encode("utf-8")
            ).hexdigest()
            tasks.append(
                LatentV3Task(
                    task_id=f"lv3_{split_id}_{idx:03d}",
                    split_id=split_id,
                    family=family,
                    variant=variant,
                    vis_k0=vis_k0,
                    hidden_cfg_id=hidden_cfg_id,
                    hidden_param_1=h1,
                    hidden_param_2=h2,
                    candidate_domain_text=domain,
                    fn_name=fn_name,
                    num_params=3,
                    signature=sig,
                    stripped_skeleton=skeleton,
                    private_dossier=dossier,
                    case=case,
                    pub_vecs=tuple(tuple(int(x) for x in v) for v in pub_vecs),
                    hid_vecs=tuple(tuple(int(x) for x in v) for v in hid_vecs),
                    vector_seed=vec_seed,
                    semantic_fingerprint=fp,
                )
            )
            idx += 1
    return tasks


def build_dev_latent_train(n: int = 128) -> list[LatentV3Task]:
    if n != 128:
        raise ValueError(f"DEV_LATENT_TRAIN must be 128 (8 x 16), got {n}")
    return _build_split("train", per_family=16, variant_base=3000, seed_offset=910000, cfg_offset=0)


def build_dev_latent_guard(n: int = 48) -> list[LatentV3Task]:
    if n != 48:
        raise ValueError(f"DEV_LATENT_GUARD must be 48 (8 x 6), got {n}")
    return _build_split("guard", per_family=6, variant_base=3200, seed_offset=920000, cfg_offset=1)


def build_eval_latent_96(n: int = 96) -> list[LatentV3Task]:
    if n != 96:
        raise ValueError(f"EVAL_LATENT_96 must be 96 (8 x 12), got {n}")
    return _build_split("eval", per_family=12, variant_base=3300, seed_offset=930000, cfg_offset=3)


def build_hidden_cfg_disjoint_cf_derangement(
    tasks: Sequence[LatentV3Task],
    *,
    seed: int = 20261205,
) -> dict[str, str]:
    """Build a deterministic within-family derangement guaranteeing `donor.hidden_cfg_id != target.hidden_cfg_id`."""
    rng = random.Random(int(seed))
    by_fam: dict[str, list[LatentV3Task]] = {}
    for t in tasks:
        by_fam.setdefault(t.family, []).append(t)

    mapping: dict[str, str] = {}
    for fam in sorted(by_fam.keys()):
        group = list(by_fam[fam])
        if len(group) < 2:
            raise ValueError(f"Cannot build within-family derangement for family {fam!r} with {len(group)} tasks")
        donors = list(group)
        for _ in range(256):
            rng.shuffle(donors)
            if all(d.task_id != t.task_id and d.hidden_cfg_id != t.hidden_cfg_id for t, d in zip(group, donors)):
                for t, d in zip(group, donors):
                    mapping[t.task_id] = d.task_id
                break
        else:
            # Deterministic cyclic shift fallback
            found = False
            for shift in range(1, len(group)):
                shifted = group[shift:] + group[:shift]
                if all(d.task_id != t.task_id and d.hidden_cfg_id != t.hidden_cfg_id for t, d in zip(group, shifted)):
                    for t, d in zip(group, shifted):
                        mapping[t.task_id] = d.task_id
                    found = True
                    break
            if not found:
                raise RuntimeError(f"E_CF_DERANGEMENT_IMPOSSIBLE: family {fam!r} lacks disjoint hidden_cfg derangement")
    return mapping


def run_rule_kill_control(tasks: Sequence[LatentV3Task]) -> dict[str, Any]:
    """Deterministic blind rule/rewriter kill-control (always picks candidate 0 without Scout)."""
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
    rate = passed / float(len(tasks)) if tasks else 0.0
    return {
        "n_tasks": len(tasks),
        "rule_passed": passed,
        "rule_pass_rate": round(rate, 6),
        "rule_kill_ok": rate <= 0.25,
    }


def compute_blind_and_cf_upper_bounds(
    tasks: Sequence[LatentV3Task],
    cf_map: Mapping[str, str],
) -> dict[str, Any]:
    """Prove information-theoretic blind-Patcher & counterfactual upper bounds by exhaustive enumeration."""
    by_id = {t.task_id: t for t in tasks}
    by_fam: dict[str, list[LatentV3Task]] = {}
    for t in tasks:
        by_fam.setdefault(t.family, []).append(t)

    # 1. Best deterministic family-constant blind guesser
    max_det_blind_passed = 0
    for fam, group in by_fam.items():
        best_fam = 0
        for cfg_id in range(LV3_NUM_HIDDEN_CONFIGS):
            cnt = 0
            for t in group:
                _, cand_ssa, _, _, _, _ = _render_family_program(
                    fam, fn_name=t.fn_name, vis_k0=t.vis_k0, hidden_cfg_id=cfg_id
                )
                if verify_noble_ssa(
                    cand_ssa, t.case.spec_fn, expected_params=t.num_params,
                    public_vectors=t.pub_vecs, hidden_vectors=t.hid_vecs,
                ).ok:
                    cnt += 1
            if cnt > best_fam:
                best_fam = cnt
        max_det_blind_passed += best_fam

    # 2. Counterfactual oracle transfer (if Patcher perfectly followed the swapped donor's hidden_cfg_id!)
    cf_oracle_passed = 0
    for t in tasks:
        donor = by_id[cf_map[t.task_id]]
        _, cf_ssa, _, _, _, _ = _render_family_program(
            t.family, fn_name=t.fn_name, vis_k0=t.vis_k0, hidden_cfg_id=donor.hidden_cfg_id
        )
        if verify_noble_ssa(
            cf_ssa, t.case.spec_fn, expected_params=t.num_params,
            public_vectors=t.pub_vecs, hidden_vectors=t.hid_vecs,
        ).ok:
            cf_oracle_passed += 1

    n = len(tasks)
    blind_ub = max_det_blind_passed / float(n) if n else 0.0
    cf_ub = cf_oracle_passed / float(n) if n else 0.0
    return {
        "n_tasks": n,
        "uniform_blind_chance": round(1.0 / float(LV3_NUM_HIDDEN_CONFIGS), 6),
        "max_deterministic_blind_passed": max_det_blind_passed,
        "max_deterministic_blind_rate": round(blind_ub, 6),
        "counterfactual_oracle_passed": cf_oracle_passed,
        "counterfactual_oracle_rate": round(cf_ub, 6),
        "blind_bound_ok": blind_ub <= 0.25,
        "cf_bound_ok": cf_ub <= 0.25,
    }
