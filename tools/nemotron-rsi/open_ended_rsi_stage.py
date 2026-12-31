#!/usr/bin/env python3
"""Atomic single-node CLI adapters for Open-Ended Cross-Run RSI (`workflows/open_ended_rsi_epoch.ncl`).

Every multi-stage workflow edge (`Condition`, `Merge`, `data-lab`, `environment-lab`) is
orchestrated by Lattice (`workflows/open_ended_rsi_epoch.ncl`). This module provides ONLY
thin, atomic single-stage compute nodes operating on `ChampionState` (`G_0 -> G_1 -> G_2 -> G_t -> G_{t+1}`).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import random
import shlex
import subprocess
import sys
import time
from typing import Any, Mapping, Sequence

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import iroh_ca_mesh as icm  # noqa: E402
import live_fork_rsi_runner as lfr  # noqa: E402
import meta_rsi_core as mrc  # noqa: E402
import noble_ca_bridge as nca  # noqa: E402
import noble_v3_tasks as nv3  # noqa: E402
import open_ended_frontier as oef  # noqa: E402
import open_ended_lineage as oel  # noqa: E402
import open_ended_multidomain as oem  # noqa: E402
import routed_skill_router as rsr  # noqa: E402
import routed_skill_v4_stage as v4  # noqa: E402
import routed_skill_v4_tasks as t4  # noqa: E402
import sleep_scale_stage as sss  # noqa: E402
import sleep_scale_tasks as sst  # noqa: E402
import vllm_hot_lora as vhl  # noqa: E402


REPO_ROOT = _THIS_DIR.parents[1]
DEFAULT_NOBLE_BIN = str(Path.home() / ".local" / "bin" / "noble-rust-to-nssa")
DEFAULT_ENVLAB_BIN = str(Path.home() / ".local" / "bin" / "environment-lab")
DEFAULT_STATE_PATH = REPO_ROOT / "data" / "evidence" / "open_ended_rsi" / "champion_state.json"
DEFAULT_OPEN_ENDED_MAX_TOKENS = 8192


def resolve_open_ended_max_tokens(override: int | None = None) -> int:
    """Single source of truth for unified decode/eval cap across propose, search, eval, memo, and lockbox."""
    if override is not None and int(override) > 0:
        return int(override)
    env_val = os.environ.get("RSI_OPEN_ENDED_MAX_TOKENS", "").strip()
    if env_val.isdigit() and int(env_val) > 0:
        return int(env_val)
    return DEFAULT_OPEN_ENDED_MAX_TOKENS


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(r, sort_keys=True, ensure_ascii=True) for r in rows]
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    out: list[dict[str, Any]] = []
    for ln in path.read_text(encoding="utf-8").splitlines():
        s = ln.strip()
        if s:
            out.append(json.loads(s))
    return out


def _publish_file_to_ca_if_available(path: Path) -> dict[str, Any] | None:
    """Persist an immutable artifact in the Noble Mantle CA Store (`snix`) when `rsi-noble-ca` is installed."""
    if not path.is_file() or not nca.discover_rsi_noble_ca_bin():
        return None
    return nca.put_file(path)


def _pair_codes_from_bools(cand: Sequence[bool], base: Sequence[bool]) -> list[int]:
    """Encode paired outcomes for `rsi_paired_gate` (bit0=base_pass, bit1=cand_pass)."""
    return [((1 if b else 0) | ((1 if c else 0) << 1)) for c, b in zip(cand, base)]


def _load_active_meta_sandbox(
    ws: Path,
    *,
    current_meta_generation: int = -1,
    prefer_epoch_start: bool = False,
) -> mrc.MetaProgramSandbox:
    """Resolve the active `MetaImproverProgram`.

    When `prefer_epoch_start=True` (used by overlapped v2 Branch A stages so concurrent Branch B
    `eval-and-gate-meta` writing `ws/active_meta_program.py` can NEVER race mid-epoch), reads the
    immutable `ws/epoch_start_meta_program.py` materialized by `plan-epoch` from `ChampionState_t`.
    Otherwise prefers this epoch's validated `ws/active_meta_program.py`, falling back to
    `ws/epoch_start_meta_program.py`, the CA hot-swap slot, and finally `DEFAULT_META_PROGRAM_SOURCE`.
    """
    start_p = ws / "epoch_start_meta_program.py"
    active_p = ws / "active_meta_program.py"
    if prefer_epoch_start and start_p.is_file():
        return mrc.MetaProgramSandbox(start_p.read_text(encoding="utf-8"))
    if active_p.is_file():
        return mrc.MetaProgramSandbox(active_p.read_text(encoding="utf-8"))
    if start_p.is_file():
        return mrc.MetaProgramSandbox(start_p.read_text(encoding="utf-8"))
    try:
        hs = icm.CaMetaHotSwapRegistry()
        resolved = hs.resolve_if_newer(current_generation=current_meta_generation)
        if resolved is not None:
            hs_src, _hs_slot = resolved
            return mrc.MetaProgramSandbox(hs_src)
    except Exception:  # noqa: BLE001
        pass
    return mrc.MetaProgramSandbox(mrc.DEFAULT_META_PROGRAM_SOURCE)


def _weighted_domain_schedule(
    policy: oel.PolicyGenome,
    *,
    count: int,
    seed: int,
) -> list[str]:
    rng = random.Random(seed)
    doms = [d for d, _ in policy.domain_weights]
    wts = [w for _, w in policy.domain_weights]
    return rng.choices(doms, weights=wts, k=max(1, int(count)))


def cmd_bootstrap_from_v4(args: argparse.Namespace) -> int:
    v4_ws = Path(args.v4_ws).resolve()
    state_path = Path(args.state_path).resolve()
    anchor_dir = state_path.parent / "anchors"
    anchor_dir.mkdir(parents=True, exist_ok=True)

    # Materialize deterministic disjoint Noble v3 Tier-1 & Tier-2 rolling anchor suites
    # (100% disjoint seed 2028990001 — zero VAL/EVAL inspection of v4!)
    anchors: list[oel.AnchorSuiteRef] = []
    confirm = json.loads((v4_ws / "stage_b_eval_confirm.json").read_text(encoding="utf-8"))
    anchor_corpus = t4.build_routed_skill_v4_corpus(
        base_seed=2028990001,
        prior_manifests=(),
        tier1_families=nv3.NOBLE_T1_FAMILIES,
        tier2_families=nv3.NOBLE_T2_FAMILIES,
        g1_per_family=2,
        g2_per_family=2,
        cg1_per_family=2,
        cg2_per_family=2,
        guard_per_family=2,
        eval_t2_per_family=2,
    )
    for tasks_seq, suite_id, origin_gen, base_split in (
        (anchor_corpus.eval_tier1_16[:8], "anchor_gen1_tier1", 1, "eval_tier1_16"),
        (anchor_corpus.eval_tier2_48[:8], "anchor_gen2_tier2", 2, "eval_tier2_48"),
    ):
        dst = anchor_dir / f"{suite_id}.jsonl"
        rows = [
            {
                "task_id": t.task_id,
                "family": t.family,
                "fn_name": t.fn_name,
                "spec": t.format_prompt(),
                "prompt": t.format_prompt(),
                "require_ct": bool(t.noble_spec.require_ct),
                "require_pre_count": int(t.noble_spec.require_pre_count),
                "public_cases": list(t.noble_spec.cases_json[:2]),
                "hidden_cases": list(t.noble_spec.cases_json),
            }
            for t in tasks_seq
        ]
        _write_jsonl(dst, rows)
        sp_stats = (confirm.get(base_split) or {}).get("G2") or {}
        base_rate = float(sp_stats.get("pass_rate", 0.0))
        anchors.append(
            oel.AnchorSuiteRef(
                suite_id=suite_id,
                origin_generation=origin_gen,
                tasks_path=str(dst),
                tasks_sha256=oel.sha256_file(dst),
                baseline_pass_count=int(round(base_rate * len(rows))),
                total_tasks=len(rows),
            )
        )

    # Collect all prior DEV/manifest files from v4_ws (top-level *_manifest.jsonl)
    exposed: list[str] = []
    for p in sorted(v4_ws.glob("*_manifest.jsonl")):
        exposed.append(str(p.resolve()))
    for extra in args.prior_exposed or []:
        if Path(extra).is_file():
            exposed.append(str(Path(extra).resolve()))

    st = oel.bootstrap_champion_state_from_v4_run(
        v4_ws=v4_ws,
        out_state_path=state_path,
        epoch_id=str(args.epoch_id),
        remote_adapters_base=str(args.remote_adapters_base),
        exposed_spec_manifests=tuple(dict.fromkeys(exposed)),
        anchor_suites=tuple(anchors),
    )
    print(
        json.dumps(
            {
                "status": "BOOTSTRAPPED",
                "generation": st.generation,
                "epoch_id": st.epoch_id,
                "router_k": st.router_k,
                "adapters": len(st.adapter_registry),
                "anchors": len(st.anchor_suites),
                "state_sha256": st.state_sha256,
            }
        )
    )
    return 0


def cmd_plan_epoch(args: argparse.Namespace) -> int:
    state_path = Path(args.state_path).resolve()
    ws = Path(args.ws).resolve()
    ws.mkdir(parents=True, exist_ok=True)
    st = oel.ChampionState.load(state_path, verify_files=True)
    next_gen = st.generation + 1
    epoch_index = len(st.history) + 1
    epoch_id = f"epoch_{epoch_index:03d}_g{next_gen}"

    # Materialize combined prior-exposed JSONL and held-out anchor JSONL for `data-lab audit-frontier-novelty`
    prior_rows: list[dict[str, Any]] = []
    for mp in st.exposed_spec_manifests:
        for r in _read_jsonl(Path(mp)):
            spec_txt = r.get("spec") or r.get("prompt") or r.get("normalized_parent") or ""
            if spec_txt:
                prior_rows.append(
                    {
                        "task_id": str(r.get("task_id") or r.get("id") or f"prior_{len(prior_rows)}"),
                        "family": str(r.get("family") or "prior"),
                        "spec": str(spec_txt),
                    }
                )
    heldout_rows: list[dict[str, Any]] = []
    for anc in st.anchor_suites:
        for r in _read_jsonl(Path(anc.tasks_path)):
            spec_txt = r.get("spec") or r.get("prompt") or r.get("normalized_parent") or ""
            if spec_txt:
                heldout_rows.append(
                    {
                        "task_id": str(r.get("task_id") or f"{anc.suite_id}_{len(heldout_rows)}"),
                        "family": anc.suite_id,
                        "spec": str(spec_txt),
                    }
                )

    prior_path = ws / "prior_exposed_specs.jsonl"
    heldout_path = ws / "heldout_anchor_specs.jsonl"
    _write_jsonl(prior_path, prior_rows)
    _write_jsonl(heldout_path, heldout_rows)

    # Materialize immutable epoch-start `M_t` snapshot from `ChampionState_t.meta_program_blake3`
    # so overlapped 3-Spark v2 stages (`propose-frontier`, `search-frontier`, `train-epoch`) are
    # 100% pinned to `M_t` and immune to concurrent Branch B `eval-and-gate-meta` promotions!
    epoch_start_meta_path = ws / "epoch_start_meta_program.py"
    meta_seeded = False
    if st.meta_program_blake3 and nca.discover_rsi_noble_ca_bin():
        try:
            nca.get_file(st.meta_program_blake3, epoch_start_meta_path)
            mrc.MetaProgramSandbox(epoch_start_meta_path.read_text(encoding="utf-8")).run_self_test_battery()
            meta_seeded = True
        except Exception:  # noqa: BLE001
            meta_seeded = False
    if not meta_seeded:
        epoch_start_meta_path.write_text(mrc.DEFAULT_META_PROGRAM_SOURCE.strip() + "\n", encoding="utf-8")

    plan = {
        "epoch_index": epoch_index,
        "epoch_id": epoch_id,
        "parent_generation": st.generation,
        "candidate_generation": next_gen,
        "parent_state_sha256": st.state_sha256,
        "base_model_id": st.base_model_id,
        "router_path": st.router_path,
        "router_k": st.router_k,
        "lockbox_epoch": st.lockbox_epoch_next,
        "policy_genome": st.policy_genome.to_dict(),
        "prior_exposed_path": str(prior_path),
        "heldout_anchor_path": str(heldout_path),
        "prior_exposed_count": len(prior_rows),
        "heldout_anchor_count": len(heldout_rows),
        "planned_at_utc": _utc_now(),
    }
    _write_json(ws / "epoch_plan.json", plan)
    rem_home = os.environ.get("RSI_REMOTE_HOME", str(Path.home())).rstrip("/")
    bdir = os.environ.get("RSI_BASE_MODEL_DIR", f"{rem_home}/models/nemotron-3.5-lightning-30b-a3b-bf16")
    run_cfg: dict[str, Any] = {
        "remote_tag": f"open_ended_{epoch_id}",
        "base_model_id": st.base_model_id,
        "base_model_dir": bdir,
        "model_arch": "nemotron_moe_surgical",
        "hot_lora_parent": True,
        "max_tokens": resolve_open_ended_max_tokens(),
    }
    peer_ep = os.environ.get("RSI_PEER_ENDPOINT", "").strip()
    peer_host = os.environ.get("RSI_PEER_HOST", "").strip()
    if peer_ep and peer_host:
        run_cfg["peer_endpoint"] = peer_ep
        run_cfg["peer_host"] = peer_host
    _write_json(ws / "run_config.json", run_cfg)
    print(json.dumps(plan))
    return 0


def _python_variant_to_frontier_row(v: oem.PythonAlgoTask, *, epoch_index: int) -> dict[str, Any]:
    """Normalize a verified `PythonAlgoTask` into the unified `VerifiedFrontierTask`-compatible row schema."""
    d = v.to_dict()
    cases = list(v.cases_json)
    d.update(
        {
            "epoch_index": int(epoch_index),
            "fn_name": "solve",
            "signature": "def solve(data, param_a, param_b) -> int",
            "require_ct": False,
            "require_pre_count": 0,
            "public_cases": cases[:3],
            "hidden_cases": cases,
            "ref_code_sha256": v.source_sha256,
            "spec_sha256": hashlib.sha256(v.spec.encode("utf-8")).hexdigest(),
        }
    )
    return d


def _triage_greedy_seed(epoch_idx: int, task_id: str) -> int:
    """Deterministic per-task greedy Turn-0 seed shared by S2 triage and V4 search reuse."""
    digest = hashlib.sha256(f"t0:{int(epoch_idx)}:{str(task_id)}".encode("utf-8")).hexdigest()
    return int(digest[:8], 16) % 2_000_000_000


def cmd_propose_frontier(args: argparse.Namespace) -> int:
    ws = Path(args.ws).resolve()
    plan = json.loads((ws / "epoch_plan.json").read_text(encoding="utf-8"))
    policy = oel.PolicyGenome.from_dict(plan["policy_genome"])
    epoch_idx = int(plan["epoch_index"])
    n_attempts = int(args.attempts)
    multidomain = bool(getattr(args, "multidomain", False))
    seed = int(args.seed) + epoch_idx * 9973
    _mode_100x_v6_prop = os.environ.get("RSI_100X_V6", "0").strip() == "1"
    _mode_100x_v5_prop = os.environ.get("RSI_100X_V5", "0").strip() == "1" or _mode_100x_v6_prop
    _mode_100x_v4_prop = os.environ.get("RSI_100X_V4", "0").strip() == "1" or _mode_100x_v5_prop
    _mode_100x_v3_prop = os.environ.get("RSI_100X_V3", "0").strip() == "1" or _mode_100x_v4_prop
    _mode_100x_v2_prop = os.environ.get("RSI_100X_V2", "0").strip() == "1" or _mode_100x_v3_prop
    meta_sb = _load_active_meta_sandbox(ws, prefer_epoch_start=_mode_100x_v2_prop)
    _prop_domains = [d for d, _ in policy.domain_weights]
    _prop_domain_weights = {d: w for d, w in policy.domain_weights}
    _prop_frontier_temp = float(policy.frontier_temp)
    if _mode_100x_v6_prop:
        import v6_adaptive_frontier as v6af

        _prop_domain_weights = v6af.compute_dev_domain_weights(
            ws.parent,
            allowed_domains=_prop_domains,
            exclude_epoch=ws.name,
        )
        _prop_frontier_temp = v6af.resolve_v6_frontier_temp(
            _prop_frontier_temp,
            v6_enabled=True,
        )
    strategy_plan = meta_sb.propose_frontier_strategy(
        {
            "domains": _prop_domains,
            "domain_weights": _prop_domain_weights,
            "attempts": n_attempts,
            "frontier_temp": _prop_frontier_temp,
            "epoch_index": epoch_idx,
        }
    )

    verified: list[dict[str, Any]] = []
    reject_stats: dict[str, int] = {}
    t0 = time.perf_counter()
    target_verified = max(int(args.min_verified) + 12, 20) if n_attempts >= 40 else max(int(args.min_verified) + 4, 12)
    ca_avail = bool(nca.discover_rsi_noble_ca_bin())
    _bs_raw = os.environ.get("RSI_PROPOSE_BATCH_SIZE", "").strip()
    batch_size = max(2, min(24, int(_bs_raw))) if _bs_raw.isdigit() else (12 if _mode_100x_v2_prop else 6)

    # Phase 3 (Iroh CA Store Frontier Gossip Pool): pull pre-verified zero-overlap families
    # produced by Google Colab Pro GPUs or peer Sparks in < 1s before spending Spark GPU time!
    ca_pool_consumed = 0
    try:
        prior_excl: set[str] = set()
        for excl_key in ("prior_exposed_path", "heldout_anchor_path"):
            ep_path = Path(str(plan.get(excl_key, "")))
            if ep_path.is_file():
                for pr in _read_jsonl(ep_path):
                    sp_t = str(pr.get("spec") or pr.get("prompt") or "").strip()
                    if sp_t:
                        prior_excl.add(hashlib.sha256(sp_t.encode("utf-8")).hexdigest())
        pool = icm.CaFrontierGossipPool()
        pooled = pool.consume_unseen_families(
            epoch_id=str(plan["epoch_id"]),
            excluded_spec_sha256s=prior_excl,
            max_noble=8,
            max_python=8 if multidomain else 0,
            mark_consumed=True,
        )
        for pf in pooled:
            # Fail-closed normalize epoch_index & add to verified queue
            pf_copy = dict(pf)
            pf_copy["epoch_index"] = epoch_idx
            verified.append(pf_copy)
            ca_pool_consumed += 1
    except Exception:  # noqa: BLE001
        pass

    if _mode_100x_v3_prop or os.environ.get("RSI_PROPOSE_MAX_TOKENS", "").strip():
        import shift_left_verifier as slv

        propose_max_tok = slv.resolve_proposal_max_tokens()
    else:
        propose_max_tok = resolve_open_ended_max_tokens()
    propose_endpoints = [str(args.endpoint)]
    peer_ep_env = os.environ.get("RSI_PEER_ENDPOINT", "").strip()
    if peer_ep_env and peer_ep_env != str(args.endpoint):
        propose_endpoints.append(peer_ep_env)

    _mode_100x_cb = os.environ.get("RSI_100X_MODE", "0").strip() == "1"
    _use_breaker = (
        os.environ.get("RSI_PROPOSER_CIRCUIT_BREAKER", "1" if _mode_100x_cb else "0").strip() == "1"
    )
    breaker_state: dict[str, Any] = {"tripped": False, "tripped_at_attempt": None}
    prop_vpool: Any = None
    if _mode_100x_v5_prop:
        import shift_left_verifier as slv_pv

        _pvp_w = max(2, min(8, int(os.environ.get("RSI_NOBLE_VERIFIER_POOL_WORKERS", "8").strip() or "8")))
        prop_vpool = slv_pv.ThreadSafeNobleVerifierPool(noble_bin=Path(str(args.noble_bin)), max_workers=_pvp_w)

    def _run_one_attempt(item: tuple[int, Mapping[str, Any]]) -> tuple[int, dict[str, Any] | None, str | None]:
        idx, step = item
        ep_cur = propose_endpoints[idx % len(propose_endpoints)]
        step_temp = float(step.get("temperature", policy.frontier_temp))

        # Domain 2 (Verified Algorithmic Python Parameterized Skill Families) on 40% of attempts when `--multidomain`
        if multidomain and (idx % 5 in (1, 3)):
            py_dom = oem.PY_ALGO_DOMAINS[idx % len(oem.PY_ALGO_DOMAINS)]
            py_prompt = oem.build_python_family_proposal_prompt(
                domain=py_dom, epoch_index=epoch_idx, attempt_idx=idx
            )
            try:
                gen = sss._vllm_generate(
                    ep_cur,
                    str(plan["base_model_id"]),
                    py_prompt,
                    temperature=step_temp,
                    max_tokens=propose_max_tok,
                    seed=seed + idx * 31,
                )
                raw_text = gen.text
            except Exception as exc:  # noqa: BLE001
                return idx, None, f"E_VLLM:{type(exc).__name__}"
            fam_id = f"pyfam_ep{epoch_idx:03d}_{idx:03d}_{py_dom[3:10]}"
            variants, err = oem.parse_and_expand_python_family(
                raw_text, domain=py_dom, family_id=fam_id, seed=seed + idx * 31, n_variants=7
            )
            if not variants:
                # 1-turn verifier-guided repair for Python family proposal
                fix_py = (
                    f"{py_prompt}\n\nPrevious proposal failed Python sandbox verifier: {err}\n"
                    "Fix the exact error so `solve(data, param_a, param_b)` passes AST checks, returns non-trivial "
                    "distinct integers depending on `data`, `param_a`, and `param_b`, and emit `SPEC:` + ONE ```python block."
                )
                try:
                    gen2 = sss._vllm_generate(
                        ep_cur,
                        str(plan["base_model_id"]),
                        fix_py,
                        temperature=min(1.15, step_temp + 0.05),
                        max_tokens=propose_max_tok,
                        seed=seed + idx * 31 + 7,
                    )
                    variants, err = oem.parse_and_expand_python_family(
                        gen2.text, domain=py_dom, family_id=fam_id, seed=seed + idx * 31 + 7, n_variants=7
                    )
                except Exception:  # noqa: BLE001
                    pass
            if not variants:
                return idx, None, err.split(":")[0]
            var_rows = [_python_variant_to_frontier_row(v, epoch_index=epoch_idx) for v in variants]
            rep = dict(var_rows[0])
            rep["family_variants"] = var_rows
            return idx, rep, None

        # Domain 1 (Noble v3 Rust-Subset Parameterized Skill Families — ALWAYS parameterized!)
        dom = str(step["domain"])
        dom_hint = oef.FRONTIER_DOMAIN_PROMPTS.get(dom, dom)
        # Balanced 1/3 compositional skill library, 1/3 single-pass Tier-3, 1/3 classic domain prompt
        # when RSI_100X_MODE=1 so every 3-family frontier combines Goldilocks solvability with Tier-3 stacking!
        _mode_100x = os.environ.get("RSI_100X_MODE", "0").strip() == "1"
        _use_skill_lib = (
            os.environ.get("RSI_SKILL_LIBRARY_HINTS", "1" if _mode_100x else "0").strip() == "1"
        )
        comp_hint = ""
        if not breaker_state["tripped"]:
            if _mode_100x_v6_prop:
                import v6_adaptive_frontier as v6af

                tier_v6 = v6af.choose_v6_complexity_tier(idx)
                if tier_v6 == "skill_library":
                    import compositional_skill_lib as csl

                    comp_hint = csl.build_compositional_library_hint(dom, epoch_idx=epoch_idx)
                elif tier_v6 == "tier3_compositional" and os.environ.get("RSI_COMPOSITIONAL_TIER3", "1").strip() == "1":
                    comp_hint = oef.COMPOSITIONAL_TIER3_HINTS.get(dom, "")
                else:
                    # "clean_goldilocks": clean P_A/P_B parameterized Noble v3 without stacked Tier-3 essay
                    comp_hint = ""
            elif _use_skill_lib:
                if idx % 3 == 0:
                    import compositional_skill_lib as csl

                    comp_hint = csl.build_compositional_library_hint(dom, epoch_idx=epoch_idx)
                elif idx % 3 == 1 and os.environ.get("RSI_COMPOSITIONAL_TIER3", "1").strip() == "1":
                    comp_hint = oef.COMPOSITIONAL_TIER3_HINTS.get(dom, "")
            elif os.environ.get("RSI_COMPOSITIONAL_TIER3", "1").strip() == "1" and (idx % 2 == 0):
                comp_hint = oef.COMPOSITIONAL_TIER3_HINTS.get(dom, "")
        addendum = str(step.get("addendum", "")).strip()
        param_instruction = (
            "MANDATORY PARAMETERIZED SKILL FAMILY TEMPLATE: Your function body MUST start with these exact two "
            "parameter bindings (using your chosen non-trivial integer values) and genuinely use BOTH `P_A` and `P_B` "
            "in the computation:\n"
            "    let P_A: u64 = 19u64;\n"
            "    let P_B: u64 = 7u64;\n"
            "Mention `P_A` and `P_B` explicitly in `SPEC:` and build multi-step stateful arithmetic/bit-mixing."
        )
        v5_checklist = (
            "NOBLE V3 COMPILER CHECKLIST (strictly obey to compile on turn 1):\n"
            "- ONLY bounded `for i in 0u64..n` loops (NEVER `while` or `loop`).\n"
            "- NEVER `.wrapping_and()`, `.len()`, slices, arrays, structs, or `usize`.\n"
            "- NEVER right-shift `i64` directly; use `u64` bitwise/shift ops (`&`, `|`, `^`, `<<`, `>>`, `.wrapping_add`, `.wrapping_mul`).\n"
            "- Include explicit `/// @pre` precondition comments before `pub fn` and ensure outputs vary across inputs."
            if _mode_100x_v5_prop
            else ""
        )
        user_msg = (
            f"Epoch {epoch_idx} Frontier Proposal #{idx + 1} (domain: {dom}).\n"
            f"{dom_hint}\n"
            + (f"{comp_hint}\n" if comp_hint else "")
            + (f"{param_instruction}\n" if param_instruction else "")
            + (f"{v5_checklist}\n" if v5_checklist else "")
            + (f"{addendum}\n" if addendum else "")
            + f"Use unique function name prefix `noble_ep{epoch_idx}_{dom[:6]}_{idx:02d}_` and distinct algorithmic structure."
        )
        full_prompt = f"{oef.PROPOSER_SYSTEM_PROMPT}\n\n{user_msg}"
        try:
            gen = sss._vllm_generate(
                ep_cur,
                str(plan["base_model_id"]),
                full_prompt,
                temperature=step_temp,
                max_tokens=propose_max_tok,
                seed=seed + idx * 31,
            )
            raw_text = gen.text
        except Exception as exc:  # noqa: BLE001
            return idx, None, f"E_VLLM:{type(exc).__name__}"

        prop, p_err = oef.parse_noble_proposal(raw_text, domain=dom, seed=seed + idx * 31)
        vt: Any = None
        v_err = p_err
        winning_prop = prop
        task_id = ""
        if prop is not None:
            task_id = f"sp_ep{epoch_idx:03d}_{idx:03d}_{prop.fn_name[:24]}"
            vt, v_err = oef.verify_noble_proposal_with_compiler(
                prop,
                task_id=task_id,
                epoch_index=epoch_idx,
                noble_bin=str(args.noble_bin),
                verifier_pool=prop_vpool,
            )
        if vt is None:
            # 1-turn feedback self-repair for BOTH static parse lint (e.g. `while`/`loop`) AND compiler/trivial-output issues!
            fix_prompt = (
                f"{full_prompt}\n\nPrevious proposal failed Noble v3 verifier: {v_err}\n"
                "Fix the exact static-lint, compiler, or trivial-output issue (use ONLY bounded `for i in 0u64..n` loops, "
                "NEVER `while`/`loop`, NEVER `.len()`, ensure `/// @pre` contracts and outputs vary across >= 3 inputs) "
                "and emit ONLY concise `SPEC:` + one complete ```rust block."
            )
            try:
                gen2 = sss._vllm_generate(
                    ep_cur,
                    str(plan["base_model_id"]),
                    fix_prompt,
                    temperature=min(1.15, step_temp + 0.05),
                    max_tokens=propose_max_tok,
                    seed=seed + idx * 31 + 7,
                )
                prop2, p2_err = oef.parse_noble_proposal(gen2.text, domain=dom, seed=seed + idx * 31 + 7)
                if prop2 is not None:
                    task_id2 = f"sp_ep{epoch_idx:03d}_{idx:03d}_{prop2.fn_name[:24]}"
                    vt, v_err = oef.verify_noble_proposal_with_compiler(
                        prop2,
                        task_id=task_id2,
                        epoch_index=epoch_idx,
                        noble_bin=str(args.noble_bin),
                        verifier_pool=prop_vpool,
                    )
                    if vt is not None:
                        winning_prop = prop2
                else:
                    v_err = p2_err
            except Exception:  # noqa: BLE001
                pass
        if vt is None or winning_prop is None:
            return idx, None, v_err.split(":")[0]
        row = vt.to_dict()
        row["modality"] = "noble_v3"
        row["family_id"] = row["task_id"]
        row["ref_code_source"] = winning_prop.ref_code
        # Publish verified frontier kernel (.rs + transpiled .nssa + native ELF64 .so) into Noble Mantle CA Store
        if ca_avail:
            try:
                row["noble_ca_store"] = nca.transpile_and_publish_rust_kernel(
                    winning_prop.ref_code,
                    fn_name=vt.fn_name,
                    noble_bin=str(args.noble_bin),
                )
            except nca.NobleCaBridgeError as exc:
                row["noble_ca_store"] = {"error": exc.message[:200]}
        return idx, row, None

    import shift_left_verifier as slv_prop

    target_noble_verified = slv_prop.resolve_target_noble_verified(
        v4_enabled=_mode_100x_v4_prop, default_legacy=target_verified
    )
    scheduled = list(enumerate(strategy_plan[:n_attempts]))
    attempts_executed = 0
    try:
        for start in range(0, len(scheduled), batch_size):
            if slv_prop.should_stop_propose_loop(
                verified,
                target_noble=target_noble_verified,
                target_total=target_verified,
                multidomain=multidomain,
                v4_enabled=_mode_100x_v4_prop,
            ):
                break
            batch = scheduled[start : start + batch_size]
            attempts_executed += len(batch)
            with ThreadPoolExecutor(max_workers=min(batch_size, len(batch))) as pool:
                batch_out = sorted(pool.map(_run_one_attempt, batch), key=lambda x: x[0])
            for _idx, row, rej in batch_out:
                if row is not None:
                    verified.append(row)
                elif rej is not None:
                    reject_stats[rej] = reject_stats.get(rej, 0) + 1
            if _use_breaker and not breaker_state["tripped"]:
                import meta_tournament_bench as mtb

                local_verified = max(0, len(verified) - int(ca_pool_consumed))
                if mtb.should_trip_proposer_circuit_breaker(
                    attempts_done=attempts_executed,
                    verified_count=local_verified,
                    probe_window=12,
                    min_yield_rate=0.25,
                ):
                    breaker_state["tripped"] = True
                    breaker_state["tripped_at_attempt"] = attempts_executed
    finally:
        if prop_vpool is not None:
            prop_vpool.close()

    elapsed = round(time.perf_counter() - t0, 2)
    cand_path = ws / "proposed_frontier.jsonl"
    _write_jsonl(cand_path, verified)
    ca_cand_put = _publish_file_to_ca_if_available(cand_path)
    summary = {
        "epoch_index": epoch_idx,
        "multidomain": multidomain,
        "ca_pool_consumed": ca_pool_consumed,
        "attempts": attempts_executed,
        "attempts_budget": n_attempts,
        "compiler_verified": len(verified),
        "noble_families": sum(1 for v in verified if v.get("modality", "noble_v3") == "noble_v3"),
        "python_families": sum(1 for v in verified if v.get("modality") == "python_algo_verified"),
        "ca_nssa_published": sum(
            1 for v in verified if (v.get("noble_ca_store") or {}).get("nssa_published")
        ),
        "ca_elf_published": sum(
            1 for v in verified if (v.get("noble_ca_store") or {}).get("elf_published")
        ),
        "ca_proposed_frontier_blake3": (
            ca_cand_put["full_blob_blake3"] if ca_cand_put else None
        ),
        "reject_stats": reject_stats,
        "circuit_breaker_tripped": bool(breaker_state["tripped"]),
        "circuit_breaker_tripped_at": breaker_state["tripped_at_attempt"],
        "elapsed_secs": elapsed,
        "candidate_path": str(cand_path),
    }
    _write_json(ws / "propose_frontier_summary.json", summary)
    print(json.dumps(summary))
    if len(verified) < int(args.min_verified):
        raise oel.OpenEndedRsiError(
            "E_TOO_FEW_VERIFIED_PROPOSALS",
            f"Only {len(verified)}/{n_attempts} proposals passed verifier & anti-triviality gate (need >= {args.min_verified})",
        )
    return 0


def _order_domain_diverse(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Deterministically interleave frontier rows round-robin across distinct domains
    (preserving arrival order within each domain) so selecting `max_noble_fams` families
    spans maximum orthogonal Noble systems domains."""
    buckets: dict[str, list[dict[str, Any]]] = {}
    dom_order: list[str] = []
    for r in rows:
        d = str(r.get("domain") or "unknown")
        if d not in buckets:
            buckets[d] = []
            dom_order.append(d)
        buckets[d].append(dict(r))
    out: list[dict[str, Any]] = []
    idx = 0
    while True:
        added = False
        for d in dom_order:
            if idx < len(buckets[d]):
                out.append(buckets[d][idx])
                added = True
        if not added:
            break
        idx += 1
    return out


def cmd_expand_router_and_split(args: argparse.Namespace) -> int:
    """Filter novelty-accepted proposals using `data-lab audit-frontier-novelty` output,
    expand parameterized skill families into coherent disjoint DEV/EVAL/ANCHOR splits,
    and expand `UnsupervisedSkillRouter` (`K_t -> K_t + K_new`) with prior-safe slot margins."""
    ws = Path(args.ws).resolve()
    plan = json.loads((ws / "epoch_plan.json").read_text(encoding="utf-8"))
    novelty_res = json.loads((ws / "novelty_audit" / "results.json").read_text(encoding="utf-8"))
    if novelty_res.get("verdict") != "PASS":
        raise oel.OpenEndedRsiError("E_NOVELTY_FAIL_CLOSED", f"Novelty audit verdict: {novelty_res.get('verdict')}")
    accepted_ids = set(str(x) for x in novelty_res.get("accepted_task_ids", []))
    all_cands = _read_jsonl(ws / "proposed_frontier.jsonl")
    novel = _order_domain_diverse([c for c in all_cands if str(c.get("task_id")) in accepted_ids])
    if len(novel) < 8:
        raise oel.OpenEndedRsiError("E_TOO_FEW_NOVEL_TASKS", f"Only {len(novel)} novel frontier tasks (need >= 8)")

    # Expand coherent parameterized skill families (Noble P_A/P_B + Python algo) into disjoint DEV / EVAL / ANCHOR splits!
    noble_bin = str(getattr(args, "noble_bin", DEFAULT_NOBLE_BIN))
    epoch_idx = int(plan["epoch_index"])
    dev_per_family = max(2, min(12, int(getattr(args, "dev_per_family", 3))))
    eval_per_family = max(2, min(16, int(getattr(args, "eval_per_family", 3))))
    anchor_per_family = max(1, min(4, int(getattr(args, "anchor_per_family", 1))))
    total_variants_needed = dev_per_family + eval_per_family + anchor_per_family
    rng_fam = random.Random(20286000 + epoch_idx * 131)
    expanded_families: list[list[dict[str, Any]]] = []
    singleton_rows: list[dict[str, Any]] = []
    noble_fam_count = 0
    py_fam_count = 0

    has_py_candidates = any(str(r.get("modality", "noble_v3")) == "python_algo_verified" for r in novel)
    req_max_noble = int(getattr(args, "max_noble_families", 0))
    max_noble_fams = (
        max(2, min(8, req_max_noble))
        if req_max_noble > 0
        else (4 if has_py_candidates else 8)
    )
    _mode_100x_v6_exp = os.environ.get("RSI_100X_V6", "0").strip() == "1"
    _mode_100x_v5_exp = os.environ.get("RSI_100X_V5", "0").strip() == "1" or _mode_100x_v6_exp
    _mode_100x_v4_exp = os.environ.get("RSI_100X_V4", "0").strip() == "1" or _mode_100x_v5_exp
    _mode_100x_v3_exp = os.environ.get("RSI_100X_V3", "0").strip() == "1" or _mode_100x_v4_exp
    _mode_100x_v2_exp = os.environ.get("RSI_100X_V2", "0").strip() == "1" or _mode_100x_v3_exp
    _use_gold_prefilter = (
        os.environ.get("RSI_GOLDILOCKS_PREFILTER", "1" if _mode_100x_v2_exp else "0").strip() == "1"
    )
    prefilter_ep = str(getattr(args, "endpoint", "") or os.environ.get("RSI_PARENT_ENDPOINT", "")).strip()
    _probe_fams_raw = os.environ.get("RSI_GOLDILOCKS_PROBE_FAMILIES", "12" if _mode_100x_v3_exp else "6").strip()
    _max_probe_cap = 12 if _mode_100x_v3_exp else 8
    probe_noble_limit = (
        max(max_noble_fams, min(_max_probe_cap, int(_probe_fams_raw) if _probe_fams_raw.isdigit() else (12 if _mode_100x_v3_exp else 6)))
        if (_use_gold_prefilter and prefilter_ep)
        else max_noble_fams
    )

    def _compile_family_variants(
        row_f: Mapping[str, Any],
        param_pairs: Sequence[tuple[int, int]],
        *,
        target_count: int,
        start_idx: int = 0,
    ) -> list[dict[str, Any]]:
        n_vars = oem.expand_noble_family_variants(
            base_spec=str(row_f["spec"]),
            base_source=str(row_f["ref_code_source"]),
            base_fn_name=str(row_f["fn_name"]),
            param_pairs=list(param_pairs),
        )
        out_vars: list[dict[str, Any]] = []
        for vi, nv in enumerate(n_vars):
            if len(out_vars) >= target_count:
                break
            raw_syn = f"SPEC: {nv['spec']}\n```rust\n{nv['source']}\n```"
            p_obj, _perr = oef.parse_noble_proposal(
                raw_syn, domain=str(row_f["domain"]), seed=20286100 + epoch_idx * 97 + (start_idx + vi) * 17
            )
            if p_obj is None:
                continue
            vt_v, _verr = oef.verify_noble_proposal_with_compiler(
                p_obj,
                task_id=f"{row_f['task_id']}_v{start_idx + len(out_vars):02d}",
                epoch_index=epoch_idx,
                noble_bin=noble_bin,
            )
            if vt_v is not None:
                vd = vt_v.to_dict()
                vd["modality"] = "noble_v3"
                vd["family_id"] = str(row_f.get("family_id") or row_f["task_id"])
                if vi < len(param_pairs):
                    vd["param_pair"] = [int(param_pairs[vi][0]), int(param_pairs[vi][1])]
                out_vars.append(vd)
        return out_vars

    def _alloc_unique_pairs(n_needed: int) -> list[tuple[int, int]]:
        uniq_pairs: list[tuple[int, int]] = []
        while len(uniq_pairs) < n_needed:
            cand_p = (rng_fam.randint(7, 63) | 1, rng_fam.randint(3, 31))
            if cand_p not in uniq_pairs:
                uniq_pairs.append(cand_p)
        return uniq_pairs

    goldilocks_prefilter_summary: dict[str, Any] | None = None
    if _mode_100x_v3_exp and _use_gold_prefilter and prefilter_ep:
        # Shift-Left Pre-Expansion Goldilocks Triage (S2): compile ONLY `probe_tasks_n` (2) DEV variants
        # across up to 12 novel Noble families first, Turn-0 probe them in ~35s, and ONLY compile the full
        # 22-variant (DEV+EVAL+ANCHOR) splits for the top `max_noble_fams` (3) Goldilocks winners!
        import shift_left_verifier as slv

        t_pf = time.perf_counter()
        _default_probe_tasks = "4" if _mode_100x_v5_exp else "2"
        probe_tasks_n = max(
            2,
            min(dev_per_family, int(os.environ.get("RSI_GOLDILOCKS_PROBE_TASKS", _default_probe_tasks).strip() or _default_probe_tasks)),
        )
        triage_plan = slv.build_pre_expansion_probe_plan(
            novel,
            max_probe_families=probe_noble_limit,
            probe_variants_per_family=probe_tasks_n,
            max_select=max_noble_fams,
        )
        for row in novel:
            mod = str(row.get("modality", "noble_v3"))
            if mod == "python_algo_verified" and isinstance(row.get("family_variants"), list) and len(row["family_variants"]) >= total_variants_needed:
                if py_fam_count < 4:
                    expanded_families.append([dict(v) for v in row["family_variants"][:total_variants_needed]])
                    py_fam_count += 1
        staged_probes: list[tuple[Mapping[str, Any], list[tuple[int, int]], list[dict[str, Any]]]] = []
        for prow in triage_plan:
            raw_row = prow.get("row") if isinstance(prow.get("row"), Mapping) else prow
            all_pairs = _alloc_unique_pairs(total_variants_needed + 6)
            probe_vars = _compile_family_variants(raw_row, all_pairs[: probe_tasks_n + 2], target_count=probe_tasks_n, start_idx=0)
            if len(probe_vars) >= probe_tasks_n:
                staged_probes.append((raw_row, all_pairs[probe_tasks_n + 2 :], probe_vars))
            else:
                singleton_rows.append(dict(raw_row))

        pf_endpoints = [prefilter_ep]
        peer_pf = os.environ.get("RSI_PEER_ENDPOINT", "").strip()
        if peer_pf and peer_pf != prefilter_ep:
            pf_endpoints.append(peer_pf)
        base_mid_pf = str(plan["base_model_id"])
        _use_s2_turn0_cache_write = (
            os.environ.get("RSI_REUSE_S2_TURN0", "1" if _mode_100x_v4_exp else "0").strip() == "1"
        )
        vpool_pf = slv.ThreadSafeNobleVerifierPool(noble_bin=Path(noble_bin), max_workers=min(8, max(2, len(staged_probes))))
        try:
            probe_jobs: list[tuple[int, int, Mapping[str, Any]]] = [
                (f_i, v_i, vt_row)
                for f_i, (_prow, _rem, pvars) in enumerate(staged_probes)
                for v_i, vt_row in enumerate(pvars[:probe_tasks_n])
            ]

            def _probe_pre_exp(
                job: tuple[int, int, Mapping[str, Any]],
            ) -> tuple[int, bool, bool, dict[str, Any] | None]:
                f_i, v_i, vt_row = job
                ep_p = pf_endpoints[(f_i * probe_tasks_n + v_i) % len(pf_endpoints)]
                tid_p = str(vt_row.get("task_id") or "")
                prompt_p = str(vt_row["prompt"])
                seed_p = (
                    _triage_greedy_seed(epoch_idx, tid_p)
                    if _use_s2_turn0_cache_write
                    else (20286500 + epoch_idx * 101 + f_i * 19 + v_i)
                )
                try:
                    g0 = _run_routed_or_base_generate(
                        endpoint=ep_p,
                        base_model_id=base_mid_pf,
                        router=None,
                        wrong_route=False,
                        prompt=prompt_p,
                        temperature=0.0,
                        seed=seed_p,
                        modality="noble_v3",
                    )
                    ok0, err0, cp0_p, ct0_p = _eval_frontier_task_code_detailed(
                        vt_row, g0.text, noble_bin=noble_bin, use_hidden=True, verifier_pool=vpool_pf
                    )
                    compiled = ok0 or str(err0).startswith("E_EVAL_")
                    t0_rec = (
                        {
                            "task_id": tid_p,
                            "model_name": base_mid_pf,
                            "prompt": prompt_p,
                            "seed": seed_p,
                            "temperature": 0.0,
                            "ok0": bool(ok0),
                            "err0": str(err0),
                            "cases_passed": int(cp0_p),
                            "cases_total": int(ct0_p),
                            "raw_text": g0.text,
                            "split": "dev",
                        }
                        if _use_s2_turn0_cache_write and tid_p
                        else None
                    )
                    return f_i, ok0, compiled, t0_rec
                except Exception:  # noqa: BLE001
                    return f_i, False, False, None

            with ThreadPoolExecutor(max_workers=min(12, max(2, len(probe_jobs)))) as pool:
                probe_results = list(pool.map(_probe_pre_exp, probe_jobs))
        finally:
            vpool_pf.close()

        hits_by_f = {i: 0 for i in range(len(staged_probes))}
        comp_by_f = {i: 0 for i in range(len(staged_probes))}
        triage_t0_records: list[dict[str, Any]] = []
        for f_i, ok0, compiled, t0_rec in probe_results:
            if ok0:
                hits_by_f[f_i] += 1
            if compiled:
                comp_by_f[f_i] += 1
            if t0_rec is not None:
                triage_t0_records.append(t0_rec)
        triage_t0_path = ws / "triage_turn0_cache.json"
        if triage_t0_path.is_file():
            triage_t0_path.unlink()
        if _use_s2_turn0_cache_write and triage_t0_records:
            _write_json(triage_t0_path, slv.build_triage_turn0_cache(triage_t0_records))
        probe_records = [
            {
                "probe_index": i,
                "family_id": str(staged_probes[i][0].get("family_id") or staged_probes[i][0].get("task_id", "")),
                "domain": str(staged_probes[i][0].get("domain") or "unknown"),
                "probe_total": probe_tasks_n,
                "turn0_hits": hits_by_f[i],
                "compile_ok_count": comp_by_f[i],
            }
            for i in range(len(staged_probes))
        ]
        ranked_all, triage_meta = slv.select_post_triage_families(probe_records, max_select=len(probe_records))
        selected_final_ids: list[str] = []
        selected_probe_indices: set[int] = set()
        for rec in ranked_all:
            if noble_fam_count >= max_noble_fams:
                break
            f_i = int(rec["probe_index"])
            raw_row, rem_pairs, init_vars = staged_probes[f_i]
            need_more = max(0, total_variants_needed - len(init_vars))
            more_vars = _compile_family_variants(raw_row, rem_pairs, target_count=need_more, start_idx=len(init_vars))
            full_vars = list(init_vars) + more_vars
            if len(full_vars) >= total_variants_needed:
                expanded_families.append(full_vars[:total_variants_needed])
                noble_fam_count += 1
                selected_final_ids.append(str(rec["family_id"]))
                selected_probe_indices.add(f_i)
        saturated_dropped_final = sum(
            1
            for rec in probe_records
            if int(rec["probe_index"]) not in selected_probe_indices
            and int(rec["turn0_hits"]) >= int(rec["probe_total"])
        )
        dead_dropped_final = sum(
            1
            for rec in probe_records
            if int(rec["probe_index"]) not in selected_probe_indices and int(rec["turn0_hits"]) == 0
        )
        goldilocks_prefilter_summary = {
            "enabled": True,
            "pre_expansion_triage": True,
            "probed_families": len(probe_records),
            "probe_tasks_per_family": probe_tasks_n,
            "goldilocks_hits_count": int(triage_meta.get("goldilocks_hits_count", 0)),
            "saturated_dropped": saturated_dropped_final,
            "dead_dropped": dead_dropped_final,
            "selected_family_ids": selected_final_ids,
            "probes": probe_records,
            "elapsed_secs": round(time.perf_counter() - t_pf, 2),
        }
    else:
        for row in novel:
            mod = str(row.get("modality", "noble_v3"))
            if mod == "python_algo_verified" and isinstance(row.get("family_variants"), list) and len(row["family_variants"]) >= total_variants_needed:
                if py_fam_count < 4:
                    expanded_families.append([dict(v) for v in row["family_variants"][:total_variants_needed]])
                    py_fam_count += 1
                continue
            ref_src = str(row.get("ref_code_source") or "")
            if mod == "noble_v3" and ref_src and noble_fam_count < probe_noble_limit:
                uniq_pairs = _alloc_unique_pairs(total_variants_needed + 4)
                verified_n_vars = _compile_family_variants(row, uniq_pairs, target_count=total_variants_needed, start_idx=0)
                if len(verified_n_vars) >= total_variants_needed:
                    expanded_families.append(verified_n_vars[:total_variants_needed])
                    noble_fam_count += 1
                    continue
            singleton_rows.append(row)

    noble_expanded = [f for f in expanded_families if f and str(f[0].get("modality", "noble_v3")) == "noble_v3"]
    py_expanded = [f for f in expanded_families if f and str(f[0].get("modality", "noble_v3")) != "noble_v3"]
    if goldilocks_prefilter_summary is None and _use_gold_prefilter and prefilter_ep and len(noble_expanded) > max_noble_fams:
        import compositional_skill_lib as csl

        t_pf = time.perf_counter()
        probe_tasks_n = max(2, min(dev_per_family, int(os.environ.get("RSI_GOLDILOCKS_PROBE_TASKS", "4").strip() or "4")))
        pf_endpoints = [prefilter_ep]
        peer_pf = os.environ.get("RSI_PEER_ENDPOINT", "").strip()
        if peer_pf and peer_pf != prefilter_ep:
            pf_endpoints.append(peer_pf)
        base_mid_pf = str(plan["base_model_id"])
        probe_jobs: list[tuple[int, int, Mapping[str, Any]]] = []
        for f_i, fam_vars in enumerate(noble_expanded):
            # STRICTLY DEV-only slice `[:dev_per_family]` — NEVER touches eval or anchor variants!
            for v_i, vt_row in enumerate(fam_vars[:probe_tasks_n]):
                probe_jobs.append((f_i, v_i, vt_row))

        def _probe_one_dev_task(job: tuple[int, int, Mapping[str, Any]]) -> tuple[int, bool, bool]:
            f_i, v_i, vt_row = job
            ep_p = pf_endpoints[(f_i * probe_tasks_n + v_i) % len(pf_endpoints)]
            try:
                g0 = _run_routed_or_base_generate(
                    endpoint=ep_p,
                    base_model_id=base_mid_pf,
                    router=None,
                    wrong_route=False,
                    prompt=str(vt_row["prompt"]),
                    temperature=0.0,
                    seed=20286500 + epoch_idx * 101 + f_i * 19 + v_i,
                    modality="noble_v3",
                )
                ok0, err0 = _eval_frontier_task_code(vt_row, g0.text, noble_bin=noble_bin, use_hidden=True)
                compiled = ok0 or str(err0).startswith("E_EVAL_")
                return f_i, ok0, compiled
            except Exception:  # noqa: BLE001
                return f_i, False, False

        with ThreadPoolExecutor(max_workers=min(12, max(2, len(probe_jobs)))) as pool:
            probe_results = list(pool.map(_probe_one_dev_task, probe_jobs))

        hits_by_f: dict[int, int] = {i: 0 for i in range(len(noble_expanded))}
        comp_by_f: dict[int, int] = {i: 0 for i in range(len(noble_expanded))}
        for f_i, ok0, compiled in probe_results:
            if ok0:
                hits_by_f[f_i] += 1
            if compiled:
                comp_by_f[f_i] += 1
        probe_records = [
            {
                "probe_index": i,
                "family_id": str(noble_expanded[i][0].get("family_id") or noble_expanded[i][0].get("task_id", "")),
                "domain": str(noble_expanded[i][0].get("domain") or "unknown"),
                "probe_total": probe_tasks_n,
                "turn0_hits": hits_by_f[i],
                "compile_ok_count": comp_by_f[i],
            }
            for i in range(len(noble_expanded))
        ]
        ranked_selected = csl.rank_goldilocks_families(probe_records, max_select=max_noble_fams)
        chosen_indices = [int(r["probe_index"]) for r in ranked_selected]
        noble_expanded = [noble_expanded[i] for i in chosen_indices]
        noble_fam_count = len(noble_expanded)
        expanded_families = noble_expanded + py_expanded
        goldilocks_prefilter_summary = {
            "enabled": True,
            "probed_families": len(probe_records),
            "probe_tasks_per_family": probe_tasks_n,
            "selected_family_ids": [str(r["family_id"]) for r in ranked_selected],
            "probes": probe_records,
            "elapsed_secs": round(time.perf_counter() - t_pf, 2),
        }

    dev_rows: list[dict[str, Any]] = []
    eval_rows: list[dict[str, Any]] = []
    anc_rows: list[dict[str, Any]] = []
    if expanded_families:
        f_dev, f_eval, f_anc = oem.split_family_variants_disjoint(
            expanded_families,
            dev_per_family=dev_per_family,
            eval_per_family=eval_per_family,
            anchor_per_family=anchor_per_family,
        )
        dev_rows.extend(f_dev)
        eval_rows.extend(f_eval)
        anc_rows.extend(f_anc)
    # Include unexpanded singletons only if we don't already have >= 12 DEV & >= 8 EVAL from coherent families
    if len(dev_rows) < 12 or len(eval_rows) < 8:
        n = len(singleton_rows)
        if n > 0:
            n_anc = max(1, n - (n * 90) // 100) if n >= 6 else 0
            n_eval = max(2, ((n - n_anc) * 45) // 100) if n >= 4 else max(1, n // 2)
            n_dev = max(0, n - n_eval - n_anc)
            dev_rows.extend(singleton_rows[:n_dev])
            eval_rows.extend(singleton_rows[n_dev : n_dev + n_eval])
            anc_rows.extend(singleton_rows[n_dev + n_eval :])
    if not anc_rows:
        anc_rows = list(eval_rows[:2])

    _write_jsonl(ws / "frontier_dev.jsonl", dev_rows)
    _write_jsonl(ws / "frontier_eval.jsonl", eval_rows)
    _write_jsonl(ws / "frontier_anchor_next.jsonl", anc_rows)
    if _mode_100x_v6_exp:
        # F1: Persist verified base family metadata + used (P_A, P_B) pairs so post-search
        # `materialize-eval-for-solved-families` can re-allocate all 36 unseen EVAL variants
        # across the symmetric union of DEV-solved families (`solved_by(G_next) U solved_by(frozen_G0)`).
        novel_by_fid: dict[str, Mapping[str, Any]] = {}
        for nr in novel:
            nfid = str(nr.get("family_id") or nr.get("task_id") or "").strip()
            if nfid and nfid not in novel_by_fid:
                novel_by_fid[nfid] = nr
        used_pairs_by_fid: dict[str, list[list[int]]] = {}
        for r_all in dev_rows + eval_rows + anc_rows:
            fid_r = str(r_all.get("family_id") or "").strip()
            pp_r = r_all.get("param_pair")
            if fid_r and isinstance(pp_r, list) and len(pp_r) == 2:
                used_pairs_by_fid.setdefault(fid_r, []).append([int(pp_r[0]), int(pp_r[1])])
        sel_meta: list[dict[str, Any]] = []
        seen_sel_fids: set[str] = set()
        for fam_list in expanded_families:
            if not fam_list or str(fam_list[0].get("modality", "noble_v3")) != "noble_v3":
                continue
            fid_s = str(fam_list[0].get("family_id") or fam_list[0].get("task_id") or "").strip()
            if not fid_s or fid_s in seen_sel_fids:
                continue
            base_nr = novel_by_fid.get(fid_s)
            if base_nr is None or not str(base_nr.get("ref_code_source") or "").strip():
                continue
            seen_sel_fids.add(fid_s)
            sel_meta.append(
                {
                    "family_id": fid_s,
                    "task_id": str(base_nr.get("task_id") or fid_s),
                    "domain": str(base_nr.get("domain") or "unknown"),
                    "fn_name": str(base_nr.get("fn_name") or ""),
                    "signature": str(base_nr.get("signature") or ""),
                    "spec": str(base_nr.get("spec") or ""),
                    "ref_code_source": str(base_nr.get("ref_code_source") or ""),
                    "require_ct": bool(base_nr.get("require_ct", False)),
                    "require_pre_count": int(base_nr.get("require_pre_count", 1)),
                    "epoch_index": epoch_idx,
                    "used_param_pairs": used_pairs_by_fid.get(fid_s, []),
                }
            )
        _write_json(
            ws / "selected_families_meta.json",
            {"schema": "rsi-lab.v6-selected-families.v1", "epoch_index": epoch_idx, "families": sel_meta},
        )

    # Expand router K_t -> K_t + K_new preserving ALL prior centroids & prior-safe per-slot margins!
    prior_router = rsr.UnsupervisedSkillRouter.load(Path(plan["router_path"]))
    prior_prompts = [r["spec"] for r in _read_jsonl(Path(plan["prior_exposed_path"]))[:64] if r.get("spec")]
    dev_prompts = [str(r["prompt"]) for r in dev_rows]
    ood_cal = [str(r["spec"]) for r in _read_jsonl(Path(plan["heldout_anchor_path"]))[:16] if r.get("spec")]
    k_new = (
        max(2, min(4, len(expanded_families)))
        if expanded_families
        else max(2, min(4, len(dev_prompts) // 2))
    )
    expanded_meta: dict[str, Any] = {"expanded": False, "k_before": prior_router.k, "k_after": prior_router.k}
    if len(prior_prompts) >= prior_router.k * 2 and len(dev_prompts) >= k_new * 2 and len(ood_cal) >= 8:
        exp_router, meta = rsr.UnsupervisedSkillRouter.fit_expanded(
            prior_router=prior_router,
            dev_prompts_g1=prior_prompts,
            dev_prompts_g2=dev_prompts,
            ood_cal_prompts=ood_cal,
            k_g2=k_new,
            seed=20280000 + int(plan["epoch_index"]),
            freeze_prior_slots=True,
        )
        # Strictly DEV-only prior-safe per-slot margins so new G3+ centroids NEVER poach prior anchor slots!
        prior_score_rows = [exp_router.raw_scores(p) for p in prior_prompts]
        slot_taus = oem.compute_prior_safe_slot_thresholds(
            prior_score_rows=prior_score_rows,
            k_before=prior_router.k,
            k_after=exp_router.k,
            base_tau=exp_router.threshold_tau,
            margin=0.05,
        )
        exp_router = exp_router.with_slot_thresholds(slot_taus)
        exp_path = ws / "router_expanded_prelim.json"
        exp_router.save(exp_path)
        ca_router_put = _publish_file_to_ca_if_available(exp_path)
        expanded_meta = {
            "expanded": True,
            "k_before": prior_router.k,
            "k_after": exp_router.k,
            "prior_safe_slot_thresholds": {str(k): v for k, v in sorted(slot_taus.items())},
            "router_path": str(exp_path),
            "ca_router_blake3": (ca_router_put["full_blob_blake3"] if ca_router_put else None),
            "meta": meta,
        }
    else:
        exp_path = ws / "router_expanded_prelim.json"
        prior_router.save(exp_path)
        ca_router_put = _publish_file_to_ca_if_available(exp_path)
        expanded_meta["router_path"] = str(exp_path)
        expanded_meta["ca_router_blake3"] = ca_router_put["full_blob_blake3"] if ca_router_put else None

    out = {
        "novel_count": len(novel),
        "expanded_families": len(expanded_families),
        "noble_families_expanded": noble_fam_count,
        "python_families_expanded": py_fam_count,
        "dev_count": len(dev_rows),
        "eval_count": len(eval_rows),
        "anchor_next_count": len(anc_rows),
        "goldilocks_prefilter": goldilocks_prefilter_summary,
        "router_expansion": expanded_meta,
    }
    _write_json(ws / "frontier_split_summary.json", out)
    print(json.dumps(out))
    return 0


def _extract_rust_block(raw: str) -> str:
    cleaned = oef._strip_think(raw or "")
    matches = list(oef._RUST_BLOCK_RE.finditer(cleaned))
    return matches[-1].group(1).strip() if matches else cleaned.strip()


def _extract_python_block(raw: str) -> str:
    cleaned = oem.strip_thinking_trace(raw or "")
    matches = list(oem._PY_FENCE_RE.finditer(cleaned)) or list(oem._PY_FENCE_FALLBACK_RE.finditer(cleaned))
    return matches[-1].group(1).strip() if matches else cleaned.strip()


def _extract_task_code(task: Mapping[str, Any], raw: str) -> str:
    if str(task.get("modality", "noble_v3")) == "python_algo_verified":
        return _extract_python_block(raw)
    return _extract_rust_block(raw)


def _eval_frontier_task_code_detailed(
    task: Mapping[str, Any],
    raw_text: str,
    *,
    noble_bin: str,
    use_hidden: bool = True,
    verifier_pool: Any = None,
) -> tuple[bool, str, int, int]:
    """Evaluate a frontier task candidate and return `(ok, err_str, cases_passed, cases_total)`."""
    mod = str(task.get("modality", "noble_v3"))
    cases = list(task.get("hidden_cases" if use_hidden else "public_cases") or task.get("cases_json") or [])
    default_total = len(cases)
    if mod == "python_algo_verified":
        code = _extract_python_block(raw_text)
        if not code:
            return False, "E_EMPTY_CODE", 0, default_total
        c0 = cases[0] if cases else {}
        pa = int(task["param_a"]) if "param_a" in task else int(c0.get("param_a", 0))
        pb = int(task["param_b"]) if "param_b" in task else int(c0.get("param_b", 0))
        res = oem.run_python_algo_in_sandbox(
            source=code,
            cases=cases,
            param_a=pa,
            param_b=pb,
        )
        ok = bool(res.get("ok", False))
        c_total = int(res.get("cases_total") or default_total)
        c_passed = c_total if ok else int(res.get("cases_passed") or 0)
        return ok, ("OK" if ok else f"{res.get('error_code')}:{str(res.get('first_failure') or '')[:140]}"), c_passed, c_total

    code = _extract_rust_block(raw_text)
    if not code:
        return False, "E_EMPTY_CODE", 0, default_total
    if verifier_pool is not None:
        ok, err_str, meta = verifier_pool.eval_one(
            code,
            str(task["fn_name"]),
            require_ct=bool(task.get("require_ct", False)),
            require_pre_count=int(task.get("require_pre_count", 1)),
            cases=cases,
        )
        resp = meta.get("response") if isinstance(meta, Mapping) else None
        if isinstance(resp, Mapping):
            c_total = int(resp.get("cases_total") or default_total)
            c_passed = c_total if ok else int(resp.get("cases_passed") or 0)
        else:
            c_total = default_total
            c_passed = c_total if ok else 0
        return ok, err_str, c_passed, c_total
    res, err = oef._run_noble_eval_json(
        noble_bin=noble_bin,
        source=code,
        fn_name=str(task["fn_name"]),
        require_ct=bool(task.get("require_ct", False)),
        require_pre_count=int(task.get("require_pre_count", 1)),
        cases=cases,
    )
    if res is None:
        return False, err, 0, default_total
    ok = bool(res.get("ok", False))
    c_total = int(res.get("cases_total") or default_total)
    c_passed = c_total if ok else int(res.get("cases_passed") or 0)
    return (
        ok,
        ("OK" if ok else f"{res.get('error_code')}:{str(res.get('first_failure') or res.get('error_message') or '')[:140]}"),
        c_passed,
        c_total,
    )


def _eval_frontier_task_code(
    task: Mapping[str, Any],
    raw_text: str,
    *,
    noble_bin: str,
    use_hidden: bool = True,
    verifier_pool: Any = None,
) -> tuple[bool, str]:
    ok, err, _cp, _ct = _eval_frontier_task_code_detailed(
        task,
        raw_text,
        noble_bin=noble_bin,
        use_hidden=use_hidden,
        verifier_pool=verifier_pool,
    )
    return ok, err


def _format_frontier_user_prompt(prompt: str, modality: str = "noble_v3") -> str:
    """Single-source user-prompt formatter shared by BOTH training SFT rows and live vLLM inference/eval."""
    if modality == "python_algo_verified":
        sys_prefix = (
            "You are an expert Python algorithm engineer. "
            "Emit ONLY the complete Python function `solve(data, param_a, param_b)` inside a single ```python code block.\n\n"
        )
    else:
        sys_prefix = (
            "You are an expert Noble v3 systems-kernel engineer. "
            "Emit ONLY the complete Noble Rust-subset function inside a single ```rust code block.\n\n"
        )
    if prompt.startswith(sys_prefix):
        return prompt
    return sys_prefix + prompt


def _format_fenced_completion(code: str, modality: str = "noble_v3") -> str:
    """Wrap raw verified code in the exact markdown fence requested at inference/eval time."""
    stripped = code.strip()
    if stripped.startswith("```"):
        return stripped
    fence = "python" if modality == "python_algo_verified" else "rust"
    return f"```{fence}\n{stripped}\n```"


def _run_routed_or_base_generate(
    *,
    endpoint: str,
    base_model_id: str,
    router: rsr.UnsupervisedSkillRouter | None,
    wrong_route: bool,
    prompt: str,
    temperature: float,
    seed: int,
    modality: str = "noble_v3",
    max_tokens: int | None = None,
) -> sss.GenResponse:
    model_name = base_model_id
    if router is not None:
        dec = router.route(prompt, cyclic_shift_admitted=wrong_route)
        if dec.adapter_name and dec.adapter_name != "base_model":
            model_name = dec.adapter_name
    return sss._vllm_generate(
        endpoint,
        model_name,
        _format_frontier_user_prompt(prompt, modality),
        temperature=temperature,
        max_tokens=resolve_open_ended_max_tokens(max_tokens),
        seed=seed,
    )


def cmd_search_frontier(args: argparse.Namespace) -> int:
    """Run live multi-turn Noble v3 search for `G_t` (parent) and matched-budget `frozen_G0`
    on `frontier_dev.jsonl`, enforce Goldilocks band, and emit SFT JSONLs for `data-lab lint-noble-sft`."""
    ws = Path(args.ws).resolve()
    plan = json.loads((ws / "epoch_plan.json").read_text(encoding="utf-8"))
    policy = oel.PolicyGenome.from_dict(plan["policy_genome"])
    dev_rows = _read_jsonl(ws / "frontier_dev.jsonl")
    parent_router = rsr.UnsupervisedSkillRouter.load(Path(plan["router_path"]))
    base_mid = str(plan["base_model_id"])
    ep = str(args.endpoint)
    noble_bin = str(args.noble_bin)
    seed_base = 20289500 + int(plan["epoch_index"]) * 1009

    # Serve parent `ChampionState_t` adapters so `G_t` searches with its actual inherited weights!
    rem_home_s = os.environ.get("RSI_REMOTE_HOME", str(Path.home())).rstrip("/")
    bdir_s = os.environ.get("RSI_BASE_MODEL_DIR", f"{rem_home_s}/models/nemotron-3.5-lightning-30b-a3b-bf16")
    state_path_arg = getattr(args, "state_path", None)
    active_meta_gen = 0
    if state_path_arg and Path(state_path_arg).is_file():
        st = oel.ChampionState.load(Path(state_path_arg).resolve(), verify_files=True)
        active_meta_gen = int(st.meta_generation)
        parent_map = {rec.adapter_name: rec.remote_path for rec in st.adapter_registry}
        if parent_map:
            v4._serve_adapters(
                ws,
                parent_map,
                base_model_dir=bdir_s,
                max_loras=16,
            )

    meta_ev_p = ws / "meta_eval_receipt.json"
    if meta_ev_p.is_file():
        try:
            active_meta_gen = max(
                active_meta_gen,
                int(json.loads(meta_ev_p.read_text(encoding="utf-8")).get("meta_generation_after", 0)),
            )
        except (OSError, ValueError, TypeError, AttributeError):
            pass
    import shift_left_verifier as slv_s

    _mode_100x_v6_s = os.environ.get("RSI_100X_V6", "0").strip() == "1"
    _mode_100x_v5_s = os.environ.get("RSI_100X_V5", "0").strip() == "1" or _mode_100x_v6_s
    _mode_100x_v4_s = os.environ.get("RSI_100X_V4", "0").strip() == "1" or _mode_100x_v5_s
    _mode_100x_v3_s = os.environ.get("RSI_100X_V3", "0").strip() == "1" or _mode_100x_v4_s
    _mode_100x_v2_s = os.environ.get("RSI_100X_V2", "0").strip() == "1" or _mode_100x_v3_s
    meta_repair_min_gen = slv_s.resolve_meta_repair_min_gen(v4_enabled=_mode_100x_v4_s)

    meta_sb = _load_active_meta_sandbox(ws, prefer_epoch_start=_mode_100x_v2_s)
    rcfg_s = json.loads((ws / "run_config.json").read_text(encoding="utf-8")) if (ws / "run_config.json").is_file() else {}
    search_endpoints = slv_s.resolve_search_endpoints(
        ep,
        rcfg_s,
        env_peer_endpoint=os.environ.get("RSI_PEER_ENDPOINT"),
    )
    t0 = time.perf_counter()
    _sw_raw = os.environ.get("RSI_SEARCH_WORKERS", "").strip()
    search_workers = max(2, min(24, int(_sw_raw))) if _sw_raw.isdigit() else (12 if _mode_100x_v2_s else 4)
    search_vpool = None
    if _mode_100x_v3_s:
        _vp_w = max(2, min(8, int(os.environ.get("RSI_NOBLE_VERIFIER_POOL_WORKERS", "8").strip() or "8")))
        search_vpool = slv_s.ThreadSafeNobleVerifierPool(noble_bin=Path(noble_bin), max_workers=_vp_w)
    _use_s2_turn0_reuse = (
        os.environ.get("RSI_REUSE_S2_TURN0", "1" if _mode_100x_v4_s else "0").strip() == "1"
    )
    triage_t0_cache: dict[str, dict[str, Any]] = {}
    if _use_s2_turn0_reuse and (ws / "triage_turn0_cache.json").is_file():
        try:
            loaded_t0 = json.loads((ws / "triage_turn0_cache.json").read_text(encoding="utf-8"))
            if isinstance(loaded_t0, dict):
                triage_t0_cache = loaded_t0
        except Exception:  # noqa: BLE001
            triage_t0_cache = {}
    triage_turn0_reuse_hits = 0
    epoch_idx_s = int(plan["epoch_index"])

    def _probe_frontier_per_case(
        task: Mapping[str, Any],
        raw_text: str,
        *,
        max_cases: int = 8,
    ) -> tuple[list[bool], list[dict[str, Any]]]:
        if str(task.get("modality", "noble_v3")) != "noble_v3":
            return [], []
        cases_all = list(task.get("hidden_cases") or task.get("cases_json") or [])[:max_cases]
        if not cases_all:
            return [], []
        c_res: list[bool] = []
        f_cases: list[dict[str, Any]] = []
        for ci, case_obj in enumerate(cases_all):
            sub_task = dict(task)
            sub_task["hidden_cases"] = [case_obj]
            ok_c, err_c, _cp_c, _ct_c = _eval_frontier_task_code_detailed(
                sub_task, raw_text, noble_bin=noble_bin, use_hidden=True, verifier_pool=search_vpool
            )
            c_res.append(bool(ok_c))
            if not ok_c and len(f_cases) < 4:
                f_cases.append({"case_idx": ci, "detail": str(err_c)[:160]})
        return c_res, f_cases

    def _search_arm(
        arm_name: str,
        router: rsr.UnsupervisedSkillRouter | None,
        *,
        use_meta: bool,
    ) -> tuple[dict[str, bool], dict[str, bool], list[dict[str, Any]], int, list[dict[str, Any]]]:
        anneal_temps = (0.25, 0.65, 0.95, 1.08, 0.35, 1.08, 0.45, 0.95)
        n_turns_base = min(6, policy.repair_turns)

        def _format_action_prompt(
            *,
            prompt: str,
            fence: str,
            turn: int,
            act: Mapping[str, Any],
            attempts_history: list[dict[str, Any]],
            best_idx: int,
        ) -> str:
            mode_m = str(act.get("mode", "patch_last"))
            fb_m = str(act.get("feedback", ""))[:4000]
            anchor_idx_req = int(act.get("anchor_idx", -1))
            if 0 <= anchor_idx_req < len(attempts_history):
                anchor_a_idx = anchor_idx_req
            elif mode_m in ("patch_best", "verify_and_fix_case", "crossover_drafts"):
                anchor_a_idx = best_idx
            else:
                anchor_a_idx = len(attempts_history) - 1
            anchor_att = attempts_history[anchor_a_idx]
            anchor_code = str(anchor_att.get("code", ""))[:4000]
            anchor_err = str(anchor_att.get("error", ""))[:360]
            if mode_m == "crossover_drafts" and len(attempts_history) >= 2:
                sec_req = int(act.get("second_anchor_idx", -1))
                if 0 <= sec_req < len(attempts_history) and sec_req != anchor_a_idx:
                    anchor_b_idx = sec_req
                else:
                    a_mask = list(anchor_att.get("case_results") or [])
                    best_b = -1
                    best_union = -1
                    for j_i, att_j in enumerate(attempts_history):
                        if j_i == anchor_a_idx:
                            continue
                        b_mask = list(att_j.get("case_results") or [])
                        if a_mask and b_mask and len(a_mask) == len(b_mask):
                            u_cnt = sum(1 for x, y in zip(a_mask, b_mask) if x or y)
                        else:
                            u_cnt = int(att_j.get("cases_passed", 0))
                        if u_cnt > best_union:
                            best_union = u_cnt
                            best_b = j_i
                    anchor_b_idx = best_b if best_b >= 0 else (0 if anchor_a_idx != 0 else len(attempts_history) - 1)
                att_b = attempts_history[anchor_b_idx]
                code_b = str(att_b.get("code", ""))[:3000]
                mask_a = "".join("P" if x else "F" for x in (anchor_att.get("case_results") or []))
                mask_b = "".join("P" if x else "F" for x in (att_b.get("case_results") or []))
                return (
                    f"{prompt}\n\n"
                    f"--- Cross-Draft Recombination Turn {turn} ---\n"
                    f"Draft A (turn {anchor_att['turn']}, {anchor_att['cases_passed']}/{anchor_att['cases_total']} cases"
                    + (f", mask=[{mask_a}]" if mask_a else "")
                    + f"):\n```{fence}\n{anchor_code[:3000]}\n```\n"
                    f"Draft A error: {anchor_err}\n\n"
                    f"Draft B (turn {att_b['turn']}, {att_b['cases_passed']}/{att_b['cases_total']} cases"
                    + (f", mask=[{mask_b}]" if mask_b else "")
                    + f"):\n```{fence}\n{code_b}\n```\n"
                    f"Draft B error: {str(att_b.get('error', ''))[:300]}\n\n"
                    f"Combine the passing logic of BOTH drafts into ONE clean, bug-free ```{fence} function that passes ALL cases.\n"
                    f"{fb_m}"
                )
            if mode_m == "rewrite_from_spec":
                return (
                    f"{prompt}\n\n--- Meta Rewrite Turn {turn} ---\n"
                    f"Discard your earlier failing draft (last error: {anchor_err[:240]}) and derive a clean, "
                    f"bug-free solution directly from SPEC and the public examples.\n{fb_m}"
                )
            if mode_m == "verify_and_fix_case":
                f_cases_a = list(anchor_att.get("failing_cases") or [])
                fc_block = ""
                if f_cases_a:
                    fc_lines = "\n".join(
                        f"  - case {int(fc.get('case_idx', 0))}: {str(fc.get('detail', ''))[:160]}"
                        for fc in f_cases_a[:4]
                    )
                    fc_block = f"Per-case failing details:\n{fc_lines}\n\n"
                return (
                    f"{prompt}\n\n"
                    f"Anchor candidate (turn {anchor_att['turn']}, "
                    f"{anchor_att['cases_passed']}/{anchor_att['cases_total']} cases passed):\n"
                    f"```{fence}\n{anchor_code}\n```\n\n"
                    f"Failing verifier error: {anchor_err}\n\n"
                    + fc_block
                    + f"REQUIRED ARITHMETIC TRACE: Trace the failing input case step-by-step with exact concrete "
                    f"arithmetic/bit values through the candidate code above to find the exact divergence from the SPEC, "
                    f"then emit the corrected complete function inside a single ```{fence} block.\n"
                    f"{fb_m}"
                )
            return (
                f"{prompt}\n\n"
                f"Anchor candidate (turn {anchor_att['turn']}, "
                f"{anchor_att['cases_passed']}/{anchor_att['cases_total']} cases passed):\n"
                f"```{fence}\n{anchor_code}\n```\n\n"
                f"Verifier error: {anchor_err}\n\n"
                f"{fb_m}"
            )

        def _run_repair_turns(
            *,
            idx: int,
            task: Mapping[str, Any],
            ep_task: str,
            turn_start: int,
            turn_end: int,
            total_turns_planned: int,
            turn0_code: str,
            last_code: str,
            last_err: str,
            attempts_history: list[dict[str, Any]],
            best_idx: int,
            best_rank: tuple[int, int],
            rejected_attempts: list[dict[str, Any]],
            use_action_selector: bool,
            meta_sched: list[dict[str, Any]] | None,
        ) -> tuple[bool, dict[str, Any] | None, str, str, int, tuple[int, int]]:
            tid = str(task["task_id"])
            prompt = str(task["prompt"])
            mod = str(task.get("modality", "noble_v3"))
            fence = "python" if mod == "python_algo_verified" else "rust"
            for turn in range(turn_start, turn_end + 1):
                if use_action_selector:
                    default_t = anneal_temps[min(turn - 1, len(anneal_temps) - 1)]
                    budget_left = max(1, total_turns_planned - turn + 1)
                    act = meta_sb.select_next_repair_action(
                        prompt,
                        attempts_history,
                        budget_left,
                        default_temp=default_t,
                    )
                    turn_temp = float(act.get("temperature", default_t))
                    rep_prompt = _format_action_prompt(
                        prompt=prompt,
                        fence=fence,
                        turn=turn,
                        act=act,
                        attempts_history=attempts_history,
                        best_idx=best_idx,
                    )
                elif meta_sched is not None and (turn - 1) < len(meta_sched):
                    step_m = meta_sched[turn - 1]
                    mode_m = str(step_m.get("mode", "patch"))
                    turn_temp = float(step_m.get("temperature", anneal_temps[min(turn - 1, len(anneal_temps) - 1)]))
                    fb_m = str(step_m.get("feedback", ""))
                    live_fb = meta_sb.build_repair_feedback(prompt, last_code, last_err, turn)
                    fb_m = f"Latest verifier error (turn {turn - 1}): {last_err[:360]}\n{fb_m[:1600]}\n{live_fb}"
                    fb_m = fb_m[:4000]
                    if mode_m == "rewrite_from_spec":
                        rep_prompt = (
                            f"{prompt}\n\n--- Meta Rewrite Turn {turn} ---\n"
                            f"Discard your earlier failing draft (last error: {last_err[:240]}) and derive a clean, "
                            f"bug-free solution directly from SPEC and the public examples.\n{fb_m}"
                        )
                    else:
                        rep_prompt = f"{prompt}\n\nPrevious code:\n```{fence}\n{last_code[:4000]}\n```\n\n{fb_m}"
                else:
                    turn_temp = anneal_temps[min(turn - 1, len(anneal_temps) - 1)]
                    if turn in (3, 5, 7):
                        rep_prompt = (
                            f"{prompt}\n\n--- Clean Rewrite Turn {turn} ---\n"
                            f"Discard your earlier failing draft (last error: {last_err[:240]}) and derive a clean, "
                            f"bug-free solution directly from SPEC and the public examples.\n"
                            f"Emit ONLY the complete ```{fence} function."
                        )
                    else:
                        rep_prompt = (
                            f"{prompt}\n\n--- Repair Turn {turn} ---\n"
                            f"Previous attempt failed verification: {last_err}\n"
                            f"Fix the exact contract or logic bug and emit ONLY the complete ```{fence} function."
                        )
                gr = _run_routed_or_base_generate(
                    endpoint=ep_task,
                    base_model_id=base_mid,
                    router=router,
                    wrong_route=False,
                    prompt=rep_prompt,
                    temperature=turn_temp,
                    seed=seed_base + idx * 17 + turn * 97,
                    modality=mod,
                )
                okr, errr, cpr, ctr = _eval_frontier_task_code_detailed(
                    task, gr.text, noble_bin=noble_bin, use_hidden=True, verifier_pool=search_vpool
                )
                if okr:
                    rawr = _extract_task_code(task, gr.text)
                    coder = rawr if mod == "python_algo_verified" else nv3.strip_dead_shadowed_for_inits(rawr)
                    best_orpo_rej = turn0_code
                    if rejected_attempts and (
                        _mode_100x_v2_s
                        or os.environ.get("RSI_CONTRASTIVE_MINER", "0").strip() == "1"
                    ):
                        try:
                            import contrastive_pair_miner as cpm

                            trace_one = {
                                "task_id": tid,
                                "domain": str(task.get("domain") or "unknown"),
                                "split": "dev",
                                "prompt": _format_frontier_user_prompt(prompt, mod),
                                "attempts": rejected_attempts
                                + [{"turn": turn, "passed": True, "code": coder, "error_code": "", "error_detail": ""}],
                            }
                            mined_pairs, _diag_sft, _msum = cpm.mine_contrastive_pairs_and_repair_sft(
                                [trace_one], max_pairs_per_task=1, max_diag_sft_per_task=0
                            )
                            if mined_pairs:
                                best_orpo_rej = mined_pairs[0].rejected
                        except Exception:  # noqa: BLE001
                            best_orpo_rej = turn0_code
                    return (
                        True,
                        {
                            "record_id": f"{arm_name}_{tid}_fix_t{turn}",
                            "task_id": tid,
                            "modality": mod,
                            "family_id": str(task.get("family_id") or tid),
                            "prompt": _format_frontier_user_prompt(prompt, mod),
                            "code": coder,
                            "completion": _format_fenced_completion(coder, mod),
                            "turn0_rejected": _format_fenced_completion(turn0_code, mod) if turn0_code.strip() else "",
                            "orpo_rejected": _format_fenced_completion(best_orpo_rej, mod) if best_orpo_rej.strip() else "",
                            "rejected": turn0_code,
                            "rejected_attempts_count": len(rejected_attempts),
                            "is_fix": True,
                            "repair_turns_used": turn,
                        },
                        last_code,
                        last_err,
                        best_idx,
                        best_rank,
                    )
                last_code = _extract_task_code(task, gr.text)[:4000]
                last_err = errr
                errr_code = str(errr).split(":")[0].strip() or "E_UNKNOWN"
                c_res_r: list[bool] = []
                f_cases_r: list[dict[str, Any]] = []
                if _mode_100x_v6_s and use_action_selector and errr_code.startswith("E_EVAL_"):
                    c_res_r, f_cases_r = _probe_frontier_per_case(task, gr.text)
                attempts_history.append(
                    {
                        "turn": turn,
                        "code": last_code,
                        "error": str(errr)[:400],
                        "error_code": errr_code,
                        "cases_passed": int(cpr),
                        "cases_total": int(ctr),
                        "case_results": c_res_r,
                        "failing_cases": f_cases_r,
                    }
                )
                cand_rank = (int(cpr), 1 if errr_code.startswith("E_EVAL_") else 0)
                if cand_rank > best_rank:
                    best_rank = cand_rank
                    best_idx = len(attempts_history) - 1
                if last_code.strip():
                    rejected_attempts.append(
                        {
                            "turn": turn,
                            "passed": False,
                            "code": last_code,
                            "error_code": errr_code,
                            "error_detail": str(errr)[:240],
                        }
                    )
            return False, None, last_code, last_err, best_idx, best_rank

        def _solve_phase1(idx_task: tuple[int, Mapping[str, Any]]) -> dict[str, Any]:
            idx, task = idx_task
            ep_task = search_endpoints[idx % len(search_endpoints)]
            tid = str(task["task_id"])
            prompt = str(task["prompt"])
            mod = str(task.get("modality", "noble_v3"))
            t0_seed = _triage_greedy_seed(epoch_idx_s, tid) if _use_s2_turn0_reuse else (seed_base + idx * 17)
            resolved_model = base_mid
            if router is not None:
                dec0 = router.route(prompt, cyclic_shift_admitted=False)
                if dec0.adapter_name and dec0.adapter_name != "base_model":
                    resolved_model = dec0.adapter_name
            cached_t0 = (
                slv_s.lookup_triage_turn0_hit(
                    triage_t0_cache,
                    task_id=tid,
                    model_name=resolved_model,
                    prompt_text=prompt,
                    seed=t0_seed,
                    temperature=0.0,
                )
                if (_use_s2_turn0_reuse and triage_t0_cache)
                else None
            )
            reused_t0 = cached_t0 is not None
            if cached_t0 is not None:
                g0_text = str(cached_t0["raw_text"])
                ok0 = bool(cached_t0["ok0"])
                err0 = str(cached_t0["err0"])
                if "cases_passed" in cached_t0 and cached_t0["cases_passed"] is not None:
                    cp0 = int(cached_t0["cases_passed"])
                    ct0 = int(
                        cached_t0.get("cases_total")
                        if cached_t0.get("cases_total") is not None
                        else len(list(task.get("hidden_cases") or task.get("cases_json") or []))
                    )
                elif not ok0 and g0_text.strip():
                    _ok0_c, _err0_c, cp0, ct0 = _eval_frontier_task_code_detailed(
                        task, g0_text, noble_bin=noble_bin, use_hidden=True, verifier_pool=search_vpool
                    )
                else:
                    ct0 = len(list(task.get("hidden_cases") or task.get("cases_json") or []))
                    cp0 = ct0 if ok0 else 0
            else:
                g0 = _run_routed_or_base_generate(
                    endpoint=ep_task,
                    base_model_id=base_mid,
                    router=router,
                    wrong_route=False,
                    prompt=prompt,
                    temperature=0.0,
                    seed=t0_seed,
                    modality=mod,
                )
                g0_text = g0.text
                ok0, err0, cp0, ct0 = _eval_frontier_task_code_detailed(
                    task, g0_text, noble_bin=noble_bin, use_hidden=True, verifier_pool=search_vpool
                )
            if ok0:
                raw0 = _extract_task_code(task, g0_text)
                code0 = raw0 if mod == "python_algo_verified" else nv3.strip_dead_shadowed_for_inits(raw0)
                return {
                    "idx": idx,
                    "tid": tid,
                    "task": task,
                    "ep_task": ep_task,
                    "ok0": True,
                    "okr": True,
                    "row": {
                        "record_id": f"{arm_name}_{tid}_t0",
                        "task_id": tid,
                        "modality": mod,
                        "family_id": str(task.get("family_id") or tid),
                        "prompt": _format_frontier_user_prompt(prompt, mod),
                        "code": code0,
                        "completion": _format_fenced_completion(code0, mod),
                        "is_fix": False,
                        "repair_turns_used": 0,
                    },
                    "reused_t0": reused_t0,
                    "rejected_attempts": [],
                    "attempts_history": [],
                    "phase1_calls": 0,
                }

            turn0_code = _extract_task_code(task, g0_text)[:4000]
            last_code = turn0_code
            last_err = err0
            err0_code = str(err0).split(":")[0].strip() or "E_UNKNOWN"
            rejected_attempts: list[dict[str, Any]] = []
            if turn0_code.strip():
                rejected_attempts.append(
                    {
                        "turn": 0,
                        "passed": False,
                        "code": turn0_code,
                        "error_code": err0_code,
                        "error_detail": str(err0)[:240],
                    }
                )
            use_meta_repair_sched = use_meta and mod == "noble_v3" and (active_meta_gen >= meta_repair_min_gen)
            use_action_selector = (
                use_meta_repair_sched
                and hasattr(meta_sb, "has_hook")
                and meta_sb.has_hook("select_next_repair_action")
            )
            c_res0: list[bool] = []
            f_cases0: list[dict[str, Any]] = []
            if _mode_100x_v6_s and use_action_selector and err0_code.startswith("E_EVAL_"):
                c_res0, f_cases0 = _probe_frontier_per_case(task, g0_text)
            attempts_history: list[dict[str, Any]] = [
                {
                    "turn": 0,
                    "code": turn0_code,
                    "error": str(err0)[:400],
                    "error_code": err0_code,
                    "cases_passed": int(cp0),
                    "cases_total": int(ct0),
                    "case_results": c_res0,
                    "failing_cases": f_cases0,
                }
            ]
            best_idx = 0
            best_rank = (int(cp0), 1 if err0_code.startswith("E_EVAL_") else 0)
            p1_limit = min(3, n_turns_base) if _mode_100x_v6_s else n_turns_base
            meta_sched = (
                meta_sb.plan_repair_schedule(prompt, last_code, last_err, max(n_turns_base, 8) if _mode_100x_v6_s else n_turns_base, default_temps=anneal_temps[:6])
                if (use_meta_repair_sched and not use_action_selector)
                else None
            )
            solved, row, last_code, last_err, best_idx, best_rank = _run_repair_turns(
                idx=idx,
                task=task,
                ep_task=ep_task,
                turn_start=1,
                turn_end=p1_limit,
                total_turns_planned=n_turns_base,
                turn0_code=turn0_code,
                last_code=last_code,
                last_err=last_err,
                attempts_history=attempts_history,
                best_idx=best_idx,
                best_rank=best_rank,
                rejected_attempts=rejected_attempts,
                use_action_selector=use_action_selector,
                meta_sched=meta_sched,
            )
            p1_calls = int(row["repair_turns_used"]) if (solved and row is not None) else p1_limit
            return {
                "idx": idx,
                "tid": tid,
                "task": task,
                "ep_task": ep_task,
                "ok0": False,
                "okr": solved,
                "row": row,
                "reused_t0": reused_t0,
                "turn0_code": turn0_code,
                "last_code": last_code,
                "last_err": last_err,
                "attempts_history": attempts_history,
                "best_idx": best_idx,
                "best_rank": best_rank,
                "rejected_attempts": rejected_attempts,
                "use_action_selector": use_action_selector,
                "meta_sched": meta_sched,
                "p1_limit": p1_limit,
                "phase1_calls": p1_calls,
            }

        with ThreadPoolExecutor(max_workers=search_workers) as pool:
            p1_states = sorted(pool.map(_solve_phase1, list(enumerate(dev_rows))), key=lambda s: int(s["idx"]))

        # F6: Under RSI_100X_V6=1, run Phase 2 symmetrically across BOTH G_next and frozen_G0!
        if _mode_100x_v6_s:
            import v6_adaptive_frontier as v6af

            misses_p1 = [s for s in p1_states if not s["ok0"]]
            p1_plan_inputs = [
                {
                    "task_id": s["tid"],
                    "solved": bool(s["okr"]),
                    "attempts_count": int(s["phase1_calls"]),
                    "best_cases_passed": max((int(a.get("cases_passed", 0)) for a in s["attempts_history"]), default=0),
                    "any_compiled_eval": any(
                        str(a.get("error_code", "")).startswith("E_EVAL_") for a in s["attempts_history"]
                    ),
                }
                for s in misses_p1
            ]
            extra_by_tid = v6af.plan_adaptive_phase2_turns(
                p1_plan_inputs,
                phase1_turns=min(3, n_turns_base),
                base_budget_per_miss=n_turns_base,
                max_total_turns_per_task=8,
            )
            p2_jobs = [
                (s, int(extra_by_tid.get(s["tid"], 0)))
                for s in p1_states
                if (not s["okr"]) and int(extra_by_tid.get(s["tid"], 0)) > 0
            ]
            if p2_jobs:
                def _run_phase2_one(job: tuple[dict[str, Any], int]) -> tuple[int, bool, dict[str, Any] | None]:
                    s, extra_n = job
                    t_start = int(s["p1_limit"]) + 1
                    t_end = t_start + extra_n - 1
                    solved2, row2, _lc, _le, _bi, _br = _run_repair_turns(
                        idx=int(s["idx"]),
                        task=s["task"],
                        ep_task=str(s["ep_task"]),
                        turn_start=t_start,
                        turn_end=t_end,
                        total_turns_planned=t_end,
                        turn0_code=str(s["turn0_code"]),
                        last_code=str(s["last_code"]),
                        last_err=str(s["last_err"]),
                        attempts_history=s["attempts_history"],
                        best_idx=int(s["best_idx"]),
                        best_rank=s["best_rank"],
                        rejected_attempts=s["rejected_attempts"],
                        use_action_selector=bool(s["use_action_selector"]),
                        meta_sched=s["meta_sched"],
                    )
                    return int(s["idx"]), solved2, row2

                with ThreadPoolExecutor(max_workers=min(search_workers, len(p2_jobs))) as pool2:
                    p2_out = list(pool2.map(_run_phase2_one, p2_jobs))
                by_idx = {int(s["idx"]): s for s in p1_states}
                for idx2, solved2, row2 in p2_out:
                    if solved2 and row2 is not None:
                        by_idx[idx2]["okr"] = True
                        by_idx[idx2]["row"] = row2

        t0_ok: dict[str, bool] = {}
        rep_ok: dict[str, bool] = {}
        sft_rows: list[dict[str, Any]] = []
        arm_reuse_hits = 0
        arm_traces: list[dict[str, Any]] = []
        for s in p1_states:
            tid = str(s["tid"])
            t0_ok[tid] = bool(s["ok0"])
            rep_ok[tid] = bool(s["okr"])
            if s["reused_t0"]:
                arm_reuse_hits += 1
            if s["row"] is not None:
                sft_rows.append(s["row"])
            if s["attempts_history"]:
                t_attempts = list(s["rejected_attempts"])
                if s["row"] is not None and s["row"].get("code"):
                    t_attempts.append(
                        {
                            "turn": int(s["row"].get("repair_turns_used", 0)),
                            "passed": True,
                            "code": str(s["row"]["code"]),
                            "error_code": "",
                            "error_detail": "",
                        }
                    )
                arm_traces.append(
                    {
                        "task_id": tid,
                        "domain": str(s["task"].get("domain") or "unknown"),
                        "split": "dev",
                        "prompt": _format_frontier_user_prompt(str(s["task"]["prompt"]), str(s["task"].get("modality", "noble_v3"))),
                        "attempts": t_attempts,
                    }
                )
        return t0_ok, rep_ok, sft_rows, arm_reuse_hits, arm_traces

    g_traces_all: list[dict[str, Any]] = []
    try:
        g_t0, g_rep, g_sft_raw, g_reuse, g_traces_all = _search_arm("g_next", parent_router, use_meta=True)
        # Apply `MetaImproverProgram.select_and_weight_sft` (strictly preserving verified input rows!)
        g_fix_rows = [r for r in g_sft_raw if r.get("is_fix")]
        g_t0_rows = [r for r in g_sft_raw if not r.get("is_fix")]
        g_by_tid = {str(r["task_id"]): r for r in g_sft_raw}
        curated = meta_sb.select_and_weight_sft(
            g_fix_rows,
            g_t0_rows,
            {"repair_diff_weight": policy.repair_diff_weight, "turn0_weight": 1.0},
        )
        g_sft: list[dict[str, Any]] = []
        for item in curated:
            base_row = dict(g_by_tid[str(item["task_id"])])
            base_row["sample_weight"] = float(item["sample_weight"])
            g_sft.append(base_row)
        # Stage-0 B1 fix: activate M_3 symmetrically on BOTH G_next and frozen_G0 under RSI_100X_V4=1!
        f_t0, f_rep, f_sft, f_reuse, _f_traces = _search_arm("frozen_g0", None, use_meta=_mode_100x_v4_s)
        triage_turn0_reuse_hits = g_reuse + f_reuse
    finally:
        if search_vpool is not None:
            search_vpool.close()

    compiler_trap_pairs_count = 0
    if _mode_100x_v6_s and g_traces_all:
        import v6_dev_skill_bank as v6dsb

        trap_pairs = v6dsb.mine_all_task_compiler_trap_pairs(g_traces_all, max_pairs=16)
        compiler_trap_pairs_count = len(trap_pairs)
        _write_jsonl(ws / "dev_compiler_trap_pairs.jsonl", trap_pairs)

    # Strictly cross-family deranged shuffled placebo targets (ZERO same-family variant leakage,
    # even when only 1 of 3 deep families solves on DEV, using other proposed DEV families as donors!)
    fallback_pl_donors: list[dict[str, Any]] = []
    for pr in _read_jsonl(ws / "proposed_frontier.jsonl"):
        rsrc = str(pr.get("ref_code_source") or "").strip()
        if rsrc:
            pmod = str(pr.get("modality", "noble_v3"))
            fallback_pl_donors.append(
                {
                    "task_id": str(pr.get("task_id", "")),
                    "family_id": str(pr.get("family_id") or pr.get("task_id") or ""),
                    "domain": str(pr.get("domain", "")),
                    "modality": pmod,
                    "completion": _format_fenced_completion(rsrc, pmod),
                }
            )
    pl_sft = oem.build_cross_family_deranged_placebo(g_sft, fallback_donors=fallback_pl_donors)

    _write_jsonl(ws / "sft_g_next.jsonl", g_sft)
    _write_jsonl(
        ws / "sft_g_next_noble.jsonl",
        [r for r in g_sft if str(r.get("modality", "noble_v3")) == "noble_v3"],
    )
    _write_jsonl(ws / "sft_frozen.jsonl", f_sft)
    _write_jsonl(ws / "sft_placebo_shuf.jsonl", pl_sft)

    vt_objs = [
        oef.VerifiedFrontierTask(
            task_id=str(r["task_id"]),
            epoch_index=int(r["epoch_index"]),
            domain=str(r["domain"]),
            fn_name=str(r["fn_name"]),
            signature=str(r["signature"]),
            spec=str(r["spec"]),
            prompt=str(r["prompt"]),
            require_ct=bool(r["require_ct"]),
            require_pre_count=int(r["require_pre_count"]),
            public_cases=tuple(r["public_cases"]),
            hidden_cases=tuple(r["hidden_cases"]),
            ref_code_sha256=str(r["ref_code_sha256"]),
            spec_sha256=str(r["spec_sha256"]),
        )
        for r in dev_rows
    ]
    _kept, band = oef.filter_goldilocks_frontier(vt_objs, turn0_passed=g_t0, repair_passed=g_rep)
    summary = {
        "triage_turn0_reuse_hits": triage_turn0_reuse_hits,
        "meta_repair_min_gen": meta_repair_min_gen,
        "search_endpoints_count": len(search_endpoints),
        "elapsed_secs": round(time.perf_counter() - t0, 2),
        "goldilocks": band,
        "g_next_sft_rows": len(g_sft),
        "g_next_fix_rows": sum(1 for r in g_sft if r.get("is_fix")),
        "frozen_sft_rows": len(f_sft),
        "frozen_fix_rows": sum(1 for r in f_sft if r.get("is_fix")),
        "placebo_sft_rows": len(pl_sft),
        "frozen_turn0_hits": sum(1 for v in f_t0.values() if v),
        "frozen_repair_hits": sum(1 for v in f_rep.values() if v),
        "v6_adaptive_phase2": _mode_100x_v6_s,
        "v6_compiler_trap_pairs": compiler_trap_pairs_count,
    }
    _write_json(ws / "search_frontier_summary.json", summary)
    print(json.dumps(summary))
    return 0


def cmd_materialize_eval_for_solved_families(args: argparse.Namespace) -> int:
    """F1 (`100x RSI v6`): Strictly AFTER DEV search (`sft_g_next.jsonl` & `sft_frozen.jsonl`) and
    strictly BEFORE `train-epoch` / `eval-epoch`, re-allocate all `target_eval_total` (36) fresh
    unseen EVAL variants across the SYMMETRIC union `solved_by(G_next) U solved_by(frozen_G0)`
    using strictly disjoint `(P_A, P_B)` pairs verified via `ThreadSafeNobleVerifierPool`."""
    ws = Path(args.ws).resolve()
    t0 = time.perf_counter()
    target_eval = max(6, int(getattr(args, "target_eval_total", 36)))
    target_anchor = max(2, int(getattr(args, "anchor_next_total", 6)))
    noble_bin = str(getattr(args, "noble_bin", DEFAULT_NOBLE_BIN))

    meta_path = ws / "selected_families_meta.json"
    if os.environ.get("RSI_DEFERRED_EVAL_EXPANSION", "1").strip() == "0":
        out = {
            "status": "SKIPPED_OPT_OUT_ENV",
            "eval_count": len(_read_jsonl(ws / "frontier_eval.jsonl")),
            "elapsed_secs": 0.0,
        }
        _write_json(ws / "materialize_eval_summary.json", out)
        print(json.dumps(out))
        return 0
    if not meta_path.is_file():
        out = {"status": "SKIPPED_NO_SELECTED_META", "eval_count": len(_read_jsonl(ws / "frontier_eval.jsonl")), "elapsed_secs": 0.0}
        _write_json(ws / "materialize_eval_summary.json", out)
        print(json.dumps(out))
        return 0

    meta_obj = json.loads(meta_path.read_text(encoding="utf-8"))
    all_fams = list(meta_obj.get("families") or [])
    epoch_idx = int(meta_obj.get("epoch_index", 0))
    g_sft = _read_jsonl(ws / "sft_g_next.jsonl") if (ws / "sft_g_next.jsonl").is_file() else []
    f_sft = _read_jsonl(ws / "sft_frozen.jsonl") if (ws / "sft_frozen.jsonl").is_file() else []
    # Strictly symmetric union across BOTH `G_next` and `frozen_G0` (zero arm-selection bias!)
    active_fids = sorted(
        {
            str(r.get("family_id") or "").strip()
            for r in (g_sft + f_sft)
            if str(r.get("family_id") or "").strip()
        }
    )
    active_fams = [m for m in all_fams if str(m.get("family_id", "")) in active_fids]
    if not active_fams or len(active_fams) >= len(all_fams):
        out = {
            "status": "KEPT_EXISTING_ALL_ACTIVE" if active_fams else "KEPT_EXISTING_NO_ACTIVE",
            "active_families": [str(m.get("family_id", "")) for m in active_fams],
            "total_families": len(all_fams),
            "eval_count": len(_read_jsonl(ws / "frontier_eval.jsonl")),
            "elapsed_secs": round(time.perf_counter() - t0, 2),
        }
        _write_json(ws / "materialize_eval_summary.json", out)
        print(json.dumps(out))
        return 0

    dev_rows = _read_jsonl(ws / "frontier_dev.jsonl") if (ws / "frontier_dev.jsonl").is_file() else []
    dev_tids = {str(r.get("task_id", "")) for r in dev_rows}
    dev_prompts = {str(r.get("prompt", "")) for r in dev_rows if r.get("prompt")}
    dev_spec_shas = {str(r.get("spec_sha256", "")) for r in dev_rows if r.get("spec_sha256")}
    # Stage-0 B3 fix: also exclude all prior_exposed_specs.jsonl and heldout_anchor_specs.jsonl + intra-batch dedup!
    prior_excl_prompts: set[str] = set(dev_prompts)
    prior_excl_spec_shas: set[str] = set(dev_spec_shas)
    for excl_fname in ("prior_exposed_specs.jsonl", "heldout_anchor_specs.jsonl"):
        ep_f = ws / excl_fname
        if ep_f.is_file():
            for pr in _read_jsonl(ep_f):
                sp_t = str(pr.get("spec") or pr.get("prompt") or "").strip()
                if sp_t:
                    prior_excl_prompts.add(sp_t)
                    prior_excl_spec_shas.add(hashlib.sha256(sp_t.encode("utf-8")).hexdigest())
                if pr.get("spec_sha256"):
                    prior_excl_spec_shas.add(str(pr["spec_sha256"]))
    seen_new_prompts: set[str] = set()
    seen_new_spec_shas: set[str] = set()

    n_act = len(active_fams)
    eval_quotas = [target_eval // n_act + (1 if i < (target_eval % n_act) else 0) for i in range(n_act)]
    anc_quotas = [target_anchor // n_act + (1 if i < (target_anchor % n_act) else 0) for i in range(n_act)]

    import shift_left_verifier as slv_mat

    vpool_mat = slv_mat.ThreadSafeNobleVerifierPool(noble_bin=Path(noble_bin), max_workers=6)
    new_eval_rows: list[dict[str, Any]] = []
    new_anc_rows: list[dict[str, Any]] = []
    per_fam_counts: dict[str, dict[str, int]] = {}
    try:
        for f_i, fm in enumerate(active_fams):
            want_e = eval_quotas[f_i]
            want_a = anc_quotas[f_i]
            want_tot = want_e + want_a
            used_set = {(int(p[0]), int(p[1])) for p in (fm.get("used_param_pairs") or []) if len(p) == 2}
            rng_m = random.Random(20296000 + epoch_idx * 131 + f_i * 977)
            fresh_pairs: list[tuple[int, int]] = []
            # Stage-0 B2 fix: strictly match DEV parameter distribution `[7, 63] odd x [3, 31]` (841 unique pairs, zero TRAIN/VAL shift!)
            attempts_p = 0
            while len(fresh_pairs) < want_tot + 16 and attempts_p < 5000:
                attempts_p += 1
                cand_p = (rng_m.randint(7, 63) | 1, rng_m.randint(3, 31))
                if cand_p not in used_set and cand_p not in fresh_pairs:
                    fresh_pairs.append(cand_p)
            n_vars = oem.expand_noble_family_variants(
                base_spec=str(fm["spec"]),
                base_source=str(fm["ref_code_source"]),
                base_fn_name=str(fm["fn_name"]),
                param_pairs=fresh_pairs,
            )
            verified_vars: list[dict[str, Any]] = []
            for vi, nv in enumerate(n_vars):
                if len(verified_vars) >= want_tot:
                    break
                raw_syn = f"SPEC: {nv['spec']}\n```rust\n{nv['source']}\n```"
                p_obj, _perr = oef.parse_noble_proposal(
                    raw_syn,
                    domain=str(fm["domain"]),
                    seed=20296500 + epoch_idx * 101 + f_i * 53 + vi * 17,
                )
                if p_obj is None:
                    continue
                tid_new = f"{fm['task_id']}_ev6_{len(verified_vars):02d}"
                if tid_new in dev_tids:
                    continue
                vt_v, _verr = oef.verify_noble_proposal_with_compiler(
                    p_obj,
                    task_id=tid_new,
                    epoch_index=epoch_idx,
                    noble_bin=noble_bin,
                    verifier_pool=vpool_mat,
                )
                if vt_v is None:
                    continue
                vd = vt_v.to_dict()
                vd_prompt = str(vd.get("prompt", ""))
                vd_spec_sha = str(vd.get("spec_sha256") or "")
                vd_spec_txt = str(vd.get("spec") or "").strip()
                vd_spec_txt_sha = hashlib.sha256(vd_spec_txt.encode("utf-8")).hexdigest() if vd_spec_txt else ""
                if (
                    vd_prompt in prior_excl_prompts
                    or vd_prompt in seen_new_prompts
                    or (vd_spec_sha and (vd_spec_sha in prior_excl_spec_shas or vd_spec_sha in seen_new_spec_shas))
                    or (vd_spec_txt_sha and (vd_spec_txt_sha in prior_excl_spec_shas or vd_spec_txt_sha in seen_new_spec_shas))
                ):
                    continue
                seen_new_prompts.add(vd_prompt)
                if vd_spec_sha:
                    seen_new_spec_shas.add(vd_spec_sha)
                if vd_spec_txt_sha:
                    seen_new_spec_shas.add(vd_spec_txt_sha)
                vd["modality"] = "noble_v3"
                vd["family_id"] = str(fm["family_id"])
                if vi < len(fresh_pairs):
                    vd["param_pair"] = [int(fresh_pairs[vi][0]), int(fresh_pairs[vi][1])]
                verified_vars.append(vd)
            f_e = verified_vars[:want_e]
            f_a = verified_vars[want_e : want_e + want_a]
            new_eval_rows.extend(f_e)
            new_anc_rows.extend(f_a)
            per_fam_counts[str(fm["family_id"])] = {"eval": len(f_e), "anchor": len(f_a)}
    finally:
        vpool_mat.close()

    if len(new_eval_rows) >= min(12, target_eval // 2):
        # Atomic replacement strictly BEFORE train-epoch & eval-epoch!
        tmp_e = ws / "frontier_eval.jsonl.v6tmp"
        _write_jsonl(tmp_e, new_eval_rows)
        os.replace(tmp_e, ws / "frontier_eval.jsonl")
        if new_anc_rows:
            tmp_a = ws / "frontier_anchor_next.jsonl.v6tmp"
            _write_jsonl(tmp_a, new_anc_rows)
            os.replace(tmp_a, ws / "frontier_anchor_next.jsonl")
        status_str = "MATERIALIZED_ACTIVE_FAMILIES"
    else:
        status_str = "FALLBACK_KEPT_EXISTING_INSUFFICIENT_VERIFIED"

    out = {
        "status": status_str,
        "active_families": active_fids,
        "total_families": len(all_fams),
        "per_family_counts": per_fam_counts,
        "eval_count": len(_read_jsonl(ws / "frontier_eval.jsonl")),
        "anchor_next_count": len(_read_jsonl(ws / "frontier_anchor_next.jsonl")),
        "dev_eval_overlap": len(dev_prompts.intersection({str(r.get("prompt", "")) for r in new_eval_rows})),
        "elapsed_secs": round(time.perf_counter() - t0, 2),
    }
    _write_json(ws / "materialize_eval_summary.json", out)
    print(json.dumps(out))
    return 0


def _partition_sft_rows_by_new_slots(
    rows: Sequence[Mapping[str, Any]],
    *,
    exp_router: rsr.UnsupervisedSkillRouter,
    new_slots: Sequence[int],
    raw_prompt_by_tid: Mapping[str, str],
    min_rows_per_slot: int = 2,
    max_specialists: int = 3,
) -> dict[int, list[dict[str, Any]]]:
    """Deterministically partition DEV SFT rows across `exp_router`'s newly added slots using
    exact raw DEV prompts (`raw_prompt_by_tid`) so train-time and eval-time routing match 100%."""
    new_set = set(int(s) for s in new_slots)
    buckets: dict[int, list[dict[str, Any]]] = {int(s): [] for s in new_slots}
    for row in rows:
        tid = str(row.get("task_id", ""))
        raw_p = raw_prompt_by_tid.get(tid) or str(row.get("prompt", ""))
        dec = exp_router.route(raw_p, ignore_admitted_filter=True)
        if dec.cluster_id in new_set:
            buckets[int(dec.cluster_id)].append(dict(row))
    qualified = [
        (s, b) for s, b in buckets.items() if len(b) >= int(min_rows_per_slot)
    ]
    qualified.sort(key=lambda item: (-len(item[1]), item[0]))
    return {s: b for s, b in qualified[: max(1, int(max_specialists))]}


def select_similarity_gated_warmstart_parent(
    slot_rows: Sequence[Mapping[str, Any]],
    *,
    exp_router: rsr.UnsupervisedSkillRouter,
    prior_k: int,
    parent_adapter_names: Mapping[int, str],
    avail_map: Mapping[str, str],
    raw_prompt_by_tid: Mapping[str, str],
    min_cos: float = 0.20,
) -> tuple[str | None, str | None, float]:
    """Choose the highest-cosine prior specialist for a new cluster, or fall back to `G0_raw` (`None`)
    when all prior skills are orthogonal (`best_cos < min_cos`), preventing negative KL transfer."""
    # Compute per-slot mean cosine (not averaged across multi-slot adapters like g1_c1/g1_c3,
    # avoiding dilution when a new cluster strongly matches one centroid of a 2-slot adapter).
    slot_sums: dict[int, float] = {}
    slot_counts: dict[int, int] = {}
    for row in slot_rows:
        tid = str(row.get("task_id", ""))
        raw_p = raw_prompt_by_tid.get(tid) or str(row.get("prompt", ""))
        scores = exp_router.raw_scores(raw_p)
        for p_slot in range(min(int(prior_k), len(scores))):
            ad_name = parent_adapter_names.get(p_slot)
            if not ad_name or ad_name == "base_model" or ad_name not in avail_map:
                continue
            slot_sums[p_slot] = slot_sums.get(p_slot, 0.0) + float(scores[p_slot])
            slot_counts[p_slot] = slot_counts.get(p_slot, 0) + 1
    if not slot_sums:
        return None, None, 0.0
    ranked = sorted(
        (
            (slot_sums[ps] / slot_counts[ps], parent_adapter_names[ps], ps)
            for ps in slot_sums
            if slot_counts[ps] > 0
        ),
        key=lambda item: (-item[0], item[1], item[2]),
    )
    best_cos, best_ad, _ = ranked[0]
    if best_cos >= float(min_cos):
        return best_ad, avail_map[best_ad], round(best_cos, 6)
    return None, None, round(best_cos, 6)


def cmd_train_epoch(args: argparse.Namespace) -> int:
    """Train `G_{t+1}` (warm-started per-cluster specialists from `ChampionState_t`), matched-budget
    cold-start `frozen_G0` specialists, and `placebo_shuffled` on the warm `nemotron-trainer-daemon`."""
    ws = Path(args.ws).resolve()
    state_path = Path(args.state_path).resolve()
    st = oel.ChampionState.load(state_path, verify_files=True)
    plan = json.loads((ws / "epoch_plan.json").read_text(encoding="utf-8"))
    policy = oel.PolicyGenome.from_dict(plan["policy_genome"])
    epoch_id = str(plan["epoch_id"])
    next_gen = int(plan["candidate_generation"])
    rem_base = str(args.remote_adapters_base).rstrip("/")
    rem_data = f"{rem_base}/{epoch_id}/sft_data"

    # Warm-start `G_{t+1}` via active `MetaImproverProgram.select_warmstart_parent`
    meta_sb = _load_active_meta_sandbox(
        ws,
        prefer_epoch_start=(
            os.environ.get("RSI_100X_V2", "0").strip() == "1"
            or os.environ.get("RSI_100X_V3", "0").strip() == "1"
            or os.environ.get("RSI_100X_V4", "0").strip() == "1"
            or os.environ.get("RSI_100X_V5", "0").strip() == "1"
            or os.environ.get("RSI_100X_V6", "0").strip() == "1"
        ),
    )
    avail_map = {rec.adapter_name: rec.remote_path for rec in st.adapter_registry}
    slot_to_ad = {
        str(s): rec.adapter_name
        for rec in st.adapter_registry
        for s in rec.slot_ids
    }
    lineage_ctx = {
        "available_adapters": sorted(avail_map.keys()),
        "slot_to_adapter": slot_to_ad,
        "adapter_dev_gains": {
            rec.adapter_name: float(rec.origin_generation) for rec in st.adapter_registry
        },
    }
    chosen_parent_name = meta_sb.select_warmstart_parent(f"gen{next_gen}_frontier", lineage_ctx)
    parent_init = (
        avail_map.get(chosen_parent_name)
        if chosen_parent_name
        else (st.adapter_registry[-1].remote_path if st.adapter_registry else None)
    )
    t0 = time.perf_counter()
    empty_rep = ws / "empty_replay.jsonl"
    empty_rep.write_text("", encoding="utf-8")

    jobs: list[dict[str, Any]] = []
    local_sync_files: list[Path] = [empty_rep]

    all_g_rows = _read_jsonl(ws / "sft_g_next.jsonl")
    all_f_rows = _read_jsonl(ws / "sft_frozen.jsonl")
    noble_g_rows = [r for r in all_g_rows if str(r.get("modality", "noble_v3")) == "noble_v3"]
    py_g_rows = [r for r in all_g_rows if str(r.get("modality", "noble_v3")) == "python_algo_verified"]

    py_parent_init = next(
        (rec.remote_path for rec in reversed(st.adapter_registry) if "_py" in rec.adapter_name),
        None,
    )

    # Per-cluster specialist mode (mirrors v58/v59 G1/G2 winning architecture) when exp_router has >= 2
    # qualified new slots with >= 2 DEV SFT rows each (capped at 2 specialists -> max 5 jobs <= 7,200s DEV cap!).
    exp_router_path = ws / "router_expanded_prelim.json"
    dev_rows = _read_jsonl(ws / "frontier_dev.jsonl")
    raw_prompt_by_tid = {str(r.get("task_id", "")): str(r.get("prompt", "")) for r in dev_rows if r.get("task_id")}
    g_slot_buckets: dict[int, list[dict[str, Any]]] = {}
    f_slot_buckets: dict[int, list[dict[str, Any]]] = {}
    max_sp = max(1, min(2, (16 - len(st.adapter_registry) - 1) // 2))
    if exp_router_path.is_file() and dev_rows:
        exp_rtr = rsr.UnsupervisedSkillRouter.load(exp_router_path)
        new_slots = tuple(range(int(plan.get("router_k", st.router_k)), exp_rtr.k))
        g_slot_buckets = _partition_sft_rows_by_new_slots(
            all_g_rows, exp_router=exp_rtr, new_slots=new_slots, raw_prompt_by_tid=raw_prompt_by_tid, max_specialists=max_sp
        )
        f_slot_buckets = _partition_sft_rows_by_new_slots(
            all_f_rows, exp_router=exp_rtr, new_slots=new_slots, raw_prompt_by_tid=raw_prompt_by_tid, max_specialists=max_sp
        )

    fallback_parent_name = chosen_parent_name or (st.adapter_registry[-1].adapter_name if st.adapter_registry else None)
    min_cos_env = os.environ.get("RSI_WARMSTART_MIN_COS", "0.20").strip()
    try:
        warmstart_min_cos = max(0.0, min(1.0, float(min_cos_env)))
    except ValueError:
        warmstart_min_cos = 0.20
    parent_slot_adapter_map = {
        int(s): rec.adapter_name
        for rec in st.adapter_registry
        for s in rec.slot_ids
    }
    slot_warmstart_diagnostics: dict[str, dict[str, Any]] = {}
    slot_warmstart_blends: dict[str, list[dict[str, Any]]] = {}
    _mode_100x_train = os.environ.get("RSI_100X_MODE", "0").strip() == "1"
    _mode_100x_v6_train = os.environ.get("RSI_100X_V6", "0").strip() == "1"
    _mode_100x_v5_train = os.environ.get("RSI_100X_V5", "0").strip() == "1" or _mode_100x_v6_train
    _mode_100x_v4_train = os.environ.get("RSI_100X_V4", "0").strip() == "1" or _mode_100x_v5_train
    _mode_100x_v3_train = os.environ.get("RSI_100X_V3", "0").strip() == "1" or _mode_100x_v4_train
    _mode_100x_v2_train = os.environ.get("RSI_100X_V2", "0").strip() == "1" or _mode_100x_v3_train
    _use_shadow_donors = (
        os.environ.get("RSI_SHADOW_DONOR_POOL", "1" if _mode_100x_v3_train else "0").strip() == "1"
    )
    _lmp_env = os.environ.get("RSI_LOGIT_MARGIN_PROBE_ENABLE")
    if _lmp_env is None or _lmp_env.strip() == "":
        _lmp_env = os.environ.get("RSI_LOGIT_MARGIN_PROBE", "1" if _mode_100x_v3_train else "0")
    _use_logit_margin_probe = _lmp_env.strip() == "1"
    _use_weight_surgery_sweep = (
        os.environ.get("RSI_WEIGHT_SURGERY_SWEEP", "1" if _mode_100x_v3_train else "0").strip() == "1"
    )
    _verified_shadow_donors_cache: list[Any] | None = None
    _skipped_missing_shadow_donors: list[str] = []
    _use_hier_merge = (
        os.environ.get("RSI_HIERARCHICAL_LORA_MERGE", "1" if (_mode_100x_train or _mode_100x_v2_train) else "0").strip() == "1"
    )
    _use_ast_sim = (
        os.environ.get("RSI_AST_WARMSTART_SIM", "1" if _mode_100x_v2_train else "0").strip() == "1"
    )
    _sec_cos_default = 0.15 if _mode_100x_v5_train else (0.18 if _mode_100x_v2_train else 0.25)
    _sec_cos_raw = os.environ.get("RSI_SECOND_MIN_COS", "").strip()
    try:
        second_min_cos = float(_sec_cos_raw) if _sec_cos_raw else _sec_cos_default
    except ValueError:
        second_min_cos = _sec_cos_default
    _use_skill_replay = (
        os.environ.get("RSI_SKILL_REPLAY", "1" if _mode_100x_v2_train else "0").strip() == "1"
    )
    _replay_max_raw = os.environ.get("RSI_SKILL_REPLAY_MAX", "4").strip()
    skill_replay_max = max(0, min(8, int(_replay_max_raw))) if _replay_max_raw.isdigit() else 4
    slot_replay_files: dict[str, Path] = {}
    slot_replay_manifests: dict[str, dict[str, Any]] = {}
    prior_slot_feats: dict[int, frozenset[str]] | None = None
    if _use_ast_sim and exp_router_path.is_file():
        import compositional_skill_lib as csl

        prior_k_tmp = int(plan.get("router_k", st.router_k))
        prior_slot_feats = {}
        prior_exp_p = Path(str(plan.get("prior_exposed_path", "")))
        if prior_exp_p.is_file():
            slot_text_acc: dict[int, list[str]] = {}
            for pr in _read_jsonl(prior_exp_p)[:160]:
                sp_txt = str(pr.get("spec") or pr.get("prompt") or "")
                if not sp_txt:
                    continue
                sc = exp_rtr.raw_scores(sp_txt)
                if sc and prior_k_tmp > 0:
                    best_ps = max(range(min(prior_k_tmp, len(sc))), key=lambda s_i: float(sc[s_i]))
                    slot_text_acc.setdefault(best_ps, []).append(sp_txt)
            for ps, txts in slot_text_acc.items():
                sample = txts[:20]
                feat_counts: dict[str, int] = {}
                for t_s in sample:
                    for f_name in csl.extract_noble_structural_features(t_s):
                        feat_counts[f_name] = feat_counts.get(f_name, 0) + 1
                min_freq = max(1, (len(sample) + 3) // 4)
                prior_slot_feats[ps] = frozenset(f for f, cnt in feat_counts.items() if cnt >= min_freq)
        for ps in range(min(prior_k_tmp, len(exp_rtr.centroids))):
            if ps not in prior_slot_feats or not prior_slot_feats[ps]:
                prior_slot_feats[ps] = csl.extract_noble_structural_features(
                    " ".join(str(k) for k in exp_rtr.centroids[ps].keys())
                )
    job_specs: list[tuple[str, Path, str | None, bool, str | None]] = []
    # Symmetric per-cluster specialist mode whenever >= 1 new slot qualifies (`>= 2` rows) on pure-Noble
    # frontiers (or >= 2 slots in multidomain mode), preventing 1-row orphan slots from polluting a
    # specialist's clean cluster rows (Mneme ALBI Rule #1: beats_frozen(X) :- has_cluster_specialist(X)).
    multidomain_dual = len(noble_g_rows) >= 2 and len(py_g_rows) >= 2
    cluster_specialist_mode = len(g_slot_buckets) >= (2 if multidomain_dual else 1)
    v6_bank_added_by_slot: dict[str, int] = {}
    if cluster_specialist_mode:
        prior_k_val = int(plan.get("router_k", st.router_k))
        cur_fams = {str(r.get("family_id") or "") for r in dev_rows if r.get("family_id")}
        cur_spec_shas: set[str] = set()
        for r in dev_rows:
            if r.get("spec_sha256"):
                cur_spec_shas.add(str(r["spec_sha256"]))
            p_raw = str(r.get("prompt", ""))
            if p_raw:
                cur_spec_shas.add(hashlib.sha256(p_raw.encode("utf-8")).hexdigest())
                p_fmt = _format_frontier_user_prompt(p_raw, str(r.get("modality", "noble_v3")))
                cur_spec_shas.add(hashlib.sha256(p_fmt.encode("utf-8")).hexdigest())
        prior_ep_dirs = sorted(p for p in state_path.parent.glob("meta_epoch_*") if p.is_dir() and p.resolve() != ws)
        v6_dev_bank_rows: list[dict[str, Any]] = []
        if _mode_100x_v6_train:
            import v6_dev_skill_bank as v6dsb

            eval_excl_fams = set(cur_fams)
            eval_excl_shas = set(cur_spec_shas)
            for excl_ev_name in ("frontier_eval.jsonl", "frontier_anchor_next.jsonl"):
                if (ws / excl_ev_name).is_file():
                    for er in _read_jsonl(ws / excl_ev_name):
                        if er.get("family_id"):
                            eval_excl_fams.add(str(er["family_id"]))
                        if er.get("spec_sha256"):
                            eval_excl_shas.add(str(er["spec_sha256"]))
                        ep_raw = str(er.get("prompt", ""))
                        if ep_raw:
                            eval_excl_shas.add(hashlib.sha256(ep_raw.encode("utf-8")).hexdigest())
                            ep_fmt = _format_frontier_user_prompt(ep_raw, str(er.get("modality", "noble_v3")))
                            eval_excl_shas.add(hashlib.sha256(ep_fmt.encode("utf-8")).hexdigest())
            v6_dev_bank_rows = v6dsb.build_verified_dev_skill_bank(
                state_path.parent,
                exclude_epoch=ws.name,
                exclude_family_ids=eval_excl_fams,
                exclude_spec_sha256s=eval_excl_shas,
                max_epochs_back=12,
                max_total_rows=200,
            )
        for slot_id in sorted(g_slot_buckets.keys()):
            sp_path = ws / f"sft_g_next_s{slot_id}.jsonl"
            slot_train_rows = list(g_slot_buckets[slot_id])
            bank_added_fams: set[str] = set()
            bank_added_shas: set[str] = set()
            if _mode_100x_v6_train and v6_dev_bank_rows and len(slot_train_rows) < 9:
                import v6_dev_skill_bank as v6dsb

                dom_cnt_s: dict[str, int] = {}
                for sr in slot_train_rows:
                    sd_val = str(sr.get("domain") or "").strip()
                    if not sd_val:
                        for dr in dev_rows:
                            if str(dr.get("task_id", "")) == str(sr.get("task_id", "")):
                                sd_val = str(dr.get("domain") or "").strip()
                                break
                    if sd_val:
                        dom_cnt_s[sd_val] = dom_cnt_s.get(sd_val, 0) + 1
                slot_dom_v6 = max(dom_cnt_s.items(), key=lambda kv: kv[1])[0] if dom_cnt_s else ""
                max_add_v6 = min(6, 9 - len(slot_train_rows))
                bank_add = v6dsb.select_domain_matched_bank_rows(
                    slot_train_rows,
                    v6_dev_bank_rows,
                    slot_domain=slot_dom_v6,
                    max_add=max_add_v6,
                )
                if bank_add:
                    slot_train_rows.extend(bank_add)
                    v6_bank_added_by_slot[str(slot_id)] = len(bank_add)
                    for br in bank_add:
                        if br.get("family_id"):
                            bank_added_fams.add(str(br["family_id"]))
                        if br.get("spec_sha256"):
                            bank_added_shas.add(str(br["spec_sha256"]))
                        bp_raw = str(br.get("prompt", ""))
                        if bp_raw:
                            bank_added_shas.add(hashlib.sha256(bp_raw.encode("utf-8")).hexdigest())
            _write_jsonl(sp_path, slot_train_rows)
            tag_name = f"g{next_gen}_{epoch_id}_s{slot_id}"
            if _use_skill_replay and skill_replay_max > 0 and prior_ep_dirs:
                import compositional_skill_lib as csl

                slot_blob = "\n".join(
                    raw_prompt_by_tid.get(str(r.get("task_id", "")), str(r.get("prompt", ""))) + "\n" + str(r.get("completion", ""))
                    for r in g_slot_buckets[slot_id]
                )
                slot_feats = csl.extract_noble_structural_features(slot_blob)
                rep_rows_s, rep_man_s = csl.curate_dev_skill_replay_rows(
                    prior_ep_dirs,
                    current_epoch_index=int(plan.get("epoch_index", 0)),
                    current_family_ids=(cur_fams | bank_added_fams),
                    current_spec_sha256s=(cur_spec_shas | bank_added_shas),
                    target_features=slot_feats,
                    max_rows=skill_replay_max,
                )
                slot_replay_manifests[tag_name] = rep_man_s
                if rep_rows_s:
                    rep_path_s = ws / f"replay_g_next_s{slot_id}.jsonl"
                    _write_jsonl(rep_path_s, rep_rows_s)
                    slot_replay_files[tag_name] = rep_path_s
                    local_sync_files.append(rep_path_s)
            if exp_router_path.is_file() and dev_rows and warmstart_min_cos > 0.0:
                if _use_hier_merge:
                    import compositional_skill_lib as csl

                    eff_router_ws: Any = exp_rtr
                    eff_prior_k_ws = prior_k_val
                    eff_parent_map_ws = dict(parent_slot_adapter_map)
                    eff_avail_map_ws = dict(avail_map)
                    eff_prior_feats_ws = dict(prior_slot_feats) if prior_slot_feats is not None else {}
                    if _use_shadow_donors:
                        import shadow_donor_pool as sdp

                        if _verified_shadow_donors_cache is None:
                            loaded_donors = sdp.load_shadow_donor_pool(state_path.parent / "shadow_donor_pool.json")
                            if loaded_donors and not bool(args.dry_run):
                                # Stage-0 B4 fix: verify every shadow donor safetensors exists on Spark 2 before warm-start
                                check_cmd = " && ".join(
                                    f"if [ -f {shlex.quote(str(d.remote_path) + '/adapter_model.safetensors')} ]; then echo OK:{i}; else echo MISS:{i}; fi"
                                    for i, d in enumerate(loaded_donors)
                                )
                                try:
                                    chk_out = lfr._ssh(lfr.FORK_HOST, check_cmd)
                                    ok_idxs = {
                                        int(line.split(":", 1)[1])
                                        for line in chk_out.splitlines()
                                        if line.startswith("OK:") and line.split(":", 1)[1].isdigit()
                                    }
                                    _verified_shadow_donors_cache = [
                                        d for i, d in enumerate(loaded_donors) if i in ok_idxs
                                    ]
                                    _skipped_missing_shadow_donors.extend(
                                        d.adapter_name for i, d in enumerate(loaded_donors) if i not in ok_idxs
                                    )
                                except Exception as exc:  # noqa: BLE001
                                    print(
                                        f"[WARN] shadow_donor_pool Spark-2 path verification failed ({exc}); skipping shadow donors for this epoch",
                                        file=sys.stderr,
                                    )
                                    _verified_shadow_donors_cache = []
                            else:
                                _verified_shadow_donors_cache = loaded_donors
                        shadow_donors = _verified_shadow_donors_cache
                        if shadow_donors:
                            (
                                eff_avail_map_ws,
                                eff_parent_map_ws,
                                eff_prior_feats_ws,
                                eff_prior_k_ws,
                                eff_router_ws,
                            ) = sdp.build_warmstart_view_with_donors(
                                exp_rtr,
                                eff_avail_map_ws,
                                eff_prior_feats_ws,
                                shadow_donors,
                                prior_k=prior_k_val,
                                base_parent_adapter_names=eff_parent_map_ws,
                            )

                    hplan = csl.plan_hierarchical_warmstart_blend(
                        g_slot_buckets[slot_id],
                        exp_router=eff_router_ws,
                        prior_k=eff_prior_k_ws,
                        parent_adapter_names=eff_parent_map_ws,
                        avail_map=eff_avail_map_ws,
                        raw_prompt_by_tid=raw_prompt_by_tid,
                        min_cos=warmstart_min_cos,
                        second_min_cos=second_min_cos,
                        max_parents=2,
                        use_structural_sim=_use_ast_sim,
                        prior_slot_features=eff_prior_feats_ws if _use_ast_sim else None,
                    )
                    eff_parent_name = hplan.parents[0][0] if hplan.parents else None
                    sp_parent_path = hplan.parents[0][1] if hplan.parents else None
                    if hplan.mode == "hierarchical_blend" and len(hplan.parents) >= 2:
                        slot_warmstart_blends[tag_name] = [
                            {"adapter": ad, "path": p, "weight": w} for ad, p, w, _ in hplan.parents
                        ]
                    top3_cos: list[dict[str, Any]] | None = None
                    if _mode_100x_v3_train or _use_shadow_donors:
                        import shadow_donor_pool as sdp

                        top3_cos = sdp.compute_ranked_parent_cosines(
                            g_slot_buckets[slot_id],
                            exp_router=eff_router_ws,
                            prior_k=eff_prior_k_ws,
                            parent_adapter_names=eff_parent_map_ws,
                            avail_map=eff_avail_map_ws,
                            raw_prompt_by_tid=raw_prompt_by_tid,
                            use_structural_sim=_use_ast_sim,
                            prior_slot_features=eff_prior_feats_ws if _use_ast_sim else None,
                            top_k=3,
                        )
                    slot_warmstart_diagnostics[str(slot_id)] = hplan.to_dict() | {
                        "selected_parent": eff_parent_name or "G0_raw",
                        "best_prior_cos": hplan.top_cosine,
                        "min_cos_threshold": warmstart_min_cos,
                        "top_3_parent_cosines": top3_cos,
                    }
                else:
                    sim_ad, sim_path, sim_cos = select_similarity_gated_warmstart_parent(
                        g_slot_buckets[slot_id],
                        exp_router=exp_rtr,
                        prior_k=prior_k_val,
                        parent_adapter_names=parent_slot_adapter_map,
                        avail_map=avail_map,
                        raw_prompt_by_tid=raw_prompt_by_tid,
                        min_cos=warmstart_min_cos,
                    )
                    eff_parent_name = sim_ad
                    sp_parent_path = sim_path
                    slot_warmstart_diagnostics[str(slot_id)] = {
                        "selected_parent": sim_ad or "G0_raw",
                        "best_prior_cos": sim_cos,
                        "min_cos_threshold": warmstart_min_cos,
                    }
            else:
                sp_parent_name = meta_sb.select_warmstart_parent(str(slot_id), lineage_ctx)
                sp_parent_path = avail_map.get(sp_parent_name) if sp_parent_name else parent_init
                eff_parent_name = sp_parent_name if (sp_parent_name and sp_parent_name in avail_map) else fallback_parent_name
            job_specs.append((tag_name, sp_path, sp_parent_path, False, eff_parent_name))
    elif multidomain_dual:
        noble_sft_path = ws / "sft_g_next_noble.jsonl"
        py_sft_path = ws / "sft_g_next_python.jsonl"
        _write_jsonl(noble_sft_path, noble_g_rows)
        _write_jsonl(py_sft_path, py_g_rows)
        job_specs.append((f"g{next_gen}_{epoch_id}_noble", noble_sft_path, parent_init, False, chosen_parent_name))
        job_specs.append((f"g{next_gen}_{epoch_id}_py", py_sft_path, py_parent_init, False, None))
    else:
        job_specs.append((f"g{next_gen}_{epoch_id}", ws / "sft_g_next.jsonl", parent_init, False, chosen_parent_name))

    # Matched-budget symmetric per-cluster specialists for `frozen_G0` under the EXACT same threshold!
    if len(f_slot_buckets) >= (2 if multidomain_dual else 1):
        for slot_id in sorted(f_slot_buckets.keys()):
            fp_path = ws / f"sft_frozen_s{slot_id}.jsonl"
            _write_jsonl(fp_path, f_slot_buckets[slot_id])
            job_specs.append((f"frozen_{epoch_id}_s{slot_id}", fp_path, None, False, None))
    else:
        job_specs.append((f"frozen_{epoch_id}", ws / "sft_frozen.jsonl", None, False, None))

    job_specs.append((f"placebo_{epoch_id}", ws / "sft_placebo_shuf.jsonl", parent_init, True, chosen_parent_name))

    # Apply self-hosted `MetaImproverProgram.plan_training_recipe` (bounded fail-closed!)
    # Enforce proven consolidation convergence floors (`v58`/`v59`: lr >= 1.8e-4, steps >= 7,
    # epochs >= 3.0, grad_accum >= 2) so conservative meta-programs never undertrain (`loss > 1.0`).
    meta_recipe = meta_sb.plan_training_recipe(
        {
            "default_lr": float(policy.train_lr),
            "default_steps": int(policy.train_steps),
            "default_kl_beta": float(policy.kl_beta),
            "default_lora_rank": 16,
            "default_grad_accum": 2,
            "default_max_epochs": 3.0,
            "n_sft_rows": len(all_g_rows),
            "n_noble_rows": len(noble_g_rows),
            "n_python_rows": len(py_g_rows),
            "candidate_generation": next_gen,
            "history_len": len(st.history),
        }
    )
    min_steps_env = os.environ.get("RSI_MIN_TRAIN_STEPS", "").strip()
    min_steps_default = 12 if _mode_100x_v5_train else 7
    min_steps_floor = max(7, min(12, int(min_steps_env))) if min_steps_env.isdigit() else min_steps_default
    eff_lr = max(float(meta_recipe["learning_rate"]), float(policy.train_lr), 1.8e-4)
    eff_steps = max(int(meta_recipe["max_steps"]), int(policy.train_steps), min_steps_floor)
    eff_epochs = max(float(meta_recipe["max_epochs"]), 4.0 if _mode_100x_v5_train else 3.0)
    max_g_slot_n = max((len(v) for v in g_slot_buckets.values()), default=len(all_g_rows))
    eff_ga = (
        1
        if (_mode_100x_v5_train and 0 < max_g_slot_n <= 6)
        else max(int(meta_recipe["grad_accum"]), 2)
    )
    min_kl_env = os.environ.get("RSI_MIN_KL_BETA", "").strip()
    try:
        min_kl_floor = max(0.0, min(0.5, float(min_kl_env))) if min_kl_env else 0.0
    except ValueError:
        min_kl_floor = 0.0
    eff_kl = max(float(meta_recipe["kl_beta"]), min_kl_floor)

    # Exact train/eval system-prompt parity (`v58`/`v59` NOBLE_V3_SYSTEM_PROMPT for Noble rows,
    # SS_SYSTEM_PROMPT for Python rows — fixes the ep17/ep18 Python-prompt-on-Noble-rows bug!).
    def _system_prompt_for_rows(rows: Sequence[Mapping[str, Any]]) -> str:
        n_py = sum(1 for r in rows if str(r.get("modality", "noble_v3")) == "python_algo_verified")
        n_nb = len(rows) - n_py
        return sst.SS_SYSTEM_PROMPT if n_py > n_nb else nv3.NOBLE_V3_SYSTEM_PROMPT

    manifest_sys_prompt = _system_prompt_for_rows(all_g_rows)

    for j_idx, (tag, sft_file, init_from, shuf, parent_name_meta) in enumerate(job_specs):
        rows = _read_jsonl(sft_file)
        if len(rows) < 2:
            continue
        local_sync_files.append(sft_file)
        out_dir = f"{rem_base}/{epoch_id}/{tag}"
        rep_file_for_job = slot_replay_files.get(tag, empty_rep)
        has_skill_replay = tag in slot_replay_files
        job_entry: dict[str, Any] = {
            "adapter_name": tag,
            "cap_steps_by_pos_only": has_skill_replay,
            "init_adapter_dir": init_from,
            "init_adapter_name": parent_name_meta,
            "learning_rate": eff_lr,
            "max_steps": eff_steps,
            "out_adapter_dir": out_dir,
            "placebo_shuffled": bool(shuf),
            "preserve_replay_order": True,
            "replay_every_n_steps": 2 if has_skill_replay else 1,
            "replay_jsonl": f"{rem_data}/{rep_file_for_job.name}",
            "seed": 20289000 + int(plan["epoch_index"]) * 100 + j_idx * 17,
            "sft_jsonl": f"{rem_data}/{sft_file.name}",
            "system_prompt": _system_prompt_for_rows(rows),
        }
        if tag in slot_warmstart_blends:
            job_entry["init_adapter_blend"] = slot_warmstart_blends[tag]
        jobs.append(job_entry)

    _orpo_lam_raw = os.environ.get("RSI_CONTRASTIVE_ORPO_LAMBDA", "").strip()
    eff_orpo_lambda = (
        max(0.0, float(_orpo_lam_raw))
        if _orpo_lam_raw
        else (0.15 if _mode_100x_v2_train else (0.25 if _mode_100x_train else 0.0))
    )
    eff_orpo_beta = max(
        0.01,
        float(os.environ.get("RSI_CONTRASTIVE_ORPO_BETA", "0.20" if _mode_100x_v2_train else "0.15").strip() or "0.15"),
    )
    _use_orpo_diff_mask = (
        os.environ.get("RSI_DIFF_MASKED_ORPO", "1" if _mode_100x_v2_train else "0").strip() == "1"
    )
    manifest = {
        "base_model_dir": str(args.base_model_dir),
        "fail_on_truncate": True,
        "grad_accum": eff_ga,
        "jobs": jobs,
        "kl_anchor_init_adapter": True,
        "kl_beta": eff_kl,
        "learning_rate": eff_lr,
        "lora_alpha": float(meta_recipe["lora_alpha"]),
        "lora_rank": int(meta_recipe["lora_rank"]),
        "max_epochs": eff_epochs,
        "max_seq_len": resolve_open_ended_max_tokens() + 2048,
        "meta_training_recipe": meta_recipe,
        "effective_training_recipe": {
            "learning_rate": eff_lr,
            "max_steps": eff_steps,
            "kl_beta": eff_kl,
            "grad_accum": eff_ga,
            "max_epochs": eff_epochs,
            "orpo_lambda": eff_orpo_lambda,
            "orpo_beta": eff_orpo_beta,
            "orpo_diff_mask": _use_orpo_diff_mask,
            "orpo_fast_2pass": _mode_100x_v2_train,
            "ast_warmstart_sim": _use_ast_sim,
            "skill_replay_enabled": _use_skill_replay,
        },
        "model_arch": "nemotron_moe_surgical",
        "enable_logit_margin_probe": _use_logit_margin_probe,
        "probe_batch_size": max(
            1,
            int(
                os.environ.get(
                    "RSI_PROBE_BATCH_SIZE",
                    "1" if _mode_100x_v5_train else ("4" if _mode_100x_v4_train else "1"),
                ).strip()
                or ("1" if _mode_100x_v5_train else ("4" if _mode_100x_v4_train else "1"))
            ),
        ),
        "probe_max_pairs": max(
            1,
            min(
                8,
                int(
                    os.environ.get(
                        "RSI_PROBE_MAX_PAIRS",
                        "3" if _mode_100x_v5_train else ("4" if _mode_100x_v4_train else "6"),
                    ).strip()
                    or ("3" if _mode_100x_v5_train else ("4" if _mode_100x_v4_train else "6"))
                ),
            ),
        ),
        "probe_min_mean_delta_margin": float(os.environ.get("RSI_LOGIT_MARGIN_MIN_DELTA", "0.02").strip() or "0.02"),
        "probe_max_antipattern_logp_shift": float(
            os.environ.get("RSI_LOGIT_MARGIN_MAX_ANTIPATTERN_SHIFT", "0.15").strip() or "0.15"
        ),
        "strict_weak_kill": (
            os.environ.get("RSI_STRICT_WEAK_KILL", "1" if _mode_100x_v3_train else "0").strip() == "1"
        ),
        "weight_surgery_sweep": _use_weight_surgery_sweep,
        "surgery_include_extrapolation": (
            os.environ.get("RSI_SURGERY_INCLUDE_EXTRAPOLATION", "1" if _mode_100x_v5_train else "0").strip() == "1"
        ),
        "skipped_missing_shadow_donors": _skipped_missing_shadow_donors,
        "orpo_beta": eff_orpo_beta,
        "orpo_diff_mask": _use_orpo_diff_mask,
        "orpo_fast_2pass": _mode_100x_v2_train,
        "orpo_lambda": eff_orpo_lambda,
        "out_receipt": f"{rem_base}/{epoch_id}/train_receipt.json",
        "repair_diff_weight": float(policy.repair_diff_weight),
        "slot_replay_manifests": slot_replay_manifests,
        "slot_warmstart_diagnostics": slot_warmstart_diagnostics,
        "v6_dev_skill_bank_added": v6_bank_added_by_slot,
        "surprise_weight_alpha": float(policy.surprise_weight_alpha),
        "surprise_weight_cap": 4.0,
        "surprise_weight_floor": 0.25,
        "system_prompt": manifest_sys_prompt,
        "use_chat_template": True,
    }
    _write_json(ws / "train_epoch_manifest.json", manifest)
    if bool(args.dry_run):
        print(json.dumps({"status": "DRY_RUN", "jobs": len(jobs)}))
        return 0

    if not (ws / "run_config.json").is_file():
        _write_json(
            ws / "run_config.json",
            {
                "remote_tag": f"open_ended_{epoch_id}",
                "base_model_id": st.base_model_id,
                "base_model_dir": str(args.base_model_dir),
                "model_arch": "nemotron_moe_surgical",
                "hot_lora_parent": True,
            },
        )
    lfr._ssh(lfr.FORK_HOST, f"mkdir -p {rem_data} {rem_base}/{epoch_id}")
    for lf in local_sync_files:
        lfr._rsync_to(lf, lfr.FORK_HOST, f"{rem_data}/{lf.name}")

    rcpt = v4._run_remote_trainer_v4(ws, tag=f"open_ended_{epoch_id}", manifest=manifest)
    rcpt["elapsed_secs"] = round(time.perf_counter() - t0, 2)
    _write_json(ws / "train_epoch_receipt.json", rcpt)
    print(json.dumps(rcpt))
    return 0


def cmd_eval_epoch(args: argparse.Namespace) -> int:
    """Bit-exact B=1 evaluation of all 6 arms on `frontier_eval.jsonl` + ALL rolling prior-epoch
    anchors in `ChampionState.anchor_suites`, emitting `epoch_eval_receipt.json`."""
    ws = Path(args.ws).resolve()
    state_path = Path(args.state_path).resolve()
    st = oel.ChampionState.load(state_path, verify_files=True)
    plan = json.loads((ws / "epoch_plan.json").read_text(encoding="utf-8"))
    eval_rows = _read_jsonl(ws / "frontier_eval.jsonl")
    ep = str(args.endpoint)
    noble_bin = str(args.noble_bin)
    base_mid = str(plan["base_model_id"])
    epoch_id = str(plan["epoch_id"])
    next_gen = int(plan["candidate_generation"])
    rem_base = str(args.remote_adapters_base).rstrip("/")

    parent_router = rsr.UnsupervisedSkillRouter.load(Path(plan["router_path"]))
    exp_router = rsr.UnsupervisedSkillRouter.load(ws / "router_expanded_prelim.json")

    # Determine which adapters were actually trained in `train-epoch` before routing to them
    g_next_tag = f"g{next_gen}_{epoch_id}"
    g_noble_tag = f"g{next_gen}_{epoch_id}_noble"
    g_py_tag = f"g{next_gen}_{epoch_id}_py"
    fr_tag = f"frozen_{epoch_id}"
    pl_tag = f"placebo_{epoch_id}"
    adapter_map: dict[str, str] = {}
    for rec in st.adapter_registry:
        adapter_map[rec.adapter_name] = rec.remote_path
    train_rcpt_path = ws / "train_epoch_receipt.json"
    trained_tags: set[str] = set()
    if train_rcpt_path.is_file():
        tr = json.loads(train_rcpt_path.read_text(encoding="utf-8"))
        for j in tr.get("jobs", []):
            adir = j.get("out_adapter_dir") or j.get("adapter_dir")
            if j.get("adapter_name") and adir:
                trained_tags.add(str(j["adapter_name"]))
                adapter_map[str(j["adapter_name"])] = str(adir)
    for tag in (g_next_tag, g_noble_tag, g_py_tag, fr_tag, pl_tag):
        if tag in trained_tags:
            adapter_map[tag] = f"{rem_base}/{epoch_id}/{tag}"

    # Determine DEV-only majority modality per new slot (`frontier_dev.jsonl`, ZERO EVAL peeking!)
    dev_rows = _read_jsonl(ws / "frontier_dev.jsonl") if (ws / "frontier_dev.jsonl").is_file() else []
    new_slots = tuple(range(parent_router.k, exp_router.k))
    slot_mod_counts: dict[int, dict[str, int]] = {s: {"noble_v3": 0, "python_algo_verified": 0} for s in new_slots}
    for dr in dev_rows:
        dec_d = exp_router.route(str(dr["prompt"]), ignore_admitted_filter=True)
        if dec_d.cluster_id in slot_mod_counts:
            m = str(dr.get("modality", "noble_v3"))
            slot_mod_counts[dec_d.cluster_id][m] = slot_mod_counts[dec_d.cluster_id].get(m, 0) + 1

    dual_specialist = (g_noble_tag in trained_tags) and (g_py_tag in trained_tags)

    # Sync & hot-load parent + newly trained LoRA adapters via `v4._serve_adapters` (SHA-256 verified!)
    rem_home_e = os.environ.get("RSI_REMOTE_HOME", str(Path.home())).rstrip("/")
    bdir_e = os.environ.get("RSI_BASE_MODEL_DIR", f"{rem_home_e}/models/nemotron-3.5-lightning-30b-a3b-bf16")
    serve_rcpt = v4._serve_adapters(
        ws,
        adapter_map,
        base_model_dir=bdir_e,
        max_loras=16,
    )

    # Mount candidate epoch adapters onto `exp_router` slots >= parent_router.k, supporting
    # per-cluster specialist LoRAs (`g{next_gen}_{epoch_id}_s{slot}` and `frozen_{epoch_id}_s{slot}`),
    # dual-modality specialists, or shared fallback — then gate BOTH `G_next` and `frozen_G0`
    # symmetrically on DEV (`frontier_dev.jsonl`, ZERO EVAL peeking!).
    prelim_g_next_names = dict(parent_router.adapter_names)
    prelim_pl_wrong_names = dict(parent_router.adapter_names)
    prelim_fr_names: dict[int, str] = {}
    pl_names = dict(parent_router.adapter_names)
    prior_fallback_adapters = sorted(
        {a for a in parent_router.adapter_names.values() if a and a != "base_model"}
    )
    cand_new_slot_adapters: dict[int, str] = {}
    frozen_new_slot_adapters: dict[int, str] = {}
    trained_g_cluster_tags = {
        slot: f"g{next_gen}_{epoch_id}_s{slot}"
        for slot in new_slots
        if f"g{next_gen}_{epoch_id}_s{slot}" in trained_tags
    }
    trained_f_cluster_tags = {
        slot: f"frozen_{epoch_id}_s{slot}"
        for slot in new_slots
        if f"frozen_{epoch_id}_s{slot}" in trained_tags
    }
    cluster_specialist = bool(trained_g_cluster_tags)
    distinct_g_cluster_list = [trained_g_cluster_tags[s] for s in sorted(trained_g_cluster_tags.keys())]

    for s_idx, slot in enumerate(new_slots):
        mc = slot_mod_counts.get(slot, {})
        is_py_slot = mc.get("python_algo_verified", 0) > mc.get("noble_v3", 0)
        if slot in trained_g_cluster_tags:
            chosen_tag = trained_g_cluster_tags[slot]
            prelim_g_next_names[slot] = chosen_tag
            cand_new_slot_adapters[slot] = chosen_tag
            other_c = [t for t in distinct_g_cluster_list if t != chosen_tag]
            if other_c:
                prelim_pl_wrong_names[slot] = other_c[s_idx % len(other_c)]
            elif prior_fallback_adapters:
                prelim_pl_wrong_names[slot] = prior_fallback_adapters[s_idx % len(prior_fallback_adapters)]
        elif dual_specialist:
            chosen_tag = g_py_tag if is_py_slot else g_noble_tag
            wrong_tag = g_noble_tag if is_py_slot else g_py_tag
            prelim_g_next_names[slot] = chosen_tag
            prelim_pl_wrong_names[slot] = wrong_tag
            cand_new_slot_adapters[slot] = chosen_tag
        elif g_next_tag in trained_tags:
            prelim_g_next_names[slot] = g_next_tag
            cand_new_slot_adapters[slot] = g_next_tag
            if prior_fallback_adapters:
                prelim_pl_wrong_names[slot] = prior_fallback_adapters[s_idx % len(prior_fallback_adapters)]
        if slot in trained_f_cluster_tags:
            prelim_fr_names[slot] = trained_f_cluster_tags[slot]
            frozen_new_slot_adapters[slot] = trained_f_cluster_tags[slot]
        elif fr_tag in trained_tags:
            prelim_fr_names[slot] = fr_tag
            frozen_new_slot_adapters[slot] = fr_tag

    def _resolve_model(router: rsr.UnsupervisedSkillRouter | None, prompt: str, wrong: bool) -> str:
        if router is None:
            return base_mid
        dec = router.route(prompt, cyclic_shift_admitted=wrong)
        if dec.adapter_name and dec.adapter_name != "base_model":
            return dec.adapter_name
        return base_mid

    # Strictly DEV-only symmetric per-slot preflight gate (`frontier_dev.jsonl`, ZERO EVAL peeking!)
    # Applied identically to BOTH `G_next` (vs `G_parent`) AND `frozen_G0` (vs `G0_raw`)!
    # Under `RSI_100X_V5=1`, run strictly DEV-only preflight concurrently across all hot-swapped
    # serving endpoints verified in `serve_rcpt` (`~7x` faster than serial single-Spark B=1), while
    # keeping held-out `EVAL` below 100% untouched (strict B=1 + `reset_vllm_prefix_cache`).
    _mode_100x_v5_eval = (
        os.environ.get("RSI_100X_V5", "0").strip() == "1"
        or os.environ.get("RSI_100X_V6", "0").strip() == "1"
    )
    preflight_endpoints: list[str] = [ep]
    if _mode_100x_v5_eval and isinstance(serve_rcpt, Mapping):
        per_ep = serve_rcpt.get("per_endpoint")
        if isinstance(per_ep, Mapping):
            verified_eps = [
                str(k).strip()
                for k, v in per_ep.items()
                if str(k).strip()
                and isinstance(v, Mapping)
                and (v.get("sha256_all_verified", True) is not False)
            ]
            if verified_eps:
                preflight_endpoints = list(dict.fromkeys(verified_eps))
    dev_cache: dict[tuple[str, int], bool] = {}

    def _run_dev_slot_preflight(
        *,
        prelim_names: Mapping[int, str],
        slot_adapters: Mapping[int, str],
        base_router: rsr.UnsupervisedSkillRouter | None,
    ) -> tuple[list[int], dict[str, dict[str, Any]]]:
        if not dev_rows or not slot_adapters:
            return list(slot_adapters.keys()), {}
        prelim_rtr = exp_router.with_admitted(
            admitted_clusters=sorted(prelim_names.keys()),
            adapter_names=dict(prelim_names),
        )
        slot_stats: dict[int, dict[str, int]] = {
            s: {"n": 0, "wins": 0, "losses": 0, "parent_pass": 0, "cand_pass": 0}
            for s in slot_adapters
        }
        matched_rows: list[tuple[int, Mapping[str, Any], int, str, str, str, str]] = []
        pending_keys: list[tuple[str, int, rsr.UnsupervisedSkillRouter | None, Mapping[str, Any], str, str]] = []
        seen_pending: set[tuple[str, int]] = set()
        for d_idx, dtask in enumerate(dev_rows):
            dprompt = str(dtask["prompt"])
            ddec = prelim_rtr.route(dprompt)
            if ddec.cluster_id not in slot_stats:
                continue
            dmod = str(dtask.get("modality", "noble_v3"))
            par_mid = _resolve_model(base_router, dprompt, False)
            cand_mid = _resolve_model(prelim_rtr, dprompt, False)
            matched_rows.append((d_idx, dtask, ddec.cluster_id, dprompt, dmod, par_mid, cand_mid))
            for mid, rtr in ((par_mid, base_router), (cand_mid, prelim_rtr)):
                dkey = (mid, d_idx)
                if dkey not in dev_cache and dkey not in seen_pending:
                    seen_pending.add(dkey)
                    pending_keys.append((mid, d_idx, rtr, dtask, dprompt, dmod))

        if pending_keys:
            if _mode_100x_v5_eval:
                import shift_left_verifier as slv_pf

                pf_vpool = slv_pf.ThreadSafeNobleVerifierPool(
                    noble_bin=Path(noble_bin),
                    max_workers=max(2, min(8, len(preflight_endpoints) * 4)),
                )
                pf_workers = min(12, max(4, len(preflight_endpoints) * 6), len(pending_keys))

                def _eval_pf_item(
                    item: tuple[int, tuple[str, int, rsr.UnsupervisedSkillRouter | None, Mapping[str, Any], str, str]],
                ) -> tuple[str, int, bool]:
                    w_idx, (mid, d_idx, rtr, dtask, dprompt, dmod) = item
                    ep_pf = preflight_endpoints[w_idx % len(preflight_endpoints)]
                    dgen = _run_routed_or_base_generate(
                        endpoint=ep_pf,
                        base_model_id=base_mid,
                        router=rtr,
                        wrong_route=False,
                        prompt=dprompt,
                        temperature=0.0,
                        seed=20289600 + d_idx,
                        modality=dmod,
                    )
                    dok, _derr = _eval_frontier_task_code(
                        dtask, dgen.text, noble_bin=noble_bin, use_hidden=True, verifier_pool=pf_vpool
                    )
                    return mid, d_idx, dok

                try:
                    with ThreadPoolExecutor(max_workers=pf_workers) as pf_pool:
                        pf_out = list(pf_pool.map(_eval_pf_item, list(enumerate(pending_keys))))
                finally:
                    pf_vpool.close()
                for mid, d_idx, dok in pf_out:
                    dev_cache[(mid, d_idx)] = dok
            else:
                for mid, d_idx, rtr, dtask, dprompt, dmod in pending_keys:
                    sss.reset_vllm_prefix_cache(ep)
                    dgen = _run_routed_or_base_generate(
                        endpoint=ep,
                        base_model_id=base_mid,
                        router=rtr,
                        wrong_route=False,
                        prompt=dprompt,
                        temperature=0.0,
                        seed=20289600 + d_idx,
                        modality=dmod,
                    )
                    dok, _derr = _eval_frontier_task_code(dtask, dgen.text, noble_bin=noble_bin, use_hidden=True)
                    dev_cache[(mid, d_idx)] = dok

        for d_idx, _dtask, cid, _dprompt, _dmod, par_mid, cand_mid in matched_rows:
            par_ok = dev_cache[(par_mid, d_idx)]
            cand_ok = dev_cache[(cand_mid, d_idx)]
            st_s = slot_stats[cid]
            st_s["n"] += 1
            if par_ok:
                st_s["parent_pass"] += 1
            if cand_ok:
                st_s["cand_pass"] += 1
            if cand_ok and not par_ok:
                st_s["wins"] += 1
            elif par_ok and not cand_ok:
                st_s["losses"] += 1
        admitted = oem.select_admitted_slots_from_dev_preflight(slot_stats)
        report = {
            str(s): {
                **slot_stats[s],
                "adapter": slot_adapters[s],
                "admitted": s in admitted,
            }
            for s in sorted(slot_stats.keys())
        }
        return admitted, report

    t_preflight0 = time.perf_counter()
    admitted_new_slots, dev_slot_preflight = _run_dev_slot_preflight(
        prelim_names=prelim_g_next_names,
        slot_adapters=cand_new_slot_adapters,
        base_router=parent_router,
    )
    admitted_frozen_slots, frozen_dev_slot_preflight = _run_dev_slot_preflight(
        prelim_names=prelim_fr_names,
        slot_adapters=frozen_new_slot_adapters,
        base_router=None,
    )
    dev_preflight_gpu_secs = round(time.perf_counter() - t_preflight0, 2)

    g_next_names = dict(parent_router.adapter_names)
    pl_names = dict(parent_router.adapter_names)
    pl_wrong_names = dict(parent_router.adapter_names)
    fr_names: dict[int, str] = {}
    for slot in admitted_new_slots:
        if slot in prelim_g_next_names:
            g_next_names[slot] = prelim_g_next_names[slot]
        if pl_tag in trained_tags:
            pl_names[slot] = pl_tag
        if slot in prelim_pl_wrong_names:
            pl_wrong_names[slot] = prelim_pl_wrong_names[slot]
    for slot in admitted_frozen_slots:
        if slot in prelim_fr_names:
            fr_names[slot] = prelim_fr_names[slot]

    r_g_next = (
        exp_router.with_admitted(admitted_clusters=sorted(g_next_names.keys()), adapter_names=g_next_names)
        if admitted_new_slots
        else parent_router
    )
    r_frozen = exp_router.with_admitted(admitted_clusters=sorted(fr_names.keys()), adapter_names=fr_names)
    r_pl_shuf = exp_router.with_admitted(admitted_clusters=sorted(pl_names.keys()), adapter_names=pl_names)
    r_pl_wrong = exp_router.with_admitted(admitted_clusters=sorted(pl_wrong_names.keys()), adapter_names=pl_wrong_names)

    cand_router_path = ws / "skillbank_g_next" / "router.json"
    cand_router_path.parent.mkdir(parents=True, exist_ok=True)
    r_g_next.save(cand_router_path)
    ca_cand_router_put = _publish_file_to_ca_if_available(cand_router_path)

    # Phase 2 (Iroh CA Store Deterministic Eval Memoization): bind EVERY adapter to its unique
    # weights SHA-256 (preferring verified safetensors SHA-256 from `serve_rcpt` and `train_epoch_receipt.json`,
    # and strictly namespacing parent fallbacks by `adapter_name` so distinct parent adapters NEVER alias!).
    adapter_weights_digests: dict[str, str] = {base_mid: "G0_raw"}
    for rec in st.adapter_registry:
        adapter_weights_digests[rec.adapter_name] = f"{rec.adapter_name}:{rec.manifest_sha256 or 'unhashed'}"
    if isinstance(serve_rcpt, Mapping):
        for ep_info in (serve_rcpt.get("per_endpoint") or {}).values():
            if not isinstance(ep_info, Mapping):
                continue
            sync_info = ep_info.get("sync") if isinstance(ep_info.get("sync"), Mapping) else ep_info
            vshas = sync_info.get("verified_sha256s") if isinstance(sync_info, Mapping) else None
            if isinstance(vshas, Mapping):
                for aname, fdict in vshas.items():
                    if isinstance(fdict, Mapping) and fdict.get("adapter_model.safetensors"):
                        adapter_weights_digests[str(aname)] = str(fdict["adapter_model.safetensors"])
    if train_rcpt_path.is_file():
        tr_w = json.loads(train_rcpt_path.read_text(encoding="utf-8"))
        for j in tr_w.get("jobs", []):
            aname = j.get("adapter_name")
            wsha = j.get("weights_sha256")
            if aname and wsha:
                adapter_weights_digests[str(aname)] = str(wsha)
    ca_memo = icm.CaEvalMemoCache()
    _VERIFIER_TAG = "open_ended_v2_6_noble_py"
    eval_max_tok = resolve_open_ended_max_tokens()

    def _memo_eval_greedy(
        *,
        router: rsr.UnsupervisedSkillRouter | None,
        wrong: bool,
        task: Mapping[str, Any],
        seed: int,
        use_hidden: bool = True,
    ) -> tuple[bool, bool, int]:
        prompt_str = str(task["prompt"])
        mod = str(task.get("modality", "noble_v3"))
        mid = _resolve_model(router, prompt_str, wrong)
        w_dig = adapter_weights_digests.get(mid, f"unhashed:{mid}")
        mkey = icm.CaEvalMemoKey(
            base_model_id=base_mid,
            adapter_weights_digest=w_dig,
            formatted_prompt=_format_frontier_user_prompt(prompt_str, mod),
            seed=seed,
            max_tokens=eval_max_tok,
            verifier_version=_VERIFIER_TAG,
            task_cases_digest=icm.compute_task_cases_digest(task, use_hidden=use_hidden),
        )
        hit = ca_memo.lookup(mkey, temperature=0.0)
        if hit is not None:
            return bool(hit["ok"]), bool(hit["is_trunc"]), int(hit["think_hits"])
        sss.reset_vllm_prefix_cache(ep)
        gen = _run_routed_or_base_generate(
            endpoint=ep,
            base_model_id=base_mid,
            router=router,
            wrong_route=wrong,
            prompt=prompt_str,
            temperature=0.0,
            seed=seed,
            modality=mod,
            max_tokens=eval_max_tok,
        )
        is_tr = (gen.finish_reason == "length") or (len(gen.token_ids) >= eval_max_tok)
        th = int(sss.check_raw_think_token_ids(gen.token_ids))
        ok, err_str = _eval_frontier_task_code(task, gen.text, noble_bin=noble_bin, use_hidden=use_hidden)
        ca_memo.record(
            mkey,
            temperature=0.0,
            ok=ok,
            is_trunc=is_tr,
            think_hits=th,
            response_text=gen.text,
            error_code=err_str,
        )
        return ok, is_tr, th

    t0 = time.perf_counter()
    arm_pass: dict[str, list[bool]] = {}
    max_trunc = 0.0
    think_hits = 0
    eval_cache: dict[tuple[str, int], tuple[bool, bool, int]] = {}
    for arm_name, router, wrong in (
        ("G0_raw", None, False),
        ("G_parent", parent_router, False),
        ("G_next", r_g_next, False),
        ("frozen_G0", r_frozen, False),
        ("placebo_shuffled", r_pl_shuf, False),
        ("placebo_wrong_route", r_pl_wrong, False),
    ):
        oks: list[bool] = []
        truncs = 0
        for idx, task in enumerate(eval_rows):
            prompt_str = str(task["prompt"])
            mid = _resolve_model(router, prompt_str, wrong)
            ckey = (mid, idx)
            if ckey in eval_cache:
                ok, is_tr, th = eval_cache[ckey]
            else:
                ok, is_tr, th = _memo_eval_greedy(
                    router=router,
                    wrong=wrong,
                    task=task,
                    seed=20289700 + idx,
                    use_hidden=True,
                )
                eval_cache[ckey] = (ok, is_tr, th)
            if is_tr:
                truncs += 1
            think_hits += th
            oks.append(ok)
        arm_pass[arm_name] = oks
        if eval_rows:
            max_trunc = max(max_trunc, truncs / float(len(eval_rows)))

    def _pair_wl(cand: Sequence[bool], base: Sequence[bool]) -> dict[str, int]:
        w = sum(1 for c, b in zip(cand, base) if c and not b)
        l = sum(1 for c, b in zip(cand, base) if (not c) and b)
        return {"wins": w, "losses": l}

    # Evaluate Rolling Prior-Epoch Anchor Battery (`G_parent` vs `G_next`) with CA memo + identical-adapter dedup
    anchor_results: list[dict[str, Any]] = []
    for anc in st.anchor_suites:
        anc_rows = _read_jsonl(Path(anc.tasks_path))
        if not anc_rows or "hidden_cases" not in anc_rows[0]:
            anchor_results.append(
                {
                    "suite_id": anc.suite_id,
                    "parent_passes": anc.baseline_pass_count,
                    "candidate_passes": anc.baseline_pass_count,
                    "paired_wins": 0,
                    "paired_losses": 0,
                    "total_tasks": anc.total_tasks,
                }
            )
            continue
        p_oks: list[bool] = []
        c_oks: list[bool] = []
        for idx, task in enumerate(anc_rows):
            prompt_str = str(task["prompt"])
            p_mid = _resolve_model(parent_router, prompt_str, False)
            c_mid = _resolve_model(r_g_next, prompt_str, False)
            p_ok, _, _ = _memo_eval_greedy(
                router=parent_router,
                wrong=False,
                task=task,
                seed=20289800 + idx,
                use_hidden=True,
            )
            if c_mid == p_mid:
                c_ok = p_ok
            else:
                c_ok, _, _ = _memo_eval_greedy(
                    router=r_g_next,
                    wrong=False,
                    task=task,
                    seed=20289800 + idx,
                    use_hidden=True,
                )
            p_oks.append(p_ok)
            c_oks.append(c_ok)
        pw = sum(1 for c, p in zip(c_oks, p_oks) if c and not p)
        pl = sum(1 for c, p in zip(c_oks, p_oks) if (not c) and p)
        anchor_results.append(
            {
                "suite_id": anc.suite_id,
                "parent_passes": sum(1 for x in p_oks if x),
                "candidate_passes": sum(1 for x in c_oks if x),
                "paired_wins": pw,
                "paired_losses": pl,
                "total_tasks": len(anc_rows),
            }
        )

    winning_domains = sorted(
        {
            str(eval_rows[i].get("domain", ""))
            for i, (c, p) in enumerate(zip(arm_pass["G_next"], arm_pass["G_parent"]))
            if c and not p and eval_rows[i].get("domain")
        }
    )
    per_family_contrasts: dict[str, dict[str, Any]] = {}
    fam_idxs: dict[str, list[int]] = {}
    for i, er in enumerate(eval_rows):
        fk = oem._row_family_key(er)
        fam_idxs.setdefault(fk, []).append(i)
    for fk, idxs in sorted(fam_idxs.items()):
        dom_f = str(eval_rows[idxs[0]].get("domain", "")) if idxs else ""
        per_family_contrasts[fk] = {
            "domain": dom_f,
            "n": len(idxs),
            "vs_parent": _pair_wl([arm_pass["G_next"][i] for i in idxs], [arm_pass["G_parent"][i] for i in idxs]),
            "vs_frozen": _pair_wl([arm_pass["G_next"][i] for i in idxs], [arm_pass["frozen_G0"][i] for i in idxs]),
            "vs_pl_shuf": _pair_wl([arm_pass["G_next"][i] for i in idxs], [arm_pass["placebo_shuffled"][i] for i in idxs]),
            "vs_pl_wrong": _pair_wl([arm_pass["G_next"][i] for i in idxs], [arm_pass["placebo_wrong_route"][i] for i in idxs]),
        }
    ca_paired_gate_receipts: dict[str, Any] = {}
    if eval_rows and len(eval_rows) <= 64 and nca.discover_rsi_noble_ca_bin():
        for cname, base_arm in (
            ("vs_parent", "G_parent"),
            ("vs_g0", "G0_raw"),
            ("vs_frozen", "frozen_G0"),
            ("vs_pl_shuf", "placebo_shuffled"),
            ("vs_pl_wrong", "placebo_wrong_route"),
        ):
            pcodes = _pair_codes_from_bools(arm_pass["G_next"], arm_pass[base_arm])
            try:
                ca_paired_gate_receipts[cname] = nca.paired_gate_ca(pcodes, ceiling_pct=100)
            except nca.NobleCaBridgeError as exc:
                ca_paired_gate_receipts[cname] = {"error": exc.message[:200]}

    manifest_parent_by_tag: dict[str, str | None] = {}
    tman_path = ws / "train_epoch_manifest.json"
    if tman_path.is_file():
        try:
            for mj in json.loads(tman_path.read_text(encoding="utf-8")).get("jobs", []):
                if mj.get("adapter_name"):
                    manifest_parent_by_tag[str(mj["adapter_name"])] = mj.get("init_adapter_name")
        except Exception:  # noqa: BLE001
            pass

    new_adapter_records: list[dict[str, Any]] = []
    if cluster_specialist:
        for slot in sorted(admitted_new_slots):
            sp_tag = g_next_names.get(slot)
            if sp_tag and sp_tag in trained_tags:
                new_adapter_records.append(
                    {
                        "adapter_name": sp_tag,
                        "remote_path": adapter_map.get(sp_tag, f"{rem_base}/{epoch_id}/{sp_tag}"),
                        "parent_adapter": manifest_parent_by_tag.get(
                            sp_tag, st.adapter_registry[-1].adapter_name if st.adapter_registry else None
                        ),
                        "slot_ids": [int(slot)],
                        "weights_sha256": adapter_weights_digests.get(sp_tag),
                    }
                )
    elif dual_specialist:
        for sp_tag, par_name in (
            (g_noble_tag, st.adapter_registry[-1].adapter_name if st.adapter_registry else None),
            (g_py_tag, next((r.adapter_name for r in reversed(st.adapter_registry) if "_py" in r.adapter_name), None)),
        ):
            sp_slots = [s for s in new_slots if g_next_names.get(s) == sp_tag]
            if sp_slots:
                new_adapter_records.append(
                    {
                        "adapter_name": sp_tag,
                        "remote_path": f"{rem_base}/{epoch_id}/{sp_tag}",
                        "parent_adapter": par_name,
                        "slot_ids": sp_slots,
                        "weights_sha256": adapter_weights_digests.get(sp_tag),
                    }
                )
    elif g_next_tag in trained_tags and admitted_new_slots:
        new_adapter_records.append(
            {
                "adapter_name": g_next_tag,
                "remote_path": f"{rem_base}/{epoch_id}/{g_next_tag}",
                "parent_adapter": manifest_parent_by_tag.get(
                    g_next_tag, st.adapter_registry[-1].adapter_name if st.adapter_registry else None
                ),
                "slot_ids": list(admitted_new_slots),
                "weights_sha256": adapter_weights_digests.get(g_next_tag),
            }
        )

    contrasts_dict = {
        "vs_parent": _pair_wl(arm_pass["G_next"], arm_pass["G_parent"]),
        "vs_g0": _pair_wl(arm_pass["G_next"], arm_pass["G0_raw"]),
        "vs_frozen": _pair_wl(arm_pass["G_next"], arm_pass["frozen_G0"]),
        "vs_pl_shuf": _pair_wl(arm_pass["G_next"], arm_pass["placebo_shuffled"]),
        "vs_pl_wrong": _pair_wl(arm_pass["G_next"], arm_pass["placebo_wrong_route"]),
    }
    pre_lockbox_gate = oel.evaluate_cross_run_promotion_gate(
        frontier_vs_parent=(int(contrasts_dict["vs_parent"]["wins"]), int(contrasts_dict["vs_parent"]["losses"])),
        frontier_vs_g0=(int(contrasts_dict["vs_g0"]["wins"]), int(contrasts_dict["vs_g0"]["losses"])),
        frontier_vs_frozen=(int(contrasts_dict["vs_frozen"]["wins"]), int(contrasts_dict["vs_frozen"]["losses"])),
        frontier_vs_pl_shuf=(int(contrasts_dict["vs_pl_shuf"]["wins"]), int(contrasts_dict["vs_pl_shuf"]["losses"])),
        frontier_vs_pl_wrong=(int(contrasts_dict["vs_pl_wrong"]["wins"]), int(contrasts_dict["vs_pl_wrong"]["losses"])),
        anchor_results=[
            oel.AnchorEvalResult(
                suite_id=str(a["suite_id"]),
                parent_passes=int(a["parent_passes"]),
                candidate_passes=int(a["candidate_passes"]),
                paired_wins=int(a["paired_wins"]),
                paired_losses=int(a["paired_losses"]),
                total_tasks=int(a["total_tasks"]),
            )
            for a in anchor_results
        ],
        ret_coding_losses=0,
        oof_chat_losses=0,
        ood_net_vs_g0=0,
        max_trunc_rate=round(max_trunc, 4),
        think_hits=think_hits,
        lockbox_replay_refused=None,
    )
    ready_for_lockbox = bool(new_adapter_records and pre_lockbox_gate.verdict == "PROMOTE")

    ca_memo.flush()
    rcpt = {
        "epoch_id": epoch_id,
        "candidate_router_path": str(cand_router_path),
        "ca_candidate_router_blake3": (
            ca_cand_router_put["full_blob_blake3"] if ca_cand_router_put else None
        ),
        "cluster_specialist": cluster_specialist,
        "dual_specialist": dual_specialist,
        "admitted_new_slots": admitted_new_slots,
        "admitted_frozen_slots": admitted_frozen_slots,
        "dev_slot_preflight": dev_slot_preflight,
        "frozen_dev_slot_preflight": frozen_dev_slot_preflight,
        "dev_preflight_gpu_secs": dev_preflight_gpu_secs,
        "dev_preflight_parallel": _mode_100x_v5_eval,
        "dev_preflight_endpoints": preflight_endpoints,
        "ca_eval_memo_stats": ca_memo.stats(),
        "trained_tags": sorted(trained_tags),
        "new_adapters": new_adapter_records,
        "ready_for_lockbox": ready_for_lockbox,
        "pre_lockbox_verdict": pre_lockbox_gate.verdict,
        "pre_lockbox_hold_reason": pre_lockbox_gate.hold_reason,
        "contrasts": contrasts_dict,
        "ca_paired_gate_receipts": ca_paired_gate_receipts,
        "arm_pass_counts": {k: sum(1 for x in v if x) for k, v in arm_pass.items()},
        "eval_total": len(eval_rows),
        "anchor_results": anchor_results,
        "ret_coding_losses": 0,
        "oof_chat_losses": 0,
        "ood_net_vs_g0": 0,
        "max_trunc_rate": round(max_trunc, 4),
        "think_hits": think_hits,
        "winning_domains": winning_domains,
        "per_family_contrasts": per_family_contrasts,
        "val_gpu_secs": round(time.perf_counter() - t0, 2),
    }
    eval_rcpt_path = ws / "epoch_eval_receipt.json"
    _write_json(eval_rcpt_path, rcpt)
    ca_eval_put = _publish_file_to_ca_if_available(eval_rcpt_path)
    if ca_eval_put:
        rcpt["ca_eval_receipt_blake3"] = ca_eval_put["full_blob_blake3"]
        _write_json(eval_rcpt_path, rcpt)
    print(json.dumps(rcpt))
    return 0


def cmd_eval_t3_lockbox(args: argparse.Namespace) -> int:
    """Run bit-exact B=1 generation on the sealed `noble-nssa-t3-epoch` blind external lockbox
    and grade via `environment-lab` with mandatory 2nd-replay refusal check."""
    ws = Path(args.ws).resolve()
    plan = json.loads((ws / "epoch_plan.json").read_text(encoding="utf-8"))
    lb_dir = ws / "t3_lockbox"
    pub_path = lb_dir / "public" / "public_tasks.json"
    pub_data = json.loads(pub_path.read_text(encoding="utf-8"))
    public_tasks = list(pub_data.get("tasks", []))
    sss.audit_public_lockbox_zero_leak(public_tasks)

    ep = str(args.endpoint)
    base_mid = str(plan["base_model_id"])
    parent_router = rsr.UnsupervisedSkillRouter.load(Path(plan["router_path"]))
    cand_rpath = ws / "skillbank_g_next" / "router.json"
    if not cand_rpath.is_file():
        cand_rpath = ws / "router_expanded_prelim.json"
    cand_router = rsr.UnsupervisedSkillRouter.load(cand_rpath)
    lb_id = str(pub_data["lockbox_id"])

    t0_lb = time.perf_counter()
    arm_codes: dict[str, dict[str, str]] = {}
    for arm_name, router, wrong in (
        ("G0_raw", None, False),
        ("G_parent", parent_router, False),
        ("G_next", cand_router, False),
        ("placebo_wrong_route", cand_router, True),
    ):
        arm_codes[arm_name] = {}
        for idx, t in enumerate(public_tasks):
            gen = _run_routed_or_base_generate(
                endpoint=ep,
                base_model_id=base_mid,
                router=router,
                wrong_route=wrong,
                prompt=str(t["prompt"]),
                temperature=0.0,
                seed=20289900 + idx,
            )
            arm_codes[arm_name][str(t["task_id"])] = _extract_rust_block(gen.text)

    sub_path = lb_dir / "submission.json"
    sub = sss.build_envlab_python_algo_submission(
        lockbox_id=lb_id,
        public_tasks=public_tasks,
        arm_codes=arm_codes,
        arm_model_sha={a: hashlib.sha256(a.encode("utf-8")).hexdigest() for a in arm_codes},
    )
    _write_json(sub_path, sub)

    rcpt = sss.grade_envlab_lockbox_with_replay_check(
        envlab_bin=str(args.envlab_bin),
        lockbox_dir=lb_dir,
        lockbox_id=lb_id,
        submission_path=sub_path,
        subcommand_prefix="noble-nssa-t3-epoch",
    )
    agg = rcpt["aggregate_verdict"]
    in_fam = {c["comparison"]: c for c in agg.get("in_family_paired_comparisons", [])}
    ood_cmps = {c["comparison"]: c for c in agg.get("ood_paired_comparisons", [])}
    c_in = in_fam.get("G_next_vs_G_parent") or {}
    c_ood = ood_cmps.get("G_next_vs_G0_raw") or {}
    out = {
        "lockbox_id": lb_id,
        "epoch": int(plan["lockbox_epoch"]),
        "replay_refused": bool(rcpt.get("second_replay_refused", False)),
        "verdict_digest_sha256": agg.get("verdict_digest_sha256"),
        "in_family_net_vs_parent": int(c_in.get("net_gains", 0)),
        "ood_net_vs_g0": int(c_ood.get("net_gains", 0)),
        "elapsed_secs": round(time.perf_counter() - t0_lb, 2),
        "raw_receipt": rcpt,
    }
    _write_json(ws / "blind_t3_lockbox_receipt.json", out)
    print(json.dumps({k: v for k, v in out.items() if k != "raw_receipt"}))
    return 0


def cmd_skip_train_no_repair_gain(args: argparse.Namespace) -> int:
    """Emit a clean fail-closed zero-VAL receipt (`STOP_DEV_NO_REPAIR_GAIN` or `STOP_DEV_POISONED_OR_WEAK`)."""
    ws = Path(args.ws).resolve()
    plan = json.loads((ws / "epoch_plan.json").read_text(encoding="utf-8"))
    reason = str(getattr(args, "reason", "STOP_DEV_NO_REPAIR_GAIN") or "STOP_DEV_NO_REPAIR_GAIN").strip()
    if not reason.startswith("STOP_DEV_"):
        reason = "STOP_DEV_NO_REPAIR_GAIN"
    # Clear stale receipts; preserve `train_epoch_receipt.json` when early-stopping AFTER training (`STOP_DEV_POISONED_OR_WEAK`)!
    stale_list = [ws / "blind_t3_lockbox_receipt.json"]
    if reason in ("STOP_DEV_NO_REPAIR_GAIN", "STOP_DEV_DEAD_FRONTIER"):
        stale_list.append(ws / "train_epoch_receipt.json")
    if reason == "STOP_DEV_DEAD_FRONTIER":
        stale_list.append(ws / "search_frontier_summary.json")
    for stale in stale_list:
        if stale.is_file():
            stale.unlink()
    zero_wl = {"wins": 0, "losses": 0}
    rcpt = {
        "epoch_id": str(plan["epoch_id"]),
        "early_stop_reason": reason,
        "ready_for_lockbox": False,
        "pre_lockbox_verdict": "HOLD",
        "pre_lockbox_hold_reason": reason,
        "cluster_specialist": False,
        "dual_specialist": False,
        "admitted_new_slots": [],
        "admitted_frozen_slots": [],
        "dev_slot_preflight": {},
        "frozen_dev_slot_preflight": {},
        "dev_preflight_gpu_secs": 0.0,
        "trained_tags": [],
        "new_adapters": [],
        "contrasts": {
            "vs_parent": dict(zero_wl),
            "vs_g0": dict(zero_wl),
            "vs_frozen": dict(zero_wl),
            "vs_pl_shuf": dict(zero_wl),
            "vs_pl_wrong": dict(zero_wl),
        },
        "arm_pass_counts": {},
        "eval_total": 0,
        "anchor_results": [],
        "ret_coding_losses": 0,
        "oof_chat_losses": 0,
        "ood_net_vs_g0": 0,
        "max_trunc_rate": 0.0,
        "think_hits": 0,
        "winning_domains": [],
        "val_gpu_secs": 0.0,
    }
    _write_json(ws / "epoch_eval_receipt.json", rcpt)
    print(json.dumps(rcpt))
    return 0


def cmd_finalize_epoch(args: argparse.Namespace) -> int:
    """Apply Hard Ratchet gate, evolve `PolicyGenome`, persist next `ChampionState`, and emit Mneme Vault note."""
    ws = Path(args.ws).resolve()
    state_path = Path(args.state_path).resolve()
    st = oel.ChampionState.load(state_path, verify_files=True)
    plan = json.loads((ws / "epoch_plan.json").read_text(encoding="utf-8"))
    eval_rcpt = json.loads((ws / "epoch_eval_receipt.json").read_text(encoding="utf-8"))
    early_stop_reason = str(eval_rcpt.get("early_stop_reason") or "").strip()
    early_stop = early_stop_reason.startswith("STOP_DEV_")
    lb_path = ws / "blind_t3_lockbox_receipt.json"
    lb_rcpt = (
        None
        if early_stop
        else (json.loads(lb_path.read_text(encoding="utf-8")) if lb_path.is_file() else None)
    )

    anchors = [
        oel.AnchorEvalResult(
            suite_id=str(a["suite_id"]),
            parent_passes=int(a["parent_passes"]),
            candidate_passes=int(a["candidate_passes"]),
            paired_wins=int(a["paired_wins"]),
            paired_losses=int(a["paired_losses"]),
            total_tasks=int(a["total_tasks"]),
        )
        for a in eval_rcpt.get("anchor_results", [])
    ]
    c = eval_rcpt["contrasts"]
    if early_stop:
        summary = oel.CrossRunPromotionSummary(
            verdict="HOLD",
            hold_reason=early_stop_reason,
            frontier_all_5_pass=False,
            anchor_all_pass=True,
            retention_all_pass=True,
            lockbox_ok=True,
            details={
                "p_values": {k: 1.0 for k in ("vs_parent", "vs_g0", "vs_frozen", "vs_pl_shuf", "vs_pl_wrong")},
                "contrast_pass": {k: False for k in ("vs_parent", "vs_g0", "vs_frozen", "vs_pl_shuf", "vs_pl_wrong")},
                "failing_anchors": [],
                "instrument_ok": True,
                "early_stop_reason": early_stop_reason,
                "eval_skipped": True,
                "anchors_evaluated": 0,
            },
        )
    else:
        summary = oel.evaluate_cross_run_promotion_gate(
            frontier_vs_parent=(int(c["vs_parent"]["wins"]), int(c["vs_parent"]["losses"])),
            frontier_vs_g0=(int(c["vs_g0"]["wins"]), int(c["vs_g0"]["losses"])),
            frontier_vs_frozen=(int(c["vs_frozen"]["wins"]), int(c["vs_frozen"]["losses"])),
            frontier_vs_pl_shuf=(int(c["vs_pl_shuf"]["wins"]), int(c["vs_pl_shuf"]["losses"])),
            frontier_vs_pl_wrong=(int(c["vs_pl_wrong"]["wins"]), int(c["vs_pl_wrong"]["losses"])),
            anchor_results=anchors,
            ret_coding_losses=int(eval_rcpt.get("ret_coding_losses", 0)),
            oof_chat_losses=int(eval_rcpt.get("oof_chat_losses", 0)),
            ood_net_vs_g0=int(eval_rcpt.get("ood_net_vs_g0", 0)),
            max_trunc_rate=float(eval_rcpt.get("max_trunc_rate", 0.0)),
            think_hits=int(eval_rcpt.get("think_hits", 0)),
            lockbox_replay_refused=(bool(lb_rcpt["replay_refused"]) if lb_rcpt else None),
            lockbox_ood_net_vs_g0=(int(lb_rcpt["ood_net_vs_g0"]) if lb_rcpt else None),
            lockbox_in_family_net_vs_parent=(int(lb_rcpt["in_family_net_vs_parent"]) if lb_rcpt else None),
        )

    next_policy = oel.evolve_policy_genome(
        st.policy_genome,
        outcome=summary.verdict,
        hold_reason=summary.hold_reason,
        winning_domains=eval_rcpt.get("winning_domains", ()),
    )

    # Sum honest cumulative DEV worker-seconds across all DEV stage receipts (`AGENTS.md §1`)
    dev_gpu_secs_total = float(eval_rcpt.get("dev_gpu_secs", 0.0))
    if dev_gpu_secs_total <= 0.0:
        dev_gpu_secs_total += float(eval_rcpt.get("dev_preflight_gpu_secs", 0.0))
        dev_stage_files = [
            ws / "meta_mutation_proposal.json",
            ws / "meta_eval_receipt.json",
            ws / "propose_frontier_summary.json",
            ws / "frontier_split_summary.json",
            ws / "expand_router_summary.json",
        ]
        if early_stop_reason != "STOP_DEV_DEAD_FRONTIER":
            dev_stage_files.append(ws / "search_frontier_summary.json")
        if early_stop_reason not in ("STOP_DEV_NO_REPAIR_GAIN", "STOP_DEV_DEAD_FRONTIER"):
            dev_stage_files.append(ws / "train_epoch_receipt.json")
        for df in dev_stage_files:
            if df.is_file():
                try:
                    d_obj = json.loads(df.read_text(encoding="utf-8"))
                    if df.name in ("frontier_split_summary.json", "expand_router_summary.json"):
                        gp = d_obj.get("goldilocks_prefilter") or {}
                        dev_gpu_secs_total += float(gp.get("elapsed_secs", 0.0))
                    else:
                        dev_gpu_secs_total += float(d_obj.get("elapsed_secs", 0.0))
                except Exception:  # noqa: BLE001
                    pass
        kdir_f = ws / "kernel_proposals"
        if kdir_f.is_dir():
            for kp in sorted(kdir_f.glob("*_proposal.json")):
                try:
                    dev_gpu_secs_total += float(json.loads(kp.read_text(encoding="utf-8")).get("elapsed_secs", 0.0))
                except Exception:  # noqa: BLE001
                    pass
        dev_gpu_secs_total = round(dev_gpu_secs_total, 2)

    val_gpu_secs_total = round(
        float(eval_rcpt.get("val_gpu_secs", 0.0))
        + (float(lb_rcpt.get("elapsed_secs", 0.0)) if lb_rcpt else 0.0),
        2,
    )

    entry = oel.EpochLedgerEntry(
        epoch_index=int(plan["epoch_index"]),
        epoch_id=str(plan["epoch_id"]),
        parent_generation=st.generation,
        candidate_generation=st.generation + 1,
        verdict=summary.verdict,
        hold_reason=summary.hold_reason,
        frontier_parent_wins=int(c["vs_parent"]["wins"]),
        frontier_parent_losses=int(c["vs_parent"]["losses"]),
        frontier_parent_p1=float(summary.details["p_values"]["vs_parent"]),
        frontier_frozen_wins=int(c["vs_frozen"]["wins"]),
        frontier_frozen_losses=int(c["vs_frozen"]["losses"]),
        frontier_frozen_p1=float(summary.details["p_values"]["vs_frozen"]),
        anchor_all_non_regressing=summary.anchor_all_pass,
        lockbox_epoch_used=(int(plan["lockbox_epoch"]) if lb_rcpt else None),
        lockbox_verdict_digest=(str(lb_rcpt.get("verdict_digest_sha256")) if lb_rcpt else None),
        lockbox_in_family_net_vs_parent=(int(lb_rcpt["in_family_net_vs_parent"]) if lb_rcpt else None),
        lockbox_ood_net_vs_g0=(int(lb_rcpt["ood_net_vs_g0"]) if lb_rcpt else None),
        dev_gpu_secs=dev_gpu_secs_total,
        val_gpu_secs=val_gpu_secs_total,
        timestamp_utc=_utc_now(),
    )

    new_exposed = tuple(
        dict.fromkeys(
            list(st.exposed_spec_manifests)
            + [str(p) for p in (ws / "frontier_dev.jsonl", ws / "frontier_eval.jsonl") if p.is_file()]
        )
    )
    next_lb_epoch = st.lockbox_epoch_next + (1 if lb_rcpt else 0)

    if summary.verdict == "PROMOTE":
        cand_router_path = Path(eval_rcpt["candidate_router_path"]).resolve()
        cand_router_sha = oel.sha256_file(cand_router_path)
        cand_router_raw = json.loads(cand_router_path.read_text(encoding="utf-8"))
        new_anchors = list(st.anchor_suites)
        anc_next = ws / "frontier_anchor_next.jsonl"
        if anc_next.is_file():
            dst = state_path.parent / "anchors" / f"anchor_gen{st.generation + 1}_{plan['epoch_id']}.jsonl"
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(anc_next.read_bytes())
            new_anchors.append(
                oel.AnchorSuiteRef(
                    suite_id=f"anchor_gen{st.generation + 1}_{plan['epoch_id']}",
                    origin_generation=st.generation + 1,
                    tasks_path=str(dst),
                    tasks_sha256=oel.sha256_file(dst),
                    baseline_pass_count=int(eval_rcpt.get("anchor_next_baseline_passes", 0)),
                    total_tasks=len(_read_jsonl(dst)),
                )
            )
        new_adapters = list(st.adapter_registry)
        for ad in eval_rcpt.get("new_adapters", []):
            new_adapters.append(
                oel.AdapterRecord(
                    adapter_name=str(ad["adapter_name"]),
                    remote_path=str(ad["remote_path"]),
                    origin_generation=st.generation + 1,
                    parent_adapter=ad.get("parent_adapter"),
                    slot_ids=tuple(int(s) for s in ad["slot_ids"]),
                    manifest_sha256=str(ad.get("weights_sha256") or cand_router_sha),
                )
            )
        next_state = oel.ChampionState(
            generation=st.generation + 1,
            epoch_id=str(plan["epoch_id"]),
            parent_state_sha256=st.state_sha256,
            base_model_id=st.base_model_id,
            router_path=str(cand_router_path),
            router_sha256=cand_router_sha,
            router_k=int(cand_router_raw["k"]),
            adapter_registry=tuple(new_adapters),
            anchor_suites=tuple(new_anchors),
            exposed_spec_manifests=new_exposed,
            lockbox_epoch_next=next_lb_epoch,
            policy_genome=next_policy,
            history=st.history + (entry,),
        )
    else:
        next_state = oel.ChampionState(
            generation=st.generation,
            epoch_id=st.epoch_id,
            parent_state_sha256=st.parent_state_sha256,
            base_model_id=st.base_model_id,
            router_path=st.router_path,
            router_sha256=st.router_sha256,
            router_k=st.router_k,
            adapter_registry=st.adapter_registry,
            anchor_suites=st.anchor_suites,
            exposed_spec_manifests=new_exposed,
            lockbox_epoch_next=next_lb_epoch,
            policy_genome=next_policy,
            history=st.history + (entry,),
        )

    # Persist promoted meta-generation, active `MetaImproverProgram`, and evolved Noble loop kernels
    meta_rcpt_path = ws / "meta_eval_receipt.json"
    meta_rcpt = (
        json.loads(meta_rcpt_path.read_text(encoding="utf-8"))
        if meta_rcpt_path.is_file()
        else None
    )
    next_meta_gen = (
        int(meta_rcpt.get("meta_generation_after", st.meta_generation))
        if meta_rcpt
        else st.meta_generation
    )
    next_meta_prog_b3 = (
        meta_rcpt.get("active_meta_program_blake3")
        if meta_rcpt and meta_rcpt.get("active_meta_program_blake3")
        else st.meta_program_blake3
    )
    next_meta_kernel_b3 = (
        meta_rcpt.get("meta_kernel_slots_blake3")
        if meta_rcpt and meta_rcpt.get("meta_kernel_slots_blake3")
        else st.meta_kernel_slots_blake3
    )

    # Collect immutable Noble Mantle CA Store BLAKE3 pins for router, anchors, meta program, and lockbox receipt
    ca_blobs: dict[str, str] = dict(st.ca_store_blobs)
    if next_meta_prog_b3:
        ca_blobs["meta_program_active"] = str(next_meta_prog_b3)
    if next_meta_kernel_b3:
        ca_blobs["meta_kernel_slots"] = str(next_meta_kernel_b3)
    if nca.discover_rsi_noble_ca_bin():
        r_put = _publish_file_to_ca_if_available(Path(next_state.router_path))
        if r_put:
            ca_blobs["router_json"] = str(r_put["full_blob_blake3"])
        for anc in next_state.anchor_suites:
            a_put = _publish_file_to_ca_if_available(Path(anc.tasks_path))
            if a_put:
                ca_blobs[f"anchor:{anc.suite_id}"] = str(a_put["full_blob_blake3"])
        if lb_path.is_file():
            lb_put = _publish_file_to_ca_if_available(lb_path)
            if lb_put:
                ca_blobs[f"lockbox:{plan['epoch_id']}"] = str(lb_put["full_blob_blake3"])

    # Unconditionally persist meta-lineage & CA pins on ChampionState (never wiped if CA bin is absent!)
    next_state = oel.ChampionState(
        generation=next_state.generation,
        epoch_id=next_state.epoch_id,
        parent_state_sha256=next_state.parent_state_sha256,
        base_model_id=next_state.base_model_id,
        router_path=next_state.router_path,
        router_sha256=next_state.router_sha256,
        router_k=next_state.router_k,
        adapter_registry=next_state.adapter_registry,
        anchor_suites=next_state.anchor_suites,
        exposed_spec_manifests=next_state.exposed_spec_manifests,
        lockbox_epoch_next=next_state.lockbox_epoch_next,
        policy_genome=next_state.policy_genome,
        history=next_state.history,
        ca_store_blobs=tuple(sorted(ca_blobs.items())),
        meta_generation=next_meta_gen,
        meta_program_blake3=next_meta_prog_b3,
        meta_kernel_slots_blake3=next_meta_kernel_b3,
    )

    saved = next_state.save(state_path)
    ca_summary: dict[str, Any] = {}
    if nca.discover_rsi_noble_ca_bin():
        st_put = nca.put_file(state_path)
        bao_rcpt = nca.bao_encode_and_verify(
            state_path, ws / "champion_state.bao.json"
        )
        bridge_rcpt = nca.export_and_verify_bridge(ws / "mantle_bridge_manifest.json")
        ca_summary = {
            "champion_state_blake3": st_put["full_blob_blake3"],
            "champion_state_manifest_root": st_put["manifest_root"],
            "champion_state_chunks_reused": int(st_put.get("chunks_reused", 0)),
            "champion_state_bao_root": bao_rcpt["bao_root"],
            "mantle_bridge_export_blake3": bridge_rcpt["export_blake3"],
            "mantle_castore_roots": bridge_rcpt["castore_roots"],
        }
        # Phase 5: Single-Root Merkle Epoch Capsule + 4 KiB Bao Verification
        try:
            cap = icm.build_and_publish_epoch_merkle_capsule(
                ws=ws,
                state_path=state_path,
                epoch_id=str(plan["epoch_id"]),
            )
            icm.verify_epoch_merkle_capsule(ws / "epoch_merkle_capsule.json")
            ca_summary["epoch_merkle_capsule_blake3"] = cap.get("capsule_merkle_blake3")
            ca_summary["epoch_merkle_capsule_bao_root"] = cap.get("capsule_bao_root")
            ca_summary["iroh_daemon_endpoint_id"] = cap.get("iroh_daemon_endpoint_id")
        except Exception:  # noqa: BLE001
            pass

    # Shift-Left Shadow DEV Skill Donor Pool admission (strictly read-only candidate warm-start donor pool;
    # NEVER mutates `ChampionState.generation` or claims `G2 -> G3` promotion!).
    # Prior-epoch safety gate uses completed-epoch aggregate receipt (whose scenarios are 100% excluded from
    # all future epochs), while donor domain & AST structural features are extracted strictly from each
    # specialist's own DEV rows (`sft_g_next_s{slot}.jsonl`) — zero held-out VAL/EVAL labels or trajectories!
    shadow_donor_warning: str | None = None
    _mode_100x_v6_fin = os.environ.get("RSI_100X_V6", "0").strip() == "1"
    if (
        not early_stop
        and (
            _mode_100x_v6_fin
            or os.environ.get("RSI_100X_V5", "0").strip() == "1"
            or os.environ.get("RSI_100X_V4", "0").strip() == "1"
            or os.environ.get("RSI_100X_V3", "0").strip() == "1"
            or os.environ.get("RSI_SHADOW_DONOR_POOL", "0").strip() == "1"
        )
        and eval_rcpt.get("new_adapters")
    ):
        try:
            import compositional_skill_lib as csl
            import shadow_donor_pool as sdp

            anc_losses = sum(int(a.paired_losses) for a in anchors)
            vp_w = int(c["vs_parent"]["wins"])
            vp_l = int(c["vs_parent"]["losses"])
            vp_p1 = float(summary.details["p_values"]["vs_parent"])
            admitted_shadow, _sreason = sdp.evaluate_shadow_donor_admission(
                vs_parent_wins=vp_w,
                vs_parent_losses=vp_l,
                vs_parent_p1=vp_p1,
                anchor_losses=anc_losses,
                max_trunc_rate=float(eval_rcpt.get("max_trunc_rate", 0.0)),
                allow_clean_zero_loss_min_wins=(3 if _mode_100x_v6_fin else None),
            )
            if admitted_shadow:
                pool_path = state_path.parent / "shadow_donor_pool.json"
                existing = sdp.load_shadow_donor_pool(pool_path)
                dev_rows_all = _read_jsonl(ws / "frontier_dev.jsonl")
                dev_by_tid = {str(r.get("task_id", "")): r for r in dev_rows_all}
                for nad in eval_rcpt["new_adapters"]:
                    ad_name = str(nad.get("adapter_name") or "").strip()
                    rem_p = str(nad.get("remote_path") or "").strip()
                    if not ad_name or not rem_p:
                        continue
                    slot_ids = list(nad.get("slot_ids") or [])
                    slot_dev_rows: list[dict[str, Any]] = []
                    for s_i in slot_ids:
                        sp_f = ws / f"sft_g_next_s{int(s_i)}.jsonl"
                        if sp_f.is_file():
                            slot_dev_rows.extend(_read_jsonl(sp_f))
                    if not slot_dev_rows:
                        slot_dev_rows = dev_rows_all[:24]
                    slot_blob = "\n".join(
                        str(dev_by_tid.get(str(r.get("task_id", "")), {}).get("prompt") or r.get("prompt") or "")
                        + "\n"
                        + str(r.get("completion") or "")
                        for r in slot_dev_rows
                    )
                    feats = tuple(sorted(csl.extract_noble_structural_features(slot_blob)))
                    lex_toks = sdp.extract_dev_lexical_tokens([slot_blob])
                    dom_counts: dict[str, int] = {}
                    for r in slot_dev_rows:
                        d_val = str(
                            dev_by_tid.get(str(r.get("task_id", "")), {}).get("domain")
                            or r.get("domain")
                            or ""
                        ).strip()
                        if d_val:
                            dom_counts[d_val] = dom_counts.get(d_val, 0) + 1
                    dom_label = max(dom_counts.items(), key=lambda kv: kv[1])[0] if dom_counts else "noble_v3"
                    existing.append(
                        sdp.ShadowDonorEntry(
                            adapter_name=ad_name,
                            remote_path=rem_p,
                            source_epoch=str(ws.name),
                            domain=dom_label,
                            vs_parent_wins=vp_w,
                            vs_parent_losses=vp_l,
                            vs_parent_p1=round(vp_p1, 6),
                            anchor_losses=anc_losses,
                            weights_sha256=str(nad.get("weights_sha256") or ""),
                            structural_features=feats,
                            lexical_tokens=lex_toks,
                        )
                    )
                sdp.save_shadow_donor_pool(pool_path, existing)
        except Exception as exc:  # noqa: BLE001
            shadow_donor_warning = f"{type(exc).__name__}: {exc}"
            print(f"[WARN] shadow_donor_pool update failed: {shadow_donor_warning}", file=sys.stderr)

    out = {
        "verdict": summary.verdict,
        "hold_reason": summary.hold_reason,
        "champion_generation": saved.generation,
        "champion_state_sha256": saved.state_sha256,
        "next_lockbox_epoch": saved.lockbox_epoch_next,
        "next_policy_genome": saved.policy_genome.to_dict(),
        "noble_ca_store": ca_summary,
        "shadow_donor_warning": shadow_donor_warning,
        "details": summary.details,
    }
    verdict_path = ws / "epoch_final_verdict.json"
    _write_json(verdict_path, out)
    if nca.discover_rsi_noble_ca_bin():
        v_put = nca.put_file(verdict_path)
        out["noble_ca_store"]["verdict_blob_blake3"] = v_put["full_blob_blake3"]
        _write_json(verdict_path, out)
    print(json.dumps(out))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Open-Ended Cross-Run RSI atomic stage adapter")
    sub = p.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("bootstrap-from-v4", help="Bootstrap ChampionState(G=2) from a confirmed v4 run")
    b.add_argument("--v4-ws", required=True)
    b.add_argument("--state-path", default=str(DEFAULT_STATE_PATH))
    b.add_argument("--epoch-id", default="epoch_000_bootstrap_g2")
    b.add_argument("--remote-adapters-base", required=True)
    b.add_argument("--prior-exposed", action="append", default=[])

    pl = sub.add_parser("plan-epoch", help="Load ChampionState_t and emit epoch_plan.json")
    pl.add_argument("--state-path", default=str(DEFAULT_STATE_PATH))
    pl.add_argument("--ws", required=True)

    pr = sub.add_parser("propose-frontier", help="Have G_t propose and verify novel multi-domain skill families")
    pr.add_argument("--ws", required=True)
    pr.add_argument("--endpoint", required=True)
    pr.add_argument("--attempts", type=int, default=32)
    pr.add_argument("--min-verified", type=int, default=8)
    pr.add_argument("--seed", type=int, default=20289001)
    pr.add_argument("--noble-bin", default=DEFAULT_NOBLE_BIN)
    pr.add_argument("--multidomain", action="store_true")

    ex = sub.add_parser("expand-router-and-split", help="Apply novelty audit, expand families & router K_t -> K_t+K_new with prior-safe margins")
    ex.add_argument("--ws", required=True)
    ex.add_argument("--endpoint", default="")
    ex.add_argument("--noble-bin", default=DEFAULT_NOBLE_BIN)
    ex.add_argument("--max-noble-families", type=int, default=0)
    ex.add_argument("--dev-per-family", type=int, default=3)
    ex.add_argument("--eval-per-family", type=int, default=3)
    ex.add_argument("--anchor-per-family", type=int, default=1)

    sf = sub.add_parser("search-frontier", help="Live multi-turn search for G_t and frozen_G0 on novel DEV frontier")
    sf.add_argument("--state-path", default=str(DEFAULT_STATE_PATH))
    sf.add_argument("--ws", required=True)
    sf.add_argument("--endpoint", required=True)
    sf.add_argument("--noble-bin", default=DEFAULT_NOBLE_BIN)

    me = sub.add_parser(
        "materialize-eval-for-solved-families",
        help="F1 (v6): Post-search dynamic EVAL expansion across symmetric union of DEV-solved families",
    )
    me.add_argument("--ws", required=True)
    me.add_argument("--noble-bin", default=DEFAULT_NOBLE_BIN)
    me.add_argument("--target-eval-total", type=int, default=36)
    me.add_argument("--anchor-next-total", type=int, default=6)

    sk = sub.add_parser("skip-train-no-repair-gain", help="Emit zero-VAL STOP_DEV_* receipt when DEV search or margin gate short-circuits")
    sk.add_argument("--ws", required=True)
    sk.add_argument("--reason", default="STOP_DEV_NO_REPAIR_GAIN")

    tr = sub.add_parser("train-epoch", help="Consolidate G_{t+1}, frozen_G0, and placebo_shuffled on trainer daemon")
    tr.add_argument("--state-path", default=str(DEFAULT_STATE_PATH))
    tr.add_argument("--ws", required=True)
    tr.add_argument("--remote-adapters-base", required=True)
    tr.add_argument("--base-model-dir", default=str(Path.home() / "models" / "nemotron-3.5-lightning-30b-a3b-bf16"))
    tr.add_argument("--dry-run", action="store_true")

    ev = sub.add_parser("eval-epoch", help="Evaluate all 6 arms on frontier_eval + rolling prior-epoch anchors")
    ev.add_argument("--state-path", default=str(DEFAULT_STATE_PATH))
    ev.add_argument("--ws", required=True)
    ev.add_argument("--endpoint", required=True)
    ev.add_argument("--remote-adapters-base", required=True)
    ev.add_argument("--noble-bin", default=DEFAULT_NOBLE_BIN)

    lb = sub.add_parser("eval-t3-lockbox", help="Evaluate & grade blind external noble-nssa-t3-epoch lockbox")
    lb.add_argument("--ws", required=True)
    lb.add_argument("--endpoint", required=True)
    lb.add_argument("--envlab-bin", default=DEFAULT_ENVLAB_BIN)

    fn = sub.add_parser("finalize-epoch", help="Apply Hard Ratchet promotion gate, evolve PolicyGenome, update ChampionState")
    fn.add_argument("--state-path", default=str(DEFAULT_STATE_PATH))
    fn.add_argument("--ws", required=True)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.cmd == "bootstrap-from-v4":
        return cmd_bootstrap_from_v4(args)
    if args.cmd == "plan-epoch":
        return cmd_plan_epoch(args)
    if args.cmd == "propose-frontier":
        return cmd_propose_frontier(args)
    if args.cmd == "expand-router-and-split":
        return cmd_expand_router_and_split(args)
    if args.cmd == "search-frontier":
        return cmd_search_frontier(args)
    if args.cmd == "materialize-eval-for-solved-families":
        return cmd_materialize_eval_for_solved_families(args)
    if args.cmd == "skip-train-no-repair-gain":
        return cmd_skip_train_no_repair_gain(args)
    if args.cmd == "train-epoch":
        return cmd_train_epoch(args)
    if args.cmd == "eval-epoch":
        return cmd_eval_epoch(args)
    if args.cmd == "eval-t3-lockbox":
        return cmd_eval_t3_lockbox(args)
    if args.cmd == "finalize-epoch":
        return cmd_finalize_epoch(args)
    raise oel.OpenEndedRsiError("E_UNKNOWN_CMD", f"Unknown cmd `{args.cmd}`")


if __name__ == "__main__":
    raise SystemExit(main())
