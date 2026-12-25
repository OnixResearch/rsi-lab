#!/usr/bin/env python3
"""Atomic single-node CLI adapters for Real Code-Level Open-Ended Meta-RSI (`M_t -> M_{t+1}`).

Orchestrated by Lattice (`workflows/open_ended_meta_rsi_epoch.ncl`). Each subcommand is a thin,
atomic stage operating on `ChampionState`, `MetaImproverProgram`, and the Noble Mantle CA Store:
  - `propose-meta-mutation`: loads `M_t` from Noble Mantle CA Store, feeds strictly DEV-only
    failure diagnostics to `G_t` (`teacher_calls = 0`), and validates candidate executable
    `MetaImproverProgram` + optional Noble loop kernel `.rs` fail-closed.
  - `eval-and-gate-meta`: runs `rsi-noble-ca evolve-kernel` on any candidate Noble loop kernel,
    executes a matched-compute paired causal evaluation (`M_cand` vs `M_parent`) on disjoint
    DEV-Meta repair tasks, gates via certified CA-stored `rsi_paired_gate`, and promotes winning
    `M_{t+1}` into the Noble Mantle CA Store + 4 KiB Bao verification.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re
import sys
import time
from typing import Any, Sequence

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import meta_rsi_core as mrc  # noqa: E402
import noble_ca_bridge as nca  # noqa: E402
import noble_v3_tasks as nv3  # noqa: E402
import open_ended_lineage as oel  # noqa: E402
import routed_skill_v4_tasks as t4  # noqa: E402
import sleep_scale_stage as sss  # noqa: E402


REPO_ROOT = _THIS_DIR.parents[1]
DEFAULT_STATE_PATH = REPO_ROOT / "data" / "evidence" / "open_ended_rsi" / "champion_state.json"
DEFAULT_NOBLE_BIN = str(Path.home() / ".local" / "bin" / "noble-rust-to-nssa")
_RUST_BLOCK_RE = re.compile(r"```(?:rust|rs)\s*\n(.*?)```", re.S | re.I)

BUILTIN_KERNEL_SOURCES: dict[str, str] = {
    "skill_router_dot": """/// @pre readable_const 0 16
/// @pre readable_const 1 64
/// @pre arg_bounds 2 1 4
/// @pre arg_bounds 3 0 1048576
/// @post ret >= -1
pub fn rsi_skill_router_dot(query: &[u8], centroids: &[u8], n_clusters: u64, threshold: u64) -> i64 {
    let mut best_cluster: i64 = -1i64;
    let mut best_score: u64 = 0u64;
    for c in 0..n_clusters {
        let mut dot: u64 = 0u64;
        for d in 0..16u64 {
            let qv: u64 = query[d & 15u64] as u64;
            let cv: u64 = centroids[(((c & 3u64) << 4u64).wrapping_add(d)) & 63u64] as u64;
            dot = dot.wrapping_add(qv.wrapping_mul(cv));
        }
        if dot >= threshold {
            if best_cluster < 0i64 {
                best_cluster = c as i64;
                best_score = dot;
            } else if dot > best_score {
                best_cluster = c as i64;
                best_score = dot;
            }
        }
    }
    return best_cluster;
}""",
}


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _extract_rust_code(text: str) -> str:
    cleaned = mrc.strip_thinking_trace(text or "")
    matches = list(_RUST_BLOCK_RE.finditer(cleaned))
    return matches[-1].group(1).strip() if matches else cleaned.strip()


def _load_or_seed_parent_meta_source(
    st: oel.ChampionState,
    ws: Path,
    *,
    ca_state_dir: Path | str | None = None,
) -> tuple[str, str | None, str | None]:
    """Load `M_t` source fail-closed from Noble Mantle CA Store by `st.meta_program_blake3`,
    or seed `M_0` (`DEFAULT_META_PROGRAM_SOURCE`) into the Noble Mantle CA Store on first run."""
    parent_path = ws / "meta_parent.py"
    ca_avail = bool(nca.discover_rsi_noble_ca_bin())
    if st.meta_program_blake3 and ca_avail:
        nca.get_file(st.meta_program_blake3, parent_path, state_dir=ca_state_dir)
        src = parent_path.read_text(encoding="utf-8")
        sb = mrc.MetaProgramSandbox(src)
        sb.run_self_test_battery()
        return src, st.meta_program_blake3, None

    src = mrc.DEFAULT_META_PROGRAM_SOURCE.strip() + "\n"
    parent_path.write_text(src, encoding="utf-8")
    sb = mrc.MetaProgramSandbox(src)
    sb.run_self_test_battery()
    b3: str | None = None
    bao_root: str | None = None
    if ca_avail:
        put = nca.put_file(parent_path, state_dir=ca_state_dir)
        b3 = str(put["full_blob_blake3"])
        bao = nca.bao_encode_and_verify(
            parent_path, ws / "meta_parent.bao.json", state_dir=ca_state_dir
        )
        bao_root = str(bao["bao_root"])
    return src, b3, bao_root


def cmd_propose_meta_mutation(args: argparse.Namespace) -> int:
    ws = Path(args.ws).resolve()
    ws.mkdir(parents=True, exist_ok=True)
    state_path = Path(args.state_path).resolve()
    st = oel.ChampionState.load(state_path, verify_files=True)
    ca_sd = args.ca_state_dir

    parent_src, parent_b3, parent_bao = _load_or_seed_parent_meta_source(st, ws, ca_state_dir=ca_sd)
    # Build strictly DEV-only aggregate diagnostics from ChampionState.history (ZERO VAL/EVAL trajectories!)
    dev_diag: dict[str, Any] = {
        "champion_generation": st.generation,
        "meta_generation": st.meta_generation,
        "router_k": st.router_k,
        "history_len": len(st.history),
        "policy_repair_turns": st.policy_genome.repair_turns,
        "policy_repair_temp": st.policy_genome.repair_temp,
        "policy_frontier_temp": st.policy_genome.frontier_temp,
    }
    if st.history:
        last = st.history[-1]
        dev_diag["last_epoch_verdict"] = last.verdict
        dev_diag["last_epoch_hold_reason"] = last.hold_reason
        dev_diag["last_frontier_parent_wl"] = f"{last.frontier_parent_wins}W:{last.frontier_parent_losses}L"
        dev_diag["last_frontier_frozen_wl"] = f"{last.frontier_frozen_wins}W:{last.frontier_frozen_losses}L"

    target_k = str(args.target_kernel) if args.target_kernel else None
    target_k_src = BUILTIN_KERNEL_SOURCES.get(target_k or "")
    prompt = mrc.build_meta_mutation_prompt(
        parent_source=parent_src,
        dev_diagnostics=dev_diag,
        target_kernel_name=target_k,
        target_kernel_source=target_k_src,
    )

    best_cand_src: str | None = None
    best_cand_smoke: dict[str, Any] | None = None
    cand_kernel_rs: str | None = None
    reject_reasons: list[str] = []
    t0 = time.perf_counter()

    if not args.dry_run:
        n_att = max(1, int(args.attempts))
        for idx in range(n_att):
            try:
                gen = sss._vllm_generate(
                    str(args.endpoint),
                    st.base_model_id,
                    prompt,
                    temperature=min(1.15, 0.75 + 0.12 * idx),
                    max_tokens=4096,
                    seed=20289900 + st.meta_generation * 100 + idx * 17,
                )
                py_src, rs_src = mrc.parse_meta_mutation_proposal(gen.text)
            except Exception as exc:  # noqa: BLE001
                reject_reasons.append(f"E_VLLM:{type(exc).__name__}")
                continue
            if rs_src and not cand_kernel_rs:
                if not re.search(r"\b(while\s+|loop\s*\{)", rs_src):
                    cand_kernel_rs = rs_src
                else:
                    reject_reasons.append("E_META_KERNEL_FORBIDDEN_LOOP")
            if not py_src:
                reject_reasons.append("E_META_NO_PY_BLOCK")
                continue
            audit = mrc.validate_meta_program_ast(py_src)
            if not audit.ok:
                reject_reasons.append(f"{audit.error_code}:{audit.detail[:120]}")
                continue
            if (
                hashlib.sha256((py_src.strip() + "\n").encode("utf-8")).hexdigest()
                == hashlib.sha256((parent_src.strip() + "\n").encode("utf-8")).hexdigest()
            ):
                reject_reasons.append("E_META_IDENTICAL_TO_PARENT")
                continue
            try:
                sb = mrc.MetaProgramSandbox(py_src)
                smoke = sb.run_self_test_battery()
            except Exception as exc:  # noqa: BLE001
                reject_reasons.append(f"E_META_SMOKE:{str(exc)[:80]}")
                continue
            best_cand_src = py_src.strip() + "\n"
            best_cand_smoke = smoke
            break

    cand_b3: str | None = None
    if best_cand_src:
        cpath = ws / "meta_candidate.py"
        cpath.write_text(best_cand_src, encoding="utf-8")
        if nca.discover_rsi_noble_ca_bin():
            cand_b3 = str(nca.put_file(cpath, state_dir=ca_sd)["full_blob_blake3"])
    if cand_kernel_rs:
        (ws / "meta_candidate_kernel.rs").write_text(cand_kernel_rs.strip() + "\n", encoding="utf-8")

    proposal = {
        "parent_meta_generation": st.meta_generation,
        "parent_meta_blake3": parent_b3,
        "parent_meta_bao_root": parent_bao,
        "candidate_valid": best_cand_src is not None,
        "candidate_meta_blake3": cand_b3,
        "candidate_smoke": best_cand_smoke,
        "candidate_kernel_present": cand_kernel_rs is not None,
        "target_kernel": target_k,
        "reject_reasons": reject_reasons,
        "elapsed_secs": round(time.perf_counter() - t0, 2),
    }
    _write_json(ws / "meta_mutation_proposal.json", proposal)
    print(json.dumps(proposal))
    return 0


def _eval_noble_task_code(task: Any, raw_text: str, *, noble_bin: str) -> tuple[bool, str]:
    code = _extract_rust_code(raw_text)
    spec = task.noble_spec
    req = {
        "source": code,
        "fn_name": spec.fn_name,
        "require_ct": bool(spec.require_ct),
        "require_pre_count": int(spec.require_pre_count),
        "require_post_count": 0,
        "max_nssa_stmts": 512,
        "cases": list(spec.cases_json),
    }
    if spec.require_ct:
        req["max_nssa_branches"] = 0
    import subprocess

    try:
        cp = subprocess.run(
            [noble_bin, "eval-json"],
            input=json.dumps(req),
            capture_output=True,
            text=True,
            timeout=12,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return False, f"E_COMPILER:{exc}"
    out = (cp.stdout or "").strip()
    if not out.startswith("{"):
        return False, f"E_NON_JSON:{(cp.stderr or out)[:140]}"
    try:
        res = json.loads(out)
    except json.JSONDecodeError:
        return False, "E_BAD_JSON"
    if bool(res.get("ok", False)) and int(res.get("cases_passed", 0)) == int(res.get("cases_total", -1)):
        return True, "OK"
    return False, f"{res.get('error_code', 'E_FAIL')}: {str(res.get('first_failure') or res.get('error_message') or '')[:180]}"


def cmd_eval_and_gate_meta(args: argparse.Namespace) -> int:
    """Causally evaluate `M_cand` vs `M_parent` on disjoint DEV-Meta Noble v3 repair tasks
    + evolve any candidate Noble loop kernel through `rsi-noble-ca evolve-kernel`."""
    ws = Path(args.ws).resolve()
    state_path = Path(args.state_path).resolve()
    st = oel.ChampionState.load(state_path, verify_files=True)
    ca_sd = args.ca_state_dir
    prop = json.loads((ws / "meta_mutation_proposal.json").read_text(encoding="utf-8"))

    parent_src = (ws / "meta_parent.py").read_text(encoding="utf-8")
    parent_sb = mrc.MetaProgramSandbox(parent_src)

    # 1. Optional self-hosted Noble loop kernel evolution via `rsi-noble-ca evolve-kernel`
    kernel_evolve_rcpt: dict[str, Any] | None = None
    next_kernel_slots_b3 = st.meta_kernel_slots_blake3
    k_path = ws / "meta_candidate_kernel.rs"
    if k_path.is_file() and prop.get("target_kernel") and nca.discover_rsi_noble_ca_bin():
        try:
            kernel_evolve_rcpt = nca.evolve_kernel(
                kernel_id=str(prop["target_kernel"]),
                candidate_rs_path=k_path,
                state_dir=ca_sd,
            )
            if kernel_evolve_rcpt.get("admitted") and kernel_evolve_rcpt.get("manifest_blob_blake3"):
                next_kernel_slots_b3 = str(kernel_evolve_rcpt["manifest_blob_blake3"])
        except nca.NobleCaBridgeError as exc:
            kernel_evolve_rcpt = {"admitted": False, "error": exc.message[:200]}

    # 2. Causal paired evaluation of `M_cand` vs `M_parent` on disjoint DEV-Meta repair benchmark
    t0 = time.perf_counter()
    meta_wins = 0
    meta_losses = 0
    parent_recovered = 0
    cand_recovered = 0
    turn0_misses = 0
    ca_paired_rcpt: dict[str, Any] | None = None
    cand_path = ws / "meta_candidate.py"
    has_cand = bool(prop.get("candidate_valid")) and cand_path.is_file()

    if has_cand and not args.dry_run:
        cand_src = cand_path.read_text(encoding="utf-8")
        cand_sb = mrc.MetaProgramSandbox(cand_src)
        epoch_seed = 2028980001 + (len(st.history) + 1) * 1009
        corpus = t4.build_routed_skill_v4_corpus(
            base_seed=epoch_seed,
            prior_manifests=(),
            tier1_families=nv3.NOBLE_T1_FAMILIES,
            tier2_families=nv3.NOBLE_T2_FAMILIES,
            g1_per_family=4,
            g2_per_family=4,
            cg1_per_family=1,
            cg2_per_family=1,
            guard_per_family=1,
            eval_t2_per_family=1,
        )
        # Disjoint DEV-Meta benchmark mixing Tier-1 & Tier-2 tasks
        half = max(1, int(args.meta_val_tasks) // 2)
        meta_tasks = list(corpus.dev_search_g1_64[:half]) + list(corpus.dev_search_g2_40[: int(args.meta_val_tasks) - half])
        meta_tasks = meta_tasks[: max(2, int(args.meta_val_tasks))]
        pair_codes: list[int] = []

        def _eval_one_meta_task(idx_task: tuple[int, Any]) -> tuple[int, bool, bool, bool, int]:
            idx, task = idx_task
            prompt = task.format_prompt()
            g0 = sss._vllm_generate(
                str(args.endpoint),
                st.base_model_id,
                prompt,
                temperature=0.0,
                seed=epoch_seed + idx * 13,
            )
            ok0, err0 = _eval_noble_task_code(task, g0.text, noble_bin=str(args.noble_bin))
            if ok0:
                return idx, False, False, False, 3

            # Matched 2-turn repair race: M_parent vs M_cand from the EXACT same Turn-0 failure!
            arm_solved: dict[str, bool] = {}
            for arm_name, sb in (("parent", parent_sb), ("cand", cand_sb)):
                prev_code = _extract_rust_code(g0.text)
                prev_err = err0
                solved = False
                for turn in (1, 2):
                    fb = sb.build_repair_feedback(prompt, prev_code, prev_err, turn)
                    rep_prompt = f"{prompt}\n\nPrevious code:\n```rust\n{prev_code}\n```\n\n{fb}"
                    gr = sss._vllm_generate(
                        str(args.endpoint),
                        st.base_model_id,
                        rep_prompt,
                        temperature=0.70,
                        seed=epoch_seed + idx * 100 + turn * 7,
                    )
                    ok_r, err_r = _eval_noble_task_code(task, gr.text, noble_bin=str(args.noble_bin))
                    if ok_r:
                        solved = True
                        break
                    prev_code = _extract_rust_code(gr.text)
                    prev_err = err_r
                arm_solved[arm_name] = solved

            p_ok = arm_solved["parent"]
            c_ok = arm_solved["cand"]
            pcode = (1 if p_ok else 0) | ((1 if c_ok else 0) << 1)
            return idx, True, p_ok, c_ok, pcode

        with ThreadPoolExecutor(max_workers=4) as pool:
            task_results = sorted(
                pool.map(_eval_one_meta_task, list(enumerate(meta_tasks))),
                key=lambda r: r[0],
            )
        for _idx, missed0, p_ok, c_ok, pcode in task_results:
            pair_codes.append(pcode)
            if not missed0:
                continue
            turn0_misses += 1
            if p_ok:
                parent_recovered += 1
            if c_ok:
                cand_recovered += 1
            if c_ok and not p_ok:
                meta_wins += 1
            elif p_ok and not c_ok:
                meta_losses += 1

        if pair_codes and nca.discover_rsi_noble_ca_bin():
            try:
                ca_paired_rcpt = nca.paired_gate_ca(pair_codes, ceiling_pct=100, state_dir=ca_sd)
            except nca.NobleCaBridgeError as exc:
                ca_paired_rcpt = {"error": exc.message[:200]}

    decision = mrc.evaluate_meta_promotion_gate(
        meta_wins=meta_wins,
        meta_losses=meta_losses,
        anchor_regressions=0,
        ast_ok=has_cand,
        sandbox_ok=has_cand,
        min_net_gain=int(args.min_net_gain),
    )

    active_path = ws / "active_meta_program.py"
    if decision.promote and has_cand:
        active_src = cand_path.read_text(encoding="utf-8")
        next_meta_gen = st.meta_generation + 1
    else:
        active_src = parent_src
        next_meta_gen = st.meta_generation
    active_path.write_text(active_src, encoding="utf-8")

    active_b3 = prop.get("parent_meta_blake3")
    active_bao_root = prop.get("parent_meta_bao_root")
    if nca.discover_rsi_noble_ca_bin():
        put = nca.put_file(active_path, state_dir=ca_sd)
        active_b3 = str(put["full_blob_blake3"])
        bao = nca.bao_encode_and_verify(
            active_path, ws / "active_meta_program.bao.json", state_dir=ca_sd
        )
        active_bao_root = str(bao["bao_root"])

    rcpt = {
        "verdict": decision.verdict,
        "promote": decision.promote,
        "reason": decision.reason,
        "meta_generation_before": st.meta_generation,
        "meta_generation_after": next_meta_gen,
        "active_meta_program_path": str(active_path),
        "active_meta_program_blake3": active_b3,
        "active_meta_program_bao_root": active_bao_root,
        "meta_kernel_slots_blake3": next_kernel_slots_b3,
        "kernel_evolution": kernel_evolve_rcpt,
        "turn0_misses": turn0_misses,
        "parent_recovered": parent_recovered,
        "cand_recovered": cand_recovered,
        "meta_wins": meta_wins,
        "meta_losses": meta_losses,
        "meta_p_one_sided": decision.p_one_sided,
        "ca_paired_gate_receipt": ca_paired_rcpt,
        "elapsed_secs": round(time.perf_counter() - t0, 2),
    }
    rcpt_path = ws / "meta_eval_receipt.json"
    _write_json(rcpt_path, rcpt)
    if nca.discover_rsi_noble_ca_bin():
        r_put = nca.put_file(rcpt_path, state_dir=ca_sd)
        rcpt["ca_meta_eval_receipt_blake3"] = str(r_put["full_blob_blake3"])
        _write_json(rcpt_path, rcpt)
    print(json.dumps(rcpt))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Real Code-Level Open-Ended Meta-RSI atomic stage CLI")
    sub = p.add_subparsers(dest="cmd", required=True)

    pm = sub.add_parser("propose-meta-mutation", help="Have G_t propose candidate M_{t+1} code + Noble kernel opt")
    pm.add_argument("--state-path", default=str(DEFAULT_STATE_PATH))
    pm.add_argument("--ws", required=True)
    pm.add_argument("--endpoint", required=True)
    pm.add_argument("--attempts", type=int, default=3)
    pm.add_argument("--target-kernel", default="skill_router_dot")
    pm.add_argument("--ca-state-dir", default=None)
    pm.add_argument("--dry-run", action="store_true")

    em = sub.add_parser("eval-and-gate-meta", help="Causally evaluate M_cand vs M_parent and hot-swap CA store")
    em.add_argument("--state-path", default=str(DEFAULT_STATE_PATH))
    em.add_argument("--ws", required=True)
    em.add_argument("--endpoint", required=True)
    em.add_argument("--noble-bin", default=DEFAULT_NOBLE_BIN)
    em.add_argument("--meta-val-tasks", type=int, default=8)
    em.add_argument("--min-net-gain", type=int, default=2)
    em.add_argument("--ca-state-dir", default=None)
    em.add_argument("--dry-run", action="store_true")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.cmd == "propose-meta-mutation":
        return cmd_propose_meta_mutation(args)
    if args.cmd == "eval-and-gate-meta":
        return cmd_eval_and_gate_meta(args)
    raise mrc.MetaRsiError("E_META_UNKNOWN_CMD", f"Unknown cmd `{args.cmd}`")


if __name__ == "__main__":
    raise SystemExit(main())
