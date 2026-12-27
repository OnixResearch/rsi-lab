"""Antigravity `run_workflow` 4-Angle Parallel RSI Wave Auditor.

Invoke via Antigravity's `run_workflow` tool:
  run_workflow(
      ScriptPath="<repo_root>/tools/nemotron-rsi/agy_parallel_audit_workflow.py",
      Description="4-angle parallel RSI wave audit",
      Args={
          "ws_dir": "data/evidence/inkling2_weight_space_rsi_v2_1",
          "prereg_path": "docs/prereg/inkling2_weight_space_rsi_v2_1.md",
          "dag_path": "workflows/inkling2_weight_space_rsi_v2_1.ncl",
      },
  )

Fans out 4 specialist read-only `research` auditors concurrently (`parallel`), strictly
respecting `AGENTS.md §3` (ZERO VAL/EVAL trajectory inspection — aggregate receipts &
DEV artifacts only), then synthesizes a single structured pass/fail audit verdict.
"""

ws_dir = args["ws_dir"]
prereg_path = args["prereg_path"]
dag_path = args["dag_path"]

AUDIT_SCHEMA = {
    "type": "object",
    "properties": {
        "angle": {"type": "string"},
        "status": {"type": "string", "enum": ["PASS", "WARN", "FAIL"]},
        "blockers": {"type": "array", "items": {"type": "string"}},
        "findings": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["angle", "status", "blockers", "findings"],
}

angles = [
    (
        "Math & SVD Integrity",
        (
            f"Audit `{ws_dir}` strictly for mathematical & cryptographic integrity (ZERO EVAL text inspection!). "
            f"Verify `harvest_out/harvest_receipt.json`, `ca_adapters_manifest.json`, and `ws_eval_receipt.json` "
            f"against `ws_arm_cache.json`: confirm 0 arithmetic mismatches, full rank (`r_eff >= min(rank, pairs_used)`), "
            f"`norm_ratio == 1.0`, `|cos_ec| < 1e-5`, SHA-256 matches, and CA blob verification."
        ),
    ),
    (
        "Split Hygiene & Leakage",
        (
            f"Audit `{ws_dir}` and `{prereg_path}` strictly for data/split hygiene (`AGENTS.md §3`). "
            f"NEVER print or read EVAL prompt text or trajectories; only hash normalized spec bodies and inspect "
            f"`split_summary.json`, `dev_search_summary.json`, and git commit timestamps vs file mtimes. "
            f"Verify Pre-VAL Freeze, 0% overlap against prior evidence, non-empty non-truncated DEV pairs, "
            f"and strictly held-out `anchor_gen2_tier2` exclusion from `dev_nullspace.jsonl`."
        ),
    ),
    (
        "DAG & Custody Audit",
        (
            f"Audit `{dag_path}` and `{ws_dir}/logs/` for Lattice custody & fleet invariants (`AGENTS.md §0, §4`). "
            f"Verify native Lattice `Condition`/`Merge` routing, server-mode parity (`dev:G0_raw` on same LoRA server), "
            f"no `--force-eval-best` bypass, clean `restore-fleet`, and zero private IPs / host paths in committed files."
        ),
    ),
    (
        "Stats & Governance Gate",
        (
            f"Audit `{ws_dir}/ws_eval_receipt.json` against `{prereg_path}` and `AGENTS.md §1–§6`. "
            f"Verify `optimizer_updates == 0`, `teacher_calls == 0`, `max_trunc_rate <= 0.05` across EVAL + anchors, "
            f"0 regressions on both retention suites, exact `p_one_sided <= 0.05` on BOTH `ws_vs_g0` AND `ws_vs_ctrl_orth`, "
            f"error-free Lean-4 CA `rsi_paired_gate` receipts, compute caps respected, and honest verdict classification."
        ),
    ),
]

phase("Parallel 4-Angle Specialist Audit")
reports = await parallel(
    angles,
    lambda item: agent(
        item[1],
        schema=AUDIT_SCHEMA,
        role=f"Auditor: {item[0]}",
        type_name="research",
    ),
)

for rep in reports:
    log(f"[{rep['status']}] {rep['angle']}: blockers={len(rep['blockers'])}, findings={len(rep['findings'])}")

phase("Synthesize Final Audit Verdict")
overall_blockers = [b for r in reports for b in r["blockers"]]
overall_status = "FAIL" if any(r["status"] == "FAIL" for r in reports) else (
    "WARN" if any(r["status"] == "WARN" for r in reports) else "PASS"
)
print(
    {
        "ws_dir": ws_dir,
        "overall_status": overall_status,
        "blocker_count": len(overall_blockers),
        "reports": reports,
    }
)
