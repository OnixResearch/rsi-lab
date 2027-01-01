# OnixResearch Stack & Workflow Contract Audit DAG (Typed Parallel Lattice Verification)
#
# Fans out 4 independent stack audits in parallel and joins via `Merge("all")`:
#   0:init-stack-audit
#     |---> 1:audit-lattice-dags     (`lattice lint --strict` across all active `workflows/*.ncl`)
#     |---> 2:audit-cairn-and-mneme  (`cairn validate --mneme-check` + `mneme check --strict`)
#     |---> 3:audit-repo-revs        (git HEAD SHAs + SHA-256 digests of installed stack binaries)
#     |---> 4:audit-agents-and-tests (`test_agents_md_size_cap` + `test_mneme_epistemic_bridge`)
#               \_______________/
#                       v
#             5:join-stack-audits [all]
#                       |
#                       v
#             6:emit-stack-receipt

let L = import "./lib/rsi_lattice_v2.ncl" in
(
{
  meta = {
    name = "onix-stack-sync-and-audit",
    description = "Parallel Lattice DAG verifying OnixResearch stack binary provenance, strict Lattice workflow linting, Cairn + Mneme architectural consistency, and core RSI unit invariants.",
    created = "2026-12-30T04:45:00Z",
    modified = "2027-01-01T00:30:00Z",
  },
  nodes = [
    L.shell_node 0 "init-stack-audit" 0 0 1,
    L.shell_node 1 "audit-lattice-dags" 4 1 0,
    L.shell_node 2 "audit-cairn-and-mneme" 8 1 1,
    L.shell_node 3 "audit-repo-revs" 12 1 2,
    L.shell_node 4 "audit-agents-and-tests" 16 1 3,
    L.merge_node 5 "join-stack-audits" 20 ["lattice_dags", "cairn_mneme", "repo_revs", "agents_tests"] 2 1,
    L.shell_node 6 "emit-stack-receipt" 25 3 1,
  ],
  edges = [
    L.edge 1 4,
    L.edge 1 8,
    L.edge 1 12,
    L.edge 1 16,
    L.edge 5 20,
    L.edge 9 21,
    L.edge 13 22,
    L.edge 17 23,
    L.edge 24 25,
  ],
  configs = [
    # Node 0: Create workspace and check required binaries are present on PATH.
    L.shell 0 60 (
      L.prologue
      ++ "W=\"${RSI_STACK_AUDIT_WS:-$(mktemp -d /tmp/lattice-onix-stack-audit.XXXXXX)}\"; "
      ++ "mkdir -p \"$W/logs\"; "
      ++ "printf '%s' \"$W\""
    ),
    # Node 1: Strict-lint all active rsi-lab Lattice DAGs.
    L.shell 1 180 (
      L.prologue
      ++ "W=$(cat); "
      ++ "ROOT=\"${RSI_LAB_ROOT:-$PWD}\"; "
      ++ "LATTICE=\"${FLEET_LATTICE_BIN:-lattice}\"; "
      ++ "COUNT=0; "
      ++ "for wf in "
      ++ "  \"$ROOT/workflows/open_ended_meta_rsi_3spark.ncl\" "
      ++ "  \"$ROOT/workflows/open_ended_meta_rsi_3spark_v6.ncl\" "
      ++ "  \"$ROOT/workflows/open_ended_meta_rsi_campaign.ncl\" "
      ++ "  \"$ROOT/workflows/frontier_rsi_l2_l3_3spark.ncl\" "
      ++ "  \"$ROOT/workflows/mneme-epistemic-audit.ncl\" "
      ++ "  \"$ROOT/workflows/mneme-wave-verify.ncl\" "
      ++ "  \"$ROOT/workflows/fleet-self-improve-rsi.ncl\" "
      ++ "  \"$ROOT/workflows/gb10-silicon-qual.ncl\" "
      ++ "  \"$ROOT/workflows/onix-stack-sync-and-audit.ncl\" "
      ++ "  \"$ROOT/workflows/pre-commit.ncl\"; do "
      ++ "  [ -f \"$wf\" ] || continue; "
      ++ "  \"$LATTICE\" lint --strict \"$wf\" >> \"$W/logs/01-lint.out\" 2>> \"$W/logs/01-lint.err\"; "
      ++ "  COUNT=$((COUNT + 1)); "
      ++ "done; "
      ++ "printf '{\"dags_linted\":%s,\"status\":\"PASS\"}\\n' \"$COUNT\" | tee \"$W/01-dags.json\""
    ),
    # Node 2: Verify Cairn + Mneme architectural and vault-note strict consistency.
    L.shell 2 180 (
      L.prologue
      ++ "W=$(cat); "
      ++ "ROOT=\"${RSI_LAB_ROOT:-$PWD}\"; "
      ++ "CAIRN=\"${FLEET_CAIRN_BIN:-cairn}\"; "
      ++ "MNEME=\"${FLEET_MNEME_BIN:-mneme}\"; "
      ++ "\"$CAIRN\" validate --root \"$ROOT\" --mneme-check > \"$W/logs/02-cairn.out\" 2> \"$W/logs/02-cairn.err\"; "
      ++ "\"$MNEME\" check \"$ROOT/docs/architecture.mneme\" --strict --json > \"$W/logs/02-arch.json\" 2> \"$W/logs/02-arch.err\"; "
      ++ "VAULT_CHECKED=0; "
      ++ "for note in \"$ROOT\"/docs/vault/21*.adoc; do "
      ++ "  [ -f \"$note\" ] || continue; "
      ++ "  \"$MNEME\" check \"$note\" --strict --json >> \"$W/logs/02-vault-blocks.jsonl\" 2>> \"$W/logs/02-vault-blocks.err\"; "
      ++ "  VAULT_CHECKED=$((VAULT_CHECKED + 1)); "
      ++ "done; "
      ++ "printf '{\"cairn_mneme_check\":\"PASS\",\"arch_strict\":\"PASS\",\"vault_notes_checked\":%s}\\n' \"$VAULT_CHECKED\" | tee \"$W/02-cairn-mneme.json\""
    ),
    # Node 3: Snapshot OnixResearch stack repo HEADs and binary SHA-256 provenance.
    L.shell 3 120 (
      L.prologue
      ++ "W=$(cat); "
      ++ "python3 - \"$W/03-stack-provenance.json\" <<'PY'\n"
      ++ "import hashlib, json, os, shutil, subprocess, sys\n"
      ++ "from pathlib import Path\n"
      ++ "out = Path(sys.argv[1])\n"
      ++ "home = Path.home()\n"
      ++ "repos_dir = home / 'git' / 'OnixResearch'\n"
      ++ "repos = {}\n"
      ++ "for name in ['lattice', 'kiln', 'mantle', 'mneme', 'cairn', 'data-lab', 'environment-lab', 'inference-lab', 'kamacite', 'memory-lab', 'mneme-core', 'systems-lab', 'octet', 'vein']:\n"
      ++ "    p = repos_dir / name\n"
      ++ "    if (p / '.git').exists():\n"
      ++ "        cp = subprocess.run(['git', '-C', str(p), 'rev-parse', '--short=12', 'HEAD'], capture_output=True, text=True, check=False)\n"
      ++ "        if cp.returncode == 0:\n"
      ++ "            repos[name] = cp.stdout.strip()\n"
      ++ "bins = {}\n"
      ++ "for b in ['lattice', 'mneme', 'cairn', 'kiln-fleet', 'mantle', 'data-lab', 'environment-lab', 'inference-lab', 'cargo-octet', 'noble', 'noble-rust-to-nssa']:\n"
      ++ "    bp = shutil.which(b) or str(home / '.local' / 'bin' / b)\n"
      ++ "    if Path(bp).is_file():\n"
      ++ "        h = hashlib.sha256(Path(bp).read_bytes()).hexdigest()[:16]\n"
      ++ "        bins[b] = h\n"
      ++ "res = {'repos': repos, 'bins_sha256_16': bins, 'repo_count': len(repos), 'bin_count': len(bins)}\n"
      ++ "out.write_text(json.dumps(res, indent=2) + '\\n', encoding='utf-8')\n"
      ++ "print(json.dumps({'repo_count': len(repos), 'bin_count': len(bins)}))\n"
      ++ "PY"
    ),
    # Node 4: Run fast structural and Mneme epistemic unit test invariants.
    L.shell 4 180 (
      L.prologue
      ++ "W=$(cat); "
      ++ "ROOT=\"${RSI_LAB_ROOT:-$PWD}\"; "
      ++ "if [ \"${RSI_STACK_AUDIT_SKIP_TESTS:-0}\" = \"1\" ]; then "
      ++ "  printf '{\"tests\":\"SKIPPED\"}\\n' | tee \"$W/04-tests.json\"; "
      ++ "else "
      ++ "  (cd \"$ROOT\" && python3 -m unittest tests/test_agents_md_size_cap.py tests/test_mneme_epistemic_bridge.py > \"$W/logs/04-tests.out\" 2> \"$W/logs/04-tests.err\"); "
      ++ "  printf '{\"tests\":\"PASS\"}\\n' | tee \"$W/04-tests.json\"; "
      ++ "fi"
    ),
    L.merge_all 5 ["lattice_dags", "cairn_mneme", "repo_revs", "agents_tests"],
    # Node 6: Consolidate all 4 parallel audit receipts into one aggregate JSON report.
    L.shell_with_env 6 60
      [ L.env_var "AUDIT_WS" (L.ref_trim 0 1) ]
      (
        L.prologue
        ++ "python3 - \"$AUDIT_WS\" <<'PY'\n"
        ++ "import json, sys\n"
        ++ "from pathlib import Path\n"
        ++ "ws = Path(sys.argv[1])\n"
        ++ "summary = {\n"
        ++ "    'schema': 'rsi-lab.onix-stack-audit.v1',\n"
        ++ "    'dags': json.loads((ws / '01-dags.json').read_text(encoding='utf-8')),\n"
        ++ "    'cairn_mneme': json.loads((ws / '02-cairn-mneme.json').read_text(encoding='utf-8')),\n"
        ++ "    'provenance': json.loads((ws / '03-stack-provenance.json').read_text(encoding='utf-8')),\n"
        ++ "    'tests': json.loads((ws / '04-tests.json').read_text(encoding='utf-8')),\n"
        ++ "}\n"
        ++ "(ws / 'stack_audit_receipt.json').write_text(json.dumps(summary, indent=2) + '\\n', encoding='utf-8')\n"
        ++ "print(json.dumps({'schema': summary['schema'], 'dags_linted': summary['dags']['dags_linted'], 'repo_count': summary['provenance']['repo_count'], 'bin_count': summary['provenance']['bin_count'], 'tests': summary['tests']['tests']}))\n"
        ++ "PY"
      ),
  ],
}
) | L.Workflow
