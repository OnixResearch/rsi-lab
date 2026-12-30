# Mneme Wave Verification & Hygiene Observation DAG (Lattice-First Replacement for scripts/mneme-verify-wave.sh)
#
# Replaces sequential bash glue with a typed, fail-closed Lattice Nickel DAG:
#   0:init-wave-verify
#     -> 1:run-hygiene-and-arch-gates (audits aggregate wave JSON + scans for forbidden VAL/EVAL trajectory keys)
#     -> 2:hygiene-gate [json_eq:/clean=true | else]
#          |--(clean)-----> 3:emit-clean-observation --\
#          |--(violation)-> 4:fail-hygiene-violation --> 5:join-verify [first]
#
# Strict hygiene invariant: fails closed if any forbidden trajectory key
# (`eval_rows`, `per_task_rows`, `raw_token_ids`, `verify_detail`) appears.

let L = import "./lib/rsi_lattice_v2.ncl" in
(
{
  meta = {
    name = "mneme-wave-verify",
    description = "Typed Lattice DAG verifying wave observation artifacts, checking Mneme architecture/vault blocks strictly, and failing closed on any forbidden VAL/EVAL trajectory key leakage.",
    created = "2026-12-30T04:45:00Z",
    modified = "2026-12-30T04:45:00Z",
  },
  nodes = [
    L.shell_node 0 "init-wave-verify" 0 0 1,
    L.shell_node 1 "run-hygiene-and-arch-gates" 4 1 1,
    L.condition_node 2 "hygiene-gate" 8 ["clean", "violation"] 2 1,
    L.shell_node 3 "emit-clean-observation" 11 3 0,
    L.shell_node 4 "fail-hygiene-violation" 15 3 2,
    L.merge_node 5 "join-verify" 19 ["clean_branch", "violation_branch"] 4 1,
  ],
  edges = [
    L.edge 1 4,
    L.edge 5 8,
    L.edge 9 11,
    L.edge 10 15,
    L.edge 12 19,
    L.edge 16 20,
  ],
  configs = [
    # Node 0: Initialize verification workspace.
    L.shell 0 60 (
      L.prologue
      ++ "W=\"${RSI_WAVE_VERIFY_WS:-$(mktemp -d /tmp/lattice-mneme-wave-verify.XXXXXX)}\"; "
      ++ "mkdir -p \"$W/logs\"; "
      ++ "printf '%s' \"$W\""
    ),
    # Node 1: Run aggregate wave hygiene scan + Mneme strict architecture check.
    L.shell 1 180 (
      L.prologue
      ++ "W=$(cat); "
      ++ "ROOT=\"${RSI_LAB_ROOT:-$PWD}\"; "
      ++ "MNEME=\"${FLEET_MNEME_BIN:-mneme}\"; "
      ++ "TARGET=\"${RSI_WAVE_RECEIPT_JSON:-}\"; "
      ++ "ARCH_OK=true; "
      ++ "if [ -f \"$ROOT/docs/architecture.mneme\" ] && command -v \"$MNEME\" >/dev/null 2>&1; then "
      ++ "  \"$MNEME\" check \"$ROOT/docs/architecture.mneme\" --strict --json > \"$W/logs/01-arch.json\" 2> \"$W/logs/01-arch.err\" || ARCH_OK=false; "
      ++ "fi; "
      ++ "python3 - \"$W/01-hygiene.json\" \"$TARGET\" \"$ARCH_OK\" <<'PY'\n"
      ++ "import json, sys\n"
      ++ "from pathlib import Path\n"
      ++ "out = Path(sys.argv[1])\n"
      ++ "target = sys.argv[2]\n"
      ++ "arch_ok = (sys.argv[3] == 'true')\n"
      ++ "FORBIDDEN = {'eval_rows', 'per_task_rows', 'raw_token_ids', 'verify_detail'}\n"
      ++ "violations = []\n"
      ++ "def scan(obj, pfx=''):\n"
      ++ "    if isinstance(obj, dict):\n"
      ++ "        for k, v in obj.items():\n"
      ++ "            if k in FORBIDDEN:\n"
      ++ "                violations.append(f'{pfx}.{k}' if pfx else k)\n"
      ++ "            scan(v, f'{pfx}.{k}' if pfx else k)\n"
      ++ "    elif isinstance(obj, list):\n"
      ++ "        for i, item in enumerate(obj):\n"
      ++ "            scan(item, f'{pfx}[{i}]')\n"
      ++ "if target:\n"
      ++ "    p = Path(target)\n"
      ++ "    if not p.is_file():\n"
      ++ "        violations.append('E_MISSING_RECEIPT')\n"
      ++ "    else:\n"
      ++ "        scan(json.loads(p.read_text(encoding='utf-8')))\n"
      ++ "res = {'schema': 'rsi-lab.wave-verify.hygiene.v1', 'clean': (arch_ok and len(violations) == 0), 'arch_ok': arch_ok, 'violations': violations}\n"
      ++ "out.write_text(json.dumps(res, indent=2) + '\\n', encoding='utf-8')\n"
      ++ "print(json.dumps(res))\n"
      ++ "PY"
    ),
    L.condition 2 [
      L.branch "clean" (L.pred_json_eq_bool "/clean" true),
      L.else_branch "violation",
    ],
    # Node 3: Emit clean observation JSON (zero host-local paths).
    L.shell_with_env 3 60
      [ L.env_var "VERIFY_WS" (L.ref_trim 0 1) ]
      (
        L.prologue
        ++ "W=\"$VERIFY_WS\"; "
        ++ "printf '{\"schema\":\"rsi-lab.wave-verification-observation\",\"authority\":\"local-observation-only\",\"status\":\"CLEAN\"}\\n' | tee \"$W/observation.json\""
      ),
    # Node 4: Fail closed on any hygiene or Mneme architecture violation.
    L.shell_with_env 4 60
      [ L.env_var "VERIFY_WS" (L.ref_trim 0 1) ]
      (
        L.prologue
        ++ "W=\"$VERIFY_WS\"; "
        ++ "cat \"$W/01-hygiene.json\" >&2; "
        ++ "echo 'E_HYGIENE_OR_MNEME_VIOLATION' >&2; exit 2"
      ),
    L.merge_first 5 ["clean_branch", "violation_branch"],
  ],
}
) | L.Workflow
