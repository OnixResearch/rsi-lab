# Multi-Lab GB10 Silicon Pre-Flight Qualification DAG (`inference-lab@1ee9f9b` + `compiler-lab@fbb69335`)
#
# Uses Lattice ac8b8e40 primitives via `./lib/rsi_lattice.ncl`:
#   - Parallel multi-lab pre-flight fan-out:
#       1. `inference-lab@1ee9f9b`: `inference-lab gb10-fp8-dual-spark` (GB10 FP8/NVFP4 serving
#          parity vs BF16, dual-Spark hot-LoRA speedup >= 1.70x, 3/3 negative controls rejected)
#       2. `compiler-lab@fbb69335`: Wave-14 `sm_121a` MXFP8 small-M CUDA-graph static invariants
#          (`extensions/mxfp8_small_m/qualify.py`) + `SiliconQualificationManifestV1` / Engram /
#          MIR-to-Lean manifest check (`src/silicon_qual_manifest.rs`)
#   - Fan-in evidence collection via `Merge("collect")`
#   - Fail-closed `json_eq:/passed=true` + `else` gating
#   - Unconditional `Merge("settled")` cleanup custody even on upstream failure
#
# Topology (11 nodes):
#   0:init-qual-workspace
#     |---> 1:inference-lab-gb10-fp8-dual-spark --\
#     |---> 2:compiler-lab-wave14-silicon-manifest -> 3:collect-lab-qualifications [collect]
#     |                                                 |
#     |                                                 v
#     |                                        4:synthesize-preflight-verdict
#     |                                                 |
#     |                                                 v
#     |                                        5:preflight-gate [json_eq:/passed=true | else]
#     |                                          |--(pass)-> 6:emit-qual-cleared --\
#     |                                          |--(fail)-> 7:quarantine-qual-failed -> 8:join-preflight-decision [first]
#     |                                                                                      |
#     +-----------------------------------------------------------------------------> 9:merge-settled-cleanup [settled]
#                                                                                            |
#                                                                                            v
#                                                                                    10:cleanup-qual-custody

let L = import "./lib/rsi_lattice.ncl" in
(
{
  meta = {
    name = "gb10-silicon-qual",
    description = "Typed multi-lab GB10 pre-flight qualification DAG chaining inference-lab@1ee9f9b (FP8/NVFP4 serving parity & dual-Spark hot-LoRA gate) and compiler-lab@fbb69335 (Wave-14 sm_121a MXFP8/Engram/Lean SiliconQualificationManifestV1 check) with Merge(collect), json_eq/else branching, and Merge(settled) cleanup custody.",
    created = "2026-12-29T06:56:00Z",
    modified = "2026-12-29T06:56:00Z",
  },
  nodes = [
    L.shell_node 0 "init-qual-workspace" 0 0 1,
    L.shell_node 1 "inference-lab-gb10-fp8-dual-spark" 4 1 0,
    L.shell_node 2 "compiler-lab-wave14-silicon-manifest" 8 1 2,
    L.merge_node 3 "collect-lab-qualifications" 12 ["inference_lab", "compiler_lab"] 2 1,
    L.shell_node 4 "synthesize-preflight-verdict" 15 3 1,
    L.condition_node 5 "preflight-gate" 19 ["pass", "fail"] 4 1,
    L.shell_node 6 "emit-qual-cleared" 22 5 0,
    L.shell_node 7 "quarantine-qual-failed" 26 5 2,
    L.merge_node 8 "join-preflight-decision" 30 ["cleared_branch", "hold_branch"] 6 1,
    L.merge_node 9 "merge-settled-cleanup" 33 ["init_done", "decision_done"] 7 1,
    L.shell_node 10 "cleanup-qual-custody" 36 8 1,
  ],
  edges = [
    L.edge 1 4,
    L.edge 1 8,
    L.edge 1 33,
    L.edge 5 12,
    L.edge 9 13,
    L.edge 14 15,
    L.edge 16 19,
    L.edge 20 22,
    L.edge 21 26,
    L.edge 23 30,
    L.edge 27 31,
    L.edge 32 34,
    L.edge 35 36,
  ],
  configs = [
    # Node 0: Create deterministic qualification workspace.
    L.shell 0 60 (
      L.prologue
      ++ "W=\"${GB10_QUAL_WS:-$(mktemp -d /tmp/lattice-gb10-silicon-qual.XXXXXX)}\"; "
      ++ "mkdir -p \"$W/logs\" \"$W/inference_lab\" \"$W/compiler_lab\"; "
      ++ "printf '%s' \"$W\""
    ),
    # Node 1 (Lab 1): inference-lab@1ee9f9b GB10 FP8/NVFP4 serving parity & dual-Spark hot-LoRA gate.
    L.shell 1 180 (
      L.prologue
      ++ "W=$(cat); "
      ++ "PY=\"${RSI_PYTHON_BIN:-python3}\"; "
      ++ "ILAB=\"${INFERENCE_LAB_BIN:-$HOME/.local/bin/inference-lab}\"; "
      ++ "OUT_DIR=\"$W/inference_lab/gb10_fp8_dual_spark\"; "
      ++ "rm -rf \"$OUT_DIR\"; "
      ++ "if [ -x \"$ILAB\" ] && \"$ILAB\" gb10-fp8-dual-spark --out \"$OUT_DIR\" > \"$W/logs/01-inference-lab.out\" 2> \"$W/logs/01-inference-lab.err\"; then "
      ++ "  \"$PY\" -c 'import json,pathlib,sys; d=pathlib.Path(sys.argv[1]); w=pathlib.Path(sys.argv[2]); res=json.loads((d/\"results.json\").read_text(encoding=\"utf-8\")); ok=(d/\"COMPLETE\").is_file() and res.get(\"verdict\")==\"PASS\" and (res.get(\"negative_controls_all_rejected\") is True); out={\"lab\":\"inference-lab\",\"commit\":\"1ee9f9b\",\"passed\":ok,\"verdict\":res.get(\"verdict\"),\"negative_controls_all_rejected\":res.get(\"negative_controls_all_rejected\"),\"suite_digest\":res.get(\"suite_digest\")}; (w/\"inference_qual_gate.json\").write_text(json.dumps(out,sort_keys=True)+\"\\n\",encoding=\"utf-8\"); print(json.dumps(out,separators=(\",\",\":\")),end=\"\")' \"$OUT_DIR\" \"$W\"; "
      ++ "else "
      ++ "  OUT='{\"lab\":\"inference-lab\",\"commit\":\"1ee9f9b\",\"passed\":false,\"reason\":\"inference_lab_exec_failed\"}'; "
      ++ "  printf '%s\\n' \"$OUT\" > \"$W/inference_qual_gate.json\"; "
      ++ "  printf '%s' \"$OUT\"; "
      ++ "fi"
    ),
    # Node 2 (Lab 2): compiler-lab@fbb69335 Wave-14 sm_121a MXFP8/Engram/Lean manifest check.
    L.shell 2 300 (
      L.prologue
      ++ "W=$(cat); "
      ++ "PY=\"${RSI_PYTHON_BIN:-python3}\"; "
      ++ "CLAB=\"${COMPILER_LAB_ROOT:-$HOME/git/OnixResearch/compiler-lab}\"; "
      ++ "MX_DIR=\"$W/compiler_lab/mxfp8_small_m\"; "
      ++ "rm -rf \"$MX_DIR\"; "
      ++ "MX_SCRIPT=\"$CLAB/extensions/mxfp8_small_m/qualify.py\"; "
      ++ "MAN_RS=\"$CLAB/src/silicon_qual_manifest.rs\"; "
      ++ "CARGO_OK=\"skipped\"; "
      ++ "if [ -f \"$MX_SCRIPT\" ] && [ -f \"$MAN_RS\" ] && \"$PY\" \"$MX_SCRIPT\" --out \"$MX_DIR\" > \"$W/logs/02-compiler-mxfp8.out\" 2> \"$W/logs/02-compiler-mxfp8.err\"; then "
      ++ "  if [ \"${GB10_QUAL_RUN_CARGO_TEST:-0}\" = \"1\" ]; then "
      ++ "    if cargo test --manifest-path \"$CLAB/Cargo.toml\" --locked --lib silicon_qual_manifest > \"$W/logs/02-compiler-cargo.out\" 2> \"$W/logs/02-compiler-cargo.err\"; then CARGO_OK=\"pass\"; else CARGO_OK=\"fail\"; fi; "
      ++ "  fi; "
      ++ "  \"$PY\" -c 'import json,pathlib,sys; mx=pathlib.Path(sys.argv[1]); man_rs=pathlib.Path(sys.argv[2]); w=pathlib.Path(sys.argv[3]); cargo_ok=sys.argv[4]; man_json=sys.argv[5]; s=json.loads((mx/\"summary.json\").read_text(encoding=\"utf-8\")); static_ok=bool((s.get(\"static_invariants\") or {}).get(\"passed\")); src=man_rs.read_text(encoding=\"utf-8\"); symbols_ok=all(tok in src for tok in (\"compiler-lab.silicon-qual-manifest.v1\",\"sm_121a\",\"ENGRAM_EXHAUSTIVE_PAIRS: u32 = 65_536\",\"VeinMirLeanQualification\")); ext_ok=True\nif man_json:\n p=pathlib.Path(man_json)\n if not p.is_file(): ext_ok=False\n else:\n  mj=json.loads(p.read_text(encoding=\"utf-8\"))\n  ext_ok=(mj.get(\"schema\")==\"compiler-lab.silicon-qual-manifest.v1\" and (mj.get(\"mxfp8_small_m\") or {}).get(\"target_arch\")==\"sm_121a\" and (mj.get(\"engram_fast\") or {}).get(\"verified_pairs\")==65536)\nok=static_ok and symbols_ok and ext_ok and (cargo_ok != \"fail\")\nout={\"lab\":\"compiler-lab\",\"commit\":\"fbb69335\",\"passed\":ok,\"mxfp8_profile\":s.get(\"profile\"),\"mxfp8_static_passed\":static_ok,\"manifest_symbols_ok\":symbols_ok,\"manifest_json_ok\":ext_ok,\"cargo_test\":cargo_ok}\n(w/\"compiler_qual_gate.json\").write_text(json.dumps(out,sort_keys=True)+\"\\n\",encoding=\"utf-8\")\nprint(json.dumps(out,separators=(\",\",\":\")),end=\"\")' \"$MX_DIR\" \"$MAN_RS\" \"$W\" \"$CARGO_OK\" \"${GB10_SILICON_MANIFEST_JSON:-}\"; "
      ++ "else "
      ++ "  OUT='{\"lab\":\"compiler-lab\",\"commit\":\"fbb69335\",\"passed\":false,\"reason\":\"compiler_lab_qual_failed\"}'; "
      ++ "  printf '%s\\n' \"$OUT\" > \"$W/compiler_qual_gate.json\"; "
      ++ "  printf '%s' \"$OUT\"; "
      ++ "fi"
    ),
    # Node 3: Collect multi-lab evidence via Lattice ac8b8e40 Merge("collect").
    L.merge_collect 3 ["inference_lab", "compiler_lab"],
    # Node 4: Fail-closed synthesis across inference-lab + compiler-lab qualification gates.
    L.shell_with_env 4 60 [L.env_var "GB10_QUAL_WS_FROM_INIT" "{{ node:0:port:1|trim }}"] (
      L.prologue
      ++ "cat >/dev/null; W=\"${GB10_QUAL_WS_FROM_INIT:?missing GB10_QUAL_WS_FROM_INIT}\"; "
      ++ "PY=\"${RSI_PYTHON_BIN:-python3}\"; "
      ++ "\"$PY\" -c 'import json,pathlib,sys; w=pathlib.Path(sys.argv[1]); inf_p=w/\"inference_qual_gate.json\"; cmp_p=w/\"compiler_qual_gate.json\"; inf=json.loads(inf_p.read_text(encoding=\"utf-8\")) if inf_p.is_file() else {\"passed\":False,\"missing\":True}; cmp=json.loads(cmp_p.read_text(encoding=\"utf-8\")) if cmp_p.is_file() else {\"passed\":False,\"missing\":True}; ok=(inf.get(\"passed\") is True) and (cmp.get(\"passed\") is True); out={\"schema\":\"rsi-lab.gb10-silicon-qual.v1\",\"passed\":ok,\"inference_passed\":inf.get(\"passed\") is True,\"compiler_passed\":cmp.get(\"passed\") is True,\"inference_lab\":inf,\"compiler_lab\":cmp}; (w/\"gb10_preflight_verdict.json\").write_text(json.dumps(out,sort_keys=True)+\"\\n\",encoding=\"utf-8\"); print(json.dumps(out,separators=(\",\",\":\")),end=\"\")' \"$W\""
    ),
    # Node 5: Fail-closed pre-flight gate (`json_eq:/passed=true` + `else`).
    L.condition 5 L.fail_closed_branches,
    # Node 6: Emit cleared-for-GB10-dispatch receipt.
    L.shell_with_env 6 30 [L.env_var "GB10_QUAL_WS_FROM_INIT" "{{ node:0:port:1|trim }}"] (
      L.prologue
      ++ "cat >/dev/null; W=\"${GB10_QUAL_WS_FROM_INIT:?missing GB10_QUAL_WS_FROM_INIT}\"; "
      ++ "OUT='{\"schema\":\"rsi-lab.gb10-silicon-qual.decision.v1\",\"decision\":\"QUAL_CLEARED\",\"passed\":true,\"ready_for_gb10_dispatch\":true}'; "
      ++ "printf '%s\\n' \"$OUT\" > \"$W/preflight_decision.json\"; "
      ++ "printf '%s' \"$OUT\""
    ),
    # Node 7: Quarantine failed pre-flight qualification (fail-closed hold).
    L.shell_with_env 7 30 [L.env_var "GB10_QUAL_WS_FROM_INIT" "{{ node:0:port:1|trim }}"] (
      L.prologue
      ++ "cat >/dev/null; W=\"${GB10_QUAL_WS_FROM_INIT:?missing GB10_QUAL_WS_FROM_INIT}\"; "
      ++ "OUT='{\"schema\":\"rsi-lab.gb10-silicon-qual.decision.v1\",\"decision\":\"QUAL_HOLD_FAIL_CLOSED\",\"passed\":false,\"ready_for_gb10_dispatch\":false}'; "
      ++ "printf '%s\\n' \"$OUT\" > \"$W/preflight_decision.json\"; "
      ++ "printf '%s' \"$OUT\""
    ),
    # Node 8: Rejoin cleared / hold decision branches.
    L.merge_first 8 ["cleared_branch", "hold_branch"],
    # Node 9: Unconditional Merge("settled") custody join (fires even on upstream failure).
    L.merge_settled 9 ["init_done", "decision_done"],
    # Node 10: Custody settlement & scratch cleanup.
    L.shell_with_env 10 30 [L.env_var "GB10_QUAL_WS_FROM_INIT" "{{ node:0:port:1|trim }}"] (
      L.prologue
      ++ "W=\"${GB10_QUAL_WS_FROM_INIT:-}\"; if [ -z \"$W\" ]; then W=\"${GB10_QUAL_WS:-}\"; fi; "
      ++ "if [ -n \"$W\" ] && [ -d \"$W\" ]; then "
      ++ "  rm -f \"$W\"/*.tmp \"$W\"/*.lock 2>/dev/null || true; "
      ++ "  HAS_DEC=\"false\"; if [ -f \"$W/preflight_decision.json\" ]; then HAS_DEC=\"true\"; fi; "
      ++ "  printf '{\"schema\":\"rsi-lab.gb10-silicon-qual.custody.v1\",\"settled\":true,\"decision_present\":%s}\\n' \"$HAS_DEC\" > \"$W/custody_settled.json\"; "
      ++ "  if [ \"${GB10_QUAL_CLEANUP_WS:-0}\" = \"1\" ] && [ -z \"${GB10_QUAL_WS:-}\" ]; then rm -rf \"$W\"; fi; "
      ++ "fi; "
      ++ "printf '{\"schema\":\"rsi-lab.gb10-silicon-qual.custody.v1\",\"settled\":true}\\n'"
    ),
  ],
}
) | L.Workflow
