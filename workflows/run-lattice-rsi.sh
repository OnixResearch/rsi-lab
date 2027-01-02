#!/usr/bin/env bash
# End-to-end runner for rsi-lab's typed Lattice Nickel workflows:
#   - workflows/nemotron-phase1-bootstrap.ncl
#   - workflows/nemotron-phase3-fork-rsi.ncl
#   - workflows/lattice-self-improve.ncl
#   - workflows/nemotron-lab-flywheel.ncl
#   - workflows/nemotron-phase3-seal-verdict.ncl
#
# Supports two execution modes:
#   --mode local     Direct `lattice run <name> --allow-local-effects --env ... --output json`
#                    (proves Lattice #51 + #49 without starting workflow-exchange serve)
#   --mode exchange  Imports into an isolated temporary Lattice redb store, starts
#                    `lattice workflow-exchange serve` with a `route_exact` handler
#                    profile, and dispatches via `rsi-lattice-exchange-client`
#                    (proves Lattice #50b `kiln: None, consumer_ref: Some(...)`)
#
# Usage:
#   workflows/run-lattice-rsi.sh [--workflow phase1|phase3|self-improve|lab-flywheel|phase3-seal|both|all] \
#                                [--mode exchange|local] [--workspace DIR] [--keep-temp]

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

WORKFLOW_SEL="both"
RUN_MODE="exchange"
WORKSPACE_ROOT=""
KEEP_TEMP=0

while [ $# -gt 0 ]; do
  case "$1" in
    --workflow) WORKFLOW_SEL="$2"; shift 2 ;;
    --mode) RUN_MODE="$2"; shift 2 ;;
    --workspace) WORKSPACE_ROOT="$2"; shift 2 ;;
    --keep-temp) KEEP_TEMP=1; shift ;;
    -h|--help)
      sed -n '2,18p' "$0"
      exit 0
      ;;
    *) echo "error: unknown argument: $1" >&2; exit 2 ;;
  esac
done

case "$RUN_MODE" in
  exchange|local) ;;
  *) echo "error: invalid --mode '$RUN_MODE' (expected exchange or local)" >&2; exit 2 ;;
esac

case "$WORKFLOW_SEL" in
  phase1|phase3|self-improve|lab-flywheel|phase3-seal|both|all) ;;
  *) echo "error: invalid --workflow '$WORKFLOW_SEL' (expected phase1|phase3|self-improve|lab-flywheel|phase3-seal|both|all)" >&2; exit 2 ;;
esac

find_bin() {
  local env_val="$1"; shift
  if [ -n "$env_val" ] && [ -x "$env_val" ]; then
    printf '%s' "$env_val"; return 0
  fi
  for cand in "$@"; do
    if [ -x "$cand" ]; then
      printf '%s' "$cand"; return 0
    fi
  done
  return 1
}

LATTICE_BIN="$(find_bin "${LATTICE_BIN:-}" \
  "$HOME/.cargo-target/lattice/release/lattice" \
  "$HOME/.cargo-target/lattice/debug/lattice" \
  "$(command -v lattice 2>/dev/null || true)" \
  "/workspace/git/OnixResearch/lattice/target/release/lattice" \
  "/workspace/git/OnixResearch/lattice/target/debug/lattice")" || {
    echo "error: compiled lattice binary not found (set LATTICE_BIN or build into ~/.cargo-target/lattice/release/lattice)" >&2
    exit 1
  }

CLIENT_BIN=""
NICKEL_BIN=""
if [ "$RUN_MODE" = "exchange" ]; then
  CLIENT_BIN="$(find_bin "${LATTICE_EXCHANGE_CLIENT_BIN:-}" \
    "$HOME/.cargo-target/lattice-exchange-client/release/rsi-lattice-exchange-client" \
    "$HOME/.cargo-target/lattice-exchange-client/debug/rsi-lattice-exchange-client" \
    "$(command -v rsi-lattice-exchange-client 2>/dev/null || true)")" || {
      echo "error: rsi-lattice-exchange-client not found (build workflows/lattice-exchange-client into ~/.cargo-target/lattice-exchange-client/release/rsi-lattice-exchange-client)" >&2
      exit 1
    }

  NICKEL_BIN="$(find_bin "${NICKEL_BIN:-}" \
    "$(command -v nickel 2>/dev/null || true)" \
    /mantle/store/*-nickel-*/bin/nickel \
    /nix/store/*-nickel-1.*/bin/nickel)" || {
      echo "error: nickel CLI not found (set NICKEL_BIN)" >&2
      exit 1
    }
fi

# Auto-wire compiled OnixResearch lab binaries if present in ~/.cargo-target
[ -n "${DATA_LAB_BIN:-}" ] || [ ! -x "$HOME/.cargo-target/release/data-lab" ] || export DATA_LAB_BIN="$HOME/.cargo-target/release/data-lab"
[ -n "${TRACE_LAB_BIN:-}" ] || [ ! -x "$HOME/.cargo-target/release/trace-lab" ] || export TRACE_LAB_BIN="$HOME/.cargo-target/release/trace-lab"
[ -n "${TRACE_LAB_BIN:-}" ] || [ ! -x "$HOME/.cargo-target/debug/trace-lab" ] || export TRACE_LAB_BIN="$HOME/.cargo-target/debug/trace-lab"
[ -n "${COMPILER_LAB_BIN:-}" ] || [ ! -x "$HOME/.cargo-target/release/compiler-lab" ] || export COMPILER_LAB_BIN="$HOME/.cargo-target/release/compiler-lab"
[ -n "${MEMORY_LAB_BIN:-}" ] || [ ! -x "$HOME/.cargo-target/release/memory-lab" ] || export MEMORY_LAB_BIN="$HOME/.cargo-target/release/memory-lab"
[ -n "${SYSTEMS_LAB_BIN:-}" ] || [ ! -x "$HOME/.cargo-target/release/systems-lab" ] || export SYSTEMS_LAB_BIN="$HOME/.cargo-target/release/systems-lab"
[ -n "${INFERENCE_LAB_BIN:-}" ] || [ ! -x "$HOME/.cargo-target/release/inference-lab" ] || export INFERENCE_LAB_BIN="$HOME/.cargo-target/release/inference-lab"
[ -n "${ENVLAB_BIN:-}" ] || [ ! -x "$HOME/.cargo-target/release/environment-lab" ] || export ENVLAB_BIN="$HOME/.cargo-target/release/environment-lab"
[ -n "${RESEARCH_LAB_BIN:-}" ] || [ ! -x "$HOME/.cargo-target/release/research-lab" ] || export RESEARCH_LAB_BIN="$HOME/.cargo-target/release/research-lab"
[ -n "${NOBLE_LOWER_BIN:-}" ] || [ ! -x "$HOME/.cargo-target/release/noble-lower" ] || export NOBLE_LOWER_BIN="$HOME/.cargo-target/release/noble-lower"
export RSI_LAB_ROOT="$REPO_ROOT"
export LATTICE_HOST_BIN="${LATTICE_HOST_BIN:-$LATTICE_BIN}"

TMP_ROOT="$(mktemp -d /tmp/lattice-rsi-run.XXXXXX)"
SERVER_PID=""
cleanup() {
  if [ -n "$SERVER_PID" ] && kill -0 "$SERVER_PID" 2>/dev/null; then
    kill "$SERVER_PID" 2>/dev/null || true
    wait "$SERVER_PID" 2>/dev/null || true
  fi
  if [ "$KEEP_TEMP" -eq 0 ]; then
    rm -rf "$TMP_ROOT"
  else
    echo "Preserved temp Lattice state at: $TMP_ROOT" >&2
  fi
}
trap cleanup EXIT

CFG="$TMP_ROOT/config.ncl"
# Initialize isolated Lattice config so store lives under TMP_ROOT/data
(cd "$TMP_ROOT" && "$LATTICE_BIN" --config "$CFG" --init >/dev/null)
sed -i "s|data_dir = \"~/.lattice\"|data_dir = \"$TMP_ROOT/data\"|" "$CFG"

# Import all workflows so the isolated store always has the full suite
"$LATTICE_BIN" --config "$CFG" import "$SCRIPT_DIR/nemotron-phase1-bootstrap.ncl" >&2
"$LATTICE_BIN" --config "$CFG" import "$SCRIPT_DIR/nemotron-phase3-fork-rsi.ncl" >&2
"$LATTICE_BIN" --config "$CFG" import "$SCRIPT_DIR/lattice-self-improve.ncl" >&2
"$LATTICE_BIN" --config "$CFG" import "$SCRIPT_DIR/nemotron-lab-flywheel.ncl" >&2
"$LATTICE_BIN" --config "$CFG" import "$SCRIPT_DIR/nemotron-phase3-seal-verdict.ncl" >&2

# Helper: extract exact stored workflow revision via `orchestration validate --output json`
get_workflow_revision() {
  local wf_name="$1"
  local probe="$TMP_ROOT/rev-probe-${wf_name}.ncl"
  cat > "$probe" <<EOF
{
  schema_version = 1,
  id = "rev-probe",
  objective = "Extract stored workflow revision",
  workflow = {
    workflow_name = "${wf_name}",
    content_hash = "0000000000000000000000000000000000000000000000000000000000000000",
  },
  completion = "await_proposal",
  budgets = {
    enforced = { rounds = true, agent_invocations = false, tokens = false, monetary_microunits = false, duration_millis = false },
    limits = { rounds = 1, agent_invocations = 0, tokens = 0, monetary_microunits = 0, duration_millis = 0 },
    per_round_upper_bound = { rounds = 1, agent_invocations = 0, tokens = 0, monetary_microunits = 0, duration_millis = 0 },
  },
  authority = { approvers = ["operator:local"] },
  triggers = [],
  redaction = { retain_safe_summaries = true },
}
EOF
  local out
  out="$("$LATTICE_BIN" --config "$CFG" orchestration validate "$probe" --output json || true)"
  python3 -c 'import json,sys; print(json.loads(sys.argv[1])["workflow_revision"]["content_hash"])' "$out"
}

run_one_workflow_local() {
  local wf_name="$1"
  local ws_dir="$2"
  mkdir -p "$ws_dir"

  local -a env_args=(
    "--env" "RSI_LAB_ROOT=$REPO_ROOT"
    "--env" "RSI_WORKSPACE=$ws_dir"
    "--env" "LATTICE_HOST_BIN=$LATTICE_HOST_BIN"
  )
  local var
  for var in \
    RSI_OFFLINE_SCENARIO RSI_FLYWHEEL_SCENARIO RSI_PHASE3_WS RSI_VAULT_NOTE_OUT RSI_FORK_LIVE RSI_GENERATIONS RSI_READINESS_RECEIPT \
    RSI_ROOT_CHECKPOINT_DIR RSI_PARENT_ENDPOINT RSI_FORK_ENDPOINT \
    DATA_LAB_BIN TRACE_LAB_BIN COMPILER_LAB_BIN MEMORY_LAB_BIN SYSTEMS_LAB_BIN \
    INFERENCE_LAB_BIN ENVLAB_BIN RESEARCH_LAB_BIN NOBLE_LOWER_BIN \
    LATTICE_SELF_IMPROVE_MODE LATTICE_ISSUE_REF LATTICE_FORCE_GATE_FAIL LATTICE_WORKER_CMD; do
    if [ -n "${!var:-}" ]; then
      env_args+=("--env" "${var}=${!var}")
    fi
  done

  (
    cd "$REPO_ROOT"
    "$LATTICE_BIN" --config "$CFG" run "$wf_name" \
      --allow-local-effects \
      "${env_args[@]}" \
      --output json
  )
}

run_one_workflow_exchange() {
  local wf_name="$1"
  local ws_dir="$2"
  local seed="$3"
  mkdir -p "$ws_dir"

  local exported_ncl="$TMP_ROOT/${wf_name}.export.ncl"
  local exported_json="$TMP_ROOT/${wf_name}.export.json"
  local profile_ncl="$TMP_ROOT/${wf_name}.profile.ncl"
  local sock="$TMP_ROOT/${wf_name}.sock"
  local uid
  uid="$(id -u)"

  "$LATTICE_BIN" --config "$CFG" export --expanded "$wf_name" "$exported_ncl" >&2
  "$NICKEL_BIN" export --format json "$exported_ncl" > "$exported_json"

  local rev
  rev="$(get_workflow_revision "$wf_name")"
  "$CLIENT_BIN" profile \
    --workflow-json "$exported_json" \
    --revision "$rev" \
    --socket "$sock" \
    --uid "$uid" \
    --out "$profile_ncl" >&2

  # Start bounded workflow-exchange server with RSI_WORKSPACE bound to ws_dir
  (
    cd "$REPO_ROOT"
    exec env RSI_WORKSPACE="$ws_dir" "$LATTICE_BIN" --config "$CFG" workflow-exchange serve --profile "$profile_ncl" \
      > "$TMP_ROOT/${wf_name}.serve.out" 2> "$TMP_ROOT/${wf_name}.serve.err"
  ) &
  SERVER_PID=$!

  local ready=0
  for _ in $(seq 1 100); do
    if [ -S "$sock" ]; then
      ready=1; break
    fi
    if ! kill -0 "$SERVER_PID" 2>/dev/null; then
      echo "error: lattice workflow-exchange serve exited early for $wf_name:" >&2
      cat "$TMP_ROOT/${wf_name}.serve.err" >&2
      exit 1
    fi
    sleep 0.05
  done
  if [ "$ready" -ne 1 ]; then
    echo "error: timed out waiting for workflow-exchange socket $sock" >&2
    exit 1
  fi

  local obs_json
  local rc=0
  obs_json="$("$CLIENT_BIN" run \
    --workflow-json "$exported_json" \
    --socket "$sock" \
    --uid "$uid" \
    --seed "$seed" \
    --timeout-secs "${LATTICE_RUN_TIMEOUT_SECS:-900}")" || rc=$?

  kill "$SERVER_PID" 2>/dev/null || true
  wait "$SERVER_PID" 2>/dev/null || true
  SERVER_PID=""

  printf '%s\n' "$obs_json"
  return "$rc"
}

run_one_workflow() {
  local wf_name="$1"
  local ws_dir="$2"
  local seed="$3"
  if [ "$RUN_MODE" = "local" ]; then
    run_one_workflow_local "$wf_name" "$ws_dir"
  else
    run_one_workflow_exchange "$wf_name" "$ws_dir" "$seed"
  fi
}

WS_BASE="${WORKSPACE_ROOT:-$TMP_ROOT/workspaces}"
PHASE1_JSON="null"
PHASE3_JSON="null"
SELF_IMPROVE_JSON="null"
FLYWHEEL_JSON="null"
SEAL_JSON="null"

if [ "$WORKFLOW_SEL" = "phase1" ] || [ "$WORKFLOW_SEL" = "both" ] || [ "$WORKFLOW_SEL" = "all" ]; then
  PHASE1_WS="$WS_BASE/phase1"
  PHASE1_JSON="$(run_one_workflow "nemotron-phase1-bootstrap" "$PHASE1_WS" "p1-$(date +%s)-$$")"
fi

if [ "$WORKFLOW_SEL" = "phase3" ] || [ "$WORKFLOW_SEL" = "both" ] || [ "$WORKFLOW_SEL" = "all" ]; then
  PHASE3_WS="$WS_BASE/phase3"
  PHASE3_JSON="$(run_one_workflow "nemotron-phase3-fork-rsi" "$PHASE3_WS" "p3-$(date +%s)-$$")"
fi

if [ "$WORKFLOW_SEL" = "self-improve" ] || [ "$WORKFLOW_SEL" = "all" ]; then
  SI_WS="$WS_BASE/self-improve"
  SELF_IMPROVE_JSON="$(run_one_workflow "lattice-self-improve" "$SI_WS" "si-$(date +%s)-$$")"
fi

if [ "$WORKFLOW_SEL" = "lab-flywheel" ] || [ "$WORKFLOW_SEL" = "all" ]; then
  FW_WS="$WS_BASE/lab-flywheel"
  FLYWHEEL_JSON="$(run_one_workflow "nemotron-lab-flywheel" "$FW_WS" "fw-$(date +%s)-$$")"
fi

if [ "$WORKFLOW_SEL" = "phase3-seal" ]; then
  SEAL_WS="$WS_BASE/phase3-seal"
  SEAL_JSON="$(run_one_workflow "nemotron-phase3-seal-verdict" "$SEAL_WS" "p3seal-$(date +%s)-$$")"
fi

python3 - "$LATTICE_BIN" "$RUN_MODE" "$WS_BASE" "$PHASE1_JSON" "$PHASE3_JSON" "$SELF_IMPROVE_JSON" "$FLYWHEEL_JSON" "$SEAL_JSON" <<'PY'
import json, sys
from pathlib import Path

lattice_bin, mode, ws_base, p1_raw, p3_raw, si_raw, fw_raw, seal_raw = sys.argv[1:9]
p1 = json.loads(p1_raw)
p3 = json.loads(p3_raw)
si = json.loads(si_raw)
fw = json.loads(fw_raw)
seal = json.loads(seal_raw)
out = {
    "lattice_bin": lattice_bin,
    "mode": mode,
    "workspace_base": ws_base,
    "runs": {},
}
if p1 is not None:
    s1 = Path(ws_base) / "phase1" / "phase1_summary.json"
    out["runs"]["nemotron-phase1-bootstrap"] = {
        "lattice_observation": p1,
        "summary": json.loads(s1.read_text()) if s1.is_file() else None,
    }
if p3 is not None:
    s3 = Path(ws_base) / "phase3" / "phase3_summary.json"
    out["runs"]["nemotron-phase3-fork-rsi"] = {
        "lattice_observation": p3,
        "summary": json.loads(s3.read_text()) if s3.is_file() else None,
    }
if si is not None:
    ssi = Path(ws_base) / "self-improve" / "self_improve_summary.json"
    out["runs"]["lattice-self-improve"] = {
        "lattice_observation": si,
        "summary": json.loads(ssi.read_text()) if ssi.is_file() else None,
    }
if fw is not None:
    sfw = Path(ws_base) / "lab-flywheel" / "flywheel_summary.json"
    out["runs"]["nemotron-lab-flywheel"] = {
        "lattice_observation": fw,
        "summary": json.loads(sfw.read_text()) if sfw.is_file() else None,
    }
if seal is not None:
    ss = Path(ws_base) / "phase3-seal" / "phase3_sealed_verdict.json"
    out["runs"]["nemotron-phase3-seal-verdict"] = {
        "lattice_observation": seal,
        "summary": json.loads(ss.read_text()) if ss.is_file() else None,
    }
print(json.dumps(out, indent=2, sort_keys=True))
PY
