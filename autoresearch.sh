#!/usr/bin/env bash
# Autoresearch benchmark: how reliably and efficiently the swarm's agents communicate when
# messages are lost, delayed or reordered, or a peer is partitioned.
#
# Workload (fixed; no ML, no live network):
#   - backend deterministic-test (rule table), comm policy deterministic;
#   - suites configs/eval/suite-v2 (12 flat episodes, 2-4 agents) and
#     configs/eval/suite-hier-v1/w4-d2 (6 coordinator-tree episodes, 7 agents);
#   - transports local-process (irpc local channels) and loopback-network (Iroh on 127.0.0.1);
#   - fixed intervention seeds; request timeout pinned at 5000 ms;
#   - one `swarm eval` process per (episode, condition, transport, seed), run in parallel.
#
# Metrics: fault_success_pct = % of fault-condition runs in which every task is answered
# correctly without an episode timeout (higher is better); fault_penalized_ms = mean time to a
# fully correct answer over the fault runs, a failed run charged its episode's whole timeout
# (lower is better: rewards faster recovery and cannot be lowered by giving up early).
# Gates (exit 1): release build, every run present and error-free, fault-free controls
# (multi-comm, hierarchical) 100% correct, communication-disabled control sends nothing and
# solves nothing, exactly 300 fault runs with >=97% success, clean messages/task <=10.4,
# no duplicate work or invalid actions.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
ROOT=$PWD
export LC_ALL=C

export TMPDIR="$HOME/.cache/rwkv-clm-tmp" RUSTC_WRAPPER= CARGO_TARGET_DIR="$ROOT/target"
mkdir -p "$TMPDIR"

OUT="$ROOT/target/autoresearch"
rm -rf "$OUT"
mkdir -p "$OUT/runs"

# ---- build ------------------------------------------------------------------------------
mantle_native_shell_ready() {
  type -P mantle >/dev/null && [[ -f "$ROOT/mantle.ncl" ]] || return 1
  local env_out
  if command -v timeout >/dev/null 2>&1; then
    env_out=$(timeout 10 env -u DEVENV_PROFILE mantle shell --no-substitute --no-hook --print-env sh 2>/dev/null) || return 1
  else
    env_out=$(env -u DEVENV_PROFILE mantle shell --no-substitute --no-hook --print-env sh 2>/dev/null) || return 1
  fi
  [[ -n $env_out && $env_out != *DEVENV_PROFILE=* ]]
}

export ROCPROFILER_REGISTER_ENABLED=${ROCPROFILER_REGISTER_ENABLED:-0}
[[ :$PATH: == *":$HOME/.local/bin:"* ]] || export PATH="$HOME/.local/bin:$PATH"

t0=$SECONDS
build_cmd=(cargo build --release --locked -j 6 -p swarm-cli)
if mantle_native_shell_ready; then
  build_cmd=(mantle shell -c "${build_cmd[@]}")
fi
if ! nice -n 5 "${build_cmd[@]}" >"$OUT/build.log" 2>&1; then
  tail -n 60 "$OUT/build.log" >&2
  echo "build failed" >&2
  exit 1
fi
echo "build: $((SECONDS - t0)) s"
B="$ROOT/target/release/swarm"

# ---- matrix -----------------------------------------------------------------------------
FLAT_SUITE=configs/eval/suite-v2
HIER_SUITE=configs/eval/suite-hier-v1/w4-d2
TRANSPORTS=(local loopback)
DROPS=("drop:finding,evidence_response:0.5" "drop:delegate,evidence_request:0.5" "drop:all:0.2")
DROP_SEEDS=(1 2)
FLAT_TIMING=("delay:all:50" "shuffle:all:100" "peer-down:a1:0..800")
HIER_TIMING=("peer-down:w0:0..3000")

JOBS="$OUT/jobs.txt"
: >"$JOBS"
job() { # file transport seed condition
  local tag
  tag="$(basename "$1" .json)-$2-s$3-$(printf '%s' "$4" | tr ':,.' '___')"
  printf '%s|%s|%s|%s|%s\n' "$tag" "$1" "$2" "$3" "$4" >>"$JOBS"
}
flat=("$FLAT_SUITE"/*.json)
hier=("$HIER_SUITE"/*.json)
if ((${#flat[@]} != 12 || ${#hier[@]} != 6)); then
  echo "GATE: expected 12 flat and 6 hierarchical episodes" >&2
  exit 1
fi
jq -s 'map({(.name): .timeout_ms}) | add' "${flat[@]}" "${hier[@]}" >"$OUT/timeouts.json"
# Longest runs (message loss -> request timeouts) first, for packing.
for t in "${TRANSPORTS[@]}"; do
  for f in "${hier[@]}" "${flat[@]}"; do
    for c in "${DROPS[@]}"; do
      for s in "${DROP_SEEDS[@]}"; do job "$f" "$t" "$s" "$c"; done
    done
  done
done
for t in "${TRANSPORTS[@]}"; do
  for f in "${hier[@]}"; do
    for c in "${HIER_TIMING[@]}"; do job "$f" "$t" 1 "$c"; done
    job "$f" "$t" 1 hierarchical
  done
  for f in "${flat[@]}"; do
    for c in "${FLAT_TIMING[@]}"; do job "$f" "$t" 1 "$c"; done
    job "$f" "$t" 1 multi-comm
    job "$f" "$t" 1 multi-no-comm
  done
done
njobs=$(wc -l <"$JOBS")

# ---- run --------------------------------------------------------------------------------
PAR=24
run_job() { # tag file transport seed condition
  if ! TOKIO_WORKER_THREADS=2 "$B" eval --suite "$2" --transport "$3" --seed "$4" \
    --backend deterministic-test --comm-policy deterministic --request-timeout-ms 5000 \
    --condition "$5" --out "$OUT/runs/$1.jsonl" \
    >"$OUT/runs/$1.log" 2>&1; then
    echo "$1" >>"$OUT/failed.txt"
  fi
}
t0=$SECONDS
running=0
while IFS='|' read -r tag file transport seed cond; do
  run_job "$tag" "$file" "$transport" "$seed" "$cond" </dev/null &
  running=$((running + 1))
  if ((running >= PAR)); then
    wait -n || true
    running=$((running - 1))
  fi
done <"$JOBS"
wait
eval_s=$((SECONDS - t0))
echo "eval: $njobs runs in $eval_s s (parallel $PAR)"

# ---- gates ------------------------------------------------------------------------------
fail=0
if [[ -s "$OUT/failed.txt" ]]; then
  echo "GATE: $(wc -l <"$OUT/failed.txt") eval processes failed:" >&2
  while read -r tag; do
    echo "--- $tag" >&2
    tail -n 15 "$OUT/runs/$tag.log" >&2
  done < <(head -n 5 "$OUT/failed.txt")
  fail=1
fi
ALL="$OUT/records.jsonl"
cat "$OUT"/runs/*.jsonl >"$ALL" 2>/dev/null || true
nrec=$(jq -s 'length' "$ALL")
if ((nrec != njobs)); then
  echo "GATE: $nrec records for $njobs runs" >&2
  fail=1
fi

# shellcheck disable=SC2016
jq -s -r '
  def cls: if .condition == "multi-comm" or .condition == "hierarchical" then "control"
    elif .condition == "multi-no-comm" then "nocomm"
    elif (.condition | startswith("drop:")) then "drop"
    else "timing" end;
  def sum(f): map(f) | add // 0;
  (map(select(cls == "drop" or cls == "timing"))) as $fault
  | (map(select(cls == "control"))) as $clean
  | [ (.[] | select(.error != null) | "GATE: error in \(.episode) \(.condition) \(.transport): \(.error)"),
    (.[] | select(cls == "control" and (.success | not))
         | "GATE: fault-free control failed: \(.episode) \(.condition) \(.transport)"),
    (.[] | select(cls == "nocomm" and (.messages > 0 or .success))
         | "GATE: no-comm control communicated or succeeded: \(.episode) \(.transport) messages=\(.messages) success=\(.success)"),
    (if ($fault | length) != 300 then
       "GATE: expected 300 fault runs, got \($fault | length)" else empty end),
    (if ($fault | map(select(.success)) | length) * 100 < 97 * ($fault | length) then
       "GATE: fault success below 97%" else empty end),
    (if ($clean | sum(.messages)) > 10.4 * ($clean | sum(.tasks)) then
       "GATE: clean messages/task exceeds 10.4" else empty end),
    (if sum(.duplicate_work) != 0 then "GATE: duplicate work is nonzero" else empty end),
    (if sum(.invalid_actions) != 0 then "GATE: invalid actions are nonzero" else empty end)
  ] | .[]' "$ALL" >"$OUT/gates.txt"
if [[ -s "$OUT/gates.txt" ]]; then
  head -n 20 "$OUT/gates.txt" >&2
  fail=1
fi

# ---- report -----------------------------------------------------------------------------
echo "condition breakdown (success/runs, tasks correct/tasks, mean ms, msgs/task, request timeouts):"
jq -s -r '
  group_by([(.episode | startswith("hier-")), .condition, .transport])[]
  | (.[0].episode | if startswith("hier-") then "hier" else "flat" end) as $s
  | "  \($s) \(.[0].transport | .[0:9]) \(.[0].condition): \(map(select(.success)) | length)/\(length)"
    + " tasks \(map(.tasks_correct) | add)/\(map(.tasks) | add)"
    + " ms \((map(.elapsed_ms) | add) / length | round)"
    + " msgs/task \(((map(.messages) | add) / (map(.tasks) | add) * 100 | round) / 100)"
    + " timeouts \(map(.request_timeouts) | add)"' "$ALL"

if ((fail)); then
  echo "benchmark gates failed" >&2
  exit 1
fi

jq -s -r --argjson eval_s "$eval_s" --slurpfile timeouts "$OUT/timeouts.json" '
  def cls: if .condition == "multi-comm" or .condition == "hierarchical" then "control"
    elif .condition == "multi-no-comm" then "nocomm"
    elif (.condition | startswith("drop:")) then "drop"
    else "timing" end;
  def r2: (. * 100 | round) / 100;
  def pct(a; b): if b == 0 then 0 else 100 * a / b end;
  def sum(f): map(f) | add // 0;
  def succ: pct(map(select(.success)) | length; length);
  (map(select(cls == "drop" or cls == "timing"))) as $fault
  | (map(select(cls == "drop"))) as $drop
  | (map(select(cls == "timing"))) as $timing
  | ($fault | map(select(.episode | startswith("hier-")))) as $hfault
  | (map(select(cls == "control"))) as $clean
  | [ "METRIC fault_success_pct=\($fault | succ | r2)",
      "METRIC fault_penalized_ms=\($fault | map(if .success then .elapsed_ms else $timeouts[0][.episode] end) | add / length | round)",
      "METRIC fault_task_pct=\(pct($fault | sum(.tasks_correct); $fault | sum(.tasks)) | r2)",
      "METRIC drop_success_pct=\($drop | succ | r2)",
      "METRIC timing_success_pct=\($timing | succ | r2)",
      "METRIC hier_fault_success_pct=\($hfault | succ | r2)",
      "METRIC fault_mean_ms=\($fault | sum(.elapsed_ms) / length | round)",
      "METRIC fault_request_timeouts=\($fault | sum(.request_timeouts))",
      "METRIC fault_msgs_per_task=\($fault | sum(.messages) / ($fault | sum(.tasks)) | r2)",
      "METRIC clean_msgs_per_task=\($clean | sum(.messages) / ($clean | sum(.tasks)) | r2)",
      "METRIC clean_bytes_per_task=\($clean | sum(.bytes) / ($clean | sum(.tasks)) | round)",
      "METRIC clean_mean_ms=\($clean | sum(.elapsed_ms) / length | round)",
      "METRIC duplicate_work=\(sum(.duplicate_work))",
      "METRIC invalid_actions=\(sum(.invalid_actions))",
      "METRIC fault_runs=\($fault | length)",
      "METRIC eval_wall_s=\($eval_s)"
    ] | .[]' "$ALL"
