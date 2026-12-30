#!/usr/bin/env bash
set -euo pipefail

# [DEPRECATED FOR NEW RUNS — Lattice-First Mandate (AGENTS.md §0, docs/LATTICE_FIRST_RUNBOOK.md)]
# Use `workflows/mneme-wave-verify.ncl` via `lattice run --allow-local-effects mneme-wave-verify`.
#
# Mneme Wave Verification Observation Wrapper (`rsi-lab.wave-verify.v1`)
#
# Executes the pinned `rsi-lab` wave verification gates (`rsi-run wave-validate-spec`
# + `scripts/audit-wave.py --json`), emits a tamper-evident JSON verification
# observation (`schema: "rsi-lab.wave-verification-observation"`, modeled on
# `mneme implementation verify`'s `mneme.verification-observation` v1 contract with
# `authority: "local-observation-only"`), and optionally ingests an aggregate-only,
# path-clean AsciiDoc observation note into a Mneme workspace via
# `mneme document import`.
#
# Strict hygiene invariants:
# - NEVER reads or prints VAL/EVAL per-task trajectory rows.
# - Scans captured gate JSON for forbidden keys (`eval_rows`, `per_task_rows`,
#   `raw_token_ids`, `verify_detail`) and aborts if any appear.
# - NEVER embeds host-local absolute paths in Mneme AsciiDoc notes.
# - NEVER modifies live Mneme vaults unless `--workspace <DIR>` is explicitly passed
#   without `--dry-run` and without `--no-mneme`.

usage() {
  cat <<'EOF'
Usage:
  scripts/mneme-verify-wave.sh [verify] \
    --spec <spec.json> \
    --evidence-dir <dir> \
    [--repo-root <dir>] \
    [--artifact-dir <dir>] \
    [--report <observation.json>] \
    [--workspace <mneme_workspace_dir>] \
    [--scope <class:local>] \
    [--actor <name>] \
    [--idempotency-key <key>] \
    [--document <32-hex-doc-id>] \
    [--rsi-run-bin <path>] \
    [--mneme-bin <path>] \
    [--allow-cargo-run] \
    [--require-spec-validator] \
    [--dry-run] \
    [--no-mneme]

  scripts/mneme-verify-wave.sh --check <observation.json> \
    [--report-sha256 <64-hex>] \
    [--repo-root <dir>]

Options:
  --spec <path>              Wave preregistration JSON manifest (required for verify)
  --evidence-dir <dir>       Wave aggregate evidence directory (required for verify)
  --repo-root <dir>          Repository root (default: git rev-parse --show-toplevel or .)
  --artifact-dir <dir>       Directory for gate stdout/stderr logs (default: temp dir unless specified)
  --report <path>            Output JSON path for verification observation (default: <artifact-dir>/observation.json)
  --workspace <dir>          Target Mneme workspace root for durable `mneme document import`
  --scope <scope>            Mneme scope (default: project:rsi-lab)
  --actor <actor>            Mneme actor label (default: mneme-verify-wave)
  --idempotency-key <key>    Explicit Mneme import idempotency key (default: derived from wave_id + obs sha256)
  --document <id>            Optional existing 32-hex Mneme document ID to update
  --rsi-run-bin <path>       Explicit path to prebuilt `rsi-run` binary
  --mneme-bin <path>         Explicit path to `mneme` binary (default: auto-detect)
  --allow-cargo-run          Fall back to `cargo run -p rsi-runner --bin rsi-run` if no binary found
  --require-spec-validator   Fail if `rsi-run` is unavailable (default: record skipped_no_local_binary)
  --dry-run                  Validate Mneme document import with `mneme document import --dry-run` (0 vault writes)
  --no-mneme                 Produce local observation + logs only; skip Mneme workspace import
  --check <obs.json>         Recheck a prior observation JSON, its gate log SHA-256s, and current source bindings
  --report-sha256 <hex>      Optional expected SHA-256 of <obs.json> for --check
  -h, --help                 Show this help text
EOF
}

die() {
  echo "error: $*" >&2
  exit 2
}

MODE="verify"
SPEC=""
EVIDENCE_DIR=""
REPO_ROOT=""
ARTIFACT_DIR=""
REPORT_PATH=""
WORKSPACE=""
SCOPE="project:rsi-lab"
ACTOR="mneme-verify-wave"
IDEMPOTENCY_KEY=""
DOCUMENT_ID=""
RSI_RUN_BIN="${RSI_RUN_BIN:-}"
MNEME_BIN="${MNEME_BIN:-}"
ALLOW_CARGO_RUN=0
REQUIRE_SPEC_VALIDATOR=0
DRY_RUN=0
NO_MNEME=0
CHECK_REPORT=""
CHECK_REPORT_SHA256=""

if [[ $# -gt 0 && "$1" == "verify" ]]; then
  shift
fi

while [[ $# -gt 0 ]]; do
  case "$1" in
    --spec) SPEC="${2:-}"; shift 2 ;;
    --evidence-dir) EVIDENCE_DIR="${2:-}"; shift 2 ;;
    --repo-root) REPO_ROOT="${2:-}"; shift 2 ;;
    --artifact-dir) ARTIFACT_DIR="${2:-}"; shift 2 ;;
    --report) REPORT_PATH="${2:-}"; shift 2 ;;
    --workspace) WORKSPACE="${2:-}"; shift 2 ;;
    --scope) SCOPE="${2:-}"; shift 2 ;;
    --actor) ACTOR="${2:-}"; shift 2 ;;
    --idempotency-key) IDEMPOTENCY_KEY="${2:-}"; shift 2 ;;
    --document) DOCUMENT_ID="${2:-}"; shift 2 ;;
    --rsi-run-bin) RSI_RUN_BIN="${2:-}"; shift 2 ;;
    --mneme-bin) MNEME_BIN="${2:-}"; shift 2 ;;
    --allow-cargo-run) ALLOW_CARGO_RUN=1; shift ;;
    --require-spec-validator) REQUIRE_SPEC_VALIDATOR=1; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    --no-mneme) NO_MNEME=1; shift ;;
    --check) MODE="check"; CHECK_REPORT="${2:-}"; shift 2 ;;
    --report-sha256) CHECK_REPORT_SHA256="${2:-}"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) die "Unknown option: $1" ;;
  esac
done

if [[ -z "$REPO_ROOT" ]]; then
  if git rev-parse --show-toplevel >/dev/null 2>&1; then
    REPO_ROOT="$(git rev-parse --show-toplevel)"
  else
    REPO_ROOT="$(pwd)"
  fi
fi
REPO_ROOT="$(cd "$REPO_ROOT" && pwd)"

if [[ "$MODE" == "check" ]]; then
  [[ -n "$CHECK_REPORT" ]] || die "--check requires an observation JSON path"
  [[ -f "$CHECK_REPORT" ]] || die "Observation report not found: $CHECK_REPORT"
  python3 - "$CHECK_REPORT" "$CHECK_REPORT_SHA256" "$REPO_ROOT" <<'PY'
import hashlib, json, os, sys

report_path, expected_sha, repo_root = sys.argv[1:4]

def sha256_file(p: str) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

actual_report_sha = sha256_file(report_path)
issues = []
if expected_sha and actual_report_sha != expected_sha.lower():
    issues.append({
        "code": "report-sha256-mismatch",
        "expected": expected_sha.lower(),
        "actual": actual_report_sha,
    })

with open(report_path, "r", encoding="utf-8") as fh:
    obs = json.load(fh)

if obs.get("schema") != "rsi-lab.wave-verification-observation" or obs.get("version") != 1:
    issues.append({"code": "schema-invalid", "detail": f"unexpected schema/version: {obs.get('schema')}/{obs.get('version')}"})
if obs.get("authority") != "local-observation-only" or obs.get("accepted") is not False:
    issues.append({"code": "authority-boundary-invalid"})

artifact_dir = obs.get("artifactDir")
log_checks = []
for gate in obs.get("gates", []):
    for stream_name in ("stdout", "stderr"):
        art = gate.get(stream_name)
        if not art:
            continue
        rel = art["path"]
        full = os.path.join(artifact_dir, rel) if artifact_dir and not os.path.isabs(rel) else rel
        if not os.path.isfile(full):
            issues.append({"code": "log-missing", "gate": gate.get("id"), "stream": stream_name, "path": rel})
            log_checks.append({"gate": gate.get("id"), "stream": stream_name, "ok": False})
            continue
        actual_sha = sha256_file(full)
        actual_bytes = os.path.getsize(full)
        ok = (actual_sha == art.get("sha256") and actual_bytes == art.get("capturedBytes"))
        if not ok:
            issues.append({
                "code": "log-corrupt",
                "gate": gate.get("id"),
                "stream": stream_name,
                "path": rel,
                "expectedSha256": art.get("sha256"),
                "actualSha256": actual_sha,
            })
        log_checks.append({"gate": gate.get("id"), "stream": stream_name, "ok": ok, "sha256": actual_sha})

source_drift = []
for binding in obs.get("sourceBindings", []):
    rel = binding["path"]
    full = os.path.join(repo_root, rel) if not os.path.isabs(rel) else rel
    if not os.path.isfile(full):
        source_drift.append({"path": rel, "status": "missing"})
        continue
    cur_sha = sha256_file(full)
    if cur_sha != binding["sha256"]:
        source_drift.append({"path": rel, "status": "modified", "recordedSha256": binding["sha256"], "currentSha256": cur_sha})

integrity = "valid" if not issues else "invalid"
out = {
    "schema": "rsi-lab.wave-verification-check",
    "version": 1,
    "integrity": integrity,
    "sourceBindingState": "matched" if not source_drift else "drifted",
    "reportSha256": actual_report_sha,
    "runId": obs.get("runId"),
    "waveId": obs.get("waveId"),
    "recordedStatus": obs.get("status"),
    "logChecks": log_checks,
    "sourceDrift": source_drift,
    "issues": issues,
}
print(json.dumps(out, indent=2, sort_keys=True))
sys.exit(0 if integrity == "valid" else 2)
PY
  exit $?
fi

[[ -n "$SPEC" ]] || die "--spec <spec.json> is required"
[[ -n "$EVIDENCE_DIR" ]] || die "--evidence-dir <dir> is required"
[[ -f "$SPEC" ]] || die "Spec file not found: $SPEC"
[[ -d "$EVIDENCE_DIR" ]] || die "Evidence directory not found: $EVIDENCE_DIR"

AUDITOR_SCRIPT="${REPO_ROOT}/scripts/audit-wave.py"
[[ -f "$AUDITOR_SCRIPT" ]] || die "Auditor script not found: $AUDITOR_SCRIPT"

# Auto-detect mneme binary if needed
if [[ -z "$MNEME_BIN" ]]; then
  if command -v mneme >/dev/null 2>&1; then
    MNEME_BIN="$(command -v mneme)"
  elif [[ -x "${HOME}/.nix-profile/bin/mneme" ]]; then
    MNEME_BIN="${HOME}/.nix-profile/bin/mneme"
  elif [[ -x "/run/current-system/sw/bin/mneme" ]]; then
    MNEME_BIN="/run/current-system/sw/bin/mneme"
  fi
fi

# Auto-detect prebuilt rsi-run binary
if [[ -z "$RSI_RUN_BIN" ]]; then
  if command -v rsi-run >/dev/null 2>&1; then
    RSI_RUN_BIN="$(command -v rsi-run)"
  elif [[ -x "${REPO_ROOT}/target/release-fast/rsi-run" ]]; then
    RSI_RUN_BIN="${REPO_ROOT}/target/release-fast/rsi-run"
  elif [[ -x "${REPO_ROOT}/target/release/rsi-run" ]]; then
    RSI_RUN_BIN="${REPO_ROOT}/target/release/rsi-run"
  elif [[ -x "${REPO_ROOT}/target/debug/rsi-run" ]]; then
    RSI_RUN_BIN="${REPO_ROOT}/target/debug/rsi-run"
  fi
fi

CREATED_TEMP_ARTIFACT_DIR=0
if [[ -z "$ARTIFACT_DIR" ]]; then
  ARTIFACT_DIR="$(mktemp -d /tmp/mneme-verify-wave-XXXXXX)"
  CREATED_TEMP_ARTIFACT_DIR=1
else
  mkdir -p "$ARTIFACT_DIR"
fi
ARTIFACT_DIR="$(cd "$ARTIFACT_DIR" && pwd)"

if [[ -z "$REPORT_PATH" ]]; then
  REPORT_PATH="${ARTIFACT_DIR}/observation.json"
else
  mkdir -p "$(dirname "$REPORT_PATH")"
fi

if [[ -n "$WORKSPACE" && "$NO_MNEME" -eq 0 ]]; then
  [[ -n "$MNEME_BIN" && -x "$MNEME_BIN" ]] || die "mneme binary not found (set --mneme-bin or install mneme)"
  [[ -d "$WORKSPACE" && -f "${WORKSPACE}/ledger.sqlite3" ]] || die "Mneme workspace not initialized at: $WORKSPACE"
fi

# Run verification gates, assemble observation JSON, and optionally import into Mneme.
python3 - \
  "$REPO_ROOT" \
  "$SPEC" \
  "$EVIDENCE_DIR" \
  "$AUDITOR_SCRIPT" \
  "$ARTIFACT_DIR" \
  "$REPORT_PATH" \
  "$RSI_RUN_BIN" \
  "$ALLOW_CARGO_RUN" \
  "$REQUIRE_SPEC_VALIDATOR" \
  "$WORKSPACE" \
  "$MNEME_BIN" \
  "$SCOPE" \
  "$ACTOR" \
  "$IDEMPOTENCY_KEY" \
  "$DOCUMENT_ID" \
  "$DRY_RUN" \
  "$NO_MNEME" <<'PY'
import hashlib
import json
import os
import platform
import re
import subprocess
import sys
import time
import uuid

(
    repo_root,
    spec_path,
    evidence_dir,
    auditor_script,
    artifact_dir,
    report_path,
    rsi_run_bin,
    allow_cargo_run_s,
    require_spec_val_s,
    workspace,
    mneme_bin,
    scope,
    actor,
    idempotency_key,
    document_id,
    dry_run_s,
    no_mneme_s,
) = sys.argv[1:18]

allow_cargo_run = allow_cargo_run_s == "1"
require_spec_validator = require_spec_val_s == "1"
dry_run = dry_run_s == "1"
no_mneme = no_mneme_s == "1"

FORBIDDEN_KEYS = {"eval_rows", "per_task_rows", "raw_token_ids", "verify_detail"}

def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()

def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def rel_to_repo(path: str) -> str:
    ap = os.path.abspath(path)
    rr = os.path.abspath(repo_root)
    try:
        rel = os.path.relpath(ap, rr)
        if not rel.startswith(".."):
            return rel
    except ValueError:
        pass
    return os.path.basename(ap)

def scan_forbidden(obj, prefix=""):
    hits = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            full = f"{prefix}.{k}" if prefix else k
            if k in FORBIDDEN_KEYS:
                hits.append(full)
            elif k == "rows" and isinstance(v, list) and v and isinstance(v[0], dict):
                if any(rk in v[0] for rk in ("task_id", "raw_token_ids", "verify_detail")):
                    hits.append(full)
            hits.extend(scan_forbidden(v, full))
    elif isinstance(obj, list):
        for i, item in enumerate(obj):
            if isinstance(item, (dict, list)):
                hits.extend(scan_forbidden(item, f"{prefix}[{i}]"))
    return hits

def git_output(args):
    try:
        r = subprocess.run(["git", "-C", repo_root] + args, capture_output=True, text=True, timeout=10)
        return r.stdout.strip() if r.returncode == 0 else "unknown"
    except Exception:
        return "unknown"

def write_log(rel_name: str, data: bytes):
    full = os.path.join(artifact_dir, rel_name)
    os.makedirs(os.path.dirname(full), exist_ok=True)
    with open(full, "wb") as fh:
        fh.write(data)
    return {
        "path": rel_name,
        "sha256": sha256_bytes(data),
        "capturedBytes": len(data),
        "observedBytes": len(data),
        "truncated": False,
    }

def run_gate(gate_id: str, argv, cwd: str, timeout_s: int = 300):
    t0_ms = int(time.time() * 1000)
    t0 = time.monotonic()
    proc = subprocess.run(argv, cwd=cwd, capture_output=True, timeout=timeout_s)
    elapsed_ms = int((time.monotonic() - t0) * 1000)
    t1_ms = int(time.time() * 1000)
    stdout_art = write_log(f"logs/{gate_id}.stdout.log", proc.stdout)
    stderr_art = write_log(f"logs/{gate_id}.stderr.log", proc.stderr)
    return (
        {
            "id": gate_id,
            "argv": argv,
            "disposition": "passed" if proc.returncode == 0 else "failed",
            "startedAtUnixMs": t0_ms,
            "completedAtUnixMs": t1_ms,
            "elapsedMs": elapsed_ms,
            "exitCode": proc.returncode,
            "signal": None,
            "termination": "exited",
            "stdout": stdout_art,
            "stderr": stderr_art,
            "detail": None if proc.returncode == 0 else f"exit code {proc.returncode}",
        },
        proc.stdout,
        proc.stderr,
    )

started_at_ms = int(time.time() * 1000)
t_start = time.monotonic()
run_id = f"wave-verify-{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}-{uuid.uuid4().hex[:8]}"

spec_sha = sha256_file(spec_path)
auditor_sha = sha256_file(auditor_script)
git_head = git_output(["rev-parse", "HEAD"])
git_tree = git_output(["rev-parse", "HEAD^{tree}"])
git_dirty = bool(git_output(["status", "--porcelain"]))

with open(spec_path, "r", encoding="utf-8") as fh:
    spec_obj = json.load(fh)
wave_id_hint = spec_obj.get("wave_id") or os.path.basename(os.path.abspath(evidence_dir))

gates = []
overall_passed = True

# Gate 1: rsi-run wave-validate-spec
spec_val_summary = None
if rsi_run_bin and os.path.isfile(rsi_run_bin) and os.access(rsi_run_bin, os.X_OK):
    argv = [rsi_run_bin, "wave-validate-spec", "--spec", spec_path, "--repo-root", repo_root]
    gate_obs, stdout_b, _ = run_gate("wave-validate-spec", argv, repo_root)
    gates.append(gate_obs)
    if gate_obs["disposition"] != "passed":
        overall_passed = False
    try:
        parsed = json.loads(stdout_b.decode("utf-8"))
        spec_val_summary = {
            "passed": parsed.get("passed"),
            "specSha256": parsed.get("spec_sha256"),
            "format": parsed.get("format"),
            "waveId": parsed.get("wave_id"),
            "errorCount": parsed.get("error_count"),
            "warningCount": parsed.get("warning_count"),
            "anchorReceiptsCount": len(parsed.get("anchor_receipts", [])),
        }
    except Exception as exc:
        spec_val_summary = {"parseError": str(exc)}
elif allow_cargo_run:
    argv = ["cargo", "run", "--quiet", "-p", "rsi-runner", "--bin", "rsi-run", "--", "wave-validate-spec", "--spec", spec_path, "--repo-root", repo_root]
    gate_obs, stdout_b, _ = run_gate("wave-validate-spec", argv, repo_root, timeout_s=600)
    gates.append(gate_obs)
    if gate_obs["disposition"] != "passed":
        overall_passed = False
    try:
        parsed = json.loads(stdout_b.decode("utf-8"))
        spec_val_summary = {
            "passed": parsed.get("passed"),
            "specSha256": parsed.get("spec_sha256"),
            "format": parsed.get("format"),
            "waveId": parsed.get("wave_id"),
            "errorCount": parsed.get("error_count"),
            "warningCount": parsed.get("warning_count"),
            "anchorReceiptsCount": len(parsed.get("anchor_receipts", [])),
        }
    except Exception as exc:
        spec_val_summary = {"parseError": str(exc)}
else:
    disp = "failed" if require_spec_validator else "skipped_no_local_binary"
    if require_spec_validator:
        overall_passed = False
    gates.append({
        "id": "wave-validate-spec",
        "argv": ["rsi-run", "wave-validate-spec", "--spec", rel_to_repo(spec_path), "--repo-root", "."],
        "disposition": disp,
        "startedAtUnixMs": None,
        "completedAtUnixMs": None,
        "elapsedMs": None,
        "exitCode": None,
        "signal": None,
        "termination": "not-run",
        "stdout": None,
        "stderr": None,
        "detail": "no local prebuilt rsi-run binary found; pass --rsi-run-bin <path> or --allow-cargo-run (or run on Spark fleet)",
    })
    spec_val_summary = {"status": disp}

# Gate 2: scripts/audit-wave.py --json (strictly aggregate-only)
audit_argv = [sys.executable, auditor_script, "--spec", spec_path, "--evidence-dir", evidence_dir, "--json"]
audit_gate, audit_stdout_b, _ = run_gate("audit-wave", audit_argv, repo_root)
gates.append(audit_gate)
if audit_gate["disposition"] != "passed":
    overall_passed = False

try:
    audit_json = json.loads(audit_stdout_b.decode("utf-8"))
except Exception as exc:
    sys.stderr.write(f"error: failed to parse audit-wave.py JSON output: {exc}\n")
    sys.exit(2)

forbidden_hits = scan_forbidden(audit_json)
if forbidden_hits:
    sys.stderr.write(f"error: forbidden EVAL/row keys detected in audit output: {forbidden_hits}\n")
    sys.exit(2)

wave_id = audit_json.get("wave_id") or wave_id_hint
wave_slug = re.sub(r"[^a-zA-Z0-9._-]+", "-", wave_id).strip("-").lower()

if audit_json.get("audit_status") != "AUDIT_PASS" or audit_json.get("mismatch_count", -1) != 0:
    overall_passed = False

completed_at_ms = int(time.time() * 1000)
elapsed_ms = int((time.monotonic() - t_start) * 1000)

source_bindings = [
    {"path": rel_to_repo(spec_path), "sha256": spec_sha},
    {"path": rel_to_repo(auditor_script), "sha256": auditor_sha},
]

observation = {
    "schema": "rsi-lab.wave-verification-observation",
    "version": 1,
    "runId": run_id,
    "waveId": wave_id,
    "status": "passed" if overall_passed else "failed",
    "startedAtUnixMs": started_at_ms,
    "completedAtUnixMs": completed_at_ms,
    "elapsedMs": elapsed_ms,
    "repository": "rsi-lab",
    "candidateCommit": git_head,
    "candidateTree": git_tree,
    "candidateDirty": git_dirty,
    "profileId": "rsi-lab.wave-verify.v1",
    "sourceBindings": source_bindings,
    "evidenceDirRel": rel_to_repo(evidence_dir),
    "artifactDir": artifact_dir,
    "environment": {
        "platform": platform.system().lower(),
        "architecture": platform.machine(),
        "pythonVersion": platform.python_version(),
    },
    "gates": gates,
    "specValidationSummary": spec_val_summary,
    "auditSummary": {
        "auditStatus": audit_json.get("audit_status"),
        "checksPassed": audit_json.get("checks_passed"),
        "mismatchCount": audit_json.get("mismatch_count"),
        "stage2cFormatMode": audit_json.get("stage2c_format_mode"),
        "custody": audit_json.get("custody"),
        "budgetsSecs": audit_json.get("budgets_secs"),
        "invariants": audit_json.get("invariants"),
        "stage2cAggregates": audit_json.get("stage2c_aggregates"),
        "verdict": audit_json.get("verdict"),
    },
    "accepted": False,
    "authority": "local-observation-only",
    "acceptanceReceipt": None,
}

obs_bytes = (json.dumps(observation, indent=2, sort_keys=True) + "\n").encode("utf-8")
with open(report_path, "wb") as fh:
    fh.write(obs_bytes)
obs_sha256 = sha256_bytes(obs_bytes)

# Render strictly aggregate-only, zero-host-path, content-deterministic AsciiDoc note for Mneme ingestion
# (Excludes ephemeral runId/elapsedMs/timestamps so identical verified inputs yield a bit-identical
# AsciiDoc document and 100% idempotent `mneme document import` replays; full timing/runId lives in observation.json.)
custody = audit_json.get("custody") or {}
budgets = audit_json.get("budgets_secs") or {}
verdict = audit_json.get("verdict") or {}
aggs = audit_json.get("stage2c_aggregates") or {}
invs = audit_json.get("invariants") or {}

gate_items = []
for g in gates:
    out_sha = (g.get("stdout") or {}).get("sha256", "none")
    err_sha = (g.get("stderr") or {}).get("sha256", "none")
    ec = "not-run" if g.get("exitCode") is None else str(g.get("exitCode"))
    gate_items.append(
        f"* Gate `{g['id']}`: disposition=`{g['disposition']}`, exit_code=`{ec}`, "
        f"stdout_sha256=`{out_sha}`, stderr_sha256=`{err_sha}`"
    )

oof_val = aggs.get("oof_200_arm1_arm2_gross")
if isinstance(oof_val, list) and len(oof_val) == 3:
    oof_str = f"arm1={oof_val[0]}, arm2={oof_val[1]}, gross_losses={oof_val[2]}"
else:
    oof_str = str(oof_val)

adoc_lines = [
    f"= Verification Observation: {wave_id}",
    ":toc:",
    ":idprefix:",
    ":idseparator: -",
    "",
    f"[[verify-{wave_slug}]]",
    "== Verification Metadata",
    "",
    "* *Profile:* `rsi-lab.wave-verify.v1` (`authority = local-observation-only`, `accepted = false`)",
    f"* *Wave ID:* `{wave_id}`",
    f"* *Overall Status:* `{observation['status']}` (`audit_status = {audit_json.get('audit_status')}`, `checks_passed = {audit_json.get('checks_passed')}`, `mismatch_count = {audit_json.get('mismatch_count')}`)",
    f"* *Git Commit / Tree:* `{git_head}` / `{git_tree}`",
    f"* *Spec Binding:* `{rel_to_repo(spec_path)}` (`sha256 = {spec_sha}`)",
    f"* *Auditor Binding:* `{rel_to_repo(auditor_script)}` (`sha256 = {auditor_sha}`)",
    f"* *Evidence Root (repo-relative):* `{rel_to_repo(evidence_dir)}`",
    "",
    f"[[verify-{wave_slug}-gates]]",
    "== Gate Executions",
    "",
    *gate_items,
    "",
    f"[[verify-{wave_slug}-aggregates]]",
    "== Audited Aggregate Receipt (Zero EVAL Trajectory Data)",
    "",
    f"* *Run Validity / Scientific Verdict / Final Decision:* `{verdict.get('run_validity')}` / `{verdict.get('scientific_verdict')}` / `{verdict.get('final_decision')}`",
    f"* *Custody:* `git_commit = {custody.get('git_commit')}`, `binary_sha256 = {custody.get('binary_sha256')}`, `model_sha256 = {custody.get('model_sha256')}`, `stage2c_fresh_pids = {custody.get('stage2c_fresh_pids')}`",
    f"* *Budgets (worker-s):* `dev_clean = {budgets.get('dev_clean_worker_secs')}`, `dev_total_incl_infra = {budgets.get('dev_total_including_infra_worker_secs')}`, `dev_cap = {budgets.get('dev_cap_secs')}`, `val = {budgets.get('val_worker_secs')}`, `val_cap = {budgets.get('val_cap_secs')}`",
    f"* *Invariants:* `positive_controls_all_100pct = {invs.get('positive_controls_all_100pct')}`, `red_team_exact_codes_all_100pct = {invs.get('red_team_exact_codes_all_100pct')}`, `reload_parity_16_plus_8_zero_diff = {invs.get('reload_parity_16_plus_8_zero_diff')}`, `base_forbidden_raw_think_tokens = {invs.get('base_forbidden_raw_think_tokens')}`, `base_max_length_stopped_rate = {invs.get('base_max_length_stopped_rate')}`",
    f"* *Stage 2c Aggregates:* `arm1_solved = {aggs.get('arm1_solved')}`, `arm2_solved = {aggs.get('arm2_solved')}`, `arm3_solved = {aggs.get('arm3_solved')}`, `arm4_solved = {aggs.get('arm4_solved')}`, `arm2_vs_arm1_net = {aggs.get('arm2_vs_arm1_net')}`, `mcnemar_p1 = {aggs.get('arm2_vs_arm1_mcnemar_p1')}`, `mcnemar_p2 = {aggs.get('arm2_vs_arm1_mcnemar_p2')}`, `oof_200 = ({oof_str})`",
    "",
]
adoc_text = "\n".join(adoc_lines)
adoc_sha256 = sha256_bytes(adoc_text.encode("utf-8"))

# Save a local copy alongside observation.json
local_adoc_path = os.path.join(artifact_dir, f"{wave_slug}.verify.adoc")
with open(local_adoc_path, "w", encoding="utf-8") as fh:
    fh.write(adoc_text)

mneme_result = {"status": "skipped"}
if workspace and not no_mneme:
    logical_path = f"rsi-lab/verifications/{wave_slug}.adoc"
    working_target = os.path.join(workspace, "working", logical_path)
    os.makedirs(os.path.dirname(working_target), exist_ok=True)
    with open(working_target, "w", encoding="utf-8") as fh:
        fh.write(adoc_text)
    ikey = idempotency_key or f"wave-verify:{wave_slug}:{adoc_sha256[:16]}"
    cmd = [
        mneme_bin,
        "document",
        "import",
        "--scope",
        scope,
        "--actor",
        actor,
        "--idempotency-key",
        ikey,
    ]
    if document_id:
        cmd.extend(["--document", document_id])
    if dry_run:
        cmd.append("--dry-run")
    cmd.extend([workspace, logical_path])
    imp = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    if imp.returncode != 0:
        mneme_result = {
            "status": "failed",
            "dryRun": dry_run,
            "logicalPath": logical_path,
            "idempotencyKey": ikey,
            "exitCode": imp.returncode,
            "stderr": imp.stderr.strip(),
            "stdout": imp.stdout.strip(),
        }
        overall_passed = False
    else:
        parsed_imp = json.loads(imp.stdout)
        mneme_result = {
            "status": "dry_run_valid" if dry_run else "imported",
            "dryRun": dry_run,
            "logicalPath": logical_path,
            "idempotencyKey": ikey,
            "result": parsed_imp,
        }
        if dry_run:
            # Clean up staged working file on dry-run so workspace stays untouched
            try:
                os.remove(working_target)
            except OSError:
                pass

summary = {
    "schema": "rsi-lab.wave-verify-summary",
    "version": 1,
    "status": "passed" if overall_passed else "failed",
    "runId": run_id,
    "waveId": wave_id,
    "reportPath": report_path,
    "reportSha256": obs_sha256,
    "localAdocPath": local_adoc_path,
    "adocSha256": adoc_sha256,
    "gates": [
        {
            "id": g["id"],
            "disposition": g["disposition"],
            "exitCode": g["exitCode"],
            "elapsedMs": g["elapsedMs"],
        }
        for g in gates
    ],
    "auditStatus": audit_json.get("audit_status"),
    "checksPassed": audit_json.get("checks_passed"),
    "mismatchCount": audit_json.get("mismatch_count"),
    "finalDecision": verdict.get("final_decision"),
    "mneme": mneme_result,
}
print(json.dumps(summary, indent=2, sort_keys=True))
sys.exit(0 if overall_passed else 1)
PY
