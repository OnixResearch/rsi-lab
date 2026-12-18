#!/usr/bin/env bash
set -euo pipefail

# Mneme RSI-Lab operational helper for Pillar 1 (Belief Consolidation)
# and Pillar 4 (Cross-Wave Datalog Queries).
#
# Defaults:
#   Primary vault:  /workspace/.local/share/mneme
#   Scope:          project:rsi-lab
#   Datalog rules:  docs/mneme/rules_rsi_waves.json

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

MNEME_BIN="${MNEME_BIN:-$(command -v mneme || echo /workspace/.nix-profile/bin/mneme)}"
VAULT="${MNEME_RSI_VAULT:-${HOME}/.local/share/mneme}"
USER_VAULT="${MNEME_USER_VAULT:-${HOME}/.local/share/mneme}"
SCOPE="${MNEME_RSI_SCOPE:-project:rsi-lab}"
ACTOR="${MNEME_RSI_ACTOR:-rsi-lab-operator}"
RULES="${MNEME_RSI_RULES:-${REPO_ROOT}/docs/mneme/rules_rsi_waves.json}"

die() {
  echo "error: $*" >&2
  exit 1
}

require_mneme() {
  [[ -x "${MNEME_BIN}" ]] || die "mneme executable not found: ${MNEME_BIN}"
}

usage() {
  cat <<'EOF'
Usage: scripts/mneme-rsi.sh <subcommand> [options]

Subcommands:
  status [--vault <dir>]
      Show workspace status and record-kind / lifecycle breakdown.

  consolidate --query <text> [--job-key <key>] [--max-inputs <n>] [--max-proposals <n>] [--vault <dir>]
      Run a deterministic, idempotent consolidation job (commits proposed assertions only).
      Note: Mneme lexical recall requires a non-empty --query and truncates sources > 4096 B;
      only entity-bound, non-truncated sources produce proposed assertions.

  beliefs [--at <RFC3339>] [--include-hypothetical] [--include-disputed] [--vault <dir>]
      List accepted beliefs valid at --at (defaults to current UTC timestamp).

  conflicts [--at <RFC3339>] [--vault <dir>]
      List detected belief conflicts valid at --at (defaults to current UTC timestamp).

  query [relation] [--rules <file>] [--limit <n>] [--at <ws-rev>] [--list-relations] [--vault <dir>]
      Run a bounded Datalog query using docs/mneme/rules_rsi_waves.json (default relation: wave_verdict).

  import-note <adoc-path> [--idempotency-key <key>] [--only-primary] [--dry-run]
      Import an AsciiDoc vault note via `mneme document import --from-file` under
      `rsi-lab/<basename>` into the unified vault (~/.local/share/mneme, or custom
      --vault / --user-vault when distinct).

Environment overrides:
  MNEME_BIN, MNEME_RSI_VAULT, MNEME_USER_VAULT, MNEME_RSI_SCOPE, MNEME_RSI_ACTOR, MNEME_RSI_RULES
EOF
}

cmd_status() {
  local vault="${VAULT}"
  while [[ $# -gt 0 ]]; do
    case "$1" in
      --vault) vault="${2:?missing --vault value}"; shift 2 ;;
      -h|--help) usage; exit 0 ;;
      *) die "unknown option for status: $1" ;;
    esac
  done
  require_mneme
  "${MNEME_BIN}" workspace status "${vault}"
  python3 - "${MNEME_BIN}" "${vault}" <<'PY'
import collections, json, subprocess, sys
mneme_bin, vault = sys.argv[1], sys.argv[2]
snap = json.loads(subprocess.check_output([mneme_bin, "workspace", "snapshot", vault], text=True))
recs = snap.get("records", [])
kinds = collections.Counter(r.get("kind") for r in recs)
lifecycles = collections.Counter(r.get("lifecycle") for r in recs if r.get("kind") == "assertion")
print(json.dumps({
    "vault": vault,
    "recordTotal": len(recs),
    "byKind": dict(sorted(kinds.items())),
    "assertionsByLifecycle": dict(sorted(lifecycles.items())),
}, indent=2))
PY
}

cmd_consolidate() {
  local vault="${VAULT}"
  local query=""
  local job_key=""
  local max_inputs=""
  local max_proposals=""
  while [[ $# -gt 0 ]]; do
    case "$1" in
      --vault) vault="${2:?missing --vault value}"; shift 2 ;;
      --scope) SCOPE="${2:?missing --scope value}"; shift 2 ;;
      --actor) ACTOR="${2:?missing --actor value}"; shift 2 ;;
      --query) query="${2:?missing --query value}"; shift 2 ;;
      --job-key) job_key="${2:?missing --job-key value}"; shift 2 ;;
      --max-inputs) max_inputs="${2:?missing --max-inputs value}"; shift 2 ;;
      --max-proposals) max_proposals="${2:?missing --max-proposals value}"; shift 2 ;;
      -h|--help) usage; exit 0 ;;
      *) die "unknown option for consolidate: $1" ;;
    esac
  done
  require_mneme
  [[ -n "${query}" ]] || die "consolidate requires a non-empty --query (Mneme recalls 0 items on empty query)"
  if [[ -z "${job_key}" ]]; then
    local qhash
    qhash="$(printf '%s' "${query}" | sha256sum | awk '{print substr($1,1,12)}')"
    job_key="rsi-lab-consolidate-${qhash}"
  fi
  local args=(
    memory consolidate
    --scope "${SCOPE}"
    --job-key "${job_key}"
    --query "${query}"
    --actor "${ACTOR}"
  )
  [[ -n "${max_inputs}" ]] && args+=(--max-inputs "${max_inputs}")
  [[ -n "${max_proposals}" ]] && args+=(--max-proposals "${max_proposals}")
  args+=("${vault}")
  "${MNEME_BIN}" "${args[@]}"
}

cmd_beliefs() {
  local vault="${VAULT}"
  local at_ts=""
  local extra=()
  while [[ $# -gt 0 ]]; do
    case "$1" in
      --vault) vault="${2:?missing --vault value}"; shift 2 ;;
      --scope) SCOPE="${2:?missing --scope value}"; shift 2 ;;
      --at) at_ts="${2:?missing --at value}"; shift 2 ;;
      --include-hypothetical) extra+=(--include-hypothetical); shift ;;
      --include-disputed) extra+=(--include-disputed); shift ;;
      -h|--help) usage; exit 0 ;;
      *) die "unknown option for beliefs: $1" ;;
    esac
  done
  require_mneme
  if [[ -z "${at_ts}" ]]; then
    at_ts="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  fi
  "${MNEME_BIN}" memory beliefs --scope "${SCOPE}" --at "${at_ts}" "${extra[@]}" "${vault}"
}

cmd_conflicts() {
  local vault="${VAULT}"
  local at_ts=""
  while [[ $# -gt 0 ]]; do
    case "$1" in
      --vault) vault="${2:?missing --vault value}"; shift 2 ;;
      --scope) SCOPE="${2:?missing --scope value}"; shift 2 ;;
      --at) at_ts="${2:?missing --at value}"; shift 2 ;;
      -h|--help) usage; exit 0 ;;
      *) die "unknown option for conflicts: $1" ;;
    esac
  done
  require_mneme
  if [[ -z "${at_ts}" ]]; then
    at_ts="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  fi
  "${MNEME_BIN}" memory conflicts --scope "${SCOPE}" --at "${at_ts}" "${vault}"
}

cmd_query() {
  local vault="${VAULT}"
  local rules="${RULES}"
  local relation="wave_verdict"
  local limit="100"
  local at_rev=""
  local list_only=0
  local positional_set=0

  while [[ $# -gt 0 ]]; do
    case "$1" in
      --vault) vault="${2:?missing --vault value}"; shift 2 ;;
      --scope) SCOPE="${2:?missing --scope value}"; shift 2 ;;
      --rules) rules="${2:?missing --rules value}"; shift 2 ;;
      --relation) relation="${2:?missing --relation value}"; shift 2 ;;
      --limit) limit="${2:?missing --limit value}"; shift 2 ;;
      --at) at_rev="${2:?missing --at value}"; shift 2 ;;
      --list-relations) list_only=1; shift ;;
      -h|--help) usage; exit 0 ;;
      -*) die "unknown option for query: $1" ;;
      *)
        if [[ "${positional_set}" -eq 0 ]]; then
          relation="$1"
          positional_set=1
          shift
        else
          die "unexpected extra argument for query: $1"
        fi
        ;;
    esac
  done

  [[ -f "${rules}" ]] || die "Datalog rule bundle not found: ${rules}"

  if [[ "${list_only}" -eq 1 ]]; then
    python3 - "${rules}" <<'PY'
import json, sys
doc = json.load(open(sys.argv[1]))
entries = {e["key"]["v"]: e["value"] for e in doc["value"]["entries"]}
heads = []
seen = set()
for rule in entries["rules"]["items"]:
    rmap = {e["key"]["v"]: e["value"] for e in rule["entries"]}
    hmap = {e["key"]["v"]: e["value"] for e in rmap["head"]["entries"]}
    pred = hmap["predicate"]["v"]
    arity = len(hmap["terms"]["items"])
    if pred not in seen:
        seen.add(pred)
        heads.append(f"{pred}/{arity}")
for h in heads:
    print(h)
PY
    exit 0
  fi

  require_mneme
  local args=(
    memory query
    --scope "${SCOPE}"
    --rules "${rules}"
    --relation "${relation}"
    --limit "${limit}"
  )
  [[ -n "${at_rev}" ]] && args+=(--at "${at_rev}")
  args+=("${vault}")
  "${MNEME_BIN}" "${args[@]}"
}

import_into_vault() {
  local target_vault="$1"
  local src_file="$2"
  local rel_path="$3"
  local idem_key="$4"
  local dry_run="$5"

  [[ -d "${target_vault}" ]] || die "target vault directory not found: ${target_vault}"

  local args=(
    document import
    --from-file "${src_file}"
    --scope "${SCOPE}"
    --actor "${ACTOR}"
    --idempotency-key "${idem_key}"
  )
  [[ "${dry_run}" -eq 1 ]] && args+=(--dry-run)
  args+=("${target_vault}" "${rel_path}")
  "${MNEME_BIN}" "${args[@]}"
}

cmd_import_note() {
  local adoc_path=""
  local idem_key=""
  local only_primary=0
  local dry_run=0

  while [[ $# -gt 0 ]]; do
    case "$1" in
      --vault) VAULT="${2:?missing --vault value}"; shift 2 ;;
      --user-vault) USER_VAULT="${2:?missing --user-vault value}"; shift 2 ;;
      --scope) SCOPE="${2:?missing --scope value}"; shift 2 ;;
      --actor) ACTOR="${2:?missing --actor value}"; shift 2 ;;
      --idempotency-key) idem_key="${2:?missing --idempotency-key value}"; shift 2 ;;
      --only-primary) only_primary=1; shift ;;
      --dry-run) dry_run=1; shift ;;
      -h|--help) usage; exit 0 ;;
      -*) die "unknown option for import-note: $1" ;;
      *)
        if [[ -z "${adoc_path}" ]]; then
          adoc_path="$1"
          shift
        else
          die "unexpected extra argument for import-note: $1"
        fi
        ;;
    esac
  done

  require_mneme
  [[ -n "${adoc_path}" ]] || die "import-note requires <adoc-path>"
  [[ -f "${adoc_path}" ]] || die "file not found: ${adoc_path}"

  local base stem digest rel_path
  base="$(basename "${adoc_path}")"
  stem="${base%.adoc}"
  digest="$(sha256sum "${adoc_path}" | awk '{print substr($1,1,12)}')"
  rel_path="rsi-lab/${base}"
  if [[ -z "${idem_key}" ]]; then
    idem_key="rsi-lab-import-${stem}-${digest}"
  fi

  echo "==> Importing ${rel_path} into primary vault (${VAULT}) [key=${idem_key}]" >&2
  import_into_vault "${VAULT}" "${adoc_path}" "${rel_path}" "${idem_key}" "${dry_run}"

  if [[ "${only_primary}" -eq 0 && -d "${USER_VAULT}" && "$(realpath "${USER_VAULT}")" != "$(realpath "${VAULT}")" ]]; then
    echo "==> Syncing ${rel_path} into shared vault (${USER_VAULT}) [key=${idem_key}]" >&2
    import_into_vault "${USER_VAULT}" "${adoc_path}" "${rel_path}" "${idem_key}" "${dry_run}"
  fi
}

main() {
  if [[ $# -lt 1 ]]; then
    usage
    exit 1
  fi
  local subcmd="$1"
  shift
  case "${subcmd}" in
    status) cmd_status "$@" ;;
    consolidate) cmd_consolidate "$@" ;;
    beliefs) cmd_beliefs "$@" ;;
    conflicts) cmd_conflicts "$@" ;;
    query) cmd_query "$@" ;;
    import-note) cmd_import_note "$@" ;;
    -h|--help|help) usage ;;
    *) die "unknown subcommand: ${subcmd} (run with --help)" ;;
  esac
}

main "$@"
