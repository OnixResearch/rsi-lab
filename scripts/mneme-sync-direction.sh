#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

WORKSPACE="${MNEME_RSI_VAULT:-${HOME}/.local/share/mneme}"
SCOPE="project:rsi-lab"
ACTOR="local-operator"
DIRECTION_SPEC="${REPO_ROOT}/docs/mneme/direction_rsi_lab.json"
RESEARCH_SPEC="${REPO_ROOT}/docs/mneme/research_wave_w8.json"
DRY_RUN=0

usage() {
  cat <<'EOF'
Usage: scripts/mneme-sync-direction.sh [OPTIONS]

Idempotently syncs the versioned rsi-lab `mneme direction` handoff profile and
the Wave W8 `mneme research` investigation (with revision-pinned passage citations)
into a target Mneme workspace without CAS collisions.

Options:
  --workspace <DIR>       Target Mneme workspace (default: $HOME/.local/share/mneme)
  --scope <SCOPE>         Mneme scope (default: project:rsi-lab)
  --actor <ACTOR>         Mneme actor (default: local-operator)
  --direction-spec <FILE> Direction spec JSON (default: docs/mneme/direction_rsi_lab.json)
  --research-spec <FILE>  Research spec JSON (default: docs/mneme/research_wave_w8.json)
  --dry-run               Resolve workspace pins and validate specs without writing
  -h, --help              Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --workspace)
      WORKSPACE="$2"
      shift 2
      ;;
    --scope)
      SCOPE="$2"
      shift 2
      ;;
    --actor)
      ACTOR="$2"
      shift 2
      ;;
    --direction-spec)
      DIRECTION_SPEC="$2"
      shift 2
      ;;
    --research-spec)
      RESEARCH_SPEC="$2"
      shift 2
      ;;
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "ERROR: unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

command -v mneme >/dev/null 2>&1 || { echo "ERROR: mneme binary not found in PATH" >&2; exit 1; }
command -v python3 >/dev/null 2>&1 || { echo "ERROR: python3 not found in PATH" >&2; exit 1; }
[[ -d "${WORKSPACE}" ]] || { echo "ERROR: target workspace directory does not exist: ${WORKSPACE}" >&2; exit 1; }
[[ -f "${DIRECTION_SPEC}" ]] || { echo "ERROR: direction spec not found: ${DIRECTION_SPEC}" >&2; exit 1; }
[[ -f "${RESEARCH_SPEC}" ]] || { echo "ERROR: research spec not found: ${RESEARCH_SPEC}" >&2; exit 1; }

python3 - "${WORKSPACE}" "${SCOPE}" "${ACTOR}" "${DIRECTION_SPEC}" "${RESEARCH_SPEC}" "${DRY_RUN}" "${REPO_ROOT}" <<'PYEOF'
import datetime
import hashlib
import json
import os
import subprocess
import sys
import tempfile

workspace, scope, actor, direction_spec_path, research_spec_path, dry_run_str, repo_root = sys.argv[1:8]
dry_run = dry_run_str == "1"


def run_mneme(args):
    cmd = ["mneme"] + args
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(
            f"Command failed ({proc.returncode}): {' '.join(cmd)}\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    return json.loads(proc.stdout)


def get_snapshot():
    return run_mneme(["workspace", "snapshot", workspace])


def get_metadata():
    return run_mneme(["direction", "metadata", workspace, "--scope", scope, "--actor", actor])


def resolve_document(snapshot, logical_path_suffix, expected_source_digest):
    doc_records = [
        r for r in snapshot.get("records", [])
        if r.get("kind") == "document" and r.get("scope") == scope
    ]
    # Search newest-first for speed.
    doc_records.sort(key=lambda r: r.get("recordedOrder", 0), reverse=True)
    for rec in doc_records:
        rid = rec["recordId"]
        preview = run_mneme(["document", "preview", workspace, rid])
        path = preview.get("path") or ""
        digest = preview.get("sourceDigest") or ""
        if path.endswith(logical_path_suffix) or (expected_source_digest and digest == expected_source_digest):
            canonical_path = os.path.join(repo_root, "docs", "vault", logical_path_suffix)
            working_path = os.path.join(workspace, "working", path)
            if expected_source_digest and digest != expected_source_digest:
                # Allow entity-bound revisions (`mneme document bind --publish`) whose content
                # differs only by header lines, verified via exact passage-byte matching below.
                if not (os.path.isfile(canonical_path) and os.path.isfile(working_path)):
                    raise RuntimeError(
                        f"Document {path} ({rid}) sourceDigest mismatch: got {digest}, expected {expected_source_digest}"
                    )
            return {
                "record": rec["recordId"],
                "revision": rec["revisionId"],
                "digest": rec["fullDigest"],
                "path": path,
                "source": preview["source"],
                "source_revision": preview["sourceRevision"],
                "source_digest": digest,
                "canonical_path": canonical_path if os.path.isfile(canonical_path) else None,
                "working_path": working_path if os.path.isfile(working_path) else None,
                "digest_matched": (not expected_source_digest) or (digest == expected_source_digest),
            }
    raise RuntimeError(
        f"Required document '{logical_path_suffix}' (digest={expected_source_digest}) "
        f"not found in workspace '{workspace}' under scope '{scope}'. "
        f"Import docs/vault/{logical_path_suffix} first."
    )


def citation_uri(c):
    return (
        f"mneme-passage:{c['document']}/{c['document_revision']}/{c['workspace_revision']}/"
        f"{c['source']}/{c['source_revision']}/{c['content_digest']}/{c['start']}/{c['end']}/"
        f"{c['quote_digest']}/{c['representation']}"
    )


with open(research_spec_path, "r", encoding="utf-8") as f:
    research_spec = json.load(f)
with open(direction_spec_path, "r", encoding="utf-8") as f:
    direction_spec = json.load(f)

snapshot = get_snapshot()

# 1. Resolve all source documents required by the research spec.
resolved_docs = {}
for alias, doc_meta in research_spec["source_documents"].items():
    resolved_docs[alias] = resolve_document(
        snapshot,
        doc_meta["logical_path_suffix"],
        doc_meta.get("source_digest"),
    )

# Build concrete research proposal (without passages; passages are attached via select+attach).
tpl = research_spec["proposal_template"]
concrete_attempts = []
for att in tpl["attempts"]:
    concrete_attempts.append({
        "id": att["id"],
        "alternative": att["alternative"],
        "setup": att["setup"],
        "sources": [
            {"record": resolved_docs[a]["record"], "revision": resolved_docs[a]["revision"]}
            for a in att.get("source_aliases", [])
        ],
        "artifacts": [
            {"record": resolved_docs[a]["record"], "revision": resolved_docs[a]["revision"]}
            for a in att.get("artifact_aliases", [])
        ],
        "outcome": att["outcome"],
        "observation": att["observation"],
        "unavailable": att.get("unavailable", []),
    })

proposal = {
    "version": tpl["version"],
    "question": tpl["question"],
    "interpretation": tpl["interpretation"],
    "unresolved": tpl["unresolved"],
    "alternatives": tpl["alternatives"],
    "assumptions": tpl["assumptions"],
    "attempts": concrete_attempts,
    "decisions": tpl["decisions"],
    "work": tpl["work"],
    "links": tpl["links"],
    "passages": [],
    "adrs": tpl.get("adrs", []),
}

research_id = research_spec["id"]
direction_id = direction_spec["id"]

if dry_run:
    print(json.dumps({
        "dry_run": True,
        "workspace": workspace,
        "scope": scope,
        "actor": actor,
        "resolved_documents": resolved_docs,
        "research_id": research_id,
        "direction_id": direction_id,
        "planned_passages": len(research_spec["passage_selections"]),
    }, indent=2))
    sys.exit(0)

with tempfile.TemporaryDirectory(prefix="mneme-sync-dir-") as tmpdir:
    # 2. Sync research investigation (create if absent).
    res_list = run_mneme(["research", "list", workspace, "--scope", scope, "--actor", actor, "--limit", "32"])
    existing_research = next(
        (e for e in res_list.get("entries", []) if e["pin"]["record"] == research_id),
        None,
    )
    research_action = "unchanged"
    if existing_research is None:
        meta = get_metadata()
        edit_payload = {
            "id": research_id,
            "base": meta["base"],
            "generation": meta["generation"],
            "expected": None,
            "operation_key": f"{research_spec['operation_key_base']}-init",
            "proposal": proposal,
        }
        edit_path = os.path.join(tmpdir, "research_init_edit.json")
        with open(edit_path, "w", encoding="utf-8") as f:
            json.dump(edit_payload, f, indent=2)
        run_mneme(["research", "put", workspace, "--scope", scope, "--actor", actor, edit_path])
        research_action = "created"

    # 3. Select + attach each revision-pinned passage (idempotent per (document, start, end, target, relation)).
    attached_count = 0
    for idx, psel in enumerate(research_spec["passage_selections"], start=1):
        doc_info = resolved_docs[psel["document_alias"]]
        p_start = psel["start"]
        p_end = psel["end"]
        if not doc_info["digest_matched"]:
            with open(doc_info["canonical_path"], "rb") as f:
                needle = f.read()[p_start:p_end]
            with open(doc_info["working_path"], "rb") as f:
                haystack = f.read()
            first = haystack.find(needle)
            if first < 0 or haystack.find(needle, first + 1) >= 0:
                raise RuntimeError(
                    f"Passage '{psel['label']}' could not be uniquely relocated in bound document {doc_info['path']}"
                )
            p_start = first
            p_end = first + len(needle)
        shown = run_mneme(["research", "show", workspace, "--scope", scope, "--actor", actor, research_id])
        existing_passages = shown.get("data", {}).get("passages", [])
        already_attached = any(
            p.get("target") == psel["target"]
            and p.get("relation") == psel["relation"]
            and p.get("citation", {}).get("document") == doc_info["record"]
            and p.get("citation", {}).get("start") == p_start
            and p.get("citation", {}).get("end") == p_end
            for p in existing_passages
        )
        if already_attached:
            continue

        # Prepare fresh CAS edit so edit.base and select.workspace_revision match identically.
        prep_edit = run_mneme([
            "research", "prepare", workspace,
            "--scope", scope, "--actor", actor,
            "--id", research_id,
        ])
        prep_edit_path = os.path.join(tmpdir, f"research_prep_{idx}.json")
        with open(prep_edit_path, "w", encoding="utf-8") as f:
            json.dump(prep_edit, f, indent=2)

        view_name = f"cli-sync-{psel['label']}"
        select_req = {
            "document": doc_info["record"],
            "view": view_name,
            "view_generation": 1,
            "workspace_revision": prep_edit["base"],
            "generation": prep_edit["generation"],
            "start": p_start,
            "end": p_end,
        }
        select_req_path = os.path.join(tmpdir, f"select_req_{idx}.json")
        with open(select_req_path, "w", encoding="utf-8") as f:
            json.dump(select_req, f, indent=2)

        selection = run_mneme([
            "research", "select", workspace,
            "--scope", scope, "--actor", actor,
            select_req_path,
        ])
        selection_path = os.path.join(tmpdir, f"selection_{idx}.json")
        with open(selection_path, "w", encoding="utf-8") as f:
            json.dump(selection, f, indent=2)

        run_mneme([
            "research", "attach", workspace,
            "--scope", scope, "--actor", actor,
            "--edit", prep_edit_path,
            "--selection", selection_path,
            "--view", view_name,
            "--view-generation", "1",
            "--target", psel["target"],
            "--interpretation", psel["interpretation"],
            "--relation", psel["relation"],
        ])
        attached_count += 1
        if research_action == "unchanged":
            research_action = "attached_passages"

    # Verify research list, show, and open for all attached passages.
    final_res_list = run_mneme(["research", "list", workspace, "--scope", scope, "--actor", actor, "--limit", "32"])
    final_res_show = run_mneme(["research", "show", workspace, "--scope", scope, "--actor", actor, research_id])
    verified_passages = []
    for p in final_res_show.get("data", {}).get("passages", []):
        uri = citation_uri(p["citation"])
        opened = run_mneme(["research", "open", workspace, "--scope", scope, "--actor", actor, uri])
        verified_passages.append({
            "attachment_id": p["id"],
            "target": p["target"],
            "relation": p["relation"],
            "uri": uri,
            "quote_bytes": len(opened["quote"].encode("utf-8")),
            "start": p["citation"]["start"],
            "end": p["citation"]["end"],
        })

    # 4. Sync versioned direction handoff profile pinning live document + research investigation.
    snapshot = get_snapshot()
    records_by_id = {
        r["recordId"]: r
        for r in snapshot.get("records", [])
        if r.get("scope") == scope
    }

    resolved_refs = []
    for rspec in direction_spec["reference_specs"]:
        if rspec["kind"] == "document":
            d = resolve_document(snapshot, rspec["logical_path_suffix"], rspec.get("source_digest"))
            pin = {"record": d["record"], "revision": d["revision"], "digest": d["digest"]}
        else:
            rec = records_by_id.get(rspec["record_id"])
            if rec is None:
                raise RuntimeError(f"Referenced record {rspec['record_id']} not found in scope {scope}")
            pin = {
                "record": rec["recordId"],
                "revision": rec["revisionId"],
                "digest": rec["fullDigest"],
            }
        resolved_refs.append({"role": rspec["role"], "pin": pin})

    validity_pins = [r["pin"] for r in resolved_refs]
    ptpl = direction_spec["profile_template"]
    questions = []
    for q in ptpl.get("questions", []):
        q_copy = dict(q)
        q_copy["validity"] = validity_pins
        questions.append(q_copy)

    profile = {
        "version": ptpl["version"],
        "objective": ptpl["objective"],
        "interpretation": ptpl["interpretation"],
        "change_reason": ptpl["change_reason"],
        "references": resolved_refs,
        "questions": questions,
        "delegation": ptpl.get("delegation"),
    }

    dir_list = run_mneme(["direction", "list", workspace, "--scope", scope, "--actor", actor, "--limit", "32"])
    existing_dir = next(
        (p for p in dir_list.get("profiles", []) if p["pin"]["record"] == direction_id),
        None,
    )

    direction_action = "unchanged"
    if existing_dir is None or existing_dir["profile"] != profile:
        meta = get_metadata()
        canonical_profile_hash = hashlib.sha256(
            json.dumps(profile, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()[:12]
        if existing_dir is None:
            expected_pin = None
            op_key = direction_spec["operation_key"]
            direction_action = "created"
        else:
            expected_pin = existing_dir["pin"]
            op_key = f"{direction_spec['operation_key']}-rev-{canonical_profile_hash}"
            direction_action = "updated"

        save_req = {
            "id": direction_id,
            "expected": expected_pin,
            "base": meta["base"],
            "generation": meta["generation"],
            "operation_key": op_key,
            "profile": profile,
        }
        save_req_path = os.path.join(tmpdir, "direction_save.json")
        with open(save_req_path, "w", encoding="utf-8") as f:
            json.dump(save_req, f, indent=2)
        run_mneme(["direction", "save", workspace, "--scope", scope, "--actor", actor, save_req_path])

    # 5. Verify direction list, history, and context.
    final_dir_list = run_mneme(["direction", "list", workspace, "--scope", scope, "--actor", actor, "--limit", "32"])
    final_dir_hist = run_mneme(["direction", "history", workspace, "--scope", scope, "--actor", actor, direction_id])
    current_dir_entry = next(
        p for p in final_dir_list["profiles"] if p["pin"]["record"] == direction_id
    )

    qtpl = dict(direction_spec["context_query_template"])
    qtpl["direction"] = direction_id
    qtpl["at"] = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    query_path = os.path.join(tmpdir, "direction_context_query.json")
    with open(query_path, "w", encoding="utf-8") as f:
        json.dump(qtpl, f, indent=2)
    final_dir_context = run_mneme(["direction", "context", workspace, "--scope", scope, "--actor", actor, query_path])

    summary = {
        "status": "OK",
        "workspace": workspace,
        "scope": scope,
        "actor": actor,
        "workspace_revision": final_dir_list["workspace"],
        "eligibility_generation": final_dir_list["generation"],
        "research": {
            "action": research_action,
            "newly_attached_passages": attached_count,
            "total_investigations_in_scope": final_res_list["total"],
            "pin": final_res_show["pin"],
            "verified_passages": verified_passages,
        },
        "direction": {
            "action": direction_action,
            "total_profiles_in_scope": len(final_dir_list["profiles"]),
            "pin": current_dir_entry["pin"],
            "history_revisions": len(final_dir_hist),
            "context_selected_items_count": len(final_dir_context.get("selected", {}).get("items", [])),
            "context_questions_count": len(final_dir_context.get("questions", [])),
            "context_semantic_identity": final_dir_context.get("semantic_identity"),
            "context_serialized_bytes": final_dir_context.get("serialized_bytes"),
            "context_selected_direction": final_dir_context.get("direction"),
        },
    }
    print(json.dumps(summary, indent=2))
PYEOF
