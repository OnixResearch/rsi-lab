#!/usr/bin/env python3
"""Deterministic fetcher and SHA-256 manifest builder for Wave H1 external benchmarks.

Downloads the official EvalPlus HumanEval+ release (`evalplus/humanevalplus_release`
v0.1.10 `HumanEvalPlus.jsonl.gz`), verifies its pinned SHA-256 digest, materializes
normalized JSONL files with lossless type-tagged SHA-256 output digests under
`runs/benchmarks/external/` (gitignored), and writes a compact SHA-256-pinned
manifest JSON suitable for committing.

Zero host-local paths or IPs are written into the manifest.
"""

from __future__ import annotations

import argparse
import ast
import copy
import gzip
import hashlib
import json
import pickle
import sys
import urllib.request
from pathlib import Path
from typing import Any

MANIFEST_FORMAT = "rwkv-clm-h1-external-benchmark-manifest/1"
SOURCE_REPO = "evalplus/humanevalplus_release"
RELEASE_TAG = "v0.1.10"
SOURCE_URL = (
    "https://github.com/evalplus/humanevalplus_release/releases/download/"
    "v0.1.10/HumanEvalPlus.jsonl.gz"
)
PINNED_ARCHIVE_SHA256 = (
    "272720b90ac375502c8ed23cd791c2a93dfb22a911641a494da74a426c09f101"
)
HARD_SLICE_SIZE = 48
DEFAULT_OUT_DIR = Path("runs/benchmarks/external")
DEFAULT_MANIFEST_PATH = Path("configs/benchmarks/h1_humaneval_plus_manifest.json")

# Excluded from the exact-equality Hard-48 slice because its specification allows
# non-unique polynomial roots and uses an approximate residual tolerance (`atol > 0`).
HARD_SLICE_EXCLUDED_IDS = {"HumanEval/32"}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def canonicalize_value(val: Any) -> Any:
    """Normalize dict key order and -0.0 floats while keeping fast C-pickle serialization."""
    t = type(val)
    if t is float:
        return 0.0 if val == 0.0 else val
    if t is dict:
        return {
            k: canonicalize_value(v)
            for k, v in sorted(
                val.items(), key=lambda kv: (type(kv[0]).__name__, str(kv[0]))
            )
        }
    return val


def canonical_value_digest(val: Any) -> str:
    """Return 128-bit hex digest (32 hex chars) of a type-strict Python value."""
    raw = pickle.dumps(canonicalize_value(val), protocol=4)
    return hashlib.sha256(raw).hexdigest()[:32]


def compute_structural_complexity(prompt: str, canonical_solution: str) -> dict[str, int]:
    full_code = prompt + canonical_solution
    tree = ast.parse(full_code)
    ast_nodes = sum(1 for _ in ast.walk(tree))
    control_branches = sum(
        1
        for node in ast.walk(tree)
        if isinstance(node, (ast.If, ast.For, ast.While, ast.Try, ast.IfExp))
    )
    sol_lines = len(
        [
            line
            for line in canonical_solution.splitlines()
            if line.strip() and not line.strip().startswith("#")
        ]
    )
    score = ast_nodes + 8 * control_branches + 4 * sol_lines
    return {
        "complexity_score": score,
        "ast_nodes": ast_nodes,
        "control_branches": control_branches,
        "solution_lines": sol_lines,
    }


def extract_prompt_prefix_before_entry(prompt: str, entry_point: str) -> str:
    """Extract imports and helper definitions that precede `def <entry_point>(`."""
    marker = f"def {entry_point}("
    idx = prompt.find(marker)
    if idx < 0:
        return ""
    return prompt[:idx]


def materialize_row(raw: dict[str, Any], complexity: dict[str, int]) -> dict[str, Any]:
    ns: dict[str, Any] = {}
    exec(raw["prompt"] + raw["canonical_solution"], ns)  # noqa: S102
    fn = ns[raw["entry_point"]]

    atol = float(raw.get("atol", 0.0))
    base_inputs = raw["base_input"]
    plus_inputs = raw["plus_input"]

    base_outs = [fn(*copy.deepcopy(inp)) for inp in base_inputs]
    plus_outs = [fn(*copy.deepcopy(inp)) for inp in plus_inputs]

    base_digests = [canonical_value_digest(out) for out in base_outs]
    plus_digests = [canonical_value_digest(out) for out in plus_outs]

    base_floats = [float(out) for out in base_outs] if atol > 0.0 else []
    plus_floats = [float(out) for out in plus_outs] if atol > 0.0 else []

    return {
        "task_id": raw["task_id"],
        "entry_point": raw["entry_point"],
        "prompt": raw["prompt"],
        "prompt_prefix": extract_prompt_prefix_before_entry(
            raw["prompt"], raw["entry_point"]
        ),
        "canonical_solution": raw["canonical_solution"],
        "test": raw["test"],
        "atol": atol,
        "base_input": base_inputs,
        "base_expected_digests": base_digests,
        "base_expected_floats": base_floats,
        "plus_input": plus_inputs,
        "plus_expected_digests": plus_digests,
        "plus_expected_floats": plus_floats,
        "complexity_score": complexity["complexity_score"],
        "ast_nodes": complexity["ast_nodes"],
        "control_branches": complexity["control_branches"],
        "solution_lines": complexity["solution_lines"],
    }


def download_archive(archive_path: Path, source_url: str) -> str:
    archive_path.parent.mkdir(parents=True, exist_ok=True)
    if archive_path.exists():
        digest = sha256_file(archive_path)
        if digest == PINNED_ARCHIVE_SHA256:
            return digest
        raise RuntimeError(
            f"Cached archive digest mismatch: got {digest}, expected {PINNED_ARCHIVE_SHA256}"
        )

    tmp_path = archive_path.with_suffix(".gz.part")
    req = urllib.request.Request(
        source_url,
        headers={"User-Agent": "rsi-lab-h1-benchmark-fetcher/1.0"},
    )
    with urllib.request.urlopen(req, timeout=60) as resp, tmp_path.open("wb") as out:
        while True:
            chunk = resp.read(1 << 16)
            if not chunk:
                break
            out.write(chunk)
    digest = sha256_file(tmp_path)
    if digest != PINNED_ARCHIVE_SHA256:
        tmp_path.unlink(missing_ok=True)
        raise RuntimeError(
            f"Downloaded archive digest mismatch: got {digest}, expected {PINNED_ARCHIVE_SHA256}"
        )
    tmp_path.replace(archive_path)
    return digest


def load_raw_rows(archive_path: Path) -> list[dict[str, Any]]:
    with gzip.open(archive_path, "rt", encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    if len(rows) != 164:
        raise RuntimeError(f"Expected 164 HumanEval+ rows, found {len(rows)}")
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n")
    return sha256_file(path)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Fetch and pin official EvalPlus HumanEval+ benchmarks for Wave H1."
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help="Directory for gitignored raw archive and materialized JSONL files.",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=DEFAULT_MANIFEST_PATH,
        help="Output path for the compact SHA-256-pinned manifest JSON.",
    )
    parser.add_argument(
        "--source-url",
        default=SOURCE_URL,
        help="Official EvalPlus HumanEvalPlus.jsonl.gz release URL.",
    )
    parser.add_argument(
        "--full-humaneval-plus",
        action="store_true",
        help="Also materialize the complete 164-problem HumanEval+ JSONL.",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Verify local files against the pinned manifest without downloading.",
    )
    args = parser.parse_args()

    archive_path = args.out_dir / "HumanEvalPlus.jsonl.gz"
    hard48_path = args.out_dir / "humaneval_plus_hard48.jsonl"
    full164_path = args.out_dir / "humaneval_plus_full164.jsonl"

    if args.verify_only:
        manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
        actual_archive = sha256_file(archive_path)
        actual_hard48 = sha256_file(hard48_path)
        if actual_archive != manifest["archive_sha256"]:
            raise RuntimeError(
                f"Archive SHA-256 mismatch: {actual_archive} != {manifest['archive_sha256']}"
            )
        if actual_hard48 != manifest["hard48_jsonl_sha256"]:
            raise RuntimeError(
                f"Hard-48 JSONL SHA-256 mismatch: {actual_hard48} != {manifest['hard48_jsonl_sha256']}"
            )
        if args.full_humaneval_plus and manifest.get("full164_jsonl_sha256"):
            actual_full164 = sha256_file(full164_path)
            if actual_full164 != manifest["full164_jsonl_sha256"]:
                raise RuntimeError(
                    f"Full-164 JSONL SHA-256 mismatch: {actual_full164} != {manifest['full164_jsonl_sha256']}"
                )
        print(
            json.dumps(
                {
                    "status": "verified",
                    "archive_sha256": actual_archive,
                    "hard48_jsonl_sha256": actual_hard48,
                    "hard48_count": len(manifest["hard48_tasks"]),
                },
                indent=2,
            )
        )
        return 0

    archive_sha256 = download_archive(archive_path, args.source_url)
    raw_rows = load_raw_rows(archive_path)

    ranked: list[tuple[int, str, dict[str, Any], dict[str, int]]] = []
    for raw in raw_rows:
        comp = compute_structural_complexity(raw["prompt"], raw["canonical_solution"])
        if (
            raw["task_id"] not in HARD_SLICE_EXCLUDED_IDS
            and float(raw.get("atol", 0.0)) == 0.0
            and (len(raw["base_input"]) + len(raw["plus_input"])) >= 10
        ):
            ranked.append((comp["complexity_score"], raw["task_id"], raw, comp))

    ranked.sort(key=lambda item: (-item[0], item[1]))
    selected = ranked[:HARD_SLICE_SIZE]
    if len(selected) != HARD_SLICE_SIZE:
        raise RuntimeError(
            f"Expected {HARD_SLICE_SIZE} hard problems, found {len(selected)}"
        )

    hard48_rows = [materialize_row(raw, comp) for _, _, raw, comp in selected]
    hard48_sha256 = write_jsonl(hard48_path, hard48_rows)

    full164_sha256: str | None = None
    if args.full_humaneval_plus:
        full_rows = [
            materialize_row(
                raw,
                compute_structural_complexity(raw["prompt"], raw["canonical_solution"]),
            )
            for raw in raw_rows
        ]
        full164_sha256 = write_jsonl(full164_path, full_rows)

    hard48_meta = [
        {
            "task_id": row["task_id"],
            "entry_point": row["entry_point"],
            "complexity_score": row["complexity_score"],
            "ast_nodes": row["ast_nodes"],
            "control_branches": row["control_branches"],
            "solution_lines": row["solution_lines"],
            "base_tests": len(row["base_input"]),
            "plus_tests": len(row["plus_input"]),
        }
        for row in hard48_rows
    ]

    manifest = {
        "format": MANIFEST_FORMAT,
        "source_repo": SOURCE_REPO,
        "release_tag": RELEASE_TAG,
        "source_url": args.source_url,
        "archive_filename": "HumanEvalPlus.jsonl.gz",
        "archive_sha256": archive_sha256,
        "total_upstream_tasks": len(raw_rows),
        "hard48_filename": "humaneval_plus_hard48.jsonl",
        "hard48_jsonl_sha256": hard48_sha256,
        "hard48_count": len(hard48_rows),
        "hard48_total_base_tests": sum(m["base_tests"] for m in hard48_meta),
        "hard48_total_plus_tests": sum(m["plus_tests"] for m in hard48_meta),
        "full164_filename": "humaneval_plus_full164.jsonl",
        "full164_jsonl_sha256": full164_sha256,
        "selection_rule": {
            "formula": "ast_nodes + 8 * control_branches + 4 * solution_lines",
            "tie_breaker": "task_id_asc",
            "min_total_tests": 10,
            "require_exact_atol_zero": True,
            "excluded_task_ids": sorted(HARD_SLICE_EXCLUDED_IDS),
        },
        "hard48_tasks": hard48_meta,
    }

    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "status": "ok",
                "archive_sha256": archive_sha256,
                "hard48_jsonl_sha256": hard48_sha256,
                "hard48_count": len(hard48_rows),
                "hard48_total_tests": manifest["hard48_total_base_tests"]
                + manifest["hard48_total_plus_tests"],
                "full164_jsonl_sha256": full164_sha256,
                "manifest_sha256": sha256_file(args.manifest),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
