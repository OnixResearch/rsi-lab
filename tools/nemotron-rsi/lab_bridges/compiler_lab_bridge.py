#!/usr/bin/env python3
"""Python bridge to `OnixResearch/compiler-lab` (`noble-ssa-score` & `noble-ssa-diff`).

Invokes the compiled pure-Rust `compiler-lab` binary to tie Cranelift codegen
quality and 4-way differential fuzzing directly into `rsi-lab`'s `noble-ssa/0`
autonomous RSI loop:

1. `score_noble_ssa`: Parses & SSA-validates a `noble-ssa/0` candidate, lowers
   it to Cranelift IR, runs 4-way differential verification (pure BV64
   reference interpreter vs Cranelift IR interpreter vs Cranelift JIT `none`
   vs Cranelift JIT `speed`/`speed_and_size`) across 128 deterministic BV64
   vectors (or explicit vectors), computes static SSA + lowered Cranelift
   instruction/byte cost, compares semantic equivalence & cost-reduction ratio
   against an optional baseline, and emits a SHA-256-sealed receipt.
2. `diff_noble_ssa_corpus`: Runs batch neural differential fuzzing and cost
   ranking across high-temperature Nemotron `noble-ssa/0` syntheses, raising
   structured `NeuralFuzzDiscrepancy` findings on any Cranelift disagreement.
3. `fuzz_nemotron_dev_seed_corpus`: Extracts `noble-ssa/0` functions strictly
   from DEV seed records (`dev_bootstrap.jsonl`, never inspecting EVAL) and
   sweeps them through `compiler-lab noble-ssa-diff`.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from typing import Any, Mapping, Sequence

_THIS_DIR = Path(__file__).resolve().parent
_NEMOTRON_RSI_DIR = _THIS_DIR.parent
_DEFAULT_COMPILER_LAB_REPO = Path("/workspace/git/OnixResearch/compiler-lab")
_DEFAULT_DEV_SEED_PATH = _NEMOTRON_RSI_DIR / "swarm_comm" / "seed_data" / "dev_bootstrap.jsonl"
_DEFAULT_BV64_SEED = 0x5531_7950_ED01_2026
_FORBIDDEN_HOST_MARKERS = ("/home/", "/Users/", "/root/", "/nix/store/")

_RE_NSSA_BLOCK = re.compile(
    r"(fn\s+[A-Za-z_][A-Za-z0-9_]*\s*\([^)]*\)\s*->\s*i64\s*\{[\s\S]*?\n\})",
    re.MULTILINE,
)


class CompilerLabError(RuntimeError):
    """Raised when `compiler-lab` fails closed on reject or discrepancy."""

    def __init__(self, message: str, result: Any) -> None:
        super().__init__(message)
        self.result = result


@dataclass(frozen=True)
class NeuralFuzzDiscrepancy:
    """Structured compiler discrepancy finding caught by neural fuzzing."""

    discrepancy_id: str
    candidate_id: str
    kind: str
    vector_index: int | None
    inputs: tuple[int, ...]
    reference_output: int | None
    backend_name: str
    backend_output: int | None
    alpha_ssa_sha256: str
    clif_blake3: str
    machine_code_blake3: str | None
    detail: str

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> NeuralFuzzDiscrepancy:
        vec_idx = raw.get("vector_index")
        ref_out = raw.get("reference_output")
        back_out = raw.get("backend_output")
        mc_hash = raw.get("machine_code_blake3")
        return cls(
            discrepancy_id=str(raw.get("discrepancy_id", "")),
            candidate_id=str(raw.get("candidate_id", "")),
            kind=str(raw.get("kind", "")),
            vector_index=int(vec_idx) if vec_idx is not None else None,
            inputs=tuple(int(x) for x in raw.get("inputs", ())),
            reference_output=int(ref_out) if ref_out is not None else None,
            backend_name=str(raw.get("backend_name", "")),
            backend_output=int(back_out) if back_out is not None else None,
            alpha_ssa_sha256=str(raw.get("alpha_ssa_sha256", "")),
            clif_blake3=str(raw.get("clif_blake3", "")),
            machine_code_blake3=str(mc_hash) if mc_hash is not None else None,
            detail=str(raw.get("detail", "")),
        )


@dataclass(frozen=True)
class CompilerLabScoreResult:
    """Structured receipt from `compiler-lab noble-ssa-score`."""

    ok: bool
    verdict: str
    err_code: str
    detail: str
    returncode: int
    complete_marker_exists: bool
    receipt_sha256: str
    receipt_seal_verified: bool
    candidate_id: str
    function_name: str | None
    param_count: int | None
    alpha_ssa_sha256: str | None
    vectors_evaluated: int
    ssa_op_count: int | None
    ssa_live_op_count: int | None
    ssa_dead_op_count: int | None
    ssa_critical_path_depth: int | None
    ssa_weighted_cost: int | None
    clif_inst_count: int | None
    machine_code_bytes_none: int | None
    machine_code_bytes_opt: int | None
    machine_inst_count_none: int | None
    machine_inst_count_opt: int | None
    composite_cost: float | None
    jit_executed: bool | None
    semantic_equivalent: bool | None
    composite_cost_reduction_ratio: float | None
    cost_reduction_pct: float | None
    strictly_better_cost: bool | None
    discrepancy_count: int
    discrepancies: tuple[NeuralFuzzDiscrepancy, ...]
    baseline_comparison: dict[str, Any] | None
    out_dir: str
    binary_path: str
    receipt: dict[str, Any] = field(default_factory=dict)
    stdout: str = ""
    stderr: str = ""

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "verdict": self.verdict,
            "err_code": self.err_code,
            "detail": self.detail,
            "returncode": self.returncode,
            "complete_marker_exists": self.complete_marker_exists,
            "receipt_sha256": self.receipt_sha256,
            "receipt_seal_verified": self.receipt_seal_verified,
            "candidate_id": self.candidate_id,
            "function_name": self.function_name,
            "param_count": self.param_count,
            "alpha_ssa_sha256": self.alpha_ssa_sha256,
            "vectors_evaluated": self.vectors_evaluated,
            "ssa_op_count": self.ssa_op_count,
            "ssa_critical_path_depth": self.ssa_critical_path_depth,
            "clif_inst_count": self.clif_inst_count,
            "machine_code_bytes_opt": self.machine_code_bytes_opt,
            "machine_inst_count_opt": self.machine_inst_count_opt,
            "composite_cost": self.composite_cost,
            "jit_executed": self.jit_executed,
            "semantic_equivalent": self.semantic_equivalent,
            "composite_cost_reduction_ratio": self.composite_cost_reduction_ratio,
            "cost_reduction_pct": self.cost_reduction_pct,
            "strictly_better_cost": self.strictly_better_cost,
            "discrepancy_count": self.discrepancy_count,
        }


@dataclass(frozen=True)
class CompilerLabDiffResult:
    """Structured receipt from `compiler-lab noble-ssa-diff`."""

    ok: bool
    verdict: str
    returncode: int
    complete_marker_exists: bool
    receipt_sha256: str
    receipt_seal_verified: bool
    total_candidates: int
    valid_ssa_count: int
    parse_error_count: int
    baseline_compared_count: int
    baseline_equivalent_count: int
    baseline_mismatch_count: int
    improved_cost_count: int
    discrepancy_count: int
    mean_cost_reduction_ratio: float | None
    best_cost_reduction_ratio: float | None
    best_candidate_id: str | None
    discrepancies: tuple[NeuralFuzzDiscrepancy, ...]
    per_candidate: list[dict[str, Any]]
    out_dir: str
    binary_path: str
    receipt: dict[str, Any] = field(default_factory=dict)
    stdout: str = ""
    stderr: str = ""

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "verdict": self.verdict,
            "returncode": self.returncode,
            "complete_marker_exists": self.complete_marker_exists,
            "receipt_sha256": self.receipt_sha256,
            "receipt_seal_verified": self.receipt_seal_verified,
            "total_candidates": self.total_candidates,
            "valid_ssa_count": self.valid_ssa_count,
            "parse_error_count": self.parse_error_count,
            "baseline_compared_count": self.baseline_compared_count,
            "baseline_equivalent_count": self.baseline_equivalent_count,
            "baseline_mismatch_count": self.baseline_mismatch_count,
            "improved_cost_count": self.improved_cost_count,
            "discrepancy_count": self.discrepancy_count,
            "mean_cost_reduction_ratio": self.mean_cost_reduction_ratio,
            "best_cost_reduction_ratio": self.best_cost_reduction_ratio,
            "best_candidate_id": self.best_candidate_id,
        }


def find_compiler_lab_bin(explicit_bin: str | Path | None = None) -> Path:
    """Locate the compiled `compiler-lab` binary deterministically."""
    if explicit_bin is not None:
        cand = Path(explicit_bin)
        if cand.is_file() and os.access(cand, os.X_OK):
            return cand.resolve()
        raise FileNotFoundError(f"Explicit compiler-lab binary not executable: {cand}")

    candidates: list[Path] = []
    env_bin = os.environ.get("COMPILER_LAB_BIN")
    if env_bin:
        candidates.append(Path(env_bin))
    cargo_target = os.environ.get("CARGO_TARGET_DIR")
    if cargo_target:
        candidates.append(Path(cargo_target) / "release" / "compiler-lab")
        candidates.append(Path(cargo_target) / "debug" / "compiler-lab")
    candidates.append(_DEFAULT_COMPILER_LAB_REPO / "target" / "release" / "compiler-lab")
    candidates.append(_DEFAULT_COMPILER_LAB_REPO / "target" / "debug" / "compiler-lab")
    candidates.append(Path.home() / ".cargo-target" / "release" / "compiler-lab")
    candidates.append(Path.home() / ".cargo-target" / "debug" / "compiler-lab")
    which_bin = shutil.which("compiler-lab")
    if which_bin:
        candidates.append(Path(which_bin))

    for cand in candidates:
        if cand.is_file() and os.access(cand, os.X_OK):
            return cand.resolve()

    raise FileNotFoundError(
        "Unable to locate executable `compiler-lab` binary. Build it in "
        f"{_DEFAULT_COMPILER_LAB_REPO} via `cargo build --release --locked` "
        "or set COMPILER_LAB_BIN."
    )


def verify_compiler_lab_receipt_seal(receipt_or_path: Path | str) -> bool:
    """Independently recompute and verify the SHA-256 seal on a receipt."""
    if isinstance(receipt_or_path, Path):
        raw = receipt_or_path.read_text(encoding="utf-8")
    elif "\n" not in receipt_or_path and not receipt_or_path.lstrip().startswith("{"):
        raw = Path(receipt_or_path).read_text(encoding="utf-8")
    else:
        raw = receipt_or_path
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        return False
    expected_sha = parsed.get("receipt_sha256")
    if not isinstance(expected_sha, str) or len(expected_sha) != 64:
        return False
    marker = f',"receipt_sha256":"{expected_sha}"}}'
    stripped = raw.rstrip("\n")
    if not stripped.endswith(marker):
        return False
    body = stripped[: -len(marker)] + "}"
    actual_sha = hashlib.sha256(body.encode("utf-8")).hexdigest()
    return actual_sha == expected_sha


def _opt_int(mapping: Mapping[str, Any] | None, key: str) -> int | None:
    if not mapping or mapping.get(key) is None:
        return None
    return int(mapping[key])


def _opt_float(mapping: Mapping[str, Any] | None, key: str) -> float | None:
    if not mapping or mapping.get(key) is None:
        return None
    return float(mapping[key])


def _opt_bool(mapping: Mapping[str, Any] | None, key: str) -> bool | None:
    if not mapping or mapping.get(key) is None:
        return None
    return bool(mapping[key])


def score_noble_ssa(
    candidate_ssa: str,
    *,
    baseline_ssa: str | None = None,
    vectors: Sequence[Sequence[int]] | None = None,
    candidate_id: str = "candidate",
    seed: int = _DEFAULT_BV64_SEED,
    n_public: int = 3,
    n_hidden: int = 125,
    opt_level: str = "speed",
    regalloc_checker: bool = False,
    inject_fault_control: bool = False,
    out_dir: str | Path | None = None,
    compiler_lab_bin: str | Path | None = None,
    fail_on_reject: bool = False,
    timeout_s: float = 60.0,
) -> CompilerLabScoreResult:
    """Run `compiler-lab noble-ssa-score` on one `noble-ssa/0` candidate."""
    binary = find_compiler_lab_bin(compiler_lab_bin)

    with tempfile.TemporaryDirectory(prefix="compiler-lab-score-") as scratch_str:
        scratch = Path(scratch_str)
        cand_path = scratch / "candidate.nssa"
        cand_path.write_text(candidate_ssa, encoding="utf-8")

        target_out = Path(out_dir) if out_dir is not None else (scratch / "out")

        cmd: list[str] = [
            str(binary),
            "noble-ssa-score",
            "--candidate",
            str(cand_path),
            "--candidate-id",
            candidate_id,
            "--seed",
            str(seed),
            "--n-public",
            str(n_public),
            "--n-hidden",
            str(n_hidden),
            "--opt-level",
            opt_level,
            "--out",
            str(target_out),
        ]
        if baseline_ssa is not None:
            base_path = scratch / "baseline.nssa"
            base_path.write_text(baseline_ssa, encoding="utf-8")
            cmd.extend(["--baseline", str(base_path)])
        if vectors is not None:
            vec_path = scratch / "vectors.json"
            vec_path.write_text(
                json.dumps([[int(v) for v in row] for row in vectors]),
                encoding="utf-8",
            )
            cmd.extend(["--vectors", str(vec_path)])
        if regalloc_checker:
            cmd.append("--regalloc-checker")
        if inject_fault_control:
            cmd.append("--inject-fault-control")

        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )

        receipt_path = target_out / "noble_ssa_receipt.json"
        complete_exists = (target_out / "COMPLETE").is_file()
        receipt: dict[str, Any] = {}
        seal_ok = False
        if receipt_path.is_file():
            raw = receipt_path.read_text(encoding="utf-8")
            receipt = json.loads(raw)
            seal_ok = verify_compiler_lab_receipt_seal(raw)

        verdict = str(receipt.get("verdict", "ERROR"))
        err_code = str(receipt.get("err_code", "E_SSA_PARSE"))
        detail = str(receipt.get("detail", proc.stderr.strip()))
        passed_flag = bool(receipt.get("ok", False))
        ok = (
            proc.returncode == 0
            and passed_flag
            and verdict == "PASS"
            and complete_exists
            and seal_ok
        )

        static_cost = receipt.get("static_cost")
        cranelift_cost = receipt.get("cranelift_cost")
        base_cmp = receipt.get("baseline_comparison")
        discrepancies = tuple(
            NeuralFuzzDiscrepancy.from_dict(d) for d in receipt.get("discrepancies", [])
        )

        result = CompilerLabScoreResult(
            ok=ok,
            verdict=verdict,
            err_code=err_code,
            detail=detail,
            returncode=proc.returncode,
            complete_marker_exists=complete_exists,
            receipt_sha256=str(receipt.get("receipt_sha256", "")),
            receipt_seal_verified=seal_ok,
            candidate_id=str(receipt.get("candidate_id", candidate_id)),
            function_name=receipt.get("function_name"),
            param_count=_opt_int(receipt, "param_count"),
            alpha_ssa_sha256=receipt.get("alpha_ssa_sha256"),
            vectors_evaluated=int(receipt.get("vectors_evaluated", 0)),
            ssa_op_count=_opt_int(static_cost, "ssa_op_count"),
            ssa_live_op_count=_opt_int(static_cost, "ssa_live_op_count"),
            ssa_dead_op_count=_opt_int(static_cost, "ssa_dead_op_count"),
            ssa_critical_path_depth=_opt_int(static_cost, "ssa_critical_path_depth"),
            ssa_weighted_cost=_opt_int(static_cost, "ssa_weighted_cost"),
            clif_inst_count=_opt_int(cranelift_cost, "clif_inst_count"),
            machine_code_bytes_none=_opt_int(cranelift_cost, "machine_code_bytes_none"),
            machine_code_bytes_opt=_opt_int(cranelift_cost, "machine_code_bytes_opt"),
            machine_inst_count_none=_opt_int(cranelift_cost, "machine_inst_count_none"),
            machine_inst_count_opt=_opt_int(cranelift_cost, "machine_inst_count_opt"),
            composite_cost=_opt_float(receipt, "composite_cost"),
            jit_executed=_opt_bool(cranelift_cost, "jit_executed"),
            semantic_equivalent=_opt_bool(base_cmp, "semantic_equivalent"),
            composite_cost_reduction_ratio=_opt_float(
                base_cmp, "composite_cost_reduction_ratio"
            ),
            cost_reduction_pct=_opt_float(base_cmp, "cost_reduction_pct"),
            strictly_better_cost=_opt_bool(base_cmp, "strictly_better_cost"),
            discrepancy_count=int(receipt.get("discrepancy_count", len(discrepancies))),
            discrepancies=discrepancies,
            baseline_comparison=dict(base_cmp) if isinstance(base_cmp, Mapping) else None,
            out_dir=str(target_out) if out_dir is not None else "",
            binary_path=str(binary),
            receipt=receipt,
            stdout=proc.stdout,
            stderr=proc.stderr,
        )

    if fail_on_reject and not result.ok:
        raise CompilerLabError(
            f"compiler-lab noble-ssa-score rejected '{result.candidate_id}' "
            f"(verdict={result.verdict}, err_code={result.err_code}, "
            f"discrepancies={result.discrepancy_count}): {result.detail}",
            result,
        )
    return result


def diff_noble_ssa_corpus(
    records: Sequence[Mapping[str, Any]],
    *,
    seed: int = _DEFAULT_BV64_SEED,
    n_public: int = 3,
    n_hidden: int = 125,
    opt_level: str = "speed",
    regalloc_checker: bool = False,
    strict_all_pass: bool = False,
    inject_fault_control: bool = False,
    out_dir: str | Path | None = None,
    compiler_lab_bin: str | Path | None = None,
    fail_on_discrepancy: bool = False,
    timeout_s: float = 120.0,
) -> CompilerLabDiffResult:
    """Run `compiler-lab noble-ssa-diff` across a batch of `noble-ssa/0` syntheses."""
    binary = find_compiler_lab_bin(compiler_lab_bin)

    with tempfile.TemporaryDirectory(prefix="compiler-lab-diff-") as scratch_str:
        scratch = Path(scratch_str)
        batch_path = scratch / "batch.jsonl"
        with batch_path.open("w", encoding="utf-8") as fh:
            for idx, rec in enumerate(records):
                payload: dict[str, Any] = {
                    "id": str(rec.get("id", f"cand-{idx:04d}")),
                    "candidate_ssa": str(rec["candidate_ssa"]),
                }
                if rec.get("baseline_ssa") is not None:
                    payload["baseline_ssa"] = str(rec["baseline_ssa"])
                if rec.get("vectors") is not None:
                    payload["vectors"] = [[int(v) for v in row] for row in rec["vectors"]]
                fh.write(json.dumps(payload) + "\n")

        target_out = Path(out_dir) if out_dir is not None else (scratch / "out")

        cmd: list[str] = [
            str(binary),
            "noble-ssa-diff",
            "--batch-jsonl",
            str(batch_path),
            "--seed",
            str(seed),
            "--n-public",
            str(n_public),
            "--n-hidden",
            str(n_hidden),
            "--opt-level",
            opt_level,
            "--out",
            str(target_out),
        ]
        if regalloc_checker:
            cmd.append("--regalloc-checker")
        if strict_all_pass:
            cmd.append("--strict-all-pass")
        if inject_fault_control:
            cmd.append("--inject-fault-control")

        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )

        receipt_path = target_out / "noble_ssa_diff_receipt.json"
        complete_exists = (target_out / "COMPLETE").is_file()
        receipt: dict[str, Any] = {}
        seal_ok = False
        if receipt_path.is_file():
            raw = receipt_path.read_text(encoding="utf-8")
            receipt = json.loads(raw)
            seal_ok = verify_compiler_lab_receipt_seal(raw)

        verdict = str(receipt.get("verdict", "ERROR"))
        passed_flag = bool(receipt.get("ok", False))
        ok = (
            proc.returncode == 0
            and passed_flag
            and verdict == "PASS"
            and complete_exists
            and seal_ok
        )
        discrepancies = tuple(
            NeuralFuzzDiscrepancy.from_dict(d) for d in receipt.get("discrepancies", [])
        )

        result = CompilerLabDiffResult(
            ok=ok,
            verdict=verdict,
            returncode=proc.returncode,
            complete_marker_exists=complete_exists,
            receipt_sha256=str(receipt.get("receipt_sha256", "")),
            receipt_seal_verified=seal_ok,
            total_candidates=int(receipt.get("total_candidates", 0)),
            valid_ssa_count=int(receipt.get("valid_ssa_count", 0)),
            parse_error_count=int(receipt.get("parse_error_count", 0)),
            baseline_compared_count=int(receipt.get("baseline_compared_count", 0)),
            baseline_equivalent_count=int(receipt.get("baseline_equivalent_count", 0)),
            baseline_mismatch_count=int(receipt.get("baseline_mismatch_count", 0)),
            improved_cost_count=int(receipt.get("improved_cost_count", 0)),
            discrepancy_count=int(receipt.get("discrepancy_count", len(discrepancies))),
            mean_cost_reduction_ratio=_opt_float(receipt, "mean_cost_reduction_ratio"),
            best_cost_reduction_ratio=_opt_float(receipt, "best_cost_reduction_ratio"),
            best_candidate_id=receipt.get("best_candidate_id"),
            discrepancies=discrepancies,
            per_candidate=list(receipt.get("per_candidate", [])),
            out_dir=str(target_out) if out_dir is not None else "",
            binary_path=str(binary),
            receipt=receipt,
            stdout=proc.stdout,
            stderr=proc.stderr,
        )

    if fail_on_discrepancy and (result.discrepancy_count > 0 or not result.ok):
        raise CompilerLabError(
            f"compiler-lab noble-ssa-diff flagged verdict={result.verdict} "
            f"(discrepancies={result.discrepancy_count}): {result.stderr.strip()}",
            result,
        )
    return result


def extract_dev_seed_ssa_records(
    dev_seed_path: str | Path = _DEFAULT_DEV_SEED_PATH,
    *,
    max_records: int | None = None,
) -> list[dict[str, str]]:
    """Extract `noble-ssa/0` functions strictly from DEV seed JSONL records."""
    path = Path(dev_seed_path)
    extracted: list[dict[str, str]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if max_records is not None and len(extracted) >= max_records:
                break
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            rec_id = str(obj.get("id", f"dev-{len(extracted):04d}"))
            for msg in obj.get("messages", []):
                content = str(msg.get("content", ""))
                m = _RE_NSSA_BLOCK.search(content)
                if m:
                    extracted.append(
                        {
                            "id": rec_id,
                            "candidate_ssa": m.group(1) + "\n",
                        }
                    )
                    break
    return extracted


def fuzz_nemotron_dev_seed_corpus(
    *,
    dev_seed_path: str | Path = _DEFAULT_DEV_SEED_PATH,
    max_records: int | None = 32,
    regalloc_checker: bool = False,
    out_dir: str | Path | None = None,
    compiler_lab_bin: str | Path | None = None,
    fail_on_discrepancy: bool = True,
) -> CompilerLabDiffResult:
    """Differentially fuzz Cranelift with live DEV `dev_bootstrap.jsonl` `noble-ssa/0` programs."""
    records = extract_dev_seed_ssa_records(dev_seed_path, max_records=max_records)
    return diff_noble_ssa_corpus(
        records,
        regalloc_checker=regalloc_checker,
        out_dir=out_dir,
        compiler_lab_bin=compiler_lab_bin,
        fail_on_discrepancy=fail_on_discrepancy,
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Bridge to OnixResearch/compiler-lab noble-ssa/0 scoring & fuzzing."
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_score = sub.add_parser("score", help="Score a single noble-ssa/0 file")
    p_score.add_argument("--candidate", required=True)
    p_score.add_argument("--baseline")
    p_score.add_argument("--candidate-id", default="candidate")
    p_score.add_argument("--opt-level", default="speed")
    p_score.add_argument("--regalloc-checker", action="store_true")
    p_score.add_argument("--out")

    p_fuzz = sub.add_parser("fuzz-dev-seed", help="Fuzz Cranelift on DEV seed noble-ssa/0 records")
    p_fuzz.add_argument("--max-records", type=int, default=32)
    p_fuzz.add_argument("--regalloc-checker", action="store_true")
    p_fuzz.add_argument("--out")

    args = parser.parse_args(argv)
    if args.cmd == "score":
        cand_src = Path(args.candidate).read_text(encoding="utf-8")
        base_src = Path(args.baseline).read_text(encoding="utf-8") if args.baseline else None
        res = score_noble_ssa(
            cand_src,
            baseline_ssa=base_src,
            candidate_id=args.candidate_id,
            opt_level=args.opt_level,
            regalloc_checker=args.regalloc_checker,
            out_dir=args.out,
        )
        print(json.dumps(res.to_summary_dict(), indent=2))
        return 0 if res.ok else 1

    res_diff = fuzz_nemotron_dev_seed_corpus(
        max_records=args.max_records,
        regalloc_checker=args.regalloc_checker,
        out_dir=args.out,
        fail_on_discrepancy=False,
    )
    print(json.dumps(res_diff.to_summary_dict(), indent=2))
    return 0 if res_diff.ok else 1


if __name__ == "__main__":
    sys.exit(main())
