#!/usr/bin/env python3
"""Python bridge to `OnixResearch/research-lab` (`gate-rsi-campaign`, `render-rsi-report`, `verify-rsi-receipt`).

Invokes the compiled pure-Rust `research-lab` binary as an executable statistical-governance
and publication gate for Lattice RSI DAGs (`AGENTS.md §2, §6, §7, §8`):
1. Enforces the strict aggregate-only firewall (zero per-task trajectories, hidden vectors,
   or host-local absolute paths),
2. Computes exact arbitrary-precision integer one-sided paired McNemar binomial p-values
   across `G0*`, `G1`, `G2`, `frozen_G0_fork`, `placebo_fork`, and `external_lockbox`,
3. Audits `existing_campaign_alpha_spent == 0.0`, rule-kill (`<= 25%`), baseline DEV band
   (`15%–70%`), `G0` harness health, and `OOF_36` 0-loss retention,
4. Emits tamper-evident SHA-256-sealed `gate_verdict.json` (`WEIGHT_RSI_CONFIRMED` ONLY
   when blind single-use external lockbox passed AND 2nd replay refused; else
   `READY_FOR_EXTERNAL_LOCKBOX` / `HOLD_STAY_DEV` / `VOID_HARNESS_DEFECT`),
5. Deterministically renders `plain_english_report.md` (`AGENTS.md §8`) and aggregate-only
   `vault_note.adoc` (`AGENTS.md §6`) with independent Python-side SHA-256 seal verification.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from typing import Any, Mapping, Sequence

_DEFAULT_RESEARCH_LAB_REPO = Path("/workspace/git/OnixResearch/research-lab")

VERDICT_WEIGHT_RSI_CONFIRMED = "WEIGHT_RSI_CONFIRMED"
VERDICT_READY_FOR_LOCKBOX = "READY_FOR_EXTERNAL_LOCKBOX"
VERDICT_HOLD_STAY_DEV = "HOLD_STAY_DEV"
VERDICT_VOID_HARNESS_DEFECT = "VOID_HARNESS_DEFECT"

ACCEPTED_VERDICTS: frozenset[str] = frozenset(
    {VERDICT_WEIGHT_RSI_CONFIRMED, VERDICT_READY_FOR_LOCKBOX}
)


class ResearchLabGateError(RuntimeError):
    """Raised when `research-lab gate-rsi-campaign` rejects or voids an RSI campaign."""

    def __init__(self, message: str, result: ResearchLabGateResult) -> None:
        super().__init__(message)
        self.result = result


@dataclass(frozen=True)
class ResearchLabGateResult:
    """Structured receipt from a `research-lab gate-rsi-campaign` execution."""

    ok: bool
    verdict: str
    returncode: int
    complete_marker_exists: bool
    campaign_id: str
    wave_id: str
    pipeline_valid: bool
    alpha_budget_valid: bool
    dev_calibration_valid: bool
    oof_36_zero_loss_verified: bool
    causal_inheritance_verified: bool
    external_lockbox_confirmed: bool
    receipt_sha256: str
    receipt_seal_verified: bool
    out_dir: str
    binary_path: str
    gate_verdict: dict[str, Any] = field(default_factory=dict)
    contrasts: dict[str, Any] = field(default_factory=dict)
    ladder: dict[str, str] = field(default_factory=dict)
    failures: list[dict[str, Any]] = field(default_factory=list)
    plain_english_report: str = ""
    vault_note_adoc: str = ""
    stdout: str = ""
    stderr: str = ""

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "verdict": self.verdict,
            "returncode": self.returncode,
            "complete_marker_exists": self.complete_marker_exists,
            "campaign_id": self.campaign_id,
            "wave_id": self.wave_id,
            "pipeline_valid": self.pipeline_valid,
            "alpha_budget_valid": self.alpha_budget_valid,
            "dev_calibration_valid": self.dev_calibration_valid,
            "oof_36_zero_loss_verified": self.oof_36_zero_loss_verified,
            "causal_inheritance_verified": self.causal_inheritance_verified,
            "external_lockbox_confirmed": self.external_lockbox_confirmed,
            "receipt_sha256": self.receipt_sha256,
            "receipt_seal_verified": self.receipt_seal_verified,
            "contrasts": self.contrasts,
            "ladder": self.ladder,
            "failures": self.failures,
        }


def _supports_gate_rsi_campaign(binary: Path) -> bool:
    try:
        proc = subprocess.run(
            [str(binary), "--help"],
            capture_output=True,
            text=True,
            timeout=5.0,
            check=False,
        )
    except OSError:
        return False
    combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
    return "gate-rsi-campaign" in combined


def find_research_lab_bin(explicit_bin: str | Path | None = None) -> Path:
    """Locate the compiled `research-lab` binary supporting `gate-rsi-campaign`."""
    candidates: list[Path] = []
    if explicit_bin is not None:
        candidates.append(Path(explicit_bin))
    env_bin = os.environ.get("RESEARCH_LAB_BIN")
    if env_bin:
        candidates.append(Path(env_bin))
    cargo_target = os.environ.get("CARGO_TARGET_DIR")
    if cargo_target:
        candidates.append(Path(cargo_target) / "release" / "research-lab")
        candidates.append(Path(cargo_target) / "debug" / "research-lab")
    candidates.append(_DEFAULT_RESEARCH_LAB_REPO / "target" / "release" / "research-lab")
    candidates.append(_DEFAULT_RESEARCH_LAB_REPO / "target" / "debug" / "research-lab")
    candidates.append(Path.home() / ".cargo-target" / "release" / "research-lab")
    candidates.append(Path.home() / ".cargo-target" / "debug" / "research-lab")
    which_bin = shutil.which("research-lab")
    if which_bin:
        candidates.append(Path(which_bin))

    for cand in candidates:
        if cand.is_file() and os.access(cand, os.X_OK) and _supports_gate_rsi_campaign(cand):
            return cand.resolve()

    raise FileNotFoundError(
        "Unable to locate executable `research-lab` binary supporting `gate-rsi-campaign`. "
        f"Build it in {_DEFAULT_RESEARCH_LAB_REPO} via `cargo build --release --locked` "
        "or set RESEARCH_LAB_BIN."
    )


def verify_gate_receipt_seal(receipt_path: str | Path) -> bool:
    """Independently recompute and verify the SHA-256 seal on `gate_verdict.json`."""
    raw = Path(receipt_path).read_text(encoding="utf-8")
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        return False
    expected_sha = parsed.get("receipt_sha256")
    if (
        not isinstance(expected_sha, str)
        or len(expected_sha) != 64
        or any(ch not in "0123456789abcdef" for ch in expected_sha)
    ):
        return False
    suffix = f',\n  "receipt_sha256": "{expected_sha}"\n}}\n'
    if not raw.endswith(suffix):
        return False
    reconstructed_body = raw[: -len(suffix)] + "\n}\n"
    actual_sha = hashlib.sha256(reconstructed_body.encode("utf-8")).hexdigest()
    return actual_sha == expected_sha


def verify_sealed_receipt(
    receipt_path: str | Path,
    *,
    research_lab_bin: str | Path | None = None,
    timeout_s: float = 30.0,
) -> bool:
    """Verify a sealed `gate_verdict.json` with BOTH Python SHA-256 check and `research-lab` CLI."""
    rpath = Path(receipt_path).resolve()
    if not verify_gate_receipt_seal(rpath):
        return False
    binary = find_research_lab_bin(research_lab_bin)
    proc = subprocess.run(
        [str(binary), "verify-rsi-receipt", "--receipt", str(rpath)],
        capture_output=True,
        text=True,
        timeout=timeout_s,
        check=False,
    )
    return proc.returncode == 0


def gate_rsi_campaign(
    *,
    receipt_path: str | Path | None = None,
    receipt_payload: Mapping[str, Any] | None = None,
    out_dir: str | Path | None = None,
    max_p: float | None = None,
    lockbox_max_p: float | None = None,
    research_lab_bin: str | Path | None = None,
    fail_on_reject: bool = False,
    timeout_s: float = 60.0,
) -> ResearchLabGateResult:
    """Run `research-lab gate-rsi-campaign` and return tamper-evident governance receipt."""
    if (receipt_path is None) == (receipt_payload is None):
        raise ValueError("Provide exactly one of `receipt_path` or `receipt_payload`.")

    binary = find_research_lab_bin(research_lab_bin)

    temp_input: tempfile.TemporaryDirectory[str] | None = None
    temp_out: tempfile.TemporaryDirectory[str] | None = None
    try:
        if receipt_payload is not None:
            temp_input = tempfile.TemporaryDirectory(prefix="research-lab-in-")
            in_file = Path(temp_input.name) / "campaign_receipt.json"
            in_file.write_text(
                json.dumps(receipt_payload, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
        else:
            assert receipt_path is not None
            in_file = Path(receipt_path).resolve()

        if out_dir is None:
            temp_out = tempfile.TemporaryDirectory(prefix="research-lab-out-")
            target_out = Path(temp_out.name) / "gate-run"
        else:
            target_out = Path(out_dir)

        cmd: list[str] = [
            str(binary),
            "gate-rsi-campaign",
            "--input",
            str(in_file),
            "--out",
            str(target_out),
        ]
        if max_p is not None:
            cmd.extend(["--max-p", str(max_p)])
        if lockbox_max_p is not None:
            cmd.extend(["--lockbox-max-p", str(lockbox_max_p)])

        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )

        verdict_file = target_out / "gate_verdict.json"
        md_file = target_out / "plain_english_report.md"
        adoc_file = target_out / "vault_note.adoc"
        complete_exists = (target_out / "COMPLETE").is_file()

        gate_verdict: dict[str, Any] = {}
        seal_ok = False
        if verdict_file.is_file():
            gate_verdict = json.loads(verdict_file.read_text(encoding="utf-8"))
            seal_ok = verify_gate_receipt_seal(verdict_file)

        plain_md = md_file.read_text(encoding="utf-8") if md_file.is_file() else ""
        vault_adoc = adoc_file.read_text(encoding="utf-8") if adoc_file.is_file() else ""

        verdict_str = str(gate_verdict.get("verdict", "ERROR"))
        ok = (
            proc.returncode == 0
            and verdict_str in ACCEPTED_VERDICTS
            and complete_exists
            and seal_ok
        )

        result = ResearchLabGateResult(
            ok=ok,
            verdict=verdict_str,
            returncode=proc.returncode,
            complete_marker_exists=complete_exists,
            campaign_id=str(gate_verdict.get("campaign_id", "")),
            wave_id=str(gate_verdict.get("wave_id", "")),
            pipeline_valid=bool(gate_verdict.get("pipeline_valid", False)),
            alpha_budget_valid=bool(gate_verdict.get("alpha_budget_valid", False)),
            dev_calibration_valid=bool(gate_verdict.get("dev_calibration_valid", False)),
            oof_36_zero_loss_verified=bool(gate_verdict.get("oof_36_zero_loss_verified", False)),
            causal_inheritance_verified=bool(
                gate_verdict.get("causal_inheritance_verified", False)
            ),
            external_lockbox_confirmed=bool(gate_verdict.get("external_lockbox_confirmed", False)),
            receipt_sha256=str(gate_verdict.get("receipt_sha256", "")),
            receipt_seal_verified=seal_ok,
            out_dir=str(target_out),
            binary_path=str(binary),
            gate_verdict=gate_verdict,
            contrasts=dict(gate_verdict.get("contrasts", {})),
            ladder=dict(gate_verdict.get("ladder", {})),
            failures=list(gate_verdict.get("failures", [])),
            plain_english_report=plain_md,
            vault_note_adoc=vault_adoc,
            stdout=proc.stdout,
            stderr=proc.stderr,
        )
    finally:
        if temp_input is not None:
            temp_input.cleanup()
        if temp_out is not None:
            temp_out.cleanup()

    if fail_on_reject and not result.ok:
        codes = [str(f.get("code", "")) for f in result.failures]
        raise ResearchLabGateError(
            f"research-lab gate rejected campaign '{result.campaign_id}' "
            f"(verdict={result.verdict}, returncode={result.returncode}, "
            f"failures={codes}): {result.stderr.strip()}",
            result,
        )
    return result


def render_rsi_report(
    *,
    receipt_path: str | Path | None = None,
    receipt_payload: Mapping[str, Any] | None = None,
    fmt: str = "markdown",
    research_lab_bin: str | Path | None = None,
    timeout_s: float = 30.0,
) -> str:
    """Invoke `research-lab render-rsi-report` to render Markdown or AsciiDoc deterministically."""
    if fmt not in ("markdown", "asciidoc"):
        raise ValueError(f"Unsupported format {fmt!r}; expected 'markdown' or 'asciidoc'.")
    if (receipt_path is None) == (receipt_payload is None):
        raise ValueError("Provide exactly one of `receipt_path` or `receipt_payload`.")

    binary = find_research_lab_bin(research_lab_bin)
    temp_input: tempfile.TemporaryDirectory[str] | None = None
    try:
        if receipt_payload is not None:
            temp_input = tempfile.TemporaryDirectory(prefix="research-lab-render-")
            in_file = Path(temp_input.name) / "campaign_receipt.json"
            in_file.write_text(
                json.dumps(receipt_payload, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
        else:
            assert receipt_path is not None
            in_file = Path(receipt_path).resolve()

        proc = subprocess.run(
            [
                str(binary),
                "render-rsi-report",
                "--input",
                str(in_file),
                "--format",
                fmt,
            ],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"research-lab render-rsi-report failed (rc={proc.returncode}): {proc.stderr.strip()}"
            )
        return proc.stdout
    finally:
        if temp_input is not None:
            temp_input.cleanup()


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run `OnixResearch/research-lab` statistical-governance & publication gate."
    )
    parser.add_argument("--input", type=Path, help="Aggregate-only RSI campaign receipt JSON")
    parser.add_argument("--out", type=Path, default=None, help="Fresh output directory")
    parser.add_argument("--max-p", type=float, default=None)
    parser.add_argument("--lockbox-max-p", type=float, default=None)
    parser.add_argument(
        "--print-verdict-only",
        action="store_true",
        help="Print only canonical verdict string (for Lattice condition nodes)",
    )
    parser.add_argument(
        "--verify-receipt",
        type=Path,
        default=None,
        help="Verify SHA-256 seal & hygiene on an existing gate_verdict.json",
    )
    parser.add_argument("--research-lab-bin", type=Path, default=None)
    args = parser.parse_args(argv)

    if args.verify_receipt is not None:
        ok = verify_sealed_receipt(args.verify_receipt, research_lab_bin=args.research_lab_bin)
        print("OK" if ok else "INVALID")
        return 0 if ok else 1

    if args.input is None:
        parser.error("--input is required unless --verify-receipt is given")

    res = gate_rsi_campaign(
        receipt_path=args.input,
        out_dir=args.out,
        max_p=args.max_p,
        lockbox_max_p=args.lockbox_max_p,
        research_lab_bin=args.research_lab_bin,
        fail_on_reject=False,
    )
    if args.print_verdict_only:
        print(res.verdict)
    else:
        print(json.dumps(res.to_summary_dict(), indent=2, sort_keys=True))
    return res.returncode


if __name__ == "__main__":
    raise SystemExit(main())
