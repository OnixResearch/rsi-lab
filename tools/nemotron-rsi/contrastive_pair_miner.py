"""Phase A1 (100x RSI): Zero-Teacher Verifier-Guided Contrastive Pair Miner & ORPO Core.

Functional Core (100% pure Python, zero I/O, zero GPU/PyTorch required for unit testing):
  - Extracts exact-verifier preference pairs `(prompt, chosen, rejected, error_code)` and
    diagnostic-conditioned repair SFT rows from DEV-only multi-turn search traces
    (`teacher_calls = 0`, strictly refuses any non-DEV split).
  - Provides numerically stable ORPO / margin preference loss mirrored identically in
    `routed_skill_trainer.py` when `RSI_CONTRASTIVE_ORPO_LAMBDA > 0`.
  - Provides fixed-point-free deranged contrastive placebo pairs for causal control parity.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import math
import random
from typing import Any, Mapping, Sequence


ALLOWED_DEV_SPLITS: frozenset[str] = frozenset({"dev", "dev_search", "train"})
FORBIDDEN_SPLIT_SUBSTRINGS: tuple[str, ...] = ("val", "eval", "lockbox", "heldout", "test", "anchor")

# Prioritize high-signal semantic / contract failures over formatting slips.
ERROR_CODE_PRIORITY: Mapping[str, float] = {
    "E_EVAL_WRONG_RETURN": 1.50,
    "E_STATIC_CT_BRANCH": 1.40,
    "E_STATIC_BOUNDS": 1.30,
    "E_STATIC_LOOP_BOUND": 1.25,
    "E_STATIC_SYNTAX": 1.10,
}


class ContrastiveMinerError(RuntimeError):
    """Fail-closed error carrying an exact machine-checkable error code."""

    def __init__(self, code: str, message: str) -> None:
        self.code = code
        super().__init__(f"[{code}] {message}")


@dataclass(frozen=True)
class ContrastivePair:
    task_id: str
    domain: str
    prompt: str
    chosen: str
    rejected: str
    error_code: str
    error_detail: str
    failed_turn: int
    solved_turn: int
    pair_weight: float
    pair_sha256: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class DiagnosticRepairRow:
    task_id: str
    domain: str
    prompt: str
    completion: str
    source_error_code: str
    weight: float
    kind: str = "diag_repair"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _pair_digest(task_id: str, chosen: str, rejected: str) -> str:
    h = hashlib.sha256()
    h.update(task_id.encode("utf-8"))
    h.update(b"\x00")
    h.update(chosen.encode("utf-8"))
    h.update(b"\x00")
    h.update(rejected.encode("utf-8"))
    return h.hexdigest()


def _error_weight(error_code: str) -> float:
    code = (error_code or "").strip().split(":")[0]
    return float(ERROR_CODE_PRIORITY.get(code, 1.0))


def mine_contrastive_pairs_and_repair_sft(
    task_traces: Sequence[Mapping[str, Any]],
    *,
    max_pairs_per_task: int = 3,
    max_diag_sft_per_task: int = 1,
    min_code_chars: int = 40,
) -> tuple[list[ContrastivePair], list[DiagnosticRepairRow], dict[str, Any]]:
    """Mine exact-verifier preference pairs & diagnostic-repair SFT rows strictly from DEV traces.

    Each element of `task_traces` has:
      - `task_id`: str
      - `domain`: str
      - `split`: required str (MUST be in `ALLOWED_DEV_SPLITS`; missing or non-DEV fails closed!)
      - `prompt`: str (exact model user prompt)
      - `attempts`: list[{`turn`: int, `passed`: bool, `code`: str, `error_code`: str, `error_detail`: str}]
    """
    if max_pairs_per_task < 1:
        raise ContrastiveMinerError("E_INVALID_MAX_PAIRS", f"max_pairs_per_task={max_pairs_per_task} < 1")

    pairs: list[ContrastivePair] = []
    diag_rows: list[DiagnosticRepairRow] = []
    tasks_with_pairs = 0
    error_histogram: dict[str, int] = {}

    for trace in task_traces:
        raw_split = trace.get("split")
        split = str(raw_split).strip().lower() if raw_split is not None else ""
        task_id_low = str(trace.get("task_id") or "").strip().lower()
        if (
            split not in ALLOWED_DEV_SPLITS
            or any(tok in split for tok in FORBIDDEN_SPLIT_SUBSTRINGS)
            or any(tok in task_id_low for tok in ("_eval_", "_val_", "lockbox", "heldout", "anchor"))
        ):
            raise ContrastiveMinerError(
                "E_CONTRASTIVE_NON_DEV_FORBIDDEN",
                f"Refusing to mine contrastive pairs from non-DEV split={raw_split!r} (task={trace.get('task_id')})",
            )
        task_id = str(trace.get("task_id") or "").strip()
        domain = str(trace.get("domain") or "unknown").strip()
        prompt = str(trace.get("prompt") or "")
        attempts = list(trace.get("attempts") or [])
        if not task_id or not prompt or not attempts:
            continue

        # Find earliest verified passing completion
        winners = [a for a in attempts if bool(a.get("passed", False)) and len(str(a.get("code") or "").strip()) >= min_code_chars]
        if not winners:
            continue
        winners.sort(key=lambda a: int(a.get("turn", 0)))
        win = winners[0]
        chosen = str(win["code"]).strip()
        solved_turn = int(win.get("turn", 0))

        # Collect distinct verified failing attempts strictly prior to or distinct from chosen
        seen_rej: set[str] = set()
        losers: list[Mapping[str, Any]] = []
        for att in attempts:
            if bool(att.get("passed", False)):
                continue
            rej = str(att.get("code") or "").strip()
            if len(rej) < min_code_chars or rej == chosen or rej in seen_rej:
                continue
            seen_rej.add(rej)
            losers.append(att)
        if not losers:
            continue

        # Rank losers by highest diagnostic value (`E_EVAL_WRONG_RETURN` first, then latest failing turn)
        losers.sort(
            key=lambda a: (
                -_error_weight(str(a.get("error_code") or "")),
                -int(a.get("turn", 0)),
            )
        )
        tasks_with_pairs += 1
        for att in losers[:max_pairs_per_task]:
            rej = str(att["code"]).strip()
            ecode = str(att.get("error_code") or "E_UNKNOWN").strip().split(":")[0]
            edetail = str(att.get("error_detail") or "").strip()[:280]
            fturn = int(att.get("turn", 0))
            w = round(_error_weight(ecode), 4)
            error_histogram[ecode] = error_histogram.get(ecode, 0) + 1
            pairs.append(
                ContrastivePair(
                    task_id=task_id,
                    domain=domain,
                    prompt=prompt,
                    chosen=chosen,
                    rejected=rej,
                    error_code=ecode,
                    error_detail=edetail,
                    failed_turn=fturn,
                    solved_turn=solved_turn,
                    pair_weight=w,
                    pair_sha256=_pair_digest(task_id, chosen, rej),
                )
            )

        for att in losers[: max(0, int(max_diag_sft_per_task))]:
            rej = str(att["code"]).strip()
            ecode = str(att.get("error_code") or "E_UNKNOWN").strip().split(":")[0]
            edetail = str(att.get("error_detail") or "").strip()[:280]
            diag_prompt = (
                f"{prompt}\n\n"
                f"Previous failing attempt (verifier error `{ecode}`: {edetail}):\n"
                f"```rust\n{rej}\n```\n\n"
                "Fix the exact root cause and emit ONLY the corrected Noble Rust-subset function inside a single ```rust block."
            )
            diag_rows.append(
                DiagnosticRepairRow(
                    task_id=f"{task_id}__diag_t{int(att.get('turn', 0))}",
                    domain=domain,
                    prompt=diag_prompt,
                    completion=f"```rust\n{chosen}\n```",
                    source_error_code=ecode,
                    weight=round(min(2.0, _error_weight(ecode)), 4),
                )
            )

    summary = {
        "schema": "rsi-lab.contrastive-miner.v1",
        "teacher_calls": 0,
        "traces_scanned": len(task_traces),
        "tasks_with_pairs": tasks_with_pairs,
        "pairs_mined": len(pairs),
        "diag_repair_sft_rows": len(diag_rows),
        "error_histogram": dict(sorted(error_histogram.items())),
    }
    return pairs, diag_rows, summary


def compute_orpo_margin_loss_pure(
    mean_lp_chosen: float,
    mean_lp_rejected: float,
    *,
    beta: float = 0.15,
    margin: float = 0.0,
) -> float:
    """Numerically stable preference loss `-log(sigmoid(beta * (lp_chosen - lp_rejected) - margin))`."""
    z = float(beta) * (float(mean_lp_chosen) - float(mean_lp_rejected)) - float(margin)
    if z >= 0.0:
        return math.log1p(math.exp(-z))
    return -z + math.log1p(math.exp(z))


def build_deranged_contrastive_placebo(
    pairs: Sequence[ContrastivePair],
    *,
    seed: int = 20291230,
) -> list[ContrastivePair]:
    """Invert/derange preference pairs cleanly for unbiased causal placebo control (`0` intact pairs)."""
    if not pairs:
        return []
    rng = random.Random(seed)
    out: list[ContrastivePair] = []
    # Swap chosen <-> rejected deterministically so exact same tokens are seen with inverted preference
    indices = list(range(len(pairs)))
    rng.shuffle(indices)
    for idx in indices:
        p = pairs[idx]
        out.append(
            ContrastivePair(
                task_id=p.task_id,
                domain=p.domain,
                prompt=p.prompt,
                chosen=p.rejected,
                rejected=p.chosen,
                error_code=f"PLACEBO_INV_{p.error_code}",
                error_detail=p.error_detail,
                failed_turn=p.solved_turn,
                solved_turn=p.failed_turn,
                pair_weight=p.pair_weight,
                pair_sha256=_pair_digest(p.task_id, p.rejected, p.chosen),
            )
        )
    return out
