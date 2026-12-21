"""5-Second Single-Forward DEV Logit-Margin Pre-Flight Probe.

Before committing 15-40 minutes of GPU time to Stage-B consolidation or full gating,
scores a small DEV probe set of `(prompt, good_fix, bad_bug)` pairs using a single
teacher-forced forward pass (`echo=True, max_tokens=0, logprobs=1` on OpenAI-compatible
vLLM endpoints) to verify:
1. The candidate adapter strictly improves log-probability margin on verified fixes
   vs. known Turn-0 failure modes (`mean_delta_margin > min_delta_margin`).
2. The candidate adapter does NOT inflate probability mass on forbidden anti-patterns
   (e.g., `while ` loops or hallucinated `.wrapping_and(`).
"""
from __future__ import annotations

import json
import urllib.request
from dataclasses import dataclass
from enum import Enum
from typing import Any, Callable, Sequence


class ProbeVerdict(str, Enum):
    PASS = "PROBE_PASS"
    REJECT_POISONED = "PROBE_REJECT_POISONED"
    WEAK_MARGIN = "PROBE_WEAK_MARGIN"


@dataclass(frozen=True)
class LogitProbePair:
    probe_id: str
    prompt: str
    good_completion: str
    bad_completion: str
    is_antipattern: bool = False


@dataclass(frozen=True)
class LogitProbeItemResult:
    probe_id: str
    parent_good_logp: float
    parent_bad_logp: float
    child_good_logp: float
    child_bad_logp: float
    parent_margin: float
    child_margin: float
    delta_margin: float
    bad_logp_shift: float
    is_antipattern: bool


@dataclass(frozen=True)
class LogitProbeSummary:
    verdict: ProbeVerdict
    pair_count: int
    mean_parent_margin: float
    mean_child_margin: float
    mean_delta_margin: float
    improved_pairs: int
    antipattern_inflations: int
    items: tuple[LogitProbeItemResult, ...]


ScoreFn = Callable[[str, str, str], float]


def evaluate_logit_margin_probe(
    pairs: Sequence[LogitProbePair],
    *,
    parent_model: str,
    child_model: str,
    score_completion_mean_logp: ScoreFn,
    min_mean_delta_margin: float = 0.02,
    max_antipattern_logp_shift: float = 0.15,
) -> LogitProbeSummary:
    """Pure decision core for the pre-flight DEV logit-margin probe."""
    if not pairs:
        raise ValueError("evaluate_logit_margin_probe requires at least one DEV probe pair")

    items: list[LogitProbeItemResult] = []
    antipattern_inflations = 0
    improved = 0

    for pair in pairs:
        p_good = float(score_completion_mean_logp(parent_model, pair.prompt, pair.good_completion))
        p_bad = float(score_completion_mean_logp(parent_model, pair.prompt, pair.bad_completion))
        c_good = float(score_completion_mean_logp(child_model, pair.prompt, pair.good_completion))
        c_bad = float(score_completion_mean_logp(child_model, pair.prompt, pair.bad_completion))
        p_margin = p_good - p_bad
        c_margin = c_good - c_bad
        delta = c_margin - p_margin
        bad_shift = c_bad - p_bad
        if delta > 0.0:
            improved += 1
        if pair.is_antipattern and bad_shift > max_antipattern_logp_shift:
            antipattern_inflations += 1
        items.append(
            LogitProbeItemResult(
                probe_id=pair.probe_id,
                parent_good_logp=round(p_good, 6),
                parent_bad_logp=round(p_bad, 6),
                child_good_logp=round(c_good, 6),
                child_bad_logp=round(c_bad, 6),
                parent_margin=round(p_margin, 6),
                child_margin=round(c_margin, 6),
                delta_margin=round(delta, 6),
                bad_logp_shift=round(bad_shift, 6),
                is_antipattern=pair.is_antipattern,
            )
        )

    n = float(len(items))
    mean_p = sum(it.parent_margin for it in items) / n
    mean_c = sum(it.child_margin for it in items) / n
    mean_d = sum(it.delta_margin for it in items) / n

    if antipattern_inflations > 0:
        verdict = ProbeVerdict.REJECT_POISONED
    elif mean_d >= min_mean_delta_margin:
        verdict = ProbeVerdict.PASS
    else:
        verdict = ProbeVerdict.WEAK_MARGIN

    return LogitProbeSummary(
        verdict=verdict,
        pair_count=len(items),
        mean_parent_margin=round(mean_p, 6),
        mean_child_margin=round(mean_c, 6),
        mean_delta_margin=round(mean_d, 6),
        improved_pairs=improved,
        antipattern_inflations=antipattern_inflations,
        items=tuple(items),
    )


def make_vllm_completion_logp_scorer(endpoint_v1: str, *, timeout_secs: float = 30.0) -> ScoreFn:
    """Imperative shell adapter scoring `completion` conditioned on `prompt` via vLLM `/completions`."""
    url = endpoint_v1.rstrip("/") + "/completions"

    def _score(model: str, prompt: str, completion: str) -> float:
        full_text = prompt + completion
        prompt_len = len(prompt)
        payload = json.dumps(
            {
                "model": model,
                "prompt": full_text,
                "max_tokens": 0,
                "temperature": 0.0,
                "echo": True,
                "logprobs": 1,
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout_secs) as resp:
            data: dict[str, Any] = json.loads(resp.read().decode("utf-8"))
        choice = data["choices"][0]
        lp = choice.get("logprobs") or {}
        token_logprobs = lp.get("token_logprobs") or []
        text_offsets = lp.get("text_offset") or []
        comp_logps = [
            float(val)
            for off, val in zip(text_offsets, token_logprobs)
            if off >= prompt_len and val is not None
        ]
        if not comp_logps:
            raise RuntimeError(f"vLLM returned zero completion token logprobs for model={model}")
        return sum(comp_logps) / float(len(comp_logps))

    return _score
