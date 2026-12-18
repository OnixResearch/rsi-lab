"""Paired comparison statistics for Harbor arms: an interval that is honest at six tasks, pass^k, and how
many trials a comparison plan needs before it runs (issue #25).

A reward table is, per arm, ``{task: [reward of each trial]}`` with rewards in [0, 1]: Harbor's 0/1 reward or a
verifier-subtest fraction. Tasks are the clusters. Each arm's trials of a task are averaged, and the comparison is
over the per-task differences ``d_t = mean_B(t) - mean_A(t)`` of the tasks both arms ran.

- `paired_difference`: the mean of ``d_t``, its clustered standard error (Miller, arXiv:2411.00640), and an exact
  sign-flip interval. If the ``d_t`` are symmetric about the true shift, the 2^n - 1 means of their non-empty
  subsets cut the line into 2^n intervals that hold the shift with equal probability (Hartigan 1969, "Using
  subsample values as typical values"). So ``[M_(k), M_(2^n - k)]`` with ``k = floor(alpha * 2^(n-1))`` covers
  with probability ``1 - 2k / 2^n >= 1 - alpha``, without a normal approximation. With fewer tasks than
  `min_tasks(alpha)` (6 at alpha 0.05), k is 0 and nothing can be excluded: the interval is the whole range.
  Above `EXACT_MAX_TASKS` tasks the clustered standard error gives a normal interval instead, labelled as such.
- `pass_hat_k`: tau-bench's pass^k (arXiv:2406.12045), the chance that k independent trials of a task all
  succeed. It is estimated per task as C(c, k) / C(n, k) from c successes in n >= k trials, then averaged over
  tasks; pass@1 is k = 1.
- `trials_needed`: paired observations (tasks x trials) for a two-sided test at alpha with the given power to
  detect `delta` from a baseline pass rate. It uses the normal approximation for paired differences with
  within-pair correlation `rho` (0, the default, assumes no benefit from pairing).
- `verdict`: ``unresolved`` when fewer paired observations ran than the plan needed, when there was no plan,
  or when there were too few tasks for the interval to exclude anything. Otherwise ``gain`` / ``loss`` when the
  interval excludes 0, else ``null``.

    python -m rwkv_clm_harbor.stats plan --baseline 0.5 --delta 0.17
    python -m rwkv_clm_harbor.stats compare table.json --planned-pairs 134 --out receipt.json
    python -m rwkv_clm_harbor.stats compare --a-jobs runs/harbor/x/armA1 --b-jobs runs/harbor/x/armB1 ...

`compare --a-jobs/--b-jobs` reads Harbor's binary `verifier/reward.txt` per trial (`<task>__<id>` directories);
a table file carries fractional rewards (``{"a": {...}, "b": {...}}``).
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from array import array
from pathlib import Path

#: Exact subset-mean intervals up to this many tasks (2^20 means, ~25 MB, about a second); above it, normal.
EXACT_MAX_TASKS = 20

Table = dict[str, list[float]]


def task_means(table: Table) -> dict[str, float]:
    return {t: sum(r) / len(r) for t, r in table.items() if r}


def min_tasks(alpha: float = 0.05) -> int:
    """Fewest tasks at which the exact two-sided interval can exclude anything (2 / 2^n <= alpha)."""
    if not 0 < alpha < 1:
        raise ValueError("alpha must lie in (0, 1)")
    return max(1, math.ceil(math.log2(2 / alpha)))


def _subset_means(d: list[float]) -> array:
    """Means of all non-empty subsets of ``d``, sorted."""
    sums, sizes = array("d", [0.0]), array("H", [0])
    for x in d:
        sums.extend(array("d", (s + x for s in sums)))
        sizes.extend(array("H", (z + 1 for z in sizes)))
    return array("d", sorted(s / z for s, z in zip(sums, sizes) if z))


def exact_interval(d: list[float], alpha: float = 0.05, bounds: tuple[float, float] = (-1.0, 1.0)) -> tuple[float, float, float]:
    """(low, high, coverage) of the sign-flip interval for the centre of ``d``, clipped to ``bounds``."""
    n = len(d)
    if n == 0:
        return bounds[0], bounds[1], 1.0
    k = math.floor(alpha * 2 ** (n - 1))
    if k == 0:
        return bounds[0], bounds[1], 1.0
    means = _subset_means(d)
    low, high = means[k - 1], means[len(means) - k]
    return max(bounds[0], low), min(bounds[1], high), 1 - 2 * k / 2**n


def paired_difference(a: Table, b: Table, alpha: float = 0.05) -> dict:
    """B - A over the tasks both arms ran: per-task differences, mean, clustered SE and an interval."""
    ma, mb = task_means(a), task_means(b)
    tasks = sorted(set(ma) & set(mb))
    d = [mb[t] - ma[t] for t in tasks]
    pairs = sum(min(len(a[t]), len(b[t])) for t in tasks)
    out = {
        "tasks": tasks, "per_task": dict(zip(tasks, d)), "n_tasks": len(tasks), "pairs": pairs,
        "mean": sum(d) / len(d) if d else None,
        "se_clustered": statistics.stdev(d) / math.sqrt(len(d)) if len(d) > 1 else None,
        "alpha": alpha,
    }
    if len(d) <= EXACT_MAX_TASKS:
        low, high, coverage = exact_interval(d, alpha)
        out.update(interval=[low, high], coverage=coverage, method="exact sign-flip (subset means)")
    else:
        z = statistics.NormalDist().inv_cdf(1 - alpha / 2)
        half = z * out["se_clustered"]
        out.update(interval=[max(-1.0, out["mean"] - half), min(1.0, out["mean"] + half)],
                   coverage=1 - alpha, method="normal, clustered SE")
    return out


def pass_hat_k(table: Table, k: int, success: float = 1.0) -> dict:
    """tau-bench pass^k over tasks with at least k trials; a trial succeeds when its reward >= `success`."""
    if k < 1:
        raise ValueError("k must be >= 1")
    per_task = {}
    for t, rewards in table.items():
        n = len(rewards)
        if n < k:
            continue
        c = sum(1 for r in rewards if r >= success)
        per_task[t] = math.comb(c, k) / math.comb(n, k)
    value = sum(per_task.values()) / len(per_task) if per_task else None
    return {"k": k, "value": value, "tasks": len(per_task), "skipped_tasks": len(table) - len(per_task)}


def per_pass_report(trials: list[dict], success: float = 1.0) -> dict:
    """Compute per-arm calls/wall/tokens per verified pass and end-reason x outcome table (issue #103)."""
    from .receipts import TRIAL_END_REASONS, derive_end_reason

    n_trials = len(trials)
    passes = 0
    calls_total = 0
    failed_calls = 0
    wall_ms_total = 0.0
    failed_wall_ms = 0.0
    tokens_total = 0
    tokens_complete = True
    by_reason: dict[str, dict[str, int]] = {r: {"pass": 0, "fail": 0} for r in TRIAL_END_REASONS}

    for tr in trials:
        rew = tr.get("reward")
        passed = isinstance(rew, (int, float)) and not isinstance(rew, bool) and float(rew) >= success
        if passed:
            passes += 1
        reason = str(tr.get("end_reason") or derive_end_reason(tr))
        if reason not in by_reason:
            by_reason[reason] = {"pass": 0, "fail": 0}
        by_reason[reason]["pass" if passed else "fail"] += 1

        teacher = tr.get("teacher") if isinstance(tr.get("teacher"), dict) else {}
        calls = int(teacher.get("calls", tr.get("teacher_calls", 0)) or 0)
        wall = float(tr.get("runtime_elapsed_ms", tr.get("wall_ms", 0.0)) or 0.0)
        calls_total += calls
        wall_ms_total += wall
        if not passed:
            failed_calls += calls
            failed_wall_ms += wall

        details = teacher.get("calls_detail") if isinstance(teacher.get("calls_detail"), list) else None
        if details is None:
            if calls > 0:
                tokens_complete = False
        else:
            for c in details:
                usage = c.get("usage") if isinstance(c, dict) else None
                if not isinstance(usage, dict):
                    tokens_complete = False
                    continue
                t_in = usage.get("input") or usage.get("input_tokens") or usage.get("prompt_tokens")
                t_out = usage.get("output") or usage.get("output_tokens") or usage.get("completion_tokens")
                if isinstance(t_in, int) and isinstance(t_out, int):
                    tokens_total += t_in + t_out
                else:
                    tokens_complete = False

    n_failed = n_trials - passes
    self_ended_fail = by_reason["self_ended"]["fail"]
    return {
        "n_trials": n_trials,
        "passes": passes,
        "calls_total": calls_total,
        "calls_per_pass": (calls_total / passes) if passes > 0 else None,
        "wall_ms_total": wall_ms_total,
        "wall_ms_per_pass": (wall_ms_total / passes) if passes > 0 else None,
        "tokens_total": tokens_total if tokens_complete else None,
        "tokens_per_pass": (tokens_total / passes) if (passes > 0 and tokens_complete) else None,
        "tokens_complete": tokens_complete,
        "failed_calls_share": (failed_calls / calls_total) if calls_total > 0 else 0.0,
        "failed_wall_share": (failed_wall_ms / wall_ms_total) if wall_ms_total > 0 else 0.0,
        "end_reason_x_outcome": by_reason,
        "self_ended_but_failed_rate": (self_ended_fail / n_failed) if n_failed > 0 else 0.0,
    }


def trials_needed(baseline: float, delta: float, alpha: float = 0.05, power: float = 0.8, rho: float = 0.0) -> dict:
    """Paired observations needed to detect `delta` from `baseline` (normal approximation for paired
    differences of Bernoulli outcomes with within-pair correlation `rho`), and the fewest tasks the exact
    interval needs to exclude zero at all."""
    p1 = baseline + delta
    if not (0 <= baseline <= 1 and 0 <= p1 <= 1) or delta == 0:
        raise ValueError("need 0 <= baseline, baseline + delta <= 1 and delta != 0")
    if not -1 <= rho < 1:
        raise ValueError("rho must lie in [-1, 1)")
    v0, v1 = baseline * (1 - baseline), p1 * (1 - p1)
    var = v0 + v1 - 2 * rho * math.sqrt(v0 * v1)
    nd = statistics.NormalDist()
    z = nd.inv_cdf(1 - alpha / 2) + nd.inv_cdf(power)
    return {"pairs": math.ceil(z * z * var / (delta * delta)), "min_tasks": min_tasks(alpha), "baseline": baseline,
            "delta": delta, "alpha": alpha, "power": power, "rho": rho}


def verdict(diff: dict, planned_pairs: int | None) -> dict:
    """`unresolved` unless the plan's trials ran and enough tasks exist; then gain/loss/null from the interval."""
    if planned_pairs is None:
        return {"label": "unresolved", "reason": "no preregistered trial count"}
    if diff["pairs"] < planned_pairs:
        return {"label": "unresolved", "reason": f"{diff['pairs']} paired trials ran, the plan needs {planned_pairs}"}
    need = min_tasks(diff["alpha"])
    if diff["n_tasks"] < need:
        return {"label": "unresolved", "reason": f"{diff['n_tasks']} tasks; the interval needs {need} to exclude zero"}
    low, high = diff["interval"]
    if low > 0:
        return {"label": "gain", "reason": "interval above zero"}
    if high < 0:
        return {"label": "loss", "reason": "interval below zero"}
    return {"label": "null", "reason": "interval contains zero with the planned trials"}


def compare(a: Table, b: Table, planned_pairs: int | None, alpha: float = 0.05, ks: tuple[int, ...] = (1,)) -> dict:
    diff = paired_difference(a, b, alpha)
    return {
        "format": "rwkv-clm-harbor-compare/1",
        "difference_b_minus_a": diff,
        "verdict": verdict(diff, planned_pairs),
        "planned_pairs": planned_pairs,
        "pass_hat_k": {"a": [pass_hat_k(a, k) for k in ks], "b": [pass_hat_k(b, k) for k in ks]},
    }


def table_from_jobs(jobs: list[Path]) -> Table:
    """Binary rewards per task from Harbor job directories (`<task>__<id>/verifier/reward.txt`)."""
    table: Table = {}
    for job in jobs:
        for reward in sorted(Path(job).glob("*__*/verifier/reward.txt")):
            task = reward.parent.parent.name.split("__")[0]
            text = reward.read_text().strip()
            table.setdefault(task, []).append(1.0 if text and float(text) >= 0.5 else 0.0)
    return table


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    pl = sub.add_parser("plan", help="paired trials needed before an arm runs")
    pl.add_argument("--baseline", type=float, required=True)
    pl.add_argument("--delta", type=float, required=True)
    pl.add_argument("--alpha", type=float, default=0.05)
    pl.add_argument("--power", type=float, default=0.8)
    pl.add_argument("--rho", type=float, default=0.0)
    cp = sub.add_parser("compare", help="B - A with an interval, pass^k and the verdict")
    cp.add_argument("table", nargs="?", help='JSON {"a": {task: [rewards]}, "b": {...}}')
    cp.add_argument("--a-jobs", nargs="*", default=[])
    cp.add_argument("--b-jobs", nargs="*", default=[])
    cp.add_argument("--planned-pairs", type=int, default=None)
    cp.add_argument("--alpha", type=float, default=0.05)
    cp.add_argument("--k", type=int, nargs="*", default=[1])
    cp.add_argument("--out")
    args = p.parse_args(argv)
    if args.cmd == "plan":
        print(json.dumps(trials_needed(args.baseline, args.delta, args.alpha, args.power, args.rho), indent=1))
        return 0
    if args.table:
        data = json.loads(Path(args.table).read_text())
        a, b = data["a"], data["b"]
    else:
        a, b = table_from_jobs([Path(j) for j in args.a_jobs]), table_from_jobs([Path(j) for j in args.b_jobs])
    receipt = compare(a, b, args.planned_pairs, args.alpha, tuple(args.k))
    text = json.dumps(receipt, indent=1)
    if args.out:
        Path(args.out).write_text(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
