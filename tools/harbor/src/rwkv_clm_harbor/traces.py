"""Read retained terminal-trial traces: what each agent's commands actually did.

Every benchmark failure so far looks like "explored forever, never committed", but that
was an impression. This module turns the retained `trace.jsonl` of a job into numbers:
per (trial, task) the command count, how many of them only inspect the container, how
many mutate it, the step of the first and last mutation, and the trial's reward. The
classification is a heuristic over the command text, stated here so a reader can audit
it; it never decides anything, it reports.

    python -m rwkv_clm_harbor.traces <job dir> [--json <path>] [--markdown]
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path

#: First words (after `&&`, `;`, `|`, env assignments) that change files or state.
MUTATING_VERBS = {
    "mkdir", "touch", "cp", "mv", "rm", "rmdir", "chmod", "chown", "ln", "tee",
    "patch", "install", "apt", "apt-get", "pip", "pip3", "npm", "make", "cmake",
    "gcc", "g++", "clang", "cargo", "nano", "vi", "vim", "dd", "truncate",
}
#: Markers anywhere in a command (incl. a heredoc body: a program that writes a file).
MUTATING_MARKERS = re.compile(
    r"\bsed\s+-i|\bsed\b[^|;]*\s-i\b"
    r"|write_text|write_bytes|open\([^)]*['\"]w|im\.save|\.save\(|\.to_json\(|json\.dump\("
    r"|git\s+(add|commit|apply|checkout|clone)\b"
    r"|\bcat\s*>|\bprintf\b[^|]*>[^>]|\becho\b[^|]*>[^>]"
)
#: A shell redirect to a path (never a Python comparison `n>5` or `n > 5`).
#: A discard (`2>/dev/null`) is not a mutation.
REDIRECT = re.compile(r">{1,2}\s*(/(?!dev/)[^\s;&|]+|~[^\s;&|]*|\S+\.(txt|json|py|sh|log|c|cpp|rs|toml|cfg|conf|md|out|dat)\b)")

_HEREDOC = re.compile(r"<<-?\s*(['\"]?)(\w+)\1(.*?)(?:\n\2\s*$|$)", re.S | re.M)


def _strip_heredoc_bodies(command: str) -> str:
    """The shell-level part of a command: heredoc bodies would otherwise look like shell."""
    return _HEREDOC.sub("<<HEREDOC", command)


def mutates(command: str) -> bool:
    """True when the command can change the container's files or its package/git state.

    A heuristic over the command text, deliberately conservative in *both* directions and
    stated here so a reader can audit it; it never decides anything, it reports.
    """
    if MUTATING_MARKERS.search(command):
        return True
    shell = _strip_heredoc_bodies(command)
    if REDIRECT.search(shell):
        return True
    for segment in re.split(r"&&|;|\|", shell):
        words = [w for w in segment.strip().split() if not re.match(r"^\w+=", w)]
        if words and words[0].rsplit("/", 1)[-1] in MUTATING_VERBS:
            return True
    return False


@dataclass
class TaskCommands:
    agent: str
    task: str
    total: int = 0
    inspecting: int = 0
    mutating: int = 0
    first_mutation_step: int | None = None
    last_mutation_step: int | None = None
    steps: int = 0


@dataclass
class TrialReport:
    trial: str
    reward: float | None
    tasks: list[TaskCommands] = field(default_factory=list)

    @property
    def total(self) -> int:
        return sum(t.total for t in self.tasks)

    @property
    def mutating(self) -> int:
        return sum(t.mutating for t in self.tasks)


def read_trial(trial_dir: Path) -> TrialReport:
    reward = None
    reward_path = trial_dir / "verifier" / "reward.txt"
    if reward_path.exists():
        try:
            reward = float(reward_path.read_text().strip())
        except ValueError:
            reward = None
    per: dict[tuple[str, str], TaskCommands] = {}
    trace = trial_dir / "agent" / "trace.jsonl"
    for line in trace.read_text().splitlines() if trace.exists() else []:
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if event.get("event") != "command_ran":
            continue
        key = (str(event.get("agent", "")), str(event.get("task", "")))
        row = per.setdefault(key, TaskCommands(agent=key[0], task=key[1]))
        row.total += 1
        step = int(event.get("step", 0))
        row.steps = max(row.steps, step)
        if mutates(str(event.get("command", ""))):
            row.mutating += 1
            row.first_mutation_step = (
                step if row.first_mutation_step is None else row.first_mutation_step
            )
            row.last_mutation_step = step
        else:
            row.inspecting += 1
    return TrialReport(
        trial=trial_dir.name, reward=reward, tasks=sorted(per.values(), key=lambda t: t.task)
    )


def read_job(job_dir: Path) -> list[TrialReport]:
    return [
        read_trial(d)
        for d in sorted(job_dir.iterdir())
        if d.is_dir() and (d / "agent").exists()
    ]


def markdown(jobs: dict[str, list[TrialReport]]) -> str:
    lines = [
        "| job | trial | reward | commands | inspect | mutate | first mutation step | "
        "last mutation step |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for job, trials in jobs.items():
        for t in trials:
            first = next((x.first_mutation_step for x in t.tasks if x.first_mutation_step), None)
            last = max((x.last_mutation_step or 0 for x in t.tasks), default=0) or None
            lines.append(
                f"| {job} | {t.trial.split('__')[0]} | "
                f"{'-' if t.reward is None else int(t.reward)} | {t.total} | "
                f"{sum(x.inspecting for x in t.tasks)} | {t.mutating} | "
                f"{'-' if first is None else first} | {'-' if last is None else last} |"
            )
    return "\n".join(lines) + "\n"


def summary(jobs: dict[str, list[TrialReport]]) -> dict[str, object]:
    out: dict[str, object] = {}
    for job, trials in jobs.items():
        solved = [t for t in trials if t.reward == 1.0]
        failed = [t for t in trials if t.reward == 0.0]
        out[job] = {
            "trials": len(trials),
            "solved": len(solved),
            "solved_mutations": sum(t.mutating for t in solved),
            "failed_mutations": sum(t.mutating for t in failed),
            "failed_never_mutated": sum(1 for t in failed if t.mutating == 0),
            "solved_never_mutated": sum(1 for t in solved if t.mutating == 0),
            "solved_commands": sum(t.total for t in solved),
            "failed_commands": sum(t.total for t in failed),
            "trials_detail": [asdict(t) for t in trials],
        }
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job_dirs", nargs="+", type=Path)
    parser.add_argument("--json", type=Path)
    parser.add_argument("--markdown", action="store_true")
    args = parser.parse_args(argv)
    jobs = {d.name: read_job(d) for d in args.job_dirs}
    report = summary(jobs)
    if args.json:
        args.json.write_text(json.dumps(report, indent=2) + "\n")
    if args.markdown:
        sys.stdout.write(markdown(jobs))
    else:
        for job, counts in report.items():
            print(
                f"{job}: {counts['solved']}/{counts['trials']} solved; "
                f"commands {counts['solved_commands']} solved vs {counts['failed_commands']} failed; "
                f"mutating {counts['solved_mutations']} solved vs {counts['failed_mutations']} failed; "
                f"never mutated: {counts['failed_never_mutated']} failed, "
                f"{counts['solved_never_mutated']} solved"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
