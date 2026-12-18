"""Declared-mode coverage: a task that declares several commands must be *run* in each mode.

The family's target is measured, not imagined: `custom-memory-heap-crash` crashes in **release** but
not in debug (`g++ -O2 -DNDEBUG` against `-g -O0`, two different libstdc++ builds), and the local
teacher fails exactly `test_release_build_runs_without_crash` in five of five plain repetitions. A
teacher that compiles once, sees no crash, and finishes cannot tell which mode it exercised.

A mode is declared from the task instruction, never from a verifier test:

    name|shell command

and the check is *coverage*, not repetition: for each declared mode, did the proposer ever run a
command that contains it? A missing mode becomes an observation carrying the declared command, once
per step, until it is run. This is deliberately not `probes.py`: probes run the harness's own
command and hand back its output; modes only ask whether the proposer ever entered the mode at all.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable


@dataclass(frozen=True)
class Mode:
    name: str
    command: str


def parse_modes(items: list[str] | None) -> list[Mode]:
    """["release|g++ -O2 ..."] -> [Mode(...)]. Only the FIRST pipe is a delimiter."""
    out: list[Mode] = []
    for item in items or []:
        name, sep, command = item.partition("|")
        name, command = name.strip(), command.strip()
        if not sep or not name or not command:
            raise ValueError(f"a mode wants name|shell command, got {item!r}")
        out.append(Mode(name=name, command=command))
    return out


def _normalize(text: str) -> str:
    return " ".join((text or "").split())


def was_run(mode: Mode, history: Iterable[dict[str, Any]]) -> bool:
    """Did the proposer ever run this mode's declared command?

    **Token containment**, not string containment: a proposer legitimately inserts flags -
    `valgrind --error-exitcode=99 --leak-check=full /app/release` never contains the declared
    `valgrind /app/release` as a substring, and the measured consequence was a mode reported missing
    for 38 steps of an episode in which the proposer ran it. Every token of the declared command must
    appear in the run command; a token *prefix* counts, so `/app/release` matches a longer path but
    a reordered command still matches.
    """
    declared = _normalize(mode.command).split()
    if not declared:
        return False
    for observation in history:
        ran = _normalize(str(observation.get("command") or "")).split()
        if not ran:
            continue
        if all(any(token == part for part in ran) for token in declared):
            return True
    return False


def missing(
    modes: list[Mode], history: Iterable[dict[str, Any]], already: set[str] | None = None
) -> list[Mode]:
    """Declared modes the proposer has not yet entered, in declaration order.

    `already` is the caller's cumulative record of modes it has ever seen run. Coverage must be
    cumulative: the observation window drops old steps, and a release build run at step 2 is still
    run at step 40. Measured - without this the check reported both modes missing at 18 and 36 steps
    of the same episodes where the trace shows the exact command executed.
    """
    observations = list(history)
    done = set(already or ())
    return [mode for mode in modes if mode.name not in done and not was_run(mode, observations)]


def observations_for(modes: list[Mode], history: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """One observation per missing mode, addressed to the step that just closed."""
    observations = list(history)
    gone = missing(modes, observations)
    if not gone:
        return []
    step = max((int(o.get("step") or 0) for o in observations), default=0)
    return [
        {
            "step": step,
            "source": "mode",
            "command": f"mode {mode.name}",
            "exit_code": 1,
            "stdout": "",
            "stderr": (
                f"declared mode {mode.name!r} has never been run in this episode; the task "
                f"declares it as: {mode.command}. Run it and read what it says before finishing."
            ),
        }
        for mode in gone
    ]
