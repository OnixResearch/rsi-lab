"""Structural deliverable checks: the instruction's own component list, inspected.

Prompt paragraphs cannot close a compliance gap: measured on `large-scale-text-editing`, three
repetitions with a paragraph that named "the closing step" still produced a script without one
(docs/RESULTS.md, "deliverable-checklist guidance"). So the requirement is checked where it lives -
in the artifact - and an unmet one reaches the proposer as an *observation*, the signal the proposer
already knows how to act on.

A requirement is declared from the task instruction, never from a verifier test:

    path|regex|message

`path` is the artifact, `regex` an extended regex the artifact must match at least once, `message`
what to say when it does not. Only the first and last `|` are delimiters (the regex may contain
`|` itself, which an extended regex almost always does). Declaring a check is opt-in per arm (`teacher_deliverable_checks`).
"""
from __future__ import annotations

import shlex
from dataclasses import dataclass


@dataclass(frozen=True)
class Requirement:
    path: str
    regex: str
    message: str


def parse_requirements(items: list[str] | None) -> list[Requirement]:
    """["/app/x.vim|:wq|missing exit line"] -> [Requirement(...)]."""
    out: list[Requirement] = []
    for item in items or []:
        # An extended regex itself contains `|`, so only the FIRST and LAST pipes are delimiters:
        # everything between them is the regex.
        head, sep, tail = item.partition("|")
        regex, sep2, message = tail.rpartition("|")
        if not sep or not sep2:
            raise ValueError(f"a deliverable check wants path|regex|message, got {item!r}")
        path, regex, message = (p.strip() for p in (head, regex, message))
        if not path or not regex:
            raise ValueError(f"a deliverable check needs a path and a regex: {item!r}")
        out.append(Requirement(path=path, regex=regex, message=message or f"{path} misses {regex}"))
    return out


def check_command(requirement: Requirement) -> str:
    """One read-only shell probe: exit 0 iff the artifact exists and matches."""
    return (
        f"test -f {shlex.quote(requirement.path)} && "
        f"grep -Eq -- {shlex.quote(requirement.regex)} {shlex.quote(requirement.path)}"
    )


async def unmet(environment, requirements: list[Requirement]) -> list[Requirement]:
    """Which requirements the container's artifacts do not meet (read-only; never a step)."""
    missing: list[Requirement] = []
    for requirement in requirements:
        result = await environment.exec(check_command(requirement), timeout_sec=20)
        if int(getattr(result, "exit_code", 1) or 0) != 0:
            missing.append(requirement)
    return missing
