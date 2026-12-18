"""Declared knowledge: a fact the instruction implies, handed to the proposer once.

Every other family in this module hands the proposer **evidence about its own work** - a checklist, a
probe's output, a counterexample, a mode it never ran. The measured lesson from the eight-repetition
release-crash arm is that evidence saturates: the teacher now runs the failing binary under Valgrind
and still fails the subtest, because the missing thing is not observation but a fact about
optimisation and undefined behaviour.

A knowledge item is genus knowledge, never the task's solution:

    name|statement

It reaches the proposer as an observation on the first propose of the episode and never again. The
statement must be derivable from the task instruction plus public knowledge; nothing here may name a
fix, a line, or a verifier test.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Knowledge:
    name: str
    statement: str


def parse_knowledge(items: list[str] | None) -> list[Knowledge]:
    """["flags|-DNDEBUG removes assert(): UB behind an assert is invisible in debug"] -> [...]."""
    out: list[Knowledge] = []
    for item in items or []:
        name, sep, statement = item.partition("|")
        name, statement = name.strip(), statement.strip()
        if not sep or not name or not statement:
            raise ValueError(f"a knowledge item wants name|statement, got {item!r}")
        out.append(Knowledge(name=name, statement=statement))
    return out


def observations_for(items: list[Knowledge], step: int = 1) -> list[dict]:
    """One observation per declared fact, addressed to the episode's first step."""
    return [
        {
            "step": step,
            "source": "knowledge",
            "command": f"knowledge {item.name}",
            "exit_code": 0,
            "stdout": item.statement,
            "stderr": "",
        }
        for item in items
    ]
