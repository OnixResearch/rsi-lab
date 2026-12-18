"""Executable probes: the instruction's own acceptance test, run and reported back.

A deliverable check (`deliverable.py`) inspects text. A probe *runs* something the instruction says
must hold and hands back what it printed. Measured rationale: `large-scale-text-editing`'s compliance
gap was reachable by observation once and its byte-equivalence gap was reachable by nothing; the
difference is feedback - a diff says how the artifact is wrong, a checklist cannot.

A probe is declared from the task instruction, never from a verifier test:

    name|shell command

The command runs after every propose step; a non-zero exit becomes an observation carrying the
probe's own stdout/stderr tail (for the equivalence probe: the diff itself).
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Probe:
    name: str
    command: str


def parse_probes(items: list[str] | None) -> list[Probe]:
    """["equivalence|sqlite3 ..."] -> [Probe(...)].

    Only the FIRST pipe is a delimiter: a shell command is full of pipes.
    """
    out: list[Probe] = []
    for item in items or []:
        name, sep, command = item.partition("|")
        name, command = name.strip(), command.strip()
        if not sep or not name or not command:
            raise ValueError(f"a probe wants name|command, got {item!r}")
        out.append(Probe(name=name, command=command))
    return out


def probe_excerpt(text: str, limit: int = 1200) -> str:
    """What the proposer sees: the tail of what the probe printed."""
    text = text or ""
    return text[-limit:]
