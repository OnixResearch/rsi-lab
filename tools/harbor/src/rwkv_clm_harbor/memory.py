"""Cross-episode memory: what actually verified a similar task, kept between trials.

A harness component the ablation in Agentic Harness Engineering ranks highest (+5.6 pass@1
points on Terminal-Bench 2, above tools at +3.3 and middleware at +2.2). Ours is *procedural*,
not state: the earlier test of carrying an agent's recurrent state across episodes was a NO-GO
(docs/RESULTS.md, "Seeded agents"), so what crosses episodes here is only the record of which
commands ran cleanly as an acceptance check on a similar instruction.

One JSONL file on the host, appended after every trial that has a self-check part and read before
the next one. Retrieval is lexical over the instruction (the same BM25 as the proposer corpus), so
no model is involved and the memory can be inspected by a human.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .retrieval import tokenize

#: How many past trials may contribute a note.
MAX_NOTES = 3
#: How many verified commands one note may carry.
MAX_COMMANDS_PER_NOTE = 6


@dataclass
class Note:
    instruction_digest: str
    instruction_prefix: str
    requirements: list[str]
    verified: list[str] = field(default_factory=list)
    exit_codes: list[int] = field(default_factory=list)


#: Instruction prose shares these; they carry no task identity.
_STOPWORDS = frozenset(
    """
    the and for with that this your you should must will can may into from have has are was were
    its it's them then than there their they our out all any one two use used using make made
    file files task tasks solution code run runs need needs also only not but per via e.g the
    """.split()
)


def _content_tokens(text: str) -> list[str]:
    return [t for t in tokenize(text) if t not in _STOPWORDS and len(t) > 2]


def _idf_like_overlap(a: list[str], b: list[str]) -> float:
    """Overlap of two instructions' content tokens, normalised by the recalled one's size."""
    sa, sb = set(a), set(b)
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / (len(sb) ** 0.5)


@dataclass
class TaskMemory:
    path: Path
    notes: list[Note] = field(default_factory=list)

    @classmethod
    def open(cls, path: Path) -> "TaskMemory":
        mem = cls(path=path.expanduser())
        if mem.path.is_file():
            with open(mem.path, errors="replace") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        r = json.loads(line)
                    except ValueError:
                        continue
                    mem.notes.append(
                        Note(
                            instruction_digest=str(r.get("instruction_digest") or ""),
                            instruction_prefix=str(r.get("instruction_prefix") or ""),
                            requirements=list(r.get("requirements") or []),
                            verified=list(r.get("verified") or []),
                            exit_codes=list(r.get("exit_codes") or []),
                        )
                    )
        #: One note per instruction digest, the newest: a repetition of the same six tasks must
        #: not let its own earlier trials crowd out the others.
        if mem.notes:
            newest: dict[str, Note] = {}
            for n in mem.notes:
                newest[n.instruction_digest] = n
            mem.notes = list(newest.values())
        return mem

    def _write(self, note: Note) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        row = {
            "instruction_digest": note.instruction_digest,
            "instruction_prefix": note.instruction_prefix,
            "requirements": note.requirements,
            "verified": note.verified,
            "exit_codes": note.exit_codes,
        }
        with open(self.path, "a") as fh:
            fh.write(json.dumps(row, sort_keys=True) + "\n")
        self.notes.append(note)

    def retrieve(self, instruction: str, limit: int = MAX_NOTES) -> list[Note]:
        """Past trials on a lexically similar instruction, best first; unrelated ones are dropped."""
        want = _content_tokens(instruction)
        scored: list[tuple[float, Note]] = []
        for n in self.notes:
            score = _idf_like_overlap(_content_tokens(n.instruction_prefix), want)
            if score >= 0.4:
                scored.append((score, n))
        scored.sort(key=lambda sn: (-sn[0], sn[1].instruction_digest))
        return [n for _s, n in scored[:limit]]

    def remember(
        self,
        instruction: str,
        requirements: list[str],
        observations: list[dict[str, Any]],
        limit: int = MAX_COMMANDS_PER_NOTE,
    ) -> Note:
        """Record the self-check commands that ran cleanly, for a later similar instruction."""
        verified: list[str] = []
        codes: list[int] = []
        for o in observations:
            cmd = str(o.get("command") or "").strip()
            code = o.get("exit_code")
            if not cmd or code != 0 or o.get("timed_out"):
                continue
            if cmd in verified:
                continue
            verified.append(cmd)
            codes.append(int(code))
            if len(verified) >= limit:
                break
        note = Note(
            instruction_digest=hashlib.sha256(instruction.encode()).hexdigest()[:16],
            instruction_prefix=instruction.split("\n")[0][:300],
            requirements=requirements[:20],
            verified=verified,
            exit_codes=codes,
        )
        self._write(note)
        return note


def note_text(notes: list[Note]) -> str:
    """The memory's contribution to a self-check part's question, or ''."""
    if not notes:
        return ""
    lines = ["", "Earlier trials of similar tasks recorded these checks as what verified the work:"]
    for i, n in enumerate(notes, start=1):
        lines.append(f"{i}. ({n.instruction_prefix[:120]})")
        for cmd in n.verified:
            lines.append(f"   - $ {cmd[:400]}")
        if not n.verified:
            lines.append("   - (no command verified anything; the acceptance check was not run)")
    lines.append("Treat them as leads, not as the answer: run what this task needs.")
    return "\n".join(lines)


def memory_env_instruction(request: dict[str, Any]) -> str:
    return str(request.get("question") or "")
