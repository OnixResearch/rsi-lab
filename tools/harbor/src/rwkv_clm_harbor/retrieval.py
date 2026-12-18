"""A proposer with no model: retrieve the nearest recorded (observations -> command) pair.

The teacher arm proved the runtime can follow a competent proposer (5/6, three times); the
`none` arm proved the head alone proposes nothing competitive (0/6). This is the third point:
what the swarm can do by itself, given only what it has already been shown, with no frontier
model in the loop.

Retrieval is lexical (BM25) over the reconstructed corpus the traces carry
(`python/scripts/build_proposal_corpus.py`). The score is reported per proposal so a receipt
says why it was retrieved, and `--min-score` lets a run refuse to propose rather than propose
something irrelevant.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

from .terminal import Proposal

_TOKEN = re.compile(r"[a-z0-9_.\-/]{2,}")

#: BM25 constants (the standard defaults; nothing here is tuned on the benchmark).
BM25_K1 = 1.5
BM25_B = 0.75


def tokenize(text: str) -> list[str]:
    #: Flags like `-l` are punctuation with a letter attached: they carry no task meaning.
    return [t for t in _TOKEN.findall(text.lower()) if not t.startswith("-")]


def query_text(request: dict[str, Any], max_observations: int = 4) -> str:
    """What the proposer sees, as one string: the question, the facts, recent observations."""
    parts: list[str] = [str(request.get("question") or "")]
    for obs in (request.get("observations") or [])[-max_observations:]:
        cmd = str(obs.get("command") or "")
        out = str(obs.get("stdout") or "")
        err = str(obs.get("stderr") or "")
        parts.append(cmd)
        parts.append(out[:1200])
        parts.append(err[:400])
    return "\n".join(p for p in parts if p)


@dataclass(frozen=True)
class Pair:
    id: str
    question: str
    facts_text: str
    command: str
    rationale: str
    source: str


@dataclass
class Corpus:
    pairs: list[Pair]
    df: Counter = field(default_factory=Counter)
    idf: dict[str, float] = field(default_factory=dict)
    tf: list[Counter] = field(default_factory=list)
    lengths: list[int] = field(default_factory=list)
    avg_len: float = 1.0

    @classmethod
    def load(cls, paths: Iterable[Path]) -> "Corpus":
        pairs: list[Pair] = []
        for path in paths:
            with open(path, errors="replace") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    r = json.loads(line)
                    pairs.append(
                        Pair(
                            id=str(r.get("id") or ""),
                            question=str(r.get("question") or ""),
                            facts_text=str(r.get("facts_text") or ""),
                            command=str(r.get("command") or ""),
                            rationale=str(r.get("rationale") or ""),
                            source=str(r.get("source") or ""),
                        )
                    )
        corpus = cls(pairs=pairs)
        corpus._index()
        return corpus

    def _document(self, p: Pair) -> list[str]:
        return tokenize(p.question + "\n" + p.facts_text)

    def _index(self) -> None:
        df: Counter = Counter()
        self.tf = []
        self.lengths = []
        for p in self.pairs:
            toks = self._document(p)
            counts = Counter(toks)
            self.tf.append(counts)
            self.lengths.append(len(toks))
            for t in counts:
                df[t] += 1
        self.df = df
        n = max(len(self.pairs), 1)
        self.idf = {t: math.log(1.0 + (n - c + 0.5) / (c + 0.5)) for t, c in df.items()}
        self.avg_len = (sum(self.lengths) / n) or 1.0

    def search(self, query: str, k: int = 3, min_score: float = 0.0) -> list[tuple[float, Pair]]:
        qtoks = tokenize(query)
        if not qtoks or not self.pairs:
            return []
        qcounts = Counter(qtoks)
        scored: list[tuple[float, Pair]] = []
        for i, p in enumerate(self.pairs):
            score = 0.0
            tf = self.tf[i]
            norm = BM25_K1 * (1.0 - BM25_B + BM25_B * (self.lengths[i] / self.avg_len))
            for t, qn in qcounts.items():
                f = tf.get(t)
                if not f:
                    continue
                score += qn * self.idf[t] * (f * (BM25_K1 + 1.0)) / (f + norm)
            if score > min_score:
                scored.append((score, p))
        scored.sort(key=lambda sp: (-sp[0], sp[1].id))
        #: One proposal per distinct command: a duplicate is not a second idea.
        seen: set[str] = set()
        out: list[tuple[float, Pair]] = []
        for score, p in scored:
            if p.command in seen:
                continue
            seen.add(p.command)
            out.append((score, p))
            if len(out) >= k:
                break
        return out


@dataclass
class RetrievalProposer:
    """The retrieved pair is the proposal; the receipt says which pair and why."""

    corpus: Corpus
    k: int = 3
    min_score: float = 0.0
    calls: int = 0
    retrieved: list[dict[str, Any]] = field(default_factory=list)

    async def propose(self, request: dict[str, Any]) -> list[Proposal]:
        self.calls += 1
        q = query_text(request)
        hits = self.corpus.search(q, k=self.k, min_score=self.min_score)
        out: list[Proposal] = []
        for rank, (score, p) in enumerate(hits):
            why = f"retrieved from {p.source.split('/')[-3] if '/' in p.source else p.source} (bm25 {score:.2f}, rank {rank})"
            if p.rationale:
                why += f": {p.rationale[:160]}"
            out.append(Proposal(id=f"r{rank}", command=p.command, rationale=why))
            self.retrieved.append({"rank": rank, "score": round(score, 3), "id": p.id, "command": p.command[:120]})
        return out[: int(request.get("max") or self.k)]

    def summary(self) -> dict[str, Any]:
        return {
            "proposer": "retrieval",
            "corpus_pairs": len(self.corpus.pairs),
            "calls": self.calls,
            "k": self.k,
            "min_score": self.min_score,
            "retrieved": self.retrieved[:200],
        }
