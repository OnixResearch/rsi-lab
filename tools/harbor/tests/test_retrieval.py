"""The retrieval proposer: lexical nearest pair, deterministic, honest about irrelevance."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from rwkv_clm_harbor.retrieval import Corpus, RetrievalProposer, query_text, tokenize


def _corpus(rows: list[dict]) -> Corpus:
    d = tempfile.mkdtemp()
    path = Path(d) / "pairs.jsonl"
    with open(path, "w") as fh:
        for i, r in enumerate(rows):
            fh.write(json.dumps({"id": str(i), **r}) + "\n")
    return Corpus.load([path])


ROWS = [
    {
        "question": "Write the best move for white to play to /app/move.txt in the form [src][dst].",
        "facts_text": "task.origin=root",
        "command": "ls -l /app/chess_board.png; python3 -c 'import chess'",
        "rationale": "locate the board image first",
        "source": "runs/harbor/x/chess__a/agent/trace.jsonl",
    },
    {
        "question": "Build sqlite with gcov instrumentation in /app.",
        "facts_text": "task.origin=root",
        "command": "./configure --enable-gcov && make -j8",
        "rationale": "configure then build",
        "source": "runs/harbor/x/sqlite__a/agent/trace.jsonl",
    },
    {
        "question": "Summarise the dates in the log file by range.",
        "facts_text": "task.origin=root",
        "command": "awk '{print $1}' /app/access.log | sort | uniq -c",
        "rationale": "group dates",
        "source": "runs/harbor/x/logs__a/agent/trace.jsonl",
    },
]


class RetrievalTests(unittest.TestCase):
    def test_tokenize_keeps_paths_and_drops_one_letter_tokens(self) -> None:
        self.assertEqual(tokenize("LS -l /app/x.png, a b"), ["ls", "/app/x.png"])

    def test_the_nearest_pair_wins_and_the_score_is_reported(self) -> None:
        c = _corpus(ROWS)
        hits = c.search("build sqlite with gcov", k=3)
        self.assertGreaterEqual(len(hits), 1)
        score, pair = hits[0]
        self.assertIn("gcov", pair.command)
        self.assertGreater(score, 0)

    def test_a_query_that_matches_nothing_proposes_nothing(self) -> None:
        c = _corpus(ROWS)
        self.assertEqual(c.search("kubernetes ingress tls", k=3, min_score=0.0), [])

    def test_min_score_refuses_a_weak_match(self) -> None:
        c = _corpus(ROWS)
        self.assertEqual(c.search("build sqlite with gcov", k=3, min_score=50.0), [])

    def test_one_proposal_per_distinct_command(self) -> None:
        rows = ROWS + [dict(ROWS[1]), dict(ROWS[1])]
        c = _corpus(rows)
        hits = c.search("build sqlite with gcov", k=3)
        self.assertEqual(len({p.command for _s, p in hits}), len(hits))

    def test_propose_returns_bounded_proposals_with_a_reason(self) -> None:
        c = _corpus(ROWS)
        p = RetrievalProposer(corpus=c, k=2)
        out = __import__("asyncio").run(
            p.propose({"question": "build sqlite with gcov", "observations": [], "max": 2})
        )
        self.assertLessEqual(len(out), 2)
        self.assertTrue(all(o.command for o in out))
        self.assertIn("rank 0", out[0].rationale)
        self.assertEqual(p.summary()["calls"], 1)

    def test_proposals_are_the_bridges_protocol_objects_not_dicts(self) -> None:
        #: The environment server reads `.sql` off every proposal: a dict reaches it as an
        #: AttributeError and the task then proposes nothing at all (measured:
        #: runs/harbor/terminal_20261028c/tb-heldout-retrieval).
        c = _corpus(ROWS)
        out = __import__("asyncio").run(
            RetrievalProposer(corpus=c, k=2).propose({"question": "build sqlite with gcov", "max": 2})
        )
        for p in out:
            self.assertEqual(p.sql, "")
            self.assertTrue(p.command)
            self.assertTrue(p.id)

    def test_query_text_includes_recent_observations(self) -> None:
        q = query_text(
            {
                "question": "q",
                "observations": [
                    {"command": "ls /app", "stdout": "", "stderr": ""},
                    {"command": "make -j8", "stdout": "gcc: not found", "stderr": ""},
                ],
            }
        )
        self.assertIn("make -j8", q)
        self.assertIn("gcc: not found", q)


if __name__ == "__main__":
    unittest.main()
