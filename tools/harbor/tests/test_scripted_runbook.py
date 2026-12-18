"""A frozen runbook replayed command for command (issue #32, RSR rewrite arm).

`proposer=scripted` offers the n-th step of a measured trajectory at the n-th proposal request, so the rewrite arm
re-executes a cleaned runbook with no proposer in the loop. These cases pin the loader's shape and its fail-closed
refusals.
"""
from __future__ import annotations

import asyncio
import json
import tempfile
import unittest
from pathlib import Path

from rwkv_clm_harbor.terminal import ScriptedProposer


def runbook(payload: object) -> Path:
    path = Path(tempfile.mkdtemp()) / "runbook.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


class RunbookTests(unittest.TestCase):
    def test_each_request_gets_the_next_step_and_then_nothing(self) -> None:
        proposer = ScriptedProposer.from_json(
            runbook({"t0": [["ls -la /app"], ["cat a.txt", "cat b.txt"]]})
        )
        first = asyncio.run(proposer.propose({"task": "t0", "observations": []}))
        second = asyncio.run(proposer.propose({"task": "t0", "observations": [{"step": 0}]}))
        third = asyncio.run(proposer.propose({"task": "t0", "observations": [{"step": 0}, {"step": 1}]}))
        self.assertEqual([p.command for p in first], ["ls -la /app"])
        self.assertEqual([p.command for p in second], ["cat a.txt", "cat b.txt"])
        self.assertEqual(third, [], "an exhausted runbook proposes nothing")

    def test_candidates_carry_their_step_and_index(self) -> None:
        proposer = ScriptedProposer.from_json(runbook({"t0": [["a", "b"]]}))
        got = asyncio.run(proposer.propose({"task": "t0", "observations": []}))
        self.assertEqual([p.id for p in got], ["t0-s0-c0", "t0-s0-c1"])

    def test_a_runbook_without_steps_for_the_task_proposes_nothing(self) -> None:
        proposer = ScriptedProposer.from_json(runbook({"other": [["ls"]]}))
        self.assertEqual(asyncio.run(proposer.propose({"task": "t0", "observations": []})), [])

    def test_malformed_runbooks_are_refused(self) -> None:
        for payload in ({}, [], {"t0": []}, {"t0": [[]]}, {"t0": [[""]]}, {"t0": [[1]]}, {"": [["ls"]]}):
            with self.subTest(payload=payload), self.assertRaises(ValueError):
                ScriptedProposer.from_json(runbook(payload))


class OptionTests(unittest.TestCase):
    def test_the_scripted_proposer_needs_a_runbook(self) -> None:
        from pydantic import ValidationError

        from rwkv_clm_harbor.terminal_agent import TerminalSwarmOptions

        with self.assertRaisesRegex(ValidationError, "scripted_runbook"):
            TerminalSwarmOptions(swarm_binary=Path("/bin/true"), proposer="scripted")
        ok = TerminalSwarmOptions(
            swarm_binary=Path("/bin/true"), proposer="scripted", scripted_runbook=Path("/tmp/r.json")
        )
        self.assertEqual(ok.proposer, "scripted")


if __name__ == "__main__":
    unittest.main()
