"""Budget forcing for the deliverable (`commit_by`, issue #26): when it triggers, and when it must not."""
from __future__ import annotations

import asyncio
import unittest
from dataclasses import dataclass
from pathlib import Path

from rwkv_clm_harbor.teacher import TeacherProposer
from rwkv_clm_harbor.terminal import EnvironmentServer

THREE = (
    '{"commands": [{"command": "ls /app"}, {"command": "file /app/board.png"}, '
    '{"command": "echo e2e4 > /app/move.txt"}]}'
)
WRITES = '{"commands": [{"command": "echo e2e4 > /app/move.txt"}, {"command": "ls /app"}]}'


@dataclass
class _Result:
    stdout: str = ""
    exit_code: int = 0


class _Container:
    """Answers `cksum` probes from a script of states; `None` raises like a dead exec."""

    def __init__(self, states: list[str | None]) -> None:
        self.states = list(states)

    async def exec(self, command: str, timeout_sec=None):
        state = self.states.pop(0)
        if state is None:
            raise RuntimeError("exec failed")
        return _Result(stdout=state + "\n")


def _server(states: list[str | None], paths: list[str]) -> EnvironmentServer:
    return EnvironmentServer(socket_path=None, environment=_Container(states), proposer=None, commit_paths=paths)


def _proposer(replies: list[str] | None = None, **kw) -> tuple[TeacherProposer, list[str]]:
    """A proposer whose teacher answers from `replies` in order (then THREE), recording each prompt."""
    p = TeacherProposer(python=Path("/bin/true"), repo=Path("/tmp"), max_steps=4, **kw)
    prompts: list[str] = []
    queue = list(replies or [])

    async def fake_call(prompt: str) -> dict:
        prompts.append(prompt)
        return {"ok": True, "text": queue.pop(0) if queue else THREE}

    p._call = fake_call  # type: ignore[method-assign]
    return p, prompts


def _ask(p: TeacherProposer, written: dict | None, task: str = "env-1") -> list[str]:
    request = {"task": task, "question": "Write the best move to /app/move.txt.", "observations": []}
    if written is not None:
        request["deliverables_written"] = written
    return [x.command for x in asyncio.run(p.propose(request))]


class WrittenDetectionTests(unittest.TestCase):
    def test_a_deliverable_absent_at_the_start_counts_once_it_exists(self) -> None:
        server = _server(["absent", "absent", "3141 5 /app/move.txt"], ["/app/move.txt"])
        seen = [asyncio.run(server._deliverables_written()) for _ in range(3)]
        self.assertEqual([s["/app/move.txt"] for s in seen], [False, False, True])

    def test_a_preexisting_deliverable_counts_only_when_its_content_changes(self) -> None:
        server = _server(["111 5 /app/x", "111 5 /app/x", "222 6 /app/x"], ["/app/x"])
        seen = [asyncio.run(server._deliverables_written())["/app/x"] for _ in range(3)]
        self.assertEqual(seen, [False, False, True])

    def test_a_failed_probe_reports_no_state_for_its_path(self) -> None:
        server = _server([None], ["/app/x"])
        self.assertEqual(asyncio.run(server._deliverables_written()), {})


class TriggerTests(unittest.TestCase):
    def test_the_write_is_required_once_the_fraction_of_the_budget_is_used(self) -> None:
        p, prompts = _proposer(commit_by=0.5, commit_paths=["/app/move.txt"])
        offered = [_ask(p, {"/app/move.txt": False}) for _ in range(3)]
        self.assertEqual([len(o) for o in offered], [3, 3, 1], "two steps explore; the third must write")
        self.assertNotIn("has not been written", prompts[1])
        self.assertIn("/app/move.txt has not been written", prompts[2])
        self.assertEqual(
            p.summary()["commit_forced"],
            [{"task": "env-1", "step": 3, "paths": ["/app/move.txt"], "reasked": True, "complied": False}],
        )

    def test_a_forced_step_that_ignores_the_deliverable_is_reasked_once_with_the_reason(self) -> None:
        p, prompts = _proposer([THREE, THREE, THREE, WRITES], commit_by=0.5, commit_paths=["/app/move.txt"])
        offered = [_ask(p, {"/app/move.txt": False}) for _ in range(3)]
        self.assertEqual(offered[2], ["echo e2e4 > /app/move.txt"], "the re-asked answer is what runs")
        self.assertEqual(len(prompts), 4, "one extra call, only on the forced step")
        self.assertIn("does not write /app/move.txt", prompts[3])
        self.assertEqual(p.summary()["commit_forced"][0] | {}, {"task": "env-1", "step": 3,
                         "paths": ["/app/move.txt"], "reasked": True, "complied": True})

    def test_a_compliant_forced_answer_is_not_reasked(self) -> None:
        p, prompts = _proposer([THREE, THREE, WRITES], commit_by=0.5, commit_paths=["/app/move.txt"])
        offered = [_ask(p, {"/app/move.txt": False}) for _ in range(3)]
        self.assertEqual((offered[2], len(prompts)), (["echo e2e4 > /app/move.txt"], 3))
        self.assertEqual(p.summary()["commit_forced"][0]["reasked"], False)

    def test_a_deliverable_written_before_the_threshold_is_never_forced(self) -> None:
        p, prompts = _proposer(commit_by=0.25, commit_paths=["/app/move.txt"])
        offered = [_ask(p, {"/app/move.txt": True}) for _ in range(4)]
        self.assertEqual([len(o) for o in offered], [3, 3, 3, 3])
        self.assertFalse(any("has not been written" in x for x in prompts))

    def test_without_a_declared_path_commit_by_does_nothing(self) -> None:
        p, prompts = _proposer(commit_by=0.25)
        self.assertEqual([len(_ask(p, None)) for _ in range(4)], [3, 3, 3, 3])
        self.assertEqual(p.summary()["commit_forced"], [])

    def test_an_unknown_deliverable_state_never_forces_a_write(self) -> None:
        p, _ = _proposer(commit_by=0.25, commit_paths=["/app/move.txt"])
        self.assertEqual([len(_ask(p, {})) for _ in range(4)], [3, 3, 3, 3])

    def test_the_server_state_reaches_the_proposer_and_releases_it_after_the_write(self) -> None:
        server = _server(["absent", "absent", "absent", "9 5 /app/move.txt"], ["/app/move.txt"])
        p, _ = _proposer(commit_by=0.5, commit_paths=["/app/move.txt"])
        offered = []
        for step in range(4):
            request = {"task": "env-1", "question": "q", "observations": [], "agent": "w1"}
            enriched = asyncio.run(server._remember(request))
            offered.append(len(asyncio.run(p.propose(enriched))))
        self.assertEqual(offered, [3, 3, 1, 3], "forced at the threshold, released once the file changed")


class OptionTests(unittest.TestCase):
    def test_commit_by_is_a_teacher_option_and_a_fraction(self) -> None:
        from pydantic import ValidationError

        from rwkv_clm_harbor.terminal_agent import TerminalSwarmOptions

        for kw in ({"proposer": "none", "commit_by": 0.5}, {"proposer": "teacher", "commit_by": 0.0},
                   {"proposer": "teacher", "commit_by": 1.5}):
            with self.assertRaises(ValidationError):
                TerminalSwarmOptions(swarm_binary=Path("/bin/true"), **kw)
        ok = TerminalSwarmOptions(swarm_binary=Path("/bin/true"), proposer="teacher", commit_by=0.5,
                                  commit_paths=["/app/move.txt"])
        self.assertEqual((ok.commit_by, ok.commit_paths), (0.5, ["/app/move.txt"]))


if __name__ == "__main__":
    unittest.main()
