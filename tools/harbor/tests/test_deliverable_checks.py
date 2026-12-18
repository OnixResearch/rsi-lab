"""Structural deliverable checks: declared from the instruction, reported as observations."""
from __future__ import annotations

import asyncio
import unittest
from dataclasses import dataclass

from rwkv_clm_harbor.deliverable import Requirement, check_command, parse_requirements, unmet


@dataclass
class _Result:
    exit_code: int = 0


class _Environment:
    """Answers like the container would: exit 0 for a requirement the artifact meets."""

    def __init__(self, answers: list[int]) -> None:
        self.answers = list(answers)
        self.commands: list[str] = []

    async def exec(self, command: str, timeout_sec=None):
        self.commands.append(command)
        return _Result(exit_code=self.answers.pop(0))


class ParseTests(unittest.TestCase):
    def test_three_parts_become_a_requirement(self) -> None:
        self.assertEqual(
            parse_requirements(["/app/x.vim|:wq|missing exit"]),
            [Requirement(path="/app/x.vim", regex=":wq", message="missing exit")],
        )

    def test_a_regex_may_contain_a_pipe(self) -> None:
        self.assertEqual(
            parse_requirements(["/app/x.vim|^:(wq|x)$|missing exit"]),
            [Requirement(path="/app/x.vim", regex="^:(wq|x)$", message="missing exit")],
        )

    def test_two_parts_are_refused(self) -> None:
        with self.assertRaises(ValueError):
            parse_requirements(["/app/x.vim|:wq"])

    def test_an_empty_regex_is_refused(self) -> None:
        with self.assertRaises(ValueError):
            parse_requirements(["/app/x.vim||message"])

    def test_a_check_needs_both_delimiters_and_a_path(self) -> None:
        with self.assertRaisesRegex(ValueError, r"wants path\|regex\|message"):
            parse_requirements(["/app/x.vim|^ok$"])
        with self.assertRaisesRegex(ValueError, "needs a path and a regex"):
            parse_requirements(["|^ok$|message"])

    def test_no_items_is_no_checks(self) -> None:
        self.assertEqual(parse_requirements(None), [])


class CommandTests(unittest.TestCase):
    def test_the_probe_quotes_the_path_and_regex(self) -> None:
        command = check_command(Requirement(path="/app/a b.vim", regex=":wq|:x", message=""))
        self.assertIn("test -f", command)
        self.assertIn("grep -Eq", command)
        self.assertIn("'/app/a b.vim'", command)
        self.assertIn("':wq|:x'", command)


class UnmetTests(unittest.TestCase):
    def test_only_the_failing_requirements_are_reported(self) -> None:
        env = _Environment([0, 1])
        reqs = parse_requirements(["a|1|ma", "b|2|mb"])
        missing = asyncio.run(unmet(env, reqs))
        self.assertEqual([m.message for m in missing], ["mb"])
        self.assertEqual(len(env.commands), 2)

    def test_a_missing_artifact_is_reported(self) -> None:
        env = _Environment([1])
        missing = asyncio.run(unmet(env, parse_requirements(["a|1|ma"])))
        self.assertEqual([m.path for m in missing], ["a"])


class HistoryTests(unittest.TestCase):
    """The server appends unmet requirements and never accumulates stale ones."""

    def test_a_check_observation_carries_what_is_missing(self) -> None:
        from rwkv_clm_harbor.terminal import EnvironmentServer

        env = _Environment([1])
        server = EnvironmentServer(
            socket_path=None,  # unused by the checks
            environment=env,
            proposer=None,  # unused by the checks
            deliverable_checks=parse_requirements(["a|1|the exit line"]),
        )
        history = [{"step": 3, "command": "ls", "exit_code": 0, "stdout": "x", "stderr": ""}]
        asyncio.run(server._check_deliverables(history))
        notes = [o for o in history if o.get("source") == "deliverable_check"]
        self.assertEqual(len(notes), 1)
        self.assertEqual(notes[0]["stderr"], "the exit line")
        self.assertEqual(notes[0]["exit_code"], 1)

    def test_a_met_requirement_leaves_no_note(self) -> None:
        from rwkv_clm_harbor.terminal import EnvironmentServer

        env = _Environment([0])
        server = EnvironmentServer(
            socket_path=None, environment=env, proposer=None,
            deliverable_checks=parse_requirements(["a|1|the exit line"]),
        )
        history = [{"step": 3, "command": "ls", "exit_code": 0, "stdout": "x", "stderr": ""}]
        asyncio.run(server._check_deliverables(history))
        self.assertEqual([o for o in history if o.get("source") == "deliverable_check"], [])

    def test_a_second_check_replaces_the_first_note(self) -> None:
        from rwkv_clm_harbor.terminal import EnvironmentServer

        env = _Environment([1, 0])
        server = EnvironmentServer(
            socket_path=None, environment=env, proposer=None,
            deliverable_checks=parse_requirements(["a|1|the exit line"]),
        )
        history = [{"step": 3, "command": "ls", "exit_code": 0, "stdout": "x", "stderr": ""}]
        asyncio.run(server._check_deliverables(history))
        self.assertEqual(len([o for o in history if o.get("source") == "deliverable_check"]), 1)
        asyncio.run(server._check_deliverables(history))
        self.assertEqual([o for o in history if o.get("source") == "deliverable_check"], [])


if __name__ == "__main__":
    unittest.main()
