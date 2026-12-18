"""Executable instruction probes: run after a propose step, reported with their output."""
from __future__ import annotations

import asyncio
import unittest
from dataclasses import dataclass

from rwkv_clm_harbor.probes import Probe, parse_probes, probe_excerpt


@dataclass
class _Result:
    exit_code: int = 0
    stdout: str = ""
    stderr: str = ""


class _Environment:
    def __init__(self, results: list[_Result]) -> None:
        self.results = list(results)
        self.commands: list[str] = []

    async def exec(self, command: str, timeout_sec=None):
        self.commands.append(command)
        return self.results.pop(0)


class ParseTests(unittest.TestCase):
    def test_name_and_command_are_split_on_the_first_pipe(self) -> None:
        self.assertEqual(
            parse_probes(["equivalence|sqlite3 a | head -3"]),
            [Probe(name="equivalence", command="sqlite3 a | head -3")],
        )

    def test_a_missing_command_is_refused(self) -> None:
        with self.assertRaises(ValueError):
            parse_probes(["equivalence|"])

    def test_a_probe_needs_a_name(self) -> None:
        with self.assertRaisesRegex(ValueError, r"a probe wants name\|command"):
            parse_probes(["|python3 check.py"])

    def test_no_items_is_no_probes(self) -> None:
        self.assertEqual(parse_probes(None), [])


class ExcerptTests(unittest.TestCase):
    def test_the_tail_is_kept(self) -> None:
        self.assertEqual(probe_excerpt("x" * 5000, limit=10), "x" * 10)


class RunTests(unittest.TestCase):
    def _server(self, env):
        from rwkv_clm_harbor.terminal import EnvironmentServer

        return EnvironmentServer(
            socket_path=None, environment=env, proposer=None,
            probes=parse_probes(["equivalence|cmp a b"]),
        )

    def test_a_failing_probe_becomes_an_observation_with_its_output(self) -> None:
        env = _Environment([_Result(exit_code=1, stdout="OUTPUT DIFFERS\n-1 +2\n")])
        history = [{"step": 2, "command": "ls", "exit_code": 0, "stdout": "", "stderr": ""}]
        asyncio.run(self._server(env)._run_probes(history))
        notes = [o for o in history if o.get("source") == "instruction_probe"]
        self.assertEqual(len(notes), 1)
        self.assertEqual(notes[0]["command"], "probe equivalence")
        self.assertIn("OUTPUT DIFFERS", notes[0]["stdout"])

    def test_a_passing_probe_leaves_no_observation(self) -> None:
        env = _Environment([_Result(exit_code=0)])
        history = [{"step": 2, "command": "ls", "exit_code": 0, "stdout": "", "stderr": ""}]
        asyncio.run(self._server(env)._run_probes(history))
        self.assertEqual([o for o in history if o.get("source") == "instruction_probe"], [])

    def test_a_second_run_does_not_accumulate(self) -> None:
        env = _Environment([_Result(exit_code=1), _Result(exit_code=1)])
        history = [{"step": 2, "command": "ls", "exit_code": 0, "stdout": "", "stderr": ""}]
        server = self._server(env)
        asyncio.run(server._run_probes(history))
        asyncio.run(server._run_probes(history))
        self.assertEqual(len([o for o in history if o.get("source") == "instruction_probe"]), 1)


if __name__ == "__main__":
    unittest.main()
