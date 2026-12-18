"""Counterexample minimisation: smallest failing input first."""
from __future__ import annotations

import asyncio
import unittest
from dataclasses import dataclass

from rwkv_clm_harbor.counterexamples import Scenario, combos, minimal_failure, parse_scenarios


@dataclass
class _Result:
    exit_code: int = 0
    stdout: str = ""
    stderr: str = ""


class _Environment:
    def __init__(self, failing: set[str]) -> None:
        self.failing = failing
        self.commands: list[str] = []

    async def exec(self, command: str, timeout_sec=None):
        self.commands.append(command)
        return _Result(exit_code=1 if command in self.failing else 0, stdout=command)


class ParseTests(unittest.TestCase):
    def test_numbers_and_template_are_split(self) -> None:
        got = parse_scenarios(["cancel|2,3|python3 x.py {0}{1}"])
        self.assertEqual(got[0].name, "cancel")
        self.assertEqual(got[0].params, (2, 3))
        self.assertEqual(got[0].command((1, 2)), "python3 x.py 12")

    def test_literal_braces_in_the_template_are_untouched(self) -> None:
        scenario = Scenario(name="s", params=(2,), template="python3 -c \"st={'peak':0}; run({0})\"")
        self.assertEqual(scenario.command((1,)), "python3 -c \"st={'peak':0}; run(1)\"")

    def test_a_scenario_without_numbers_is_refused(self) -> None:
        with self.assertRaises(ValueError):
            parse_scenarios(["cancel||python3 x.py"])

    def test_a_scenario_needs_a_name_and_a_template(self) -> None:
        for item in ("|1,2|python3 x.py {n}", "cancel|1,2|  "):
            with self.subTest(item=item), self.assertRaisesRegex(ValueError, "a scenario wants name"):
                parse_scenarios([item])

    def test_unreadable_numbers_are_refused(self) -> None:
        with self.assertRaises(ValueError):
            parse_scenarios(["cancel|a,b|python3 x.py {0}"])


class ComboTests(unittest.TestCase):
    def test_smallest_total_is_first(self) -> None:
        space = combos(Scenario(name="s", params=(2, 2), template="{0}{1}"))
        self.assertEqual(space[0], (0, 0))
        self.assertEqual(len(space), 4)


class MinimalFailureTests(unittest.TestCase):
    def test_the_smallest_failing_case_is_chosen(self) -> None:
        scenario = Scenario(name="s", params=(2, 2), template="run{0}{1}")
        env = _Environment({"run10", "run11"})  # (1,0) is the first failing combination
        got = asyncio.run(minimal_failure(env, scenario))
        self.assertEqual(got[0], (1, 0))
        self.assertEqual(got[1], "run10")

    def test_no_failure_returns_none(self) -> None:
        scenario = Scenario(name="s", params=(2,), template="run{0}")
        self.assertIsNone(asyncio.run(minimal_failure(_Environment(set()), scenario)))

    def test_the_search_stops_at_the_first_failure(self) -> None:
        scenario = Scenario(name="s", params=(3,), template="run{0}")
        env = _Environment({"run0"})
        asyncio.run(minimal_failure(env, scenario))
        self.assertEqual(env.commands, ["run0"])


class ServerTests(unittest.TestCase):
    def _server(self, env):
        from rwkv_clm_harbor.terminal import EnvironmentServer

        return EnvironmentServer(
            socket_path=None, environment=env, proposer=None,
            scenarios=parse_scenarios(["s|2|run{0}"]),
        )

    def test_the_counterexample_carries_values_and_output(self) -> None:
        env = _Environment({"run0"})
        history = [{"step": 4, "command": "ls", "exit_code": 0, "stdout": "", "stderr": ""}]
        asyncio.run(self._server(env)._find_counterexamples(history))
        notes = [o for o in history if o.get("source") == "counterexample"]
        self.assertEqual(len(notes), 1)
        self.assertIn("s[0]", notes[0]["command"])
        self.assertIn("[0]", notes[0]["stderr"])

    def test_a_passing_space_leaves_no_observation(self) -> None:
        env = _Environment(set())
        history = [{"step": 4, "command": "ls", "exit_code": 0, "stdout": "", "stderr": ""}]
        asyncio.run(self._server(env)._find_counterexamples(history))
        self.assertEqual([o for o in history if o.get("source") == "counterexample"], [])


if __name__ == "__main__":
    unittest.main()
