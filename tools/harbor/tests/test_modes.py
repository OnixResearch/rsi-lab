"""Declared-mode coverage: what counts as "this mode was run", and what reaches the proposer."""
from __future__ import annotations

import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from rwkv_clm_harbor.modes import Mode, missing, observations_for, parse_modes, was_run  # noqa: E402


def _history(*commands: str) -> list[dict]:
    return [{"step": index + 1, "command": command} for index, command in enumerate(commands)]


class Parsing(unittest.TestCase):
    def test_only_the_first_pipe_delimits(self) -> None:
        modes = parse_modes(["release|g++ -O2 -o /app/release … | tee log"])
        self.assertEqual(modes[0].name, "release")
        self.assertIn("| tee log", modes[0].command)

    def test_a_mode_needs_a_name_and_a_command(self) -> None:
        for bad in (["release"], ["|g++"], ["release|"]):
            with self.assertRaises(ValueError):
                parse_modes(bad)

    def test_no_declaration_is_no_check(self) -> None:
        self.assertEqual(parse_modes(None), [])
        self.assertEqual(parse_modes([]), [])


class Coverage(unittest.TestCase):
    def setUp(self) -> None:
        self.release = Mode(name="release", command="g++ -std=c++17 -o /app/release /app/main.cpp /app/user.cpp -O2")
        self.debug = Mode(name="debug", command="g++ -std=c++17 -o /app/debug /app/main.cpp /app/user.cpp -g -O0")

    def test_a_command_that_matches_in_whitespace_only(self) -> None:
        ran = ["g++ -std=c++17   -o  /app/release /app/main.cpp /app/user.cpp -O2"]
        self.assertTrue(was_run(self.release, _history(*ran)))

    def test_extra_redirection_does_not_hide_the_mode(self) -> None:
        self.assertTrue(was_run(self.release, _history("g++ -std=c++17 -o /app/release /app/main.cpp "
                                                       "/app/user.cpp -O2 > build.log 2>&1")))

    def test_inserted_flags_do_not_hide_the_mode(self) -> None:
        # measured: the declared `valgrind /app/release` was reported missing for 38 steps
        declared = Mode(name="leaks", command="valgrind /app/release")
        self.assertTrue(was_run(declared, _history(
            "valgrind --error-exitcode=99 --leak-check=full /app/release 2>&1 | tail -80")))

    def test_a_command_missing_a_token_is_not_a_run(self) -> None:
        declared = Mode(name="leaks", command="valgrind /app/release")
        self.assertFalse(was_run(declared, _history("valgrind --leak-check=full /app/debug")))

    def test_a_different_mode_is_not_a_run(self) -> None:
        # the whole point of the family: compiling debug says nothing about release
        self.assertFalse(was_run(self.release, _history(self.debug.command)))
        self.assertEqual(missing([self.release, self.debug], _history(self.debug.command)),
                         [self.release])

    def test_both_modes_run_is_no_observation(self) -> None:
        self.assertEqual(observations_for([self.release, self.debug],
                                          _history(self.release.command, self.debug.command)), [])

    def test_a_missing_mode_addressed_to_the_last_step_and_named(self) -> None:
        observations = observations_for([self.release, self.debug], _history(self.debug.command))
        self.assertEqual(len(observations), 1)
        self.assertEqual(observations[0]["step"], 1)
        self.assertEqual(observations[0]["source"], "mode")
        self.assertIn("'release'", observations[0]["stderr"])
        self.assertIn("-O2", observations[0]["stderr"])

    def test_coverage_is_cumulative_across_a_dropped_window(self) -> None:
        # the release build was run at step 2 and the window no longer holds it
        self.assertEqual(missing([self.release], [], already={"release"}), [])

    def test_an_empty_history_misses_everything(self) -> None:
        self.assertEqual(len(missing([self.release, self.debug], [])), 2)


if __name__ == "__main__":
    unittest.main()
