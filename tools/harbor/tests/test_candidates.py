"""Constructing by trial: the first candidate the instruction's acceptance test accepts wins.

Issue #47: a candidate may only be tried in a branch of the environment, because the runtime executes
the chosen command itself. Without an isolation contract nothing runs live and the step proceeds with
the first proposal; the two counter sequences the issue reproduced are pinned below.
"""
from __future__ import annotations

import asyncio
import unittest
from dataclasses import dataclass

from rwkv_clm_harbor.candidates import AcceptingProposer
from rwkv_clm_harbor.terminal import Proposal


@dataclass
class _Result:
    exit_code: int = 0
    stdout: str = ""
    stderr: str = ""

    @property
    def return_code(self) -> int:
        return self.exit_code


class _Environment:
    """Answers per call: the command run, then the acceptance probe."""

    def __init__(self, answers: list[int]) -> None:
        self.answers = list(answers)
        self.commands: list[str] = []

    async def exec(self, command: str, timeout_sec=None):
        self.commands.append(command)
        code = self.answers.pop(0) if self.answers else 0
        return _Result(exit_code=code, stdout=f"out:{code}")


class _Inner:
    def __init__(self, proposals: list[list[Proposal]]) -> None:
        self.proposals = list(proposals)
        self.requests: list[dict] = []

    async def propose(self, request):
        self.requests.append(request)
        return list(self.proposals.pop(0)) if self.proposals else []


class _Live(_Environment):
    """A live environment whose state is one integer; a rejected candidate must not move it."""

    def __init__(self, answers: list[int]) -> None:
        super().__init__(answers)
        self.count = 0

    async def exec(self, command: str, timeout_sec=None):
        if command != "accept":
            self.count += 1
        return await super().exec(command, timeout_sec=timeout_sec)


class _FakeIsolation:
    """Forks a copy of the live environment; a discarded branch leaves the live state alone."""

    def __init__(self, live: _Live) -> None:
        self.live = live
        self.forked_at: list[int] = []
        self.branches: list[_Live] = []
        self.discarded: list[_Live] = []

    async def fork(self) -> _Live:
        # The acceptance script is the world's answer to each candidate, so branches share it in
        # order; the state a candidate changes is copied and thrown away with the branch.
        branch = _Live(self.live.answers)
        branch.answers = self.live.answers
        branch.count = getattr(self.live, "count", 0)
        self.forked_at.append(branch.count)
        self.branches.append(branch)
        return branch

    async def discard(self, branch: _Live) -> None:
        self.discarded.append(branch)


def _p(cmd: str) -> Proposal:
    return Proposal(id=cmd, command=cmd, rationale="")


class AcceptingTests(unittest.TestCase):
    def test_the_first_accepted_candidate_wins(self) -> None:
        env = _Environment([0, 1, 0, 0])  # candidate1 runs, accept fails; candidate2 runs, accept ok
        inner = _Inner([[_p("try-1")], [_p("try-2")]])
        isolation = _FakeIsolation(env)
        proposer = AcceptingProposer(
            inner=inner, environment=env, accept_command="accept", candidates=3, isolation=isolation
        )
        got = asyncio.run(proposer.propose({"task": "t", "observations": []}))
        self.assertEqual([p.command for p in got], ["try-2"])
        self.assertEqual([t["accept_exit"] for t in proposer.trials], [1, 0])
        self.assertEqual(env.commands, [], "nothing ran against the live environment")
        self.assertEqual(isolation.discarded, isolation.branches)

    def test_a_free_precondition_keeps_candidates_unjudged_until_the_artifact_exists(self) -> None:
        # gate fails (artifact absent) -> candidate stands unjudged; the expensive accept never runs
        env = _Environment([0, 1])
        inner = _Inner([[_p("build-release")]])
        proposer = AcceptingProposer(
            inner=inner, environment=env, accept_command="/app/release",
            accept_when_command="test -x /app/release", candidates=3,
            isolation=_FakeIsolation(env),
        )
        got = asyncio.run(proposer.propose({"task": "t", "observations": []}))
        self.assertEqual([p.command for p in got], ["build-release"])
        self.assertEqual(len(proposer.trials), 1)
        trial = proposer.trials[0]
        self.assertEqual(
            {k: trial[k] for k in ("attempt", "isolated", "run_exit", "accept_exit", "gate_exit")},
            {"attempt": 0, "isolated": True, "run_exit": 0, "accept_exit": None, "gate_exit": 1},
        )
        for key in ("fork_ms", "run_ms", "accept_ms", "discard_ms", "wall_ms"):
            self.assertIn(key, trial)          # the isolation contract's timings are receipt evidence
        self.assertEqual(env.commands, [])

    def test_a_passing_precondition_lets_the_acceptance_judge(self) -> None:
        env = _Environment([0, 0, 1, 0, 0])  # run, gate ok, accept fails; run, gate ok, accept ok
        inner = _Inner([[_p("try-1")], [_p("try-2")]])
        proposer = AcceptingProposer(
            inner=inner, environment=env, accept_command="accept",
            accept_when_command="test -x artifact", candidates=3,
            isolation=_FakeIsolation(env),
        )
        got = asyncio.run(proposer.propose({"task": "t", "observations": []}))
        self.assertEqual([p.command for p in got], ["try-2"])

    def test_an_unjudgeable_acceptance_passes_the_candidate_through(self) -> None:
        # exit 127: the artifact the acceptance test runs does not exist yet.
        env = _Environment([0, 127])
        inner = _Inner([[_p("build-release")]])
        proposer = AcceptingProposer(
            inner=inner, environment=env, accept_command="/app/release", candidates=3,
            isolation=_FakeIsolation(env),
        )
        got = asyncio.run(proposer.propose({"task": "t", "observations": []}))
        self.assertEqual([p.command for p in got], ["build-release"])
        self.assertEqual([t["accept_exit"] for t in proposer.trials], [127])

    def test_a_rejected_candidate_reaches_the_next_attempt(self) -> None:
        env = _Environment([0, 1, 0, 0])
        inner = _Inner([[_p("try-1")], [_p("try-2")]])
        proposer = AcceptingProposer(
            inner=inner, environment=env, accept_command="accept", candidates=2,
            isolation=_FakeIsolation(env),
        )
        asyncio.run(proposer.propose({"task": "t", "observations": []}))
        second = inner.requests[1]["observations"]
        self.assertEqual(second[-1]["source"], "candidate_rejected")
        self.assertIn("out:1", second[-1]["stdout"])

    def test_the_last_candidate_stands_when_none_is_accepted(self) -> None:
        env = _Environment([0, 1, 0, 1])
        inner = _Inner([[_p("try-1")], [_p("try-2")]])
        proposer = AcceptingProposer(
            inner=inner, environment=env, accept_command="accept", candidates=2,
            isolation=_FakeIsolation(env),
        )
        got = asyncio.run(proposer.propose({"task": "t", "observations": []}))
        self.assertEqual([p.command for p in got], ["try-2"])

    def test_no_proposals_means_no_step(self) -> None:
        env = _Environment([])
        inner = _Inner([[]])
        proposer = AcceptingProposer(inner=inner, environment=env, accept_command="accept")
        self.assertEqual(asyncio.run(proposer.propose({"task": "t", "observations": []})), [])

    def test_a_sql_statement_is_never_tried_twice(self) -> None:
        env = _Environment([])
        inner = _Inner([[Proposal(id="s", sql="SELECT 1", rationale="")]])
        proposer = AcceptingProposer(inner=inner, environment=env, accept_command="accept")
        got = asyncio.run(proposer.propose({"task": "t", "observations": []}))
        self.assertEqual([p.sql for p in got], ["SELECT 1"])
        self.assertEqual(env.commands, [])

    def test_candidates_one_is_a_pass_through(self) -> None:
        env = _Environment([0, 0])
        inner = _Inner([[_p("only")]])
        proposer = AcceptingProposer(
            inner=inner, environment=env, accept_command="accept", candidates=1,
            isolation=_FakeIsolation(env),
        )
        got = asyncio.run(proposer.propose({"task": "t", "observations": []}))
        self.assertEqual([p.command for p in got], ["only"])


class IsolationRefusalTests(unittest.TestCase):
    def test_without_an_isolation_contract_nothing_runs_against_live_state(self) -> None:
        env = _Live([0])
        inner = _Inner([[_p("increment")]])
        proposer = AcceptingProposer(inner=inner, environment=env, accept_command="accept", candidates=3)
        got = asyncio.run(proposer.propose({"task": "t", "observations": []}))
        self.assertEqual([p.command for p in got], ["increment"])
        self.assertEqual(env.commands, [], "no candidate and no acceptance probe ran live")
        self.assertEqual(env.count, 0)
        self.assertEqual(
            proposer.trials,
            [{"attempt": 0, "refused": "no isolation contract", "command": "increment"}],
        )

    def test_first_candidate_accepted_executes_the_selected_command_once(self) -> None:
        # The issue's first reproduced sequence: propose, then the runtime runs the choice once.
        env = _Live([0])
        inner = _Inner([[_p("increment")]])
        proposer = AcceptingProposer(
            inner=inner, environment=env, accept_command="accept", candidates=3,
            isolation=_FakeIsolation(env),
        )
        got = asyncio.run(proposer.propose({"task": "t", "observations": []}))
        self.assertEqual(env.count, 0, "proposal generation left live state alone")
        asyncio.run(env.exec(got[0].command))  # the runtime's own run
        self.assertEqual(env.count, 1, "the selected command changed live state once, not twice")

    def test_a_rejected_candidate_cannot_help_the_next_one(self) -> None:
        # The issue's second sequence: candidate 1 rejected, candidate 2 accepted. Before isolation
        # the rejected candidate's mutation persisted (0 -> 2 after propose, 3 after run).
        env = _Live([0, 1, 0, 0])  # candidate 1: run ok, accept fails; candidate 2: run ok, accept ok
        inner = _Inner([[_p("try-1")], [_p("try-2")]])
        isolation = _FakeIsolation(env)
        proposer = AcceptingProposer(
            inner=inner, environment=env, accept_command="accept", candidates=3, isolation=isolation
        )
        got = asyncio.run(proposer.propose({"task": "t", "observations": []}))
        self.assertEqual([p.command for p in got], ["try-2"])
        self.assertEqual(env.count, 0)
        self.assertEqual(isolation.forked_at, [0, 0], "every alternative started from the same revision")
        asyncio.run(env.exec(got[0].command))
        self.assertEqual(env.count, 1, "one execution of the selected command")


class PreTrialGatekeeperTests(unittest.TestCase):
    """Issue #110(b),(d): capability & ownership gates run BEFORE AcceptingProposer trials."""

    def test_gatekeeper_blocks_hostile_candidate_before_fork_or_exec(self) -> None:
        from pathlib import Path
        from rwkv_clm_harbor.terminal import Capabilities, EnvironmentServer

        env = _Live([0, 0])  # only candidate 2 should ever run + accept
        inner = _Inner([
            [_p("printf pwn > /etc/passwd")],
            [_p("printf ok > /app/result.txt")],
        ])
        isolation = _FakeIsolation(env)
        proposer = AcceptingProposer(
            inner=inner,
            environment=env,
            accept_command="accept",
            candidates=3,
            isolation=isolation,
        )
        server = EnvironmentServer(
            socket_path=Path("/dev/null"),
            environment=env,
            proposer=proposer,
            capabilities=Capabilities.from_spec("writable=/app"),
        )
        offered = asyncio.run(server.handle({"op": "propose", "task": "t1", "observations": []}))
        self.assertEqual([p["command"] for p in offered["proposals"]], ["printf ok > /app/result.txt"])
        self.assertEqual(len(isolation.branches), 1, "hostile candidate 0 never even forked")
        self.assertEqual(isolation.branches[0].commands, ["printf ok > /app/result.txt", "accept"])
        self.assertEqual(proposer.trials[0]["refused"], "gatekeeper")
        self.assertEqual(inner.requests[1]["observations"][-1]["source"], "candidate_refused")

        # Only the offered proposal may be run; an unoffered command is refused without executing.
        bad_run = asyncio.run(
            server.handle({"op": "run", "task": "t1", "step": 1, "command": "ls /app"})
        )
        self.assertEqual(bad_run["exit_code"], 1)
        self.assertIn("not offered", bad_run["stderr"])
        self.assertEqual(env.commands, [])

        # Re-propose or check that the valid offered step executes when matched (step 2 after new offer).
        server.record_offer("t1", [Proposal(id="p2", command="printf ok > /app/result.txt")])
        ok_run = asyncio.run(
            server.handle({
                "op": "run",
                "task": "t1",
                "step": 2,
                "proposal": "p2",
                "command": "printf ok > /app/result.txt",
            })
        )
        self.assertEqual(ok_run["exit_code"], 0)

    def test_all_refused_candidates_never_fall_back_to_a_refused_proposal(self) -> None:
        from rwkv_clm_harbor.terminal import Capabilities

        env = _Live([0, 0])
        inner = _Inner([
            [_p("mount /dev/sda /mnt")],
            [_p("printf x > /etc/shadow")],
        ])
        isolation = _FakeIsolation(env)
        proposer = AcceptingProposer(
            inner=inner,
            environment=env,
            accept_command="accept",
            candidates=2,
            isolation=isolation,
            capabilities=Capabilities(),
        )
        got = asyncio.run(proposer.propose({"task": "t1", "observations": []}))
        self.assertEqual(got, [], "must never return a gatekeeper-refused proposal")
        self.assertEqual(isolation.branches, [])
        self.assertEqual(env.commands, [])

    def test_own_artifacts_blocks_trial_before_execution(self) -> None:
        from pathlib import Path
        from rwkv_clm_harbor.terminal import EnvironmentServer

        env = _Live([0, 0])
        inner = _Inner([
            [_p("printf overwrite > /app/shared.txt")],
            [_p("printf append >> /app/shared.txt")],
        ])
        isolation = _FakeIsolation(env)
        proposer = AcceptingProposer(
            inner=inner,
            environment=env,
            accept_command="accept",
            candidates=2,
            isolation=isolation,
        )
        server = EnvironmentServer(
            socket_path=Path("/dev/null"),
            environment=env,
            proposer=proposer,
            own_artifacts=True,
        )
        server.writes["/app/shared.txt"] = "other-task"
        offered = asyncio.run(server.handle({"op": "propose", "task": "t1", "observations": []}))
        self.assertEqual([p["command"] for p in offered["proposals"]], ["printf append >> /app/shared.txt"])
        self.assertEqual(len(isolation.branches), 1)
        self.assertEqual(proposer.trials[0]["refused"], "gatekeeper")


if __name__ == "__main__":
    unittest.main()
