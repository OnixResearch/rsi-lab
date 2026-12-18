"""Issue #47: the workspace-fork isolation contract for trial candidates."""

from __future__ import annotations

import asyncio
import tempfile
import unittest
from pathlib import Path

from rwkv_clm_harbor.candidates import AcceptingProposer
from rwkv_clm_harbor.isolation import IsolationUnavailable, WorkspaceFork
from rwkv_clm_harbor.terminal import Proposal, ScriptedProposer


class LocalContainer:
    """Runs commands with the host shell in a temp directory: the interfaces the fork uses are real."""

    def __init__(self, root: Path, fail_on: str | None = None):
        self.root = root
        self.fail_on = fail_on
        self.commands: list[str] = []

    async def exec(self, command, cwd=None, env=None, timeout_sec=None, user=None):  # noqa: ANN001
        del cwd, env, user
        self.commands.append(command)
        if self.fail_on and self.fail_on in command:
            raise RuntimeError("simulated exec failure")
        process = await asyncio.create_subprocess_shell(
            command, cwd=self.root, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE
        )
        try:
            out, err = await asyncio.wait_for(process.communicate(), timeout=timeout_sec or 60)
        except asyncio.TimeoutError:
            process.kill()
            out, err = await process.communicate()
        return type("ExecResult", (), {
            "stdout": out.decode(), "stderr": err.decode(),
            "exit_code": process.returncode, "return_code": process.returncode,
        })()


def _workspace(root: Path) -> Path:
    ws = root / "workspace"
    ws.mkdir(parents=True)
    (ws / "app.txt").write_text("v1\n")
    return ws


class WorkspaceForkTests(unittest.IsolatedAsyncioTestCase):
    async def test_a_candidate_runs_in_a_copy_and_the_live_workspace_is_untouched(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            ws = _workspace(root)
            container = LocalContainer(root)
            fork = WorkspaceFork(container, workspace=str(ws), fork_root=str(root / "forks"))
            branch = await fork.fork()
            await branch.exec("echo candidate > candidate.txt")
            self.assertFalse((ws / "candidate.txt").exists(), "the live workspace must not change")
            self.assertTrue(Path(branch.root, "candidate.txt").exists())
            await fork.discard(branch)
            self.assertFalse(Path(branch.root).exists(), "discard removes the branch")
            summary = fork.summary()
            self.assertEqual(summary["contract"], "workspace-fork/2")
            self.assertEqual((summary["forks"], summary["discarded"]), (1, 1))
            self.assertGreater(summary["timings_ms"]["fork_ms"], 0)
            self.assertIn("TMPDIR", summary["limitation"])

    async def test_every_candidate_starts_from_the_same_base_revision(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            ws = _workspace(root)
            fork = WorkspaceFork(LocalContainer(root), workspace=str(ws), fork_root=str(root / "forks"))
            first = await fork.fork()
            await first.exec("echo one > first.txt")
            await fork.discard(first)
            second = await fork.fork()
            self.assertEqual(first.base_revision, second.base_revision)
            self.assertFalse(Path(second.root, "first.txt").exists(),
                             "a discarded branch must not leak into the next one")
            await fork.discard(second)

    async def test_a_live_change_after_forking_makes_the_branch_stale(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            ws = _workspace(root)
            fork = WorkspaceFork(LocalContainer(root), workspace=str(ws), fork_root=str(root / "forks"))
            branch = await fork.fork()
            self.assertFalse(await fork.stale(branch))
            (ws / "app.txt").write_text("v2\n")
            self.assertTrue(await fork.stale(branch))
            self.assertEqual(fork.summary()["stale_refusals"], 1)
            await fork.discard(branch)

    async def test_an_unavailable_revision_refuses_the_fork(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            ws = _workspace(root)
            fork = WorkspaceFork(LocalContainer(root), workspace=str(root / "absent"),
                                 fork_root=str(root / "forks"))
            with self.assertRaises(IsolationUnavailable):
                await fork.fork()
            self.assertEqual(fork.forks, 0)
            self.assertEqual(fork.failed_execs, 1)
            # a revision command that fails is refused too, even when the workspace exists
            broken = WorkspaceFork(LocalContainer(root), workspace=str(ws),
                                   fork_root=str(root / "forks"), revision_command="exit 3")
            with self.assertRaises(IsolationUnavailable):
                await broken.fork()


class AcceptingProposerWithIsolationTests(unittest.IsolatedAsyncioTestCase):
    async def test_the_first_accepted_candidate_is_kept_and_timings_are_recorded(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            ws = _workspace(root)
            fork = WorkspaceFork(LocalContainer(root), workspace=str(ws), fork_root=str(root / "forks"))
            proposer = ScriptedProposer(by_task={"t1": [
                [Proposal(id="p0", command="echo bad > result.txt", rationale="runbook")],
                [Proposal(id="p1", command="echo good > result.txt", rationale="runbook")],
            ]})
            accepting = AcceptingProposer(inner=proposer, environment=None,
                                          accept_command="grep -q good result.txt",
                                          candidates=2, isolation=fork)
            chosen = await accepting.propose({"task": "t1", "observations": []})
            self.assertEqual([p.id for p in chosen], ["p1"])
            self.assertFalse((ws / "result.txt").exists(), "the live workspace is untouched")
            trials = accepting.trials
            self.assertEqual(len(trials), 2)
            self.assertEqual(trials[0]["accept_exit"], 1)
            self.assertEqual(trials[1]["accept_exit"], 0)
            for key in ("fork_ms", "run_ms", "accept_ms", "discard_ms", "wall_ms"):
                self.assertIn(key, trials[0])
            summary = accepting.isolation_summary()
            self.assertEqual(summary["forks"], 2)
            self.assertEqual(summary["discarded"], 2)

    async def test_a_stale_branch_is_refused_instead_of_committed(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            ws = _workspace(root)
            container = LocalContainer(root)
            fork = WorkspaceFork(container, workspace=str(ws), fork_root=str(root / "forks"))

            accepting = AcceptingProposer(
                inner=ScriptedProposer(by_task={"t1": [[
                    Proposal(id="p0",
                             command=f"echo good > result.txt && echo v2 > {ws / 'app.txt'}",
                             rationale="runbook"),
                ]]}),
                environment=None, accept_command="grep -q good result.txt",
                candidates=1, isolation=fork)
            chosen = await accepting.propose({"task": "t1", "observations": []})
            self.assertEqual(chosen, [], "a stale trial must not be committed")
            self.assertEqual(accepting.trials[-1]["refused"], "stale revision")

    async def test_an_exec_failure_is_recorded_as_execution_unknown_and_not_promoted(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            ws = _workspace(root)
            container = LocalContainer(root, fail_on="explode")
            fork = WorkspaceFork(container, workspace=str(ws), fork_root=str(root / "forks"))
            accepting = AcceptingProposer(
                inner=ScriptedProposer(by_task={"t1": [[
                    Proposal(id="p0", command="explode now", rationale="runbook"),
                ]]}),
                environment=None, accept_command="true", candidates=1, isolation=fork)
            chosen = await accepting.propose({"task": "t1", "observations": []})
            self.assertEqual([p.id for p in chosen], ["p0"])
            self.assertTrue(accepting.trials[-1]["execution_unknown"])
            self.assertFalse((ws / "result.txt").exists())

    async def test_tmpdir_and_xdg_scratch_are_isolated_per_branch(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            ws = _workspace(root)
            fork = WorkspaceFork(LocalContainer(root), workspace=str(ws), fork_root=str(root / "forks"))
            first = await fork.fork()
            res1 = await first.exec(
                'echo scratch > "$TMPDIR/leak.txt" && mkdir -p "$XDG_CACHE_HOME" && '
                'echo cache > "$XDG_CACHE_HOME/c.txt" && printf "%s" "$TMPDIR"'
            )
            self.assertEqual(res1.exit_code, 0)
            self.assertNotEqual(res1.stdout.strip(), "/tmp")
            self.assertTrue((Path(first.tmp_dir) / "leak.txt").is_file())
            await fork.discard(first)
            self.assertFalse(Path(first.sandbox).exists())

            second = await fork.fork()
            res2 = await second.exec('test ! -e "$TMPDIR/leak.txt" && test ! -e "$XDG_CACHE_HOME/c.txt"')
            self.assertEqual(res2.exit_code, 0, "rejected trial scratch must not leak into next branch")
            await fork.discard(second)

    async def test_extra_state_dirs_do_not_persist_across_rejected_trials_mount_ns(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            ws = _workspace(root)
            sim_tmp = root / "sim_tmp"
            sim_var_tmp = root / "sim_var_tmp"
            sim_tmp.mkdir()
            sim_var_tmp.mkdir()
            (sim_tmp / "keep.txt").write_text("clean\n")
            (sim_var_tmp / "vkeep.txt").write_text("vclean\n")

            fork = WorkspaceFork(
                LocalContainer(root),
                workspace=str(ws),
                fork_root=str(root / "forks"),
                extra_dirs=(str(sim_tmp), str(sim_var_tmp)),
                use_mount_ns=True,
            )
            proposer = ScriptedProposer(by_task={"t1": [
                [Proposal(
                    id="p0",
                    command=(
                        f"echo poisoned > {sim_tmp}/keep.txt && "
                        f"echo leaked > {sim_tmp}/leaked.txt && "
                        f"echo vleaked > {sim_var_tmp}/vleaked.txt && "
                        "echo bad > result.txt"
                    ),
                    rationale="reject",
                )],
                [Proposal(
                    id="p1",
                    command=(
                        f"test ! -e {sim_tmp}/leaked.txt && "
                        f"test ! -e {sim_var_tmp}/vleaked.txt && "
                        f"grep -qx clean {sim_tmp}/keep.txt && "
                        "echo good > result.txt"
                    ),
                    rationale="accept",
                )],
            ]})
            accepting = AcceptingProposer(
                inner=proposer,
                environment=None,
                accept_command="grep -qx good result.txt",
                candidates=2,
                isolation=fork,
            )
            chosen = await accepting.propose({"task": "t1", "observations": []})
            self.assertEqual([p.id for p in chosen], ["p1"])
            self.assertEqual((sim_tmp / "keep.txt").read_text(), "clean\n")
            self.assertFalse((sim_tmp / "leaked.txt").exists())
            self.assertFalse((sim_var_tmp / "vleaked.txt").exists())

    async def test_extra_state_dirs_roll_back_via_snapshot_when_mount_ns_disabled(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            ws = _workspace(root)
            sim_tmp = root / "sim_tmp"
            sim_var_tmp = root / "sim_var_tmp"
            sim_tmp.mkdir()
            sim_var_tmp.mkdir()
            (sim_tmp / "keep.txt").write_text("clean\n")

            fork = WorkspaceFork(
                LocalContainer(root),
                workspace=str(ws),
                fork_root=str(root / "forks"),
                extra_dirs=(str(sim_tmp), str(sim_var_tmp)),
                use_mount_ns=False,
            )
            proposer = ScriptedProposer(by_task={"t1": [
                [Proposal(
                    id="p0",
                    command=(
                        f"rm -f {sim_tmp}/keep.txt && "
                        f"echo leaked > {sim_tmp}/leaked.txt && "
                        f"echo vleaked > {sim_var_tmp}/vleaked.txt && "
                        "echo bad > result.txt"
                    ),
                    rationale="reject",
                )],
                [Proposal(
                    id="p1",
                    command=(
                        f"test ! -e {sim_tmp}/leaked.txt && "
                        f"test ! -e {sim_var_tmp}/vleaked.txt && "
                        f"grep -qx clean {sim_tmp}/keep.txt && "
                        "echo good > result.txt"
                    ),
                    rationale="accept",
                )],
            ]})
            accepting = AcceptingProposer(
                inner=proposer,
                environment=None,
                accept_command="grep -qx good result.txt",
                candidates=2,
                isolation=fork,
            )
            chosen = await accepting.propose({"task": "t1", "observations": []})
            self.assertEqual([p.id for p in chosen], ["p1"])
            self.assertEqual((sim_tmp / "keep.txt").read_text(), "clean\n")
            self.assertFalse((sim_tmp / "leaked.txt").exists())
            self.assertFalse((sim_var_tmp / "vleaked.txt").exists())


if __name__ == "__main__":
    unittest.main()
