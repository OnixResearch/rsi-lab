"""Behavioral regressions for the bounded teacher-free command student."""

from __future__ import annotations

import asyncio
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from rwkv_clm_harbor import student as student_module
from rwkv_clm_harbor.student import (
    ByteGRUActor,
    CheckpointError,
    GenerationTimeout,
    StudentProposer,
    decoder_sha256,
    load_checkpoint,
    save_checkpoint,
)
from rwkv_clm_harbor.terminal import EnvironmentServer
from rwkv_clm_harbor.teacher import TeacherProposer
from rwkv_clm_harbor.terminal_agent import (
    TerminalSwarmOptions,
    attribution_receipt,
    proposer_author,
)


class _FakeActor:
    def __init__(self, reply: bytes = b"printf ok > result.txt", *, terminated: bool = True,
                 timeout: bool = False):
        self.reply = reply
        self.terminated = terminated
        self.timeout = timeout
        self.calls = 0

    def generate(self, prompt: str, deadline: float) -> tuple[bytes, bool]:
        del prompt, deadline
        self.calls += 1
        if self.timeout:
            raise GenerationTimeout("fixture timeout")
        return self.reply, self.terminated


def _manifest() -> dict:
    return {
        "revision": "a" * 64,
        "checkpoint_sha256": "b" * 64,
        "decoder_sha256": decoder_sha256(),
        "data_lineage": {"source_kind": "owned-synthetic-test-fixture"},
        "training": {"teacher_assisted": False},
    }


class _Container:
    def __init__(self):
        self.commands: list[str] = []

    async def exec(self, command, **_kwargs):  # noqa: ANN001
        self.commands.append(command)
        return type("Result", (), {"stdout": "", "stderr": "", "return_code": 0})()


class StudentProposerTests(unittest.IsolatedAsyncioTestCase):
    async def test_instruction_and_both_observation_channels_share_the_utf8_context_budget(self):
        request = {
            "task": "t1",
            "question": "λ" * 700,
            "observations": [{"command": "cat result.txt", "exit_code": 1,
                              "stdout": "δ" * 700, "stderr": "ξ" * 700, "timed_out": False}],
        }
        actor = _FakeActor()
        student = StudentProposer(actor=actor, manifest=_manifest())
        self.assertEqual(await student.propose(request), [])
        self.assertEqual(student.calls[-1]["status"], "context_too_large")
        self.assertEqual(actor.calls, 0)

    async def test_student_emits_one_schema_valid_command_without_calling_teacher_or_execution(self):
        actor = _FakeActor()
        proposer = StudentProposer(actor=actor, manifest=_manifest())
        request = {"task": "t1", "question": "Write a result file.", "observations": []}
        with patch.object(TeacherProposer, "_call", side_effect=AssertionError("teacher called")) as call:
            proposals = await proposer.propose(request)
        call.assert_not_awaited()
        self.assertEqual(len(proposals), 1)
        proposal = proposals[0]
        self.assertEqual((proposal.author, proposal.command), ("student", "printf ok > result.txt"))
        self.assertEqual(proposal.lineage["actor_revision"], _manifest()["revision"])
        self.assertEqual(proposal.lineage["decoder_sha256"], decoder_sha256())
        self.assertEqual(proposal.lineage["inference_teacher_calls"], 0)
        self.assertEqual(proposer.summary()["teacher_calls"], 0)
        self.assertEqual(actor.calls, 1)

    @unittest.skipIf(student_module.torch is None, "the isolated worker requires PyTorch")
    async def test_pinned_model_worker_is_teacher_free_and_network_isolated(self):
        unshare = shutil.which("unshare")
        true = shutil.which("true")
        if unshare is None or true is None:
            self.skipTest("user/network namespaces are unavailable")
        preflight = subprocess.run(
            [unshare, "--user", "--map-root-user", "--net", "--", true],
            capture_output=True, timeout=5, check=False,
        )
        if preflight.returncode != 0:
            self.skipTest("user/network namespaces are unavailable")
        actor = ByteGRUActor(embedding_dim=8, hidden_dim=16, seed=1)
        with student_module.torch.no_grad():
            for parameter in actor.parameters():
                parameter.zero_()
            actor.output.bias[student_module.EOS_TOKEN] = 1.0
        with tempfile.TemporaryDirectory() as temporary:
            checkpoint = Path(temporary) / "empty-actor.pt"
            manifest = save_checkpoint(
                checkpoint, actor,
                data_lineage={"source_kind": "owned-synthetic-test-fixture"},
                training={"teacher_assisted": False}, training_teacher_assisted=False,
            )
            proposer = StudentProposer.from_checkpoint(
                checkpoint, manifest["revision"], student_python=Path(sys.executable)
            )
            request = {"task": "worker-smoke", "question": "Do a thing.", "observations": []}
            try:
                with patch.object(TeacherProposer, "_call",
                                  side_effect=AssertionError("teacher called")) as call:
                    proposals = await asyncio.gather(proposer.propose(request),
                        proposer.propose({**request, "task": "concurrent-worker-smoke"}))
                call.assert_not_awaited()
                self.assertEqual(proposals, [[], []])
                self.assertEqual(proposer.calls[-1]["status"], "empty")
                self.assertIsNotNone(proposer.calls[-1]["generated_sha256"])
                self.assertTrue(proposer.summary()["worker_network_isolated"])
                self.assertEqual(proposer.summary()["teacher_calls"], 0)
            finally:
                await proposer.close()

    async def test_student_failures_are_structured_empty_malformed_and_timeout_outcomes(self):
        cases = [
            (_FakeActor(b""), "empty"),
            (_FakeActor(b"printf ok\n"), "malformed"),
            (_FakeActor("printf \u0085".encode("utf-8")), "malformed"),
            (_FakeActor(b"\xff"), "malformed"),
            (_FakeActor(b"x" * 257), "malformed"),
            (_FakeActor(b"x" * 2049), "malformed"),
            (_FakeActor(b"printf ok", terminated=False), "malformed"),
            (_FakeActor(timeout=True), "timeout"),
        ]
        for actor, expected in cases:
            proposer = StudentProposer(actor=actor, manifest=_manifest())
            got = await proposer.propose({"task": expected, "question": "Do a thing.", "observations": []})
            self.assertEqual(got, [])
            self.assertEqual(proposer.calls[-1]["status"], expected)

        too_large = StudentProposer(actor=_FakeActor(), manifest=_manifest())
        got = await too_large.propose({"task": "large", "question": "x" * 5000, "observations": []})
        self.assertEqual(got, [])
        self.assertEqual(too_large.calls[-1]["status"], "context_too_large")

    async def test_self_check_cannot_spend_the_normal_task_command_budget(self):
        actor = _FakeActor()
        proposer = StudentProposer(actor=actor, manifest=_manifest())
        request = {"task": "env-selfcheck-0", "question": "Check the result.", "observations": []}
        for _ in range(6):
            self.assertEqual(len(await proposer.propose(request)), 1)
        self.assertEqual(await proposer.propose(request), [])
        self.assertEqual(proposer.calls[-1]["status"], "step_limit")
        self.assertEqual(actor.calls, 6)
        self.assertEqual(len(await proposer.propose({**request, "task": "normal-task"})), 1)

    async def test_checkpoint_failure_is_not_scored_as_malformed_model_output(self):
        proposer = StudentProposer(actor=None, manifest=_manifest())
        with patch.object(proposer, "start", side_effect=CheckpointError("checkpoint changed")):
            self.assertEqual(await proposer.propose({"task": "t1", "question": "Write it."}), [])
        self.assertEqual(proposer.calls[-1]["status"], "worker_error")
        self.assertIsNone(proposer.calls[-1]["generated_sha256"])

    async def test_runtime_receipt_binds_each_student_offer_and_selected_command(self):
        actor = _FakeActor()
        proposer = StudentProposer(actor=actor, manifest=_manifest())
        container = _Container()
        server = EnvironmentServer(socket_path=None, environment=container, proposer=proposer,
                                   author=proposer_author(proposer))
        request = {"op": "propose", "task": "t1", "question": "Write a result file.",
                   "observations": []}
        response = await server.handle(request)
        self.assertEqual(len(response["proposals"]), 1)
        self.assertEqual(set(response["proposals"][0]), {"id", "command", "rationale"})
        await server.handle({"op": "run", "task": "t1", "step": 0,
                             "command": response["proposals"][0]["command"]})
        receipt = attribution_receipt(server, proposer, {"teacher_model": None}, "binary-sha")
        self.assertEqual(receipt["author"], "student")
        self.assertEqual(receipt["teacher_calls"], 0)
        self.assertEqual(receipt["commands"][0]["author"], "student")
        self.assertEqual(receipt["commands"][0]["lineage"]["actor_revision"], _manifest()["revision"])
        offered = receipt["proposal_calls"][0]["proposal_provenance"][0]
        self.assertEqual(offered["author"], "student")
        self.assertEqual(offered["lineage"]["checkpoint_sha256"], _manifest()["checkpoint_sha256"])
        self.assertEqual(container.commands, ["printf ok > result.txt"])

    def test_student_mode_requires_a_pinned_checkpoint_revision_and_is_opt_in(self):
        from pydantic import ValidationError

        for options in (
            {"proposer": "student"},
            {"proposer": "student", "student_checkpoint": Path("actor.pt")},
            {"proposer": "student", "student_checkpoint": Path("actor.pt"),
             "student_revision": "not-a-digest"},
            {"proposer": "student", "student_checkpoint": Path("actor.pt"),
             "student_revision": "a" * 64},
            {"proposer": "student", "student_checkpoint": Path("actor.pt"),
             "student_revision": "a" * 64, "student_python": Path("/bin/true"),
             "teacher_candidates": 1, "teacher_candidate_accept": "pass|true"},
            {"proposer": "none", "student_checkpoint": Path("actor.pt"),
             "student_revision": "a" * 64},
        ):
            with self.assertRaises(ValidationError):
                TerminalSwarmOptions(swarm_binary=Path("/bin/true"), **options)
        valid = TerminalSwarmOptions(swarm_binary=Path("/bin/true"), proposer="student",
                                     student_checkpoint=Path("actor.pt"), student_revision="a" * 64,
                                     student_python=Path("/bin/true"))
        self.assertEqual(valid.proposer, "student")
        for extra in ({"teacher_max_steps": 16}, {"self_check_max_steps": 30},
                      {"memory": Path("teacher-memory.jsonl")}):
            with self.assertRaises(ValidationError):
                TerminalSwarmOptions(**{**valid.model_dump(), **extra})


class StudentCheckpointTests(unittest.TestCase):
    @unittest.skipIf(student_module.torch is None, "the optional student trainer requires PyTorch")
    def test_parameter_training_persists_and_revision_bound_reload_reproduces_parameters(self):
        from rwkv_clm_harbor.student_training import train_actor

        actor = ByteGRUActor(embedding_dim=8, hidden_dim=16, seed=77)
        initial = actor.parameter_sha256()
        metrics = train_actor(actor, [{"context": "Task instruction: write one line",
                                       "command": "printf x > out.txt"}],
                              epochs=1, batch_size=1, learning_rate=0.01, seed=78)
        self.assertNotEqual(initial, actor.parameter_sha256())
        self.assertEqual(metrics["final_parameter_sha256"], actor.parameter_sha256())
        with tempfile.TemporaryDirectory() as temporary:
            checkpoint = Path(temporary) / "actor.pt"
            lineage = {"source_kind": "owned-synthetic-test-fixture", "data_sha256": "c" * 64}
            manifest = save_checkpoint(
                checkpoint, actor, data_lineage=lineage, training=metrics,
                training_teacher_assisted=False,
            )
            loaded, loaded_manifest = load_checkpoint(checkpoint, manifest["revision"])
            self.assertEqual(loaded.parameter_sha256(), actor.parameter_sha256())
            self.assertEqual(loaded_manifest["revision"], manifest["revision"])
            with self.assertRaises(ValueError):
                load_checkpoint(checkpoint, "d" * 64)

    def test_each_task_has_its_own_step_budget_and_distinct_proposal_identity(self):
        async def run():
            proposer = StudentProposer(actor=_FakeActor(), manifest=_manifest(), max_steps=1)
            first = await proposer.propose({"task": "task-a", "question": "Write it.",
                                            "observations": []})
            self.assertEqual(len(first), 1)
            second = await proposer.propose({"task": "task-a", "question": "Write it.",
                                             "observations": []})
            self.assertEqual(second, [])
            self.assertEqual(proposer.calls[-1]["status"], "step_limit")
            other = await proposer.propose({"task": "task-b", "question": "Write it.",
                                             "observations": []})
            self.assertEqual(len(other), 1)
            self.assertNotEqual(first[0].id, other[0].id)

        asyncio.run(run())


if __name__ == "__main__":
    unittest.main()
