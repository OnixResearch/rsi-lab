"""Receipt attribution (issue #15's follow-up): who wrote each command, what scored it, what was loaded but idle."""

import asyncio
import tempfile
import unittest
from pathlib import Path

from rwkv_clm_harbor.terminal import EnvironmentServer, Proposal, ScriptedProposer
from rwkv_clm_harbor.terminal_agent import (RECEIPT_FORMAT, attribution_receipt, proposer_author,
                                            proposer_identity)


class FakeContainer:
    def __init__(self):
        self.calls = []

    async def exec(self, command, cwd=None, env=None, timeout_sec=None, user=None):  # noqa: ANN001
        del cwd, env, timeout_sec, user
        self.calls.append(command)
        return type("ExecResult", (), {"stdout": "", "stderr": "", "return_code": 0})()


def _runbook() -> ScriptedProposer:
    return ScriptedProposer(by_task={
        "t1": [[Proposal(id="t1-s0-c0", command="echo hi", rationale="runbook"),
                Proposal(id="t1-s0-c1", command="echo bye", rationale="runbook")]],
    })


class AttributionTests(unittest.IsolatedAsyncioTestCase):
    async def test_teacher_free_commands_name_their_author_and_the_idle_teacher_is_recorded(self):
        with tempfile.TemporaryDirectory() as temporary:
            proposer = _runbook()
            server = EnvironmentServer(Path(temporary) / "env.sock", FakeContainer(), proposer,
                                       author=proposer_author(proposer))
            offered = await server.handle({"op": "propose", "task": "t1", "observations": []})
            self.assertEqual(len(offered["proposals"]), 2)
            await server.handle({"op": "run", "task": "t1", "step": 0, "command": "echo bye"})
            # a command the offer never contained is reported as unattributed, not guessed
            await server.handle({"op": "run", "task": "t1", "step": 1, "command": "echo other"})

            settings = {"teacher_model": "openai-codex/gpt-6-sol", "teacher_base_url": None,
                        "solution_script": None}
            receipt = attribution_receipt(server, proposer, settings, "bin-sha")

            self.assertEqual(receipt["author"], "scripted")
            self.assertEqual(receipt["proposals_offered"], 2)
            self.assertEqual(receipt["teacher_calls"], 0)
            self.assertEqual(receipt["scorer"]["kind"], "runtime-catalog-ranking")
            self.assertEqual(receipt["scorer"]["swarm_binary_sha256"], "bin-sha")
            by_step = {c["step"]: c for c in receipt["commands"]}
            self.assertEqual((by_step[0]["author"], by_step[0]["proposal_id"]), ("scripted", "t1-s0-c1"))
            self.assertEqual((by_step[1]["author"], by_step[1]["proposal_id"]), ("unattributed", None))
            self.assertEqual([row["component"] for row in receipt["inactive"]], ["teacher"])
            self.assertEqual(receipt["inactive"][0]["calls"], 0)

    async def test_an_accepting_wrapper_names_its_inner_author_and_its_isolation_state(self):
        from rwkv_clm_harbor.candidates import AcceptingProposer

        wrapped = AcceptingProposer(inner=_runbook(), environment=FakeContainer(),
                                    accept_command="true")
        with tempfile.TemporaryDirectory() as temporary:
            server = EnvironmentServer(Path(temporary) / "env.sock", FakeContainer(), wrapped,
                                       author=proposer_author(wrapped))
            await server.handle({"op": "propose", "task": "t1", "observations": []})
            receipt = attribution_receipt(server, wrapped, {"teacher_model": None}, "bin-sha")
            self.assertEqual(receipt["author"], "accepting:scripted")
            self.assertEqual(receipt["proposer"]["inner"]["author"], "scripted")
            self.assertEqual(receipt["proposer"]["isolation"], "none")   # issue #47 is not wired
            self.assertEqual(receipt["inactive"], [])                    # no teacher configured

    def test_wrappers_are_named_and_the_identity_separates_rules_from_scripted(self):
        self.assertEqual(RECEIPT_FORMAT, "rwkv-clm-harbor-receipt/2")
        self.assertEqual(proposer_author(_runbook()), "scripted")
        self.assertEqual(proposer_author(ScriptedProposer()), "rules")
        identity = proposer_identity(_runbook(), {})
        self.assertEqual((identity["author"], identity["tasks"], identity["steps"]), ("scripted", 1, 1))


if __name__ == "__main__":
    unittest.main()
