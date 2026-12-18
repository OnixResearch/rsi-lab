"""Declared knowledge reaches the proposer once, and is genus knowledge."""
from __future__ import annotations

import asyncio
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from rwkv_clm_harbor.knowledge import Knowledge, observations_for, parse_knowledge  # noqa: E402
from rwkv_clm_harbor.terminal import EnvironmentServer  # noqa: E402
from test_terminal import FakeContainer, _call, _serve  # noqa: E402


class Parsing(unittest.TestCase):
    def test_statement_keeps_its_pipes(self) -> None:
        items = parse_knowledge(["flags|-DNDEBUG removes assert(); `a | b` stays"])
        self.assertEqual(items[0].name, "flags")
        self.assertIn("`a | b`", items[0].statement)

    def test_a_item_needs_a_name_and_a_statement(self) -> None:
        for bad in (["flags"], ["|statement"], ["flags|"]):
            with self.assertRaises(ValueError):
                parse_knowledge(bad)

    def test_observation_carries_the_statement_and_is_not_a_failure(self) -> None:
        items = parse_knowledge(["flags|assertions vanish"])
        observation = observations_for(items)[0]
        self.assertEqual(observation["source"], "knowledge")
        self.assertEqual(observation["exit_code"], 0)
        self.assertEqual(observation["stdout"], "assertions vanish")


class OncePerEpisode(unittest.IsolatedAsyncioTestCase):
    async def test_the_fact_reaches_the_first_propose_and_only_once(self) -> None:
        seen = []

        class Recording:
            async def propose(self, request):
                seen.append(list(request.get("observations") or []))
                return []

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            server = EnvironmentServer(
                root / "env.sock", FakeContainer(root), Recording(),
                knowledge=[Knowledge(name="flags", statement="assertions vanish")],
            )
            stop, serving = await _serve(server)
            try:
                for step in (1, 2):
                    await _call(root / "env.sock", {
                        "op": "propose", "task": "t1",
                        "observations": [{"step": step, "command": "ls"}],
                    })
            finally:
                stop.set()
                await serving
        first = [o for o in seen[0] if o.get("source") == "knowledge"]
        second = [o for o in seen[1] if o.get("source") == "knowledge"]
        self.assertEqual(len(first), 1)
        # injected once and thereafter carried by the history: never appended a second time
        self.assertEqual(len(second), 1)
        self.assertEqual(second[0]["stdout"], "assertions vanish")
        self.assertEqual(server.knowledge_notes, [{"injected": ["flags"]}])


if __name__ == "__main__":
    unittest.main()
