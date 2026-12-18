"""Cross-episode memory: procedural, inspectable, and honest about an empty note."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from rwkv_clm_harbor.memory import MAX_NOTES, TaskMemory, note_text


def _mem() -> TaskMemory:
    return TaskMemory.open(Path(tempfile.mkdtemp()) / "memory.jsonl")


INSTR = "Implement an adaptive-rejection sampler in R.\n\nRequirements:\n- name the function \"ars\""


class MemoryTests(unittest.TestCase):
    def test_it_remembers_only_the_commands_that_ran_cleanly(self) -> None:
        m = _mem()
        note = m.remember(
            INSTR,
            ['name the function "ars"'],
            [
                {"command": "Rscript -e 'source(\"/app/ars.R\")'", "exit_code": 0},
                {"command": "Rscript tests.R", "exit_code": 1},
                {"command": "ls /app", "exit_code": 0},
                {"command": "sleep 60", "exit_code": 0, "timed_out": True},
            ],
        )
        self.assertEqual(note.verified, ["Rscript -e 'source(\"/app/ars.R\")'", "ls /app"])
        self.assertEqual(note.exit_codes, [0, 0])
        self.assertEqual(note.requirements, ['name the function "ars"'])

    def test_a_later_similar_instruction_finds_the_note(self) -> None:
        m = _mem()
        m.remember(INSTR, [], [{"command": "Rscript check.R", "exit_code": 0}])
        hits = m.retrieve("Implement an adaptive rejection sampler in R with tests.")
        self.assertEqual(len(hits), 1)
        self.assertIn("Rscript check.R", note_text(hits))

    def test_an_unrelated_instruction_finds_nothing(self) -> None:
        m = _mem()
        m.remember(INSTR, [], [{"command": "Rscript check.R", "exit_code": 0}])
        self.assertEqual(m.retrieve("Recover a sqlite WAL file in /app."), [])
        self.assertEqual(note_text([]), "")

    def test_the_memory_survives_a_process_boundary(self) -> None:
        path = Path(tempfile.mkdtemp()) / "memory.jsonl"
        TaskMemory.open(path).remember(INSTR, [], [{"command": "Rscript check.R", "exit_code": 0}])
        again = TaskMemory.open(path)
        self.assertEqual(len(again.notes), 1)
        self.assertEqual(len(again.retrieve(INSTR)), 1)

    def test_an_empty_note_says_so_instead_of_pretending(self) -> None:
        m = _mem()
        m.remember(INSTR, [], [{"command": "false", "exit_code": 1}])
        self.assertIn(
            "no command verified anything",
            note_text(m.retrieve(INSTR)),
        )

    def test_a_repeated_instruction_keeps_one_note_the_newest(self) -> None:
        path = Path(tempfile.mkdtemp()) / "memory.jsonl"
        m = TaskMemory.open(path)
        m.remember(INSTR, [], [{"command": "old.R", "exit_code": 0}])
        m.remember(INSTR, [], [{"command": "new.R", "exit_code": 0}])
        again = TaskMemory.open(path)
        self.assertEqual(len(again.notes), 1)
        self.assertEqual(again.notes[0].verified, ["new.R"])

    def test_the_receipt_remembers_the_command_text(self) -> None:
        """The wire carries only stdout/stderr/exit/timed_out/truncated; the receipt must carry the text."""
        import asyncio

        from rwkv_clm_harbor.terminal import EnvironmentServer

        class Container:
            async def run(self, command: str, timeout: int) -> dict:
                return {"stdout": "", "stderr": "", "exit_code": 0, "timed_out": False, "truncated": False}

        srv = EnvironmentServer(socket_path=Path("/dev/null"), environment=Container(), proposer=None)
        asyncio.run(srv.run_command("env-selfcheck", 1, "Rscript check.R"))
        self.assertEqual(srv.commands[("env-selfcheck", 1)], "Rscript check.R")

    def test_notes_are_bounded(self) -> None:
        m = _mem()
        for _ in range(MAX_NOTES + 4):
            m.remember(INSTR, [], [{"command": "ls", "exit_code": 0}])
        self.assertLessEqual(len(m.retrieve(INSTR)), MAX_NOTES)


if __name__ == "__main__":
    unittest.main()
