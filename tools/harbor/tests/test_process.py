import asyncio
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

from rwkv_clm_harbor.process import run_child


class ProcessTests(unittest.IsolatedAsyncioTestCase):
    async def test_timeout_terminates_and_reaps_host_child(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            receipt = await run_child(
                [sys.executable, "-c", "import time; time.sleep(30)"],
                cwd=root,
                timeout_seconds=0.05,
                stdout_path=root / "stdout.log",
                stderr_path=root / "stderr.log",
            )
        self.assertTrue(receipt.timed_out)
        self.assertIsNotNone(receipt.pid)
        self.assertIsNotNone(receipt.exit_code)
        self.assertLess(receipt.elapsed_seconds, 10)

    async def test_invalid_child_deadline_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            with self.assertRaises(ValueError):
                await run_child(
                    [sys.executable, "-c", "pass"],
                    cwd=root,
                    timeout_seconds=0,
                    stdout_path=root / "stdout.log",
                    stderr_path=root / "stderr.log",
                )

    async def test_an_empty_command_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            with self.assertRaisesRegex(ValueError, "argv and a positive child timeout are required"):
                await run_child(
                    [],
                    cwd=root,
                    timeout_seconds=5,
                    stdout_path=root / "stdout.log",
                    stderr_path=root / "stderr.log",
                )

    async def test_cancellation_terminates_and_records_child(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            pid_path = root / "pid"
            task = asyncio.create_task(
                run_child(
                    [sys.executable, "-c", f"import os,time; open({str(pid_path)!r}, 'w').write(str(os.getpid())); time.sleep(30)"],
                    cwd=root,
                    timeout_seconds=30,
                    stdout_path=root / "stdout.log",
                    stderr_path=root / "stderr.log",
                    receipt_path=root / "execution.json",
                )
            )
            for _ in range(200):
                if pid_path.exists():
                    break
                await asyncio.sleep(0.01)
            self.assertTrue(pid_path.exists(), "child did not start")
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task

            receipt = json.loads((root / "execution.json").read_text())
            self.assertTrue(receipt["interrupted"])
            self.assertIsNotNone(receipt["exit_code"])
            with self.assertRaises(ProcessLookupError):
                os.kill(int(pid_path.read_text()), 0)


if __name__ == "__main__":
    unittest.main()
