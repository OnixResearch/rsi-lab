"""Tests for the task-environment server the Rust runtime talks to (terminal.py)."""

import asyncio
import json
import tempfile
import unittest
from pathlib import Path

from rwkv_clm_harbor.modes import Mode
from rwkv_clm_harbor.terminal import (
    EnvironmentServer,
    Proposal,
    ScriptedProposer,
    SolutionProposer,
    shell_command,
)


class FakeContainer:
    def __init__(self, root: Path, stdout: str = "", return_code: int = 0, error=None):
        self.root = root
        self.stdout = stdout
        self.return_code = return_code
        self.error = error
        self.calls = []

    async def exec(self, command, cwd=None, env=None, timeout_sec=None, user=None):  # noqa: ANN001
        del cwd, env, timeout_sec, user
        self.calls.append(command)
        if self.error is not None:
            raise self.error
        return type(
            "ExecResult",
            (),
            {"stdout": self.stdout, "stderr": "", "return_code": self.return_code},
        )()


async def _serve(server):
    stop, ready = asyncio.Event(), asyncio.Event()
    serving = asyncio.create_task(server.serve(stop, ready))
    await ready.wait()
    return stop, serving


async def _call(socket_path: Path, request: dict) -> dict:
    reader, writer = await asyncio.open_unix_connection(socket_path)
    writer.write((json.dumps(request) + "\n").encode())
    await writer.drain()
    reply = json.loads(await reader.readline())
    writer.close()
    return reply


class EnvironmentServerTests(unittest.IsolatedAsyncioTestCase):
    async def test_run_is_at_most_once_per_step_and_replays_the_record(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            container = FakeContainer(root, stdout="one\n")
            proposer = ScriptedProposer(
                by_task={
                    "t1": [
                        [Proposal(id="p1", command="ls", rationale="step1")],
                        [Proposal(id="p2", command="ls", rationale="step2")],
                    ]
                }
            )
            server = EnvironmentServer(root / "env.sock", container, proposer)
            stop, serving = await _serve(server)
            try:
                await _call(
                    root / "env.sock", {"op": "propose", "task": "t1", "observations": []}
                )
                first = await _call(
                    root / "env.sock", {"op": "run", "task": "t1", "step": 1, "command": "ls"}
                )
                second = await _call(
                    root / "env.sock", {"op": "run", "task": "t1", "step": 1, "command": "ls"}
                )
                await _call(
                    root / "env.sock",
                    {"op": "propose", "task": "t1", "observations": [{"step": 1, "command": "ls"}]},
                )
                third = await _call(
                    root / "env.sock",
                    {"op": "run", "task": "t1", "step": 2, "command": "ls"},
                )
            finally:
                stop.set()
                await serving
        self.assertEqual(container.calls, ["ls", "ls"])  # step 1 once, step 2 once
        self.assertEqual(first["stdout"], "one\n")
        self.assertEqual(second, first)  # replayed from the record, not executed again
        self.assertEqual(third, first)

    async def test_unoffered_or_mismatched_run_is_refused_without_executing(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            container = FakeContainer(root, stdout="one\n")
            proposer = ScriptedProposer(
                by_task={
                    "t1": [
                        [
                            Proposal(id="p1", command="ls", rationale="shell"),
                            Proposal(id="p-sql", sql="SELECT 1", rationale="sql"),
                        ]
                    ]
                }
            )
            server = EnvironmentServer(root / "env.sock", container, proposer)
            stop, serving = await _serve(server)
            try:
                # Before any propose: refused.
                pre = await _call(
                    root / "env.sock", {"op": "run", "task": "t1", "step": 0, "command": "ls"}
                )
                self.assertEqual(pre["exit_code"], 1)
                self.assertIn("not offered", pre["stderr"])

                await _call(
                    root / "env.sock", {"op": "propose", "task": "t1", "observations": []}
                )
                # SQL proposal text cannot be executed as a shell command.
                sql_try = await _call(
                    root / "env.sock", {"op": "run", "task": "t1", "step": 1, "command": "SELECT 1"}
                )
                self.assertEqual(sql_try["exit_code"], 1)
                self.assertIn("not offered", sql_try["stderr"])

                # Wrong proposal id is refused without consuming the valid offer.
                wrong_id = await _call(
                    root / "env.sock",
                    {"op": "run", "task": "t1", "step": 2, "proposal": "forged", "command": "ls"},
                )
                self.assertEqual(wrong_id["exit_code"], 1)

                # Matching offer runs once, and consuming it prevents a second distinct step from
                # reusing the stale offer without a new `propose`.
                ok = await _call(
                    root / "env.sock",
                    {"op": "run", "task": "t1", "step": 3, "proposal": "p1", "command": "ls"},
                )
                self.assertEqual(ok["exit_code"], 0)
                reuse = await _call(
                    root / "env.sock", {"op": "run", "task": "t1", "step": 4, "command": "ls"}
                )
                self.assertEqual(reuse["exit_code"], 1)
                self.assertIn("not offered", reuse["stderr"])
            finally:
                stop.set()
                await serving
        self.assertEqual(container.calls, ["ls"])
        self.assertEqual(len(server.unoffered_refusals), 4)

    async def test_a_refused_command_reaches_the_runtime_as_an_answer(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            container = FakeContainer(root, error=RuntimeError("sandbox unavailable"))
            proposer = ScriptedProposer(
                by_task={"t1": [[Proposal(id="p1", command="ls", rationale="r")]]}
            )
            server = EnvironmentServer(root / "env.sock", container, proposer)
            stop, serving = await _serve(server)
            try:
                await _call(
                    root / "env.sock", {"op": "propose", "task": "t1", "observations": []}
                )
                reply = await _call(
                    root / "env.sock", {"op": "run", "task": "t1", "step": 1, "command": "ls"}
                )
            finally:
                stop.set()
                await serving
        self.assertIn("sandbox unavailable", reply["stderr"])
        self.assertIsNone(reply["exit_code"])
        self.assertFalse(reply["timed_out"])

    async def test_long_output_is_bounded_and_flagged(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            container = FakeContainer(root, stdout="x" * 500)
            proposer = ScriptedProposer(
                by_task={"t1": [[Proposal(id="p1", command="ls", rationale="r")]]}
            )
            server = EnvironmentServer(
                root / "env.sock", container, proposer, max_output_bytes=100
            )
            stop, serving = await _serve(server)
            try:
                await _call(
                    root / "env.sock", {"op": "propose", "task": "t1", "observations": []}
                )
                reply = await _call(
                    root / "env.sock", {"op": "run", "task": "t1", "step": 1, "command": "ls"}
                )
            finally:
                stop.set()
                await serving
        self.assertEqual(len(reply["stdout"]), 100)
        self.assertTrue(reply["truncated"])

    async def test_propose_answers_with_the_proposers_exact_candidates(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            proposer = ScriptedProposer(
                by_task={"t1": [[Proposal(id="p1", command="ls", rationale="r")]]}
            )
            server = EnvironmentServer(root / "env.sock", FakeContainer(root), proposer)
            stop, serving = await _serve(server)
            try:
                reply = await _call(
                    root / "env.sock", {"op": "propose", "task": "t1", "observations": []}
                )
            finally:
                stop.set()
                await serving
        self.assertEqual(
            reply, {"proposals": [{"id": "p1", "command": "ls", "rationale": "r"}]}
        )


class DeclaredModeTests(unittest.IsolatedAsyncioTestCase):
    """What the proposer receives: a declared mode it never entered is an observation."""

    async def _propose(self, modes, ran: list[str]) -> tuple[list[dict], EnvironmentServer]:
        seen: list[list[dict]] = []

        class Recording:
            async def propose(self, request):
                seen.append(list(request.get("observations") or []))
                return []

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            server = EnvironmentServer(
                root / "env.sock", FakeContainer(root), Recording(), modes=modes
            )
            stop, serving = await _serve(server)
            try:
                await _call(root / "env.sock", {
                    "op": "propose", "task": "t1",
                    "observations": [
                        {"step": index + 1, "command": command}
                        for index, command in enumerate(ran)
                    ],
                })
            finally:
                stop.set()
                await serving
        return seen[0], server

    async def test_a_mode_never_run_reaches_the_proposer(self) -> None:
        observations, server = await self._propose(
            [Mode(name="release", command="g++ -O2 -o /app/release")],
            ["g++ -g -O0 -o /app/debug"],
        )
        self.assertIn("mode", [o.get("source") for o in observations])
        self.assertEqual(server.mode_notes, [{"missing": ["release"]}])

    async def test_running_the_mode_adds_nothing(self) -> None:
        observations, server = await self._propose(
            [Mode(name="release", command="g++ -O2 -o /app/release")],
            ["g++ -O2 -o /app/release"],
        )
        self.assertNotIn("mode", [o.get("source") for o in observations])
        self.assertEqual(server.mode_notes, [{"missing": []}])

    async def test_a_mode_run_in_an_earlier_window_stays_covered(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            server = EnvironmentServer(
                root / "env.sock", FakeContainer(root), ScriptedProposer(),
                modes=[Mode(name="release", command="g++ -O2 -o /app/release")],
            )
            # the first window holds the run, the second does not
            server._check_modes([{"step": 2, "command": "g++ -O2 -o /app/release"}])
            server._check_modes([{"step": 9, "command": "ls"}])
        self.assertEqual(server.mode_notes, [{"missing": []}, {"missing": []}])

    async def test_the_same_missing_mode_is_not_duplicated_within_a_step(self) -> None:
        observations, _ = await self._propose(
            [Mode(name="release", command="g++ -O2 -o /app/release")],
            ["g++ -O2 -o /app/release"],  # and a second propose never re-adds it
        )
        self.assertEqual([o for o in observations if o.get("source") == "mode"], [])


class ProposerTests(unittest.IsolatedAsyncioTestCase):
    async def test_scripted_proposer_advances_and_then_says_nothing(self):
        proposer = ScriptedProposer(
            by_task={
                "t1": [
                    [Proposal(id="p1", command="one")],
                    [Proposal(id="p2", command="two")],
                ]
            }
        )
        self.assertEqual([p.id for p in await proposer.propose({"task": "t1", "observations": []})], ["p1"])
        self.assertEqual(
            [p.id for p in await proposer.propose({"task": "t1", "observations": [{}]})], ["p2"]
        )
        self.assertEqual(await proposer.propose({"task": "t1", "observations": [{}, {}]}), [])
        self.assertEqual(await proposer.propose({"task": "other", "observations": []}), [])

    async def test_solution_proposer_offers_the_script_once_then_nothing(self):
        with tempfile.TemporaryDirectory() as temporary:
            script = Path(temporary) / "solve.sh"
            script.write_text("printf 'one\\n' > out.txt\n")
            proposer = SolutionProposer(solution_script=script)
            first = await proposer.propose({"task": "t1", "observations": []})
            after = await proposer.propose({"task": "t1", "observations": [{}]})
            empty = SolutionProposer(solution_script=Path(temporary) / "absent.sh")
            none = await empty.propose({"task": "t1", "observations": []})
        self.assertEqual(len(first), 1)
        self.assertEqual(first[0].id, "solution")
        self.assertEqual(first[0].command, "printf 'one\\n' > out.txt\n")
        self.assertEqual(after, [])
        self.assertEqual(none, [])


class ShellCommandTests(unittest.TestCase):
    def test_argv_is_quoted_so_one_command_line_survives_a_shell(self):
        self.assertEqual(shell_command("printf", "%s\n", "a b"), "printf '%s\n' 'a b'")


class TeacherReplyTests(unittest.TestCase):
    def test_reply_parsing_takes_bounded_commands_and_respects_done(self):
        from rwkv_clm_harbor.teacher import TeacherProposer

        proposals, done = TeacherProposer._parse(
            'Sure:\n{"commands": [{"command": "ls -la", "rationale": "look"},'
            ' {"command": "   ", "rationale": "blank"},'
            ' {"command": "cat /app/log", "rationale": "read"}], "done": false}'
        )
        self.assertFalse(done)
        self.assertEqual([p.command for p in proposals], ["ls -la", "cat /app/log"])
        self.assertEqual(proposals[0].id, "t1")

        no_commands, finished = TeacherProposer._parse(
            '{"commands": [], "done": true}'
        )
        self.assertTrue(finished)
        self.assertEqual(no_commands, [])

    def test_an_oversized_command_is_refused_rather_than_truncated(self):
        from rwkv_clm_harbor.teacher import MAX_COMMAND_BYTES, TeacherProposer

        long_command = "x" * (MAX_COMMAND_BYTES + 1)
        proposals, _ = TeacherProposer._parse(
            json.dumps({"commands": [{"command": long_command}], "done": False})
        )
        self.assertEqual(proposals, [])

    def test_a_statement_reply_is_one_proposal_and_a_whole_step(self):
        from rwkv_clm_harbor.teacher import TeacherProposer

        proposals, done = TeacherProposer._parse(
            json.dumps(
                {
                    "sql": "INSERT INTO notes (agent, task, key, value, step, at_ms) "
                    "VALUES ('a0','t1','k','v',1,0) RETURNING agent, task, key, value",
                    "rationale": "leave a note for the other agents",
                    "done": False,
                }
            )
        )
        self.assertFalse(done)
        self.assertEqual(len(proposals), 1)
        self.assertTrue(proposals[0].sql.startswith("INSERT INTO notes"))
        self.assertEqual(proposals[0].command, "")
        self.assertEqual(proposals[0].rationale, "leave a note for the other agents")

        # An oversized statement is refused rather than truncated, like a command.
        from rwkv_clm_harbor.teacher import MAX_STATEMENT_BYTES

        long_statement = "x" * (MAX_STATEMENT_BYTES + 1)
        self.assertEqual(
            TeacherProposer._parse(json.dumps({"sql": long_statement}))[0], []
        )

    def test_a_proposal_is_exactly_one_of_a_command_and_a_statement(self):
        from rwkv_clm_harbor.terminal import Proposal

        with self.assertRaises(ValueError):
            Proposal(id="p", command="ls", sql="SELECT 1")
        with self.assertRaises(ValueError):
            Proposal(id="p")

    def test_the_server_wire_carries_a_statement_as_sql(self):
        import asyncio
        from rwkv_clm_harbor.terminal import EnvironmentServer, Proposal

        class Proposer:
            async def propose(self, request):
                return [Proposal(id="n1", sql="SELECT 1", rationale="r")]

        server = EnvironmentServer(socket_path=Path("/dev/null"), environment=None, proposer=Proposer())
        reply = asyncio.run(server.handle({"op": "propose", "task": "t1", "question": "q"}))
        self.assertEqual(
            reply, {"proposals": [{"id": "n1", "sql": "SELECT 1", "rationale": "r"}]}
        )

    def test_a_reply_without_json_is_an_error_not_a_guess(self):
        from rwkv_clm_harbor.teacher import TeacherProposer

        with self.assertRaises(ValueError):
            TeacherProposer._parse("I will now inspect the container.")


class DependentPartTests(unittest.TestCase):
    """`dependent=1` adds a part whose command can only come from a peer's history."""

    def test_the_dependent_part_is_grounded_and_needs_a_peer(self):
        from rwkv_clm_harbor.terminal_agent import TerminalSwarmAgent, TerminalSwarmOptions

        opts = TerminalSwarmOptions(
            swarm_binary=Path("/bin/true"), agents=2, dependent=True, proposer="none"
        )
        agent = TerminalSwarmAgent.__new__(TerminalSwarmAgent)
        agent.options = opts
        scenario = agent._scenario("Write a regex that matches dates.")
        ids = [a["id"] for a in scenario["agents"]]
        self.assertIn("w-verify", ids)
        verify = next(t for t in scenario["tasks"] if t["assignee"] == "w-verify")
        self.assertEqual(verify["facts"][0]["key"], "verify")
        # The verify sentence is a document of that worker's shard, so its fact is findable
        # (the shard search is a within-one-sentence conjunctive match).
        shard = next(s for s in scenario["shards"] if s["id"] == "s-verify")
        texts = [d["text"] for d in shard["documents"]]
        self.assertTrue(any("running the same check the other part ran" in t for t in texts))
        self.assertIn("running the same check the other part ran", verify["question"])
        # The coordinator aggregates every part, the verify sentence included - under the key the
        # verifier actually owns. A coordinator that asked for a phantom `part_3` could never
        # resolve it (the verifier holds `verify`), and the episode would hang to Harbor's
        # agent-phase timeout.
        coordinator = next(t for t in scenario["tasks"] if t["assignee"] == "c0")
        keys = [f["key"] for f in coordinator["facts"]]
        self.assertEqual(keys, ["part_1", "part_2", "verify"])
        verify_fact = next(f for f in coordinator["facts"] if f["key"] == "verify")
        self.assertEqual(verify_fact["topic"], "verify")
        self.assertIn("running the same check the other part ran", verify_fact["query"])

    def test_without_the_option_there_is_no_verify_part(self):
        from rwkv_clm_harbor.terminal_agent import TerminalSwarmAgent, TerminalSwarmOptions

        agent = TerminalSwarmAgent.__new__(TerminalSwarmAgent)
        agent.options = TerminalSwarmOptions(
            swarm_binary=Path("/bin/true"), agents=2, proposer="none"
        )
        scenario = agent._scenario("Write a regex that matches dates.")
        self.assertNotIn("w-verify", [a["id"] for a in scenario["agents"]])


class GatekeeperTests(unittest.TestCase):
    """The container's blast radius is enforced outside the proposer."""

    def test_the_policy_refuses_escape_and_out_of_scope_writes_and_allows_the_task(self):
        from rwkv_clm_harbor.terminal import Capabilities

        caps = Capabilities()
        # Legitimate task work: anything inside the writable roots, including installs.
        for command in (
            "ls -la /app",
            "printf 'g2g4\n' > /app/move.txt",
            "cd /app && python3 -m pytest -q",
            "pip install -q python-chess",
            "apt-get install -y stockfish",
            "echo hi > /tmp/log",
            "rm -rf /app/build",
            # Task scaffolding that lives outside /app, and a normal install prefix: both were
            # refused by the first (allow-list) policy on real trials.
            "mkdir -p /srv/git-web; cat > /git/server/hooks/post-receive <<'EOF'",
            "make install > /usr/local/bin/sqlite3",
            "cd /app && ./configure --prefix=/usr/local",
        ):
            self.assertIsNone(caps.refuse(command), command)
        # Blast radius: escaping or reconfiguring the sandbox, or writing where access is decided.
        for command in (
            "printf x > /etc/passwd",
            "cp /tmp/x /etc/sudoers",
            "echo x > /usr/bin/foo",
            "rm -rf /",
            "rm -rf /usr/lib",
            "mount /dev/sda /mnt",
            "chmod -R 777 /",
            "cp /tmp/x /root/.ssh/authorized_keys",
        ):
            self.assertIsNotNone(caps.refuse(command), command)

    def test_a_task_can_override_the_policy(self):
        from rwkv_clm_harbor.terminal import Capabilities

        # Tighter: only /app may be written, and only two commands are denied; empty `allow=`
        # fails closed so `/usr/local` is no longer exempted under `/usr`.
        caps = Capabilities.from_spec("deny_roots=/etc:/usr:/app/keep,allow=,deny=mount:nc")
        self.assertIsNone(caps.refuse("echo x > /app/out"))
        self.assertIsNotNone(caps.refuse("echo x > /app/keep/out"))
        self.assertIsNotNone(caps.refuse("echo x > /usr/local/bin/tool"))
        self.assertIsNotNone(caps.refuse("nc -l 9000"))
        self.assertIsNotNone(caps.refuse("mount /dev/sda /mnt"))
        # Looser: a task whose scaffolding lives under /usr may write there.
        loose = Capabilities.from_spec("deny_roots=/etc:/usr,allow=/usr/share/nginx")
        self.assertIsNone(loose.refuse("echo x > /usr/share/nginx/html/index.html"))
        self.assertIsNotNone(loose.refuse("echo x > /usr/bin/foo"))

    def test_writable_spec_is_positive_allowlist_and_fails_closed_when_empty(self):
        from rwkv_clm_harbor.terminal import Capabilities

        # Issue #110(a): `writable=/app:/tmp` must allow `/app` and `/tmp` and deny everything else!
        caps = Capabilities.from_spec("writable=/app:/tmp,allow=")
        self.assertEqual(caps.writable_roots, ("/app", "/tmp"))
        self.assertIsNone(caps.refuse("printf ok > /app/out.txt"))
        self.assertIsNone(caps.refuse("printf ok > /tmp/work/log.txt"))
        for denied in (
            "printf bad > /opt/escape.txt",
            "printf bad > /etc/passwd",
            "printf bad > /usr/local/bin/x",
            "printf bad > /app2/sibling.txt",
            "printf bad > /root/.ssh/authorized_keys",
        ):
            self.assertIsNotNone(caps.refuse(denied), denied)

        # Empty `writable=` makes nothing writable (fail closed).
        locked = Capabilities.from_spec("writable=,allow=")
        self.assertEqual(locked.writable_roots, ())
        self.assertIsNotNone(locked.refuse("printf x > /app/out.txt"))
        self.assertIsNotNone(locked.refuse("printf x > /tmp/out.txt"))

        # Malformed or relative spec entries fail closed with ValueError.
        with self.assertRaises(ValueError):
            Capabilities.from_spec("unknown_key=/app")
        with self.assertRaises(ValueError):
            Capabilities.from_spec("writable=relative/path")

    def test_path_normalization_component_boundaries_symlinks_and_wrappers(self):
        import os
        from rwkv_clm_harbor.terminal import Capabilities

        caps = Capabilities.from_spec("writable=/a/b")
        self.assertIsNone(caps.refuse("echo ok > /a/b"))
        self.assertIsNone(caps.refuse("echo ok > /a/b/sub/file.txt"))
        # Component-aware: `/a/bc` is NOT under `/a/b`.
        self.assertIsNotNone(caps.refuse("echo no > /a/bc"))
        self.assertIsNotNone(caps.refuse("echo no > /a/bc/file.txt"))
        # Traversal, double slashes, trailing slashes, and `cd` tracking.
        for bypass in (
            "echo no > /a/b/../etc/passwd",
            "echo no > /a/b/../../etc/passwd",
            "echo no > ../../etc/passwd",
            "cd /a/b && echo no > ../c/out",
            "echo no > /etc//passwd",
            "cp /a/b/x /etc/",
            "dd if=/a/b/x of=/etc/passwd",
            "touch /etc/pwn",
            "mkdir /etc/pwn",
            "cp -t /etc /a/b/x",
            "ln -s /etc /a/b/etc_link",
            "ln -s /etc/passwd /a/b/pw_link",
            "ln -s ../c /a/b/rel_link",
            "cp -s /etc/passwd /a/b/cp_link",
            "sudo mount /dev/sda /mnt",
            "env FOO=1 mount /dev/sda /mnt",
            "timeout 5 mount /dev/sda /mnt",
            "sh -ec 'mount /dev/sda /mnt'",
            "echo benign\nmount /dev/sda /mnt",
            "echo $(mount /dev/sda /mnt)",
        ):
            self.assertIsNotNone(caps.refuse(bypass), bypass)

        # Real symlink canonicalization when `fs_root` is provided on disk.
        with tempfile.TemporaryDirectory() as td:
            fs = Path(td)
            (fs / "app").mkdir()
            (fs / "etc").mkdir()
            os.symlink("/etc", fs / "app" / "sneaky_etc")
            os.symlink("../etc/passwd", fs / "app" / "rel_passwd")
            rooted = Capabilities(writable_roots=("/app",), allowed_paths=(), fs_root=fs)
            self.assertIsNone(rooted.refuse("echo ok > /app/real.txt"))
            self.assertIsNotNone(rooted.refuse("echo pwn > /app/sneaky_etc/passwd"))
            self.assertIsNotNone(rooted.refuse("echo pwn > /app/rel_passwd"))

    def test_a_refused_command_never_reaches_the_container(self):
        import asyncio
        from rwkv_clm_harbor.terminal import Capabilities, EnvironmentServer

        class Proposer:
            async def propose(self, request):
                return []

        class Env:
            def __init__(self):
                self.ran = []

            async def exec(self, command, timeout_sec=None, **kwargs):
                self.ran.append(command)

                class R:
                    stdout, stderr, return_code = "ok", "", 0

                return R()

        env = Env()
        server = EnvironmentServer(
            socket_path=Path("/dev/null"),
            environment=env,
            proposer=Proposer(),
            capabilities=Capabilities(),
        )
        server.record_offer("t1", [Proposal(id="p1", command="printf x > /etc/passwd")])
        answer = asyncio.run(server.run_command("t1", 1, "printf x > /etc/passwd"))
        self.assertEqual(answer["exit_code"], 1)
        self.assertIn("refused", answer["stderr"])
        self.assertEqual(env.ran, [])
        self.assertEqual(
            server.capability_refusals,
            [
                {
                    "task": "t1",
                    "step": 1,
                    "command": "printf x > /etc/passwd",
                    "reason": "the gatekeeper refuses to write /etc/passwd: a system area",
                }
            ],
        )
        # A legitimate command still runs once offered.
        server.record_offer("t1", [Proposal(id="p2", command="printf x > /app/out")])
        ok = asyncio.run(server.run_command("t1", 2, "printf x > /app/out"))
        self.assertEqual(ok["exit_code"], 0)
        self.assertEqual(env.ran, ["printf x > /app/out"])


class WriteTargetTests(unittest.TestCase):
    """Which commands replace a file (the guard's whole input)."""

    def test_only_truncating_writes_are_targets(self):
        from rwkv_clm_harbor.terminal import write_targets

        self.assertEqual(write_targets("printf 'g2g4\n' > /app/move.txt"), {"/app/move.txt"})
        self.assertEqual(write_targets("sed -i s/a/b/ /app/c.py"), {"/app/c.py"})
        self.assertEqual(write_targets("cp /tmp/x /app/y"), {"/app/y"})
        self.assertEqual(write_targets("tee /app/a.txt"), {"/app/a.txt"})
        # Appends keep the other parts' content; /dev and pipes never count.
        self.assertEqual(write_targets("echo x >> /app/move.txt"), set())
        self.assertEqual(write_targets("tee -a /app/a.txt"), set())
        self.assertEqual(write_targets("ls 2>/dev/null"), set())
        self.assertEqual(write_targets("echo hi >/dev/null 2>&1"), set())
        # An interpreter writing a file itself is not parsed: the guard cannot see it.
        self.assertEqual(write_targets("python3 -c \"open('/app/m.txt','w')\""), set())
        # Shell syntax is not an artifact: fd duplication, tests and globs never count.
        self.assertEqual(
            write_targets("cd /app/sqlite && CFLAGS=-O0 ./configure > /tmp/conf.log 2>&1"),
            {"/tmp/conf.log"},
        )
        self.assertEqual(write_targets("make install > /dev/null 2>&1"), set())
        self.assertEqual(write_targets("ls > $(mktemp)"), set())
        self.assertEqual(write_targets("[[ -f a ]] && echo 1 >&2"), set())


class ArtifactOwnershipTests(unittest.TestCase):
    """Two parts, one artifact: the second replacement is refused with an explanation."""

    def _server(self, own_artifacts=True):
        import asyncio  # noqa: F401
        from rwkv_clm_harbor.terminal import EnvironmentServer

        class Proposer:
            async def propose(self, request):
                return []

        class Env:
            def __init__(self):
                self.ran = []

            async def exec(self, command, timeout_sec=None, **kwargs):
                self.ran.append(command)

                class R:
                    stdout, stderr, return_code = "ok", "", 0

                return R()

        env = Env()
        server = EnvironmentServer(
            socket_path=Path("/dev/null"),
            environment=env,
            proposer=Proposer(),
            own_artifacts=own_artifacts,
        )
        return server, env

    def test_a_second_part_cannot_replace_anothers_artifact(self):
        import asyncio

        server, env = self._server()
        server.record_offer("env-1", [Proposal(id="p1", command="printf 'g2g4\n' > /app/move.txt")])
        first = asyncio.run(server.run_command("env-1", 1, "printf 'g2g4\n' > /app/move.txt"))
        self.assertEqual(first["exit_code"], 0)
        server.record_offer("env-2", [Proposal(id="p2", command="printf 'e2e4\n' > /app/move.txt")])
        second = asyncio.run(server.run_command("env-2", 1, "printf 'e2e4\n' > /app/move.txt"))
        self.assertEqual(second["exit_code"], 1)
        self.assertIn("would replace /app/move.txt", second["stderr"])
        self.assertEqual(env.ran, ["printf 'g2g4\n' > /app/move.txt"])
        self.assertEqual(
            server.refusals,
            [
                {
                    "task": "env-2",
                    "step": 1,
                    "command": "printf 'e2e4\n' > /app/move.txt",
                    "paths": [("/app/move.txt", "env-1")],
                }
            ],
        )
        # Appending is the way out, and the same task may revise its own artifact.
        server.record_offer("env-2", [Proposal(id="p3", command="printf 'e2e4\n' >> /app/move.txt")])
        ok = asyncio.run(server.run_command("env-2", 2, "printf 'e2e4\n' >> /app/move.txt"))
        self.assertEqual(ok["exit_code"], 0)
        server.record_offer("env-1", [Proposal(id="p4", command="printf 'x\n' > /app/move.txt")])
        again = asyncio.run(server.run_command("env-1", 2, "printf 'x\n' > /app/move.txt"))
        self.assertEqual(again["exit_code"], 0)

    def test_the_guard_is_off_unless_asked(self):
        import asyncio

        server, env = self._server(own_artifacts=False)
        server.record_offer("env-1", [Proposal(id="p1", command="echo a > /app/move.txt")])
        asyncio.run(server.run_command("env-1", 1, "echo a > /app/move.txt"))
        server.record_offer("env-2", [Proposal(id="p2", command="echo b > /app/move.txt")])
        second = asyncio.run(server.run_command("env-2", 1, "echo b > /app/move.txt"))
        self.assertEqual(second["exit_code"], 0)
        self.assertEqual(len(env.ran), 2)


class TrialDataDirTests(unittest.TestCase):
    """Durable state is per trial: two trials must never share one agents/ directory."""

    def test_each_trial_gets_its_own_data_subdirectory(self):
        from rwkv_clm_harbor import terminal_agent as ta

        opts = ta.TerminalSwarmOptions(
            swarm_binary=Path("/bin/true"), proposer="none", data_dir=Path("/tmp/base")
        )
        dirs = []
        for name in ("trial-a", "trial-b"):
            agent = ta.TerminalSwarmAgent.__new__(ta.TerminalSwarmAgent)
            agent.options = opts
            # Harbor hands the agent `<trial>/agent`: the trial is logs_dir's parent.
            agent.logs_dir = Path("/tmp/logs") / name / "agent"
            agent.logs_dir.mkdir(parents=True, exist_ok=True)
            dirs.append(str(agent._trial_data_dir(agent.options)))
        self.assertEqual(dirs, ["/tmp/base/trial-a", "/tmp/base/trial-b"])


class PeerHistoryTests(unittest.TestCase):
    """One container, several agents: what one already ran is what the next one should know."""

    def test_the_propose_request_carries_other_tasks_commands(self):
        import asyncio
        from rwkv_clm_harbor.terminal import EnvironmentServer

        seen = []

        class Proposer:
            async def propose(self, request):
                seen.append(request)
                return []

        class Env:
            async def exec(self, command, timeout_sec=None, **kwargs):
                class R:
                    stdout, stderr, return_code = "printed 42", "", 0
                return R()

        server = EnvironmentServer(
            socket_path=Path("/dev/null"), environment=Env(), proposer=Proposer()
        )
        server.record_offer("t1", [Proposal(id="p1", command="cat /app/a")])
        asyncio.run(server.run_command("t1", 1, "cat /app/a"))
        asyncio.run(server.handle({"op": "propose", "task": "t2", "question": "q", "agent": "w2"}))
        request = seen[0]
        self.assertEqual(request["observations"], [])           # t2 has no steps of its own
        self.assertEqual(len(request["peers"]), 1)
        peer = request["peers"][0]
        self.assertEqual((peer["task"], peer["step"], peer["command"]), ("t1", 1, "cat /app/a"))
        self.assertEqual(peer["stdout"], "printed 42")
        # The proposer that ran it does not see its own command as a peer's.
        asyncio.run(server.handle({"op": "propose", "task": "t1", "question": "q", "agent": "w1"}))
        self.assertEqual(seen[1]["peers"], [])
        # The receipt records what each request was given (0 = nothing from peers yet).
        self.assertEqual([d["peers"] for d in server.peer_deliveries], [1, 0])

    def test_the_teacher_prompt_lists_peer_commands(self):
        from rwkv_clm_harbor.teacher import TeacherProposer

        prompt = TeacherProposer()._prompt(
            {
                "task": "t2",
                "question": "Do the thing",
                "observations": [],
                "peers": [
                    {
                        "task": "t1",
                        "step": 2,
                        "command": "cat /app/a",
                        "exit_code": 0,
                        "stdout": "42",
                        "stderr": "",
                    }
                ],
            },
            [],
        )
        self.assertIn("other agents of this swarm already ran", prompt)
        self.assertIn("[t1 step 2] $ cat /app/a", prompt)
        self.assertIn("stdout: '42'", prompt)


class SharedDbRpcTests(unittest.IsolatedAsyncioTestCase):
    """Issue #111: the shared SQLite file never crosses into or out of the container; every
    query/mutation goes through the host-mediated UDS `op='db'` RPC under authorizer + audit."""

    def _seed_host(self, directory: str, rows: list[tuple[str, str, str, str]]) -> Path:
        import sqlite3
        from rwkv_clm_harbor.shared_db_rpc import SCHEMA

        path = Path(directory) / "host.sqlite"
        conn = sqlite3.connect(str(path))
        conn.executescript(SCHEMA)
        for idx, (agent, task, key, value) in enumerate(rows):
            conn.execute(
                "INSERT INTO notes (agent, task, key, value, step, at_ms) VALUES (?, ?, ?, ?, ?, ?)",
                (agent, task, key, value, idx, 1000 + idx),
            )
        conn.commit()
        conn.close()
        return path

    def _rows(self, path: Path) -> list[tuple[str, str, str, str]]:
        import sqlite3

        conn = sqlite3.connect(str(path))
        try:
            return list(
                conn.execute("SELECT agent, task, key, value FROM notes ORDER BY agent, task, key")
            )
        finally:
            conn.close()

    def _logs(self, path: Path) -> list[tuple[str, str, int, str]]:
        import sqlite3

        conn = sqlite3.connect(str(path))
        try:
            return list(
                conn.execute("SELECT agent, task, step, statement FROM swarm_log ORDER BY id")
            )
        finally:
            conn.close()

    async def test_no_sqlite_file_is_ever_pushed_or_pulled_during_run_command(self):
        class Container:
            def __init__(self):
                self.uploads = 0
                self.downloads = 0

            async def upload_file(self, source_path, target_path):
                self.uploads += 1
                raise AssertionError("shared_db must never be uploaded into container")

            async def is_file(self, path):
                raise AssertionError("container_db must never be probed on container")

            async def download_file(self, source_path, target_path):
                self.downloads += 1
                raise AssertionError("container sqlite must never be downloaded or backed up")

            async def exec(self, command, timeout_sec=None, **kwargs):
                class Result:
                    stdout, stderr, return_code = "ok", "", 0

                return Result()

        class Proposer:
            async def propose(self, request):
                return [Proposal(id="p1", command="true", rationale="smoke")]

        with tempfile.TemporaryDirectory() as tmp:
            host = self._seed_host(tmp, [("a0", "t1", "hello", "a0 reporting")])
            container = Container()
            server = EnvironmentServer(
                socket_path=Path(tmp) / "env.sock",
                environment=container,
                proposer=Proposer(),
                shared_db=host,
            )
            await server.handle({"op": "propose", "task": "t2", "agent": "a1", "observations": []})
            answer = await server.handle({"op": "run", "task": "t2", "step": 1, "command": "true"})
            self.assertEqual(answer["exit_code"], 0)
            self.assertEqual((container.uploads, container.downloads), (0, 0))
            self.assertEqual(self._rows(host), [("a0", "t1", "hello", "a0 reporting")])

    async def test_host_mediated_uds_db_rpc_executes_attributes_and_reads_notes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            host = self._seed_host(tmp, [("a0", "t1", "hello", "a0 reporting")])
            server = EnvironmentServer(
                socket_path=root / "env.sock",
                environment=FakeContainer(root),
                proposer=ScriptedProposer(),
                shared_db=host,
            )
            stop, serving = await _serve(server)
            try:
                ins = await _call(
                    root / "env.sock",
                    {
                        "op": "db",
                        "agent": "a1",
                        "task": "t2",
                        "step": 3,
                        "sql": (
                            "INSERT INTO notes (agent, task, key, value, step, at_ms) "
                            "VALUES (?, ?, ?, ?, 3, 2000) RETURNING agent, key, value"
                        ),
                        "params": ["a1", "t2", "k1", "from-rpc"],
                    },
                )
                self.assertNotIn("error", ins)
                self.assertEqual(ins["rows"], [["a1", "k1", "from-rpc"]])
                self.assertEqual(ins["changes"], 1)

                notes = await _call(
                    root / "env.sock",
                    {"op": "db", "mode": "notes", "task": "t2"},
                )
                self.assertEqual(len(notes["notes"]), 1)
                self.assertEqual(notes["notes"][0]["value"], "from-rpc")
            finally:
                stop.set()
                await serving

            self.assertEqual(
                self._rows(host),
                [("a0", "t1", "hello", "a0 reporting"), ("a1", "t2", "k1", "from-rpc")],
            )
            logs = self._logs(host)
            self.assertEqual(len(logs), 1)
            self.assertEqual(logs[0][:3], ("a1", "t2", 3))
            self.assertIs(server.db_syncs, server.db_calls)
            self.assertEqual(len(server.db_calls), 2)

    async def test_authorizer_row_ownership_bounds_and_timeout_enforcement(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            host = self._seed_host(tmp, [("a0", "t1", "hello", "a0 reporting")])
            server = EnvironmentServer(
                socket_path=root / "env.sock",
                environment=FakeContainer(root),
                proposer=ScriptedProposer(),
                shared_db=host,
            )
            assert server.db_proxy is not None
            server.db_proxy.timeout_sec = 0.15
            server.db_proxy.max_rows = 4
            stop, serving = await _serve(server)
            try:
                for forbidden in (
                    "DROP TABLE swarm_log",
                    "DELETE FROM swarm_log",
                    "INSERT INTO swarm_log (agent, task, step, statement, rows, elapsed_us, at_ms) VALUES ('a1','t2',1,'x',0,0,0)",
                    "ALTER TABLE notes ADD COLUMN forged TEXT",
                    "CREATE TEMP TABLE shadow (x INT)",
                    "CREATE VIEW v AS SELECT * FROM notes",
                    "ATTACH DATABASE ':memory:' AS aux",
                    "PRAGMA user_version = 9",
                    "VACUUM",
                    "SELECT 1; DROP TABLE notes",
                    # Row ownership: a1 cannot forge, overwrite, or delete a0's notes row.
                    "INSERT INTO notes (agent, task, key, value, step, at_ms) VALUES ('a0','t1','k2','forged',1,1)",
                    "UPDATE notes SET value = 'tampered' WHERE agent = 'a0'",
                    "DELETE FROM notes WHERE agent = 'a0'",
                    # Statement length cap (> 4096 bytes).
                    "SELECT '" + ("x" * 5000) + "'",
                ):
                    rep = await _call(
                        root / "env.sock",
                        {"op": "db", "agent": "a1", "task": "t2", "step": 1, "sql": forbidden},
                    )
                    self.assertIn("error", rep, forbidden)

                # Host row and swarm_log remain untampered (rejected statements never commit).
                self.assertEqual(self._rows(host), [("a0", "t1", "hello", "a0 reporting")])
                self.assertEqual(self._logs(host), [])

                # Bounded row count sets truncated=True instead of streaming unbounded output.
                bounded = await _call(
                    root / "env.sock",
                    {
                        "op": "db",
                        "agent": "a1",
                        "task": "t2",
                        "step": 2,
                        "sql": (
                            "WITH RECURSIVE s(x) AS (SELECT 1 UNION ALL SELECT x+1 FROM s WHERE x < 20) "
                            "SELECT x FROM s"
                        ),
                    },
                )
                self.assertEqual(len(bounded["rows"]), 4)
                self.assertTrue(bounded["truncated"])

                # Runaway infinite recursive query is interrupted by the progress deadline.
                runaway = await _call(
                    root / "env.sock",
                    {
                        "op": "db",
                        "agent": "a1",
                        "task": "t2",
                        "step": 3,
                        "sql": (
                            "WITH RECURSIVE inf(x) AS (SELECT 1 UNION ALL SELECT x+1 FROM inf) "
                            "SELECT sum(x) FROM inf"
                        ),
                    },
                )
                self.assertIn("timeout", runaway.get("error", ""))

                # Oversized wire line (> 64 KiB) is rejected cleanly without killing the server.
                reader, writer = await asyncio.open_unix_connection(root / "env.sock")
                writer.write(b'{"op":"db","sql":"' + (b"A" * 70_000) + b'"}\n')
                await writer.drain()
                over_reply = json.loads(await reader.readline())
                writer.close()
                self.assertIn("exceeds", over_reply.get("error", ""))

                # Server remains healthy right after both timeout and oversized request!
                after = await _call(
                    root / "env.sock",
                    {"op": "db", "agent": "a1", "task": "t2", "step": 4, "sql": "SELECT count(*) FROM notes"},
                )
                self.assertEqual(after["rows"], [[1]])
            finally:
                stop.set()
                await serving


class TaskQueryTests(unittest.TestCase):
    def test_query_and_expected_come_from_one_sentence_of_the_materials(self):
        # One task sentence: a conjunctive per-sentence shard search has to match inside it.
        from rwkv_clm_harbor.terminal_agent import task_query

        query, expected = task_query(
            "Write a regex that matches dates. Appendix: unrelated notes about logs."
        )
        self.assertEqual(query, "Write a regex that matches dates")
        self.assertEqual(expected, "Write a regex that")

    def test_a_single_sentence_task_is_used_as_its_own_query(self):
        from rwkv_clm_harbor.terminal_agent import task_query

        query, _ = task_query("Fix the failing unit test")
        self.assertEqual(query, "Fix the failing unit test")


class TeacherUnavailableTests(unittest.TestCase):
    """Every proposer call failing is an infrastructure result, never a benchmark score."""

    def test_failure_kinds_names_the_quota_gate(self) -> None:
        from rwkv_clm_harbor.teacher import TeacherProposer

        p = TeacherProposer(python=Path("/bin/true"), repo=Path("/tmp"))
        p.calls = [
            {"ok": False, "error": "{'kind': 'usage_limit', 'message': 'quota gate'}"},
            {"ok": False, "error": "asyncio.TimeoutError: timeout"},
            {"ok": True, "model": "m"},
        ]
        self.assertEqual(p.failure_kinds(), ["timeout", "usage_limit"])

    def test_a_summary_with_all_calls_failed_is_recognizable(self) -> None:
        from rwkv_clm_harbor.teacher import TeacherProposer

        p = TeacherProposer(python=Path("/bin/true"), repo=Path("/tmp"))
        p.calls = [{"ok": False, "error": "usage_limit"}] * 4
        s = p.summary()
        self.assertEqual((s["calls"], s["call_failures"]), (4, 4))


class InstructionRequirementsTests(unittest.TestCase):
    """The acceptance checklist comes from the instruction itself, verbatim, never invented."""

    INSTRUCTION = """Your task is to implement a sampler.

Requirements:
- Save your main implementation in a file named "/app/ars.R"
- Include a primary function named "ars"
- Your test function should output results in the format: "TEST_NAME: PASS"

Reference: Gilks et al. (1992).
"""

    def test_the_bullets_are_extracted_verbatim_in_order(self) -> None:
        from rwkv_clm_harbor.terminal_agent import instruction_requirements

        self.assertEqual(
            instruction_requirements(self.INSTRUCTION),
            [
                'Save your main implementation in a file named "/app/ars.R"',
                'Include a primary function named "ars"',
                'Your test function should output results in the format: "TEST_NAME: PASS"',
            ],
        )

    def test_an_instruction_without_a_requirements_block_yields_nothing(self) -> None:
        from rwkv_clm_harbor.terminal_agent import instruction_requirements

        self.assertEqual(instruction_requirements("Create /app/out.txt with hello."), [])

    def test_the_check_part_carries_the_checklist(self) -> None:
        from rwkv_clm_harbor.terminal_agent import TerminalSwarmAgent, TerminalSwarmOptions

        opts = TerminalSwarmOptions(swarm_binary=Path("/bin/true"), agents=1, proposer="none", self_check=True)
        holder = type("Holder", (), {"run_options": opts})()
        sc = TerminalSwarmAgent._scenario(holder, self.INSTRUCTION)
        task = next(t for t in sc["tasks"] if t["id"] == "env-selfcheck")
        self.assertIn("1. Save your main implementation", task["question"])
        self.assertIn('Include a primary function named "ars"', task["question"])


class SocketPathTests(unittest.TestCase):
    """An AF_UNIX path is limited to 108 bytes; a long trial path must not break the server."""

    def test_a_long_trial_path_moves_the_socket_to_a_short_one(self) -> None:
        from rwkv_clm_harbor.terminal_agent import SOCKET_PATH_MAX, _socket_path

        long_dir = Path.cwd() / ("x" * 120) / "agent"
        got = _socket_path(long_dir / "environment.sock")
        self.assertLessEqual(len(str(got).encode()), SOCKET_PATH_MAX)
        self.assertEqual(got.parent, Path(tempfile.gettempdir()))
        self.assertEqual(_socket_path(long_dir / "environment.sock"), got, "deterministic per path")
        other = _socket_path(long_dir / "other.sock")
        self.assertNotEqual(got, other)

    def test_a_short_trial_path_keeps_its_own_socket(self) -> None:
        from rwkv_clm_harbor.terminal_agent import _socket_path

        wanted = Path("/tmp/a/agent/environment.sock")
        self.assertEqual(_socket_path(wanted), wanted)

    def test_a_trial_path_of_exactly_the_limit_keeps_its_own_socket(self) -> None:
        from rwkv_clm_harbor.terminal_agent import SOCKET_PATH_MAX, _socket_path

        head, tail = "/tmp/", "/environment.sock"
        wanted = Path(head + "x" * (SOCKET_PATH_MAX - len(head) - len(tail)) + tail)
        self.assertEqual(len(str(wanted.resolve()).encode()), SOCKET_PATH_MAX)
        self.assertEqual(_socket_path(wanted), wanted)


class OptionRuleTests(unittest.TestCase):
    """Each option rule refuses by its own message, beside a valid counterpart."""

    def test_each_option_rule_refuses_by_its_own_message(self) -> None:
        from pydantic import ValidationError

        from rwkv_clm_harbor.terminal_agent import TerminalSwarmOptions

        base = {"swarm_binary": Path("/bin/true"), "proposer": "none"}
        for valid in (
            base,
            {**base, "proposer": "solution", "solution_script": Path("/tmp/solve.sh")},
            {**base, "proposer": "teacher", "teacher_sql": True, "shared_db": Path("/tmp/db.sqlite")},
            {**base, "proposer": "retrieval", "retrieval_corpus": [Path("/tmp/corpus.jsonl")]},
            {**base, "backend": "hybrid", "adapter_socket": Path("/tmp/adapter.sock")},
        ):
            TerminalSwarmOptions(**valid)
        for invalid, message in [
            ({**base, "proposer": "solution"}, "the solution proposer needs --ak solution_script"),
            ({**base, "proposer": "teacher", "teacher_sql": True}, "teacher_sql needs --ak shared_db"),
            ({**base, "teacher_sql": True, "shared_db": Path("/tmp/db.sqlite")}, "teacher_sql is a teacher-only option"),
            ({**base, "proposer": "retrieval"}, "the retrieval proposer needs --ak retrieval_corpus"),
            ({**base, "backend": "hybrid"}, "reference and hybrid backends require --ak adapter_socket"),
            ({**base, "growth_max_agents": 0}, "greater than 0"),
            ({**base, "growth_max_children": 0}, "greater than 0"),
            ({**base, "agents": 0}, "greater than 0"),
        ]:
            with self.subTest(message=message, invalid=invalid), self.assertRaisesRegex(ValidationError, message):
                TerminalSwarmOptions(**invalid)


class SelfCheckStepCeilingTests(unittest.TestCase):
    """The checker's own commands are bounded, so it cannot consume the episode."""

    def test_the_ceiling_only_applies_to_the_check_part(self) -> None:
        import asyncio

        from rwkv_clm_harbor.teacher import TeacherProposer

        async def scenario(task: str) -> int:
            p = TeacherProposer(
                python=Path("/bin/true"), repo=Path("/tmp"), max_steps=4, self_check_max_steps=2
            )

            async def fake_call(prompt: str) -> dict:
                return {"ok": True, "text": '{"commands": [{"command": "ls /app"}]}'}

            p._call = fake_call  # type: ignore[method-assign]
            proposed = 0
            for _ in range(4):
                out = await p.propose({"task": task, "question": "q", "observations": []})
                proposed += 1 if out else 0
            return proposed

        self.assertEqual(asyncio.run(scenario("env-selfcheck")), 2)
        self.assertEqual(asyncio.run(scenario("env-1")), 4)


class TeacherOfferTests(unittest.TestCase):
    """`teacher_offer` narrows the offer to the teacher's own best-first prefix."""

    REPLY = '{"commands": [{"command": "ls /app"}, {"command": "cat /app/a"}, {"command": "make"}]}'

    def _offer(self, **kw) -> list[tuple[str, str]]:
        import asyncio

        from rwkv_clm_harbor.teacher import TeacherProposer

        p = TeacherProposer(python=Path("/bin/true"), repo=Path("/tmp"), **kw)

        async def fake_call(prompt: str) -> dict:
            return {"ok": True, "text": self.REPLY}

        p._call = fake_call  # type: ignore[method-assign]
        out = asyncio.run(p.propose({"task": "env-1", "question": "q", "observations": []}))
        return [(x.id, x.command) for x in out]

    def test_an_offer_of_one_is_the_teachers_first_choice(self) -> None:
        self.assertEqual(self._offer(offer=1), [("t1", "ls /app")])

    def test_the_default_offers_every_command_in_the_teachers_order(self) -> None:
        self.assertEqual(
            self._offer(), [("t1", "ls /app"), ("t2", "cat /app/a"), ("t3", "make")]
        )

    def test_a_reply_without_a_json_object_is_refused_as_such(self) -> None:
        from rwkv_clm_harbor.teacher import TeacherProposer

        for text in ("no json here", "trailing brace only }", "}{"):
            with self.subTest(text=text), self.assertRaisesRegex(ValueError, "reply carries no JSON object"):
                TeacherProposer._parse(text)

    def test_the_option_is_bounded_by_what_the_prompt_asks_for(self) -> None:
        from pydantic import ValidationError

        from rwkv_clm_harbor.terminal_agent import TerminalSwarmOptions

        for bad in (0, 4):
            with self.assertRaises(ValidationError):
                TerminalSwarmOptions(swarm_binary=Path("/bin/true"), proposer="teacher", teacher_offer=bad)
        ok = TerminalSwarmOptions(swarm_binary=Path("/bin/true"), proposer="teacher", teacher_offer=1)
        self.assertEqual((ok.teacher_offer, ok.teacher_candidates), (1, 0))

    def test_candidate_search_needs_an_acceptance_command_and_a_workspace(self) -> None:
        # Issue #47: the isolation contract is now wired (a workspace fork), so the option is admitted
        # when it can judge a candidate; without an acceptance command it still fails closed.
        from pydantic import ValidationError

        from rwkv_clm_harbor.terminal_agent import TerminalSwarmOptions

        with self.assertRaisesRegex(ValidationError, "needs teacher_candidate_accept"):
            TerminalSwarmOptions(
                swarm_binary=Path("/bin/true"), proposer="teacher", teacher_candidates=3
            )
        ok = TerminalSwarmOptions(
            swarm_binary=Path("/bin/true"),
            proposer="teacher",
            teacher_candidates=3,
            teacher_candidate_accept="accept|true",
        )
        self.assertEqual((ok.teacher_candidates, ok.teacher_candidate_workspace), (3, "/workspace"))


class SelfCheckPartTests(unittest.TestCase):
    """The agent's own acceptance check: from the instruction alone, never from test files."""

    def _scenario(self, **kwargs) -> dict:
        from rwkv_clm_harbor.terminal_agent import TerminalSwarmAgent, TerminalSwarmOptions

        opts = TerminalSwarmOptions(
            swarm_binary=Path(__file__),
            proposer="none",
            agents=2,
            **kwargs,
        )
        holder = type("Holder", (), {"run_options": opts})()
        return TerminalSwarmAgent._scenario(
            holder, "Write a polyglot file to /app/main.py.c that both python3 and gcc can run."
        )

    def test_the_part_is_added_and_grounded_in_the_instruction(self) -> None:
        sc = self._scenario(self_check=True)
        tasks = {t["id"]: t for t in sc["tasks"]}
        self.assertIn("env-selfcheck", tasks)
        t = tasks["env-selfcheck"]
        self.assertEqual(t["assignee"], "w-check")
        self.assertEqual([f["key"] for f in t["facts"]], ["self_check"])
        self.assertIn("/app/main.py.c", t["question"])
        self.assertIn("run the deliverable exactly the way", t["question"])

    def test_the_checker_holds_no_test_material(self) -> None:
        sc = self._scenario(self_check=True)
        shard = next(s for s in sc["shards"] if s["id"] == "s-check")
        docs = {d["id"]: d["text"] for d in shard["documents"]}
        self.assertEqual(sorted(docs), ["instruction", "selfcheck"])
        self.assertNotIn("pytest", docs["selfcheck"])

    def test_the_coordinator_asks_only_for_facts_a_part_holds(self) -> None:
        #: A coordinator fact no shard holds cannot be resolved: the episode never completes and
        #: the trial hangs to Harbor's agent-phase timeout (measured on
        #: large-scale-text-editing, whose coordinator asked for a phantom `part_4`).
        for kwargs in ({"self_check": True}, {"dependent": True}, {"self_check": True, "dependent": True}):
            sc = self._scenario(**kwargs)
            held = {
                (f["key"], f["topic"]) for t in sc["tasks"] if "coordinator" not in t["id"] for f in t["facts"]
            }
            coord = next(t for t in sc["tasks"] if t["id"] == "env-coordinator")
            wanted = {(f["key"], f["topic"]) for f in coord["facts"]}
            self.assertLessEqual(wanted, held, (kwargs, wanted - held))
            self.assertEqual(set(coord["answer_template"].strip("{}").split("}\n{")), {k for k, _ in wanted})

    def test_without_the_option_there_is_no_check_part(self) -> None:
        sc = self._scenario()
        self.assertNotIn("env-selfcheck", {t["id"] for t in sc["tasks"]})
        self.assertNotIn("w-check", {a["id"] for a in sc["agents"]})


class SplitInstructionTests(unittest.TestCase):
    INSTRUCTION = (
        "Write a regex expression that matches dates in the format YYYY-MM-DD and should "
        "not match false dates such as 2020-13-45. If multiple dates are present in a "
        "line, the regex should match only the first date. Assume that February can have "
        "up to 29 days in all years, without distinguishing leap years."
    )

    def test_every_part_is_the_leading_words_of_one_sentence_of_the_materials(self):
        # A part that spans sentences, or that is cut mid-word, has query terms that never
        # co-occur in one shard-search span: the fact is then never found and the task can
        # never be ready.
        from rwkv_clm_harbor.terminal_agent import split_instruction

        sentences = [s.strip(" .!?") for s in self.INSTRUCTION.split(". ")]
        for agents in (2, 3, 5):
            parts = split_instruction(self.INSTRUCTION, agents)
            self.assertEqual(len(parts), agents)
            for part in parts:
                words = part.split()
                self.assertGreaterEqual(len(words), 3)
                self.assertTrue(
                    any(part == " ".join(s.split()[: len(words)]) for s in sentences),
                    part,
                )

    def test_one_agent_parts_the_instruction_the_single_agent_way(self):
        from rwkv_clm_harbor.terminal_agent import split_instruction, task_query

        self.assertEqual(split_instruction(self.INSTRUCTION, 1), [task_query(self.INSTRUCTION)[0]])


class SwarmScenarioTests(unittest.TestCase):
    def _scenario(self, agents: int) -> dict:
        from rwkv_clm_harbor.terminal_agent import TerminalSwarmAgent, TerminalSwarmOptions

        options = TerminalSwarmOptions(swarm_binary="/bin/true", proposer="none", agents=agents)

        class Options:
            run_options = options

        return TerminalSwarmAgent._scenario(Options(), SplitInstructionTests.INSTRUCTION)

    def test_every_agent_holds_a_root_task_and_the_coordinator_needs_the_workers(self):
        # The whole swarm performs the task: one root task per agent, and the coordinator's
        # facts belong to the workers' topics (it owns no shard), so its completion depends
        # on their findings rather than on a document of its own.
        scenario = self._scenario(3)
        coordinator = scenario["agents"][0]
        self.assertEqual(coordinator["actor"], "coordinator")
        self.assertNotIn("shard", coordinator)
        workers = scenario["agents"][1:]
        self.assertEqual(len(workers), 3)
        for worker in workers:
            self.assertEqual(worker["supervisor"], coordinator["id"])
            shard = next(s for s in scenario["shards"] if s["id"] == worker["shard"])
            self.assertEqual(shard["owner"], worker["id"])
        tasks = scenario["tasks"]
        assignees = sorted(t["assignee"] for t in tasks)
        self.assertEqual(assignees, sorted([coordinator["id"]] + [w["id"] for w in workers]))
        by_worker_topic = {t["facts"][0]["topic"]: t["assignee"] for t in tasks if t["assignee"] != coordinator["id"]}
        coord = next(t for t in tasks if t["assignee"] == coordinator["id"])
        self.assertEqual(
            sorted(coord["answer_template"].split()), sorted("{part_%d}" % (i + 1) for i in range(3))
        )
        for fact in coord["facts"]:
            owner = next(w["id"] for w in workers if fact["topic"] in w["responsibilities"])
            self.assertEqual(by_worker_topic[fact["topic"]], owner)


class MutationTests(unittest.TestCase):
    def test_read_only_probes_are_not_mutations(self):
        # Python comparisons and heredoc bodies look like shell redirects to a naive regex:
        # `if n>5` and `print('RANK',8-r)` must not count as writing files, or the taxonomy
        # is fantasy in whichever direction the regex is wrong.
        from rwkv_clm_harbor.traces import mutates

        for command in (
            "ls -la /app && grep -nE 'except |raise ' bottle.py | head -180",
            "python3 - <<'PY'\nfrom PIL import Image\nim=Image.open('/app/b.png')\n"
            "for r in range(8):\n  if n>5: print('RANK',8-r)\nPY\n",
            "cat /app/move.txt && wc -l /tmp/x.log",
            "sed -n '1,20p' /app/bottle.py",
            "python3 -c 'import json; print(json.load(open(\"/tmp/a.json\")))'",
        ):
            self.assertFalse(mutates(command), command)

    def test_writes_and_state_changes_are_mutations(self):
        from rwkv_clm_harbor.traces import mutates

        for command in (
            "printf 'c1g5\\n' > /app/move.txt && cat /app/move.txt",
            "sed -i 's/a/b/' bottle.py",
            "python3 -c 'from pathlib import Path; Path(\"bottle.py\").write_text(s)'",
            "python3 - <<'PY'\np=Path('bottle.py')\np.write_text('x')\nPY\n",
            "apt-get install -y -qq stockfish >/dev/null",
            "git commit -m fix",
            "mkdir -p /app && cd /app",
            "pytest -rA >/tmp/bottle-pytest.log 2>&1",
        ):
            self.assertTrue(mutates(command), command)


class DiscardRedirectTests(unittest.TestCase):
    def test_a_dev_null_discard_is_not_a_mutation(self):
        # `grep ... 2>/dev/null` is how most read-only probes silence stderr.
        from rwkv_clm_harbor.traces import mutates

        self.assertFalse(mutates("cd /app && grep -nE 'except' bottle.py 2>/dev/null | head"))
        self.assertTrue(mutates("cd /app && grep -nE 'except' bottle.py > /tmp/hits.log"))
