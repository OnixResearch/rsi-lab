import json
import socket
import tempfile
import unittest
from pathlib import Path

from rwkv_clm_harbor.launcher import ARM_NAMES, _arms, _parser, _validate_cli_paths, main

TASK = Path(__file__).resolve().parents[3] / "eval/harbor/fetch-retirement"


class ArmSelectionTest(unittest.TestCase):
    def parse(self, *extra):
        return _parser().parse_args(["--task", "t", "--swarm-binary", "b", "--out", "o", *extra])

    def test_default_runs_every_arm(self):
        args = self.parse()
        self.assertEqual(args.arms, ARM_NAMES)
        self.assertEqual([arm.name for arm in _arms("hybrid", "deterministic", args.arms)], list(ARM_NAMES))

    def test_a_subset_runs_in_canonical_order_with_its_wiring(self):
        args = self.parse("--arms", "rules-nodes,rules, multi-comm-nodes,multi-comm,single-agent")
        arms = _arms("hybrid", "deterministic", args.arms)
        self.assertEqual([arm.name for arm in arms],
                         ["single-agent", "multi-comm", "multi-comm-nodes", "rules", "rules-nodes"])
        self.assertEqual([(arm.backend, arm.comm_policy, arm.single_agent, arm.node_per_agent) for arm in arms], [
            ("hybrid", "disabled", True, False), ("hybrid", "deterministic", False, False),
            ("hybrid", "deterministic", False, True), ("deterministic-test", "deterministic", False, False),
            ("deterministic-test", "deterministic", False, True)])

    def test_unknown_duplicate_or_empty_selections_are_refused(self):
        for value in ("", "multi-comm,multi-comm", "multi-comm,", "solo"):
            with self.subTest(value=value):
                with self.assertRaises(SystemExit):
                    self.parse("--arms", value)

    def test_only_selected_model_arms_need_the_adapter_socket(self):
        with tempfile.TemporaryDirectory() as tmp:
            binary = Path(tmp) / "swarm"
            binary.write_text("#!/bin/sh\n")
            binary.chmod(0o755)
            common = ["--task", str(TASK), "--swarm-binary", str(binary), "--out", str(Path(tmp) / "o")]
            rules_only = _parser().parse_args([*common, "--arms", "rules,rules-nodes"])
            self.assertIsNone(_validate_cli_paths(rules_only)[2])
            for model_arm in ("multi-comm", "multi-comm-nodes"):
                with_model = _parser().parse_args([*common, "--arms", f"rules,{model_arm}"])
                with self.assertRaisesRegex(RuntimeError, "--adapter-socket is required"):
                    _validate_cli_paths(with_model)

    def test_the_report_lists_only_the_selected_arms(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "out"
            # A missing binary fails validation after the initial report is written.
            code = main(["--task", str(TASK), "--swarm-binary", str(Path(tmp) / "missing"), "--backend",
                         "deterministic-test", "--arms", "multi-comm,single-agent", "--out", str(out)])
            report = json.loads((out / "report.json").read_text())
        self.assertEqual(code, 1)
        self.assertEqual(report["settings"]["arms"], ["single-agent", "multi-comm"])
        self.assertEqual([arm["name"] for arm in report["arms"]], ["single-agent", "multi-comm"])


class PreflightTest(unittest.TestCase):
    """Each launcher preflight rule refuses by its own message; later flags override the valid defaults."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.binary = self.file("swarm", "#!/bin/sh\n", 0o755)
        self.common = ["--task", str(TASK), "--swarm-binary", str(self.binary), "--out", str(self.root / "o"),
                       "--arms", "rules"]

    def file(self, name, text, mode=0o644):
        path = self.root / name
        path.write_text(text)
        path.chmod(mode)
        return path

    def validate(self, *extra):
        return _validate_cli_paths(_parser().parse_args([*self.common, *extra]))

    def test_each_preflight_rule_refuses_by_its_own_message(self):
        (self.root / "not-a-task").mkdir()
        positive = "budget and timeout values must all be positive"
        for extra, message in [
            (("--budget", "0"), positive),
            (("--timeout-ms", "0"), positive),
            (("--request-timeout-ms", "0"), positive),
            (("--task", str(self.root / "not-a-task")), "a Harbor task directory containing task.toml"),
            (("--swarm-binary", str(self.root)), "must be a readable executable file"),
            (("--swarm-binary", str(self.file("plain", "#!/bin/sh\n"))), "must be a readable executable file"),
            (("--arms", "rules,multi-comm", "--adapter-socket", str(self.file("not-a-socket", ""))),
             "must name an existing Unix socket"),
            (("--adapter-info", str(self.file("info.json", "[1]"))), "must contain one JSON object"),
        ]:
            with self.subTest(extra=extra), self.assertRaisesRegex(RuntimeError, message):
                self.validate(*extra)

    def test_a_model_arm_takes_a_real_socket_and_the_info_is_recorded_with_its_digest(self):
        path = self.root / "adapter.sock"
        server = socket.socket(socket.AF_UNIX)
        self.addCleanup(server.close)
        server.bind(str(path))
        info = self.file("info.json", '{"adapter_version": "1"}')
        task, binary, sock, recorded = self.validate("--arms", "rules,multi-comm", "--adapter-socket", str(path),
                                                     "--adapter-info", str(info))
        self.assertEqual((task, binary, sock), (TASK, self.binary.resolve(), path.resolve()))
        self.assertEqual(recorded["info"], {"adapter_version": "1"})
        self.assertEqual(len(recorded["sha256"]), 64)


if __name__ == "__main__":
    unittest.main()
