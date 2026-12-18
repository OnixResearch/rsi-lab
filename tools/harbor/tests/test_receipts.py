import unittest

from pydantic import ValidationError

from rwkv_clm_harbor.agent import SwarmAgent, SwarmOptions
from rwkv_clm_harbor.receipts import ReceiptError, primary_reward, scenario_task_id, summary_receipt

DELETE = object()
TASK = "fetch-retirement-audit"


def scenario(expected_marker=None, events=None):
    task = {"id": "fetch-retirement-audit"}
    if expected_marker is not None:
        task["expected"] = expected_marker
    value = {
        "format": "rwkv-clm-swarm-scenario",
        "version": 1,
        "tasks": [task],
    }
    if events is not None:
        value["events"] = events
    return value


def run_summary(*, answer="actual report", budget_used=20, correct=False):
    counters = {
        "backend_calls": 17,
        "backend_time_us": 937_500,
        "events_ingested": 3,
        "messages_sent": 4,
        "bytes_sent": 816,
    }
    return {
        "elapsed_ms": 1234,
        "timed_out": False,
        "budget_used": budget_used,
        "label": {"backend": "hybrid", "transport": "local-process"},
        "tasks": [{"id": "fetch-retirement-audit", "answer": answer, "correct": correct}],
        "metrics": {"counters": counters},
    }


def edited(value, path, new):
    """`value` with the item at `path` replaced by `new` (or deleted for DELETE)."""
    *keys, last = path
    target = value
    for key in keys:
        target = target[key]
    if new is DELETE:
        del target[last]
    else:
        target[last] = new
    return value


class ReceiptTests(unittest.TestCase):
    def test_public_scenario_requires_one_root_without_expected_values_or_events(self):
        self.assertEqual(scenario_task_id(scenario(expected_marker={})), "fetch-retirement-audit")
        with self.assertRaises(ReceiptError):
            scenario_task_id(scenario(expected_marker={"secret": "answer"}))
        with self.assertRaises(ReceiptError):
            scenario_task_id(scenario(events=[{"trigger": {}}]))

    def test_each_scenario_rule_refuses_by_its_own_message(self):
        cases = [
            ([], "scenario root must be an object"),
            (edited(scenario(), ("format",), "other"), "expected an RWKV-CLM scenario v1"),
            (edited(scenario(), ("version",), 2), "expected an RWKV-CLM scenario v1"),
            (edited(scenario(), ("tasks",), [{"id": "a"}, {"id": "b"}]), "exactly one root task"),
            (edited(scenario(), ("tasks", 0, "id"), 7), "no valid id"),
            (edited(scenario(), ("tasks", 0, "id"), ""), "no valid id"),
        ]
        for value, message in cases:
            with self.subTest(message=message), self.assertRaisesRegex(ReceiptError, message):
                scenario_task_id(value)

    def test_each_summary_rule_refuses_by_its_own_message(self):
        counter = "must be a nonnegative integer"
        cases = [
            (("tasks",), [{"id": TASK, "answer": "a"}, {"id": TASK, "answer": "b"}], "exactly one root task outcome"),
            (("tasks", 0, "answer"), DELETE, "no answer field"),
            (("tasks", 0, "answer"), 5, "answer must be a string or null"),
            (("metrics",), {}, "no metrics counter map"),
            (("metrics", "counters", "messages_sent"), True, f"'messages_sent' {counter}"),
            (("metrics", "counters", "bytes_sent"), 1.5, f"'bytes_sent' {counter}"),
            (("budget_used",), True, f"budget_used {counter}"),
            (("budget_used",), -1, f"budget_used {counter}"),
            (("elapsed_ms",), False, f"elapsed_ms {counter}"),
            (("elapsed_ms",), -5, f"elapsed_ms {counter}"),
            (("timed_out",), 0, "timed_out must be a boolean"),
            (("label", "backend"), None, "no backend/transport provenance label"),
            (("label", "transport"), 3, "no backend/transport provenance label"),
        ]
        with self.assertRaisesRegex(ReceiptError, "RunSummary must be a JSON object"):
            summary_receipt([], TASK)
        for path, new, message in cases:
            with self.subTest(path=path, new=new), self.assertRaisesRegex(ReceiptError, message):
                summary_receipt(edited(run_summary(), path, new), TASK)

    def test_the_receipt_records_whether_the_budget_is_its_components(self):
        components = lambda r: (r["budget_components_total"], r["budget_components_match"])  # noqa: E731
        self.assertEqual(components(summary_receipt(run_summary(budget_used=20), TASK)), (20, True))
        self.assertEqual(components(summary_receipt(run_summary(budget_used=21), TASK)), (20, False))

    def test_invalid_summary_identity_or_counter_is_rejected(self):
        wrong_task = run_summary()
        wrong_task["tasks"][0]["id"] = "different-root"
        with self.assertRaises(ReceiptError):
            summary_receipt(wrong_task, "fetch-retirement-audit")
        invalid_counter = run_summary()
        invalid_counter["metrics"]["counters"]["backend_calls"] = -1
        with self.assertRaises(ReceiptError):
            summary_receipt(invalid_counter, "fetch-retirement-audit")

    def test_verifier_reward_is_independent_and_unambiguous(self):
        self.assertEqual(primary_reward({"reward": 0}), 0.0)
        self.assertEqual(primary_reward({"match": 0.5}), 0.5)
        self.assertEqual(primary_reward({"score": 0.2, "coverage": 0.8}), None)
        self.assertEqual(primary_reward({"reward": float("nan")}), None)
        self.assertEqual(primary_reward({"reward": 0.25, "match": 1.0}), 0.25)   # the named reward wins
        self.assertIsNone(primary_reward({"reward": True}))                       # a boolean is not a reward

    def test_agent_constructor_options_reject_invalid_arm_wiring(self):
        base = {
            "arm": "multi-comm",
            "swarm_binary": "/build/swarm",
            "backend": "hybrid",
            "comm_policy": "learned",
            "adapter_socket": "/tmp/adapter.sock",
            "budget": 256,
            "timeout_ms": 120_000,
            "request_timeout_ms": 60_000,
        }
        self.assertEqual(SwarmOptions.model_validate(base).comm_policy, "learned")
        with self.assertRaises(ValidationError):
            SwarmOptions.model_validate({**base, "comm_policy": "disabled"})
        with self.assertRaises(ValidationError):
            SwarmOptions.model_validate({**base, "unexpected_host_argv": ["sh", "-c"]})
        with self.assertRaises(ValueError):
            SwarmAgent(logs_dir="/tmp/harbor-agent", **{**base, "comm_policy": "disabled"})
        nodes = {**base, "arm": "multi-comm-nodes", "node_per_agent": True}
        self.assertTrue(SwarmOptions.model_validate(nodes).node_per_agent)
        for invalid in (
            {**nodes, "node_per_agent": False},
            {**base, "node_per_agent": True},
            {**nodes, "comm_policy": "disabled"},
            {**nodes, "arm": "rules-nodes"},
        ):
            with self.subTest(invalid=invalid), self.assertRaises(ValidationError):
                SwarmOptions.model_validate(invalid)

    def test_each_arm_wiring_rule_refuses_by_its_own_message(self):
        model = {"swarm_binary": "/build/swarm", "budget": 256, "timeout_ms": 120_000,
                 "request_timeout_ms": 60_000, "backend": "hybrid", "adapter_socket": "/tmp/adapter.sock"}
        comm = {**model, "arm": "multi-comm", "comm_policy": "learned"}
        solo = {**model, "arm": "single-agent", "single_agent": True, "comm_policy": "disabled"}
        no_comm = {**model, "arm": "multi-no-comm", "comm_policy": "disabled"}
        rules = {**model, "arm": "rules", "backend": "deterministic-test", "comm_policy": "deterministic",
                 "adapter_socket": None}
        for valid in (comm, solo, no_comm, rules):
            SwarmOptions.model_validate(valid)
        no_socket = "reference and hybrid backends require --adapter-socket"
        for invalid, message in [
            ({**solo, "single_agent": False}, "single-agent arm requires the Rust --single-agent mode"),
            ({**no_comm, "single_agent": True}, "--single-agent is only valid for the solo arm"),
            ({**solo, "comm_policy": "learned"}, "solo and multi-no-comm arms must disable communication"),
            ({**no_comm, "comm_policy": "deterministic"}, "solo and multi-no-comm arms must disable communication"),
            ({**rules, "backend": "hybrid", "adapter_socket": "/tmp/s"}, "rules arm must use deterministic-test"),
            ({**rules, "comm_policy": "learned"}, "rules arm must use deterministic-test"),
            ({**comm, "adapter_socket": None}, no_socket),
            ({**comm, "backend": "reference", "adapter_socket": None}, no_socket),
            ({**comm, "budget": 0}, "greater than 0"),
            ({**comm, "timeout_ms": 0}, "greater than 0"),
            ({**comm, "request_timeout_ms": 0}, "greater than 0"),
        ]:
            with self.subTest(message=message, invalid=invalid), self.assertRaisesRegex(ValidationError, message):
                SwarmOptions.model_validate(invalid)


if __name__ == "__main__":
    unittest.main()
