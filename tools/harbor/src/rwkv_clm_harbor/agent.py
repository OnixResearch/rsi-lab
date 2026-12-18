"""External Harbor agent that runs one complete Rust swarm on the host."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Literal

from pydantic import Field, model_validator

from harbor.agents.base import BaseAgent
from harbor.agents.options import AgentOptions
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext

from . import __version__
from .process import host_deadline_seconds, receipt_dict, run_child
from .receipts import ReceiptError, scenario_task_id, summary_receipt


class HarnessInfrastructureError(RuntimeError):
    """A host, sandbox-transfer, or runtime receipt failure, not a bad answer."""


class SwarmOptions(AgentOptions):
    arm: Literal["single-agent", "multi-no-comm", "multi-comm", "multi-comm-nodes", "rules", "rules-nodes"]
    swarm_binary: Path
    backend: Literal["reference", "hybrid", "deterministic-test"]
    comm_policy: Literal["deterministic", "learned", "disabled"]
    adapter_socket: Path | None = None
    budget: int = Field(gt=0)
    timeout_ms: int = Field(gt=0)
    request_timeout_ms: int = Field(gt=0)
    single_agent: bool = False
    #: One `swarm node` process per scenario agent, over Iroh on 127.0.0.1 (the `-nodes` arms).
    node_per_agent: bool = False
    #: Defer-margin rule (docs/RESULTS.md, `defer-margin-kinds-arm`): prefer an action over
    #: defer/wait when a fact is known and the best actionable candidate sits within this many
    #: score points. None leaves the binary's shipped default (7); 0 = plain argmax.
    actionable_margin: float | None = None
    #: Allow shard-less coordinators to propose and run environment commands (default: False, issue #141).
    commands_for_coordinators: bool = False

    @model_validator(mode="after")
    def validate_runner_options(self) -> "SwarmOptions":
        base_arm = self.arm.removesuffix("-nodes")
        if self.node_per_agent != self.arm.endswith("-nodes"):
            raise ValueError("one node per agent is exactly the -nodes arms")
        if base_arm == "single-agent" and not self.single_agent:
            raise ValueError("single-agent arm requires the Rust --single-agent mode")
        if base_arm != "single-agent" and self.single_agent:
            raise ValueError("--single-agent is only valid for the solo arm")
        if base_arm == "multi-comm" and self.comm_policy == "disabled":
            raise ValueError("multi-comm arm must use deterministic or learned communication")
        if base_arm in {"single-agent", "multi-no-comm"} and self.comm_policy != "disabled":
            raise ValueError("solo and multi-no-comm arms must disable communication")
        if base_arm == "rules" and (
            self.backend != "deterministic-test" or self.comm_policy != "deterministic"
        ):
            raise ValueError("rules arm must use deterministic-test and deterministic communication")
        if self.backend in {"reference", "hybrid"} and self.adapter_socket is None:
            raise ValueError("reference and hybrid backends require --adapter-socket")
        return self


class SwarmAgent(BaseAgent):
    options_model = SwarmOptions

    @staticmethod
    def name() -> str:
        return "rwkv-clm-swarm"

    def version(self) -> str:
        return __version__

    async def setup(self, environment: BaseEnvironment) -> None:
        del environment

    @property
    def run_options(self) -> SwarmOptions:
        if not isinstance(self.options, SwarmOptions):
            raise HarnessInfrastructureError("Harbor did not parse swarm agent options")
        return self.options

    async def run(
        self,
        instruction: str,
        environment: BaseEnvironment,
        context: AgentContext,
    ) -> None:
        del instruction
        options = self.run_options
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        scenario_path = self.logs_dir / "scenario.json"
        metrics_path = self.logs_dir / "summary.json"
        trace_path = self.logs_dir / "trace.jsonl"
        nodes_dir = self.logs_dir / "nodes"
        stdout_path = self.logs_dir / "swarm.stdout.log"
        stderr_path = self.logs_dir / "swarm.stderr.log"
        argv_path = self.logs_dir / "argv.json"
        execution_path = self.logs_dir / "execution.json"
        receipt_path = self.logs_dir / "run_receipt.json"
        submission_path = self.logs_dir / "submission.json"
        context.metadata = {"rwkv_clm_harbor": {"status": "starting"}}

        try:
            await environment.download_file("/workspace/scenario.json", scenario_path)
            input_sha256 = _sha256_file(scenario_path)
            try:
                scenario = json.loads(scenario_path.read_bytes())
                task_id = scenario_task_id(scenario)
            except (OSError, UnicodeDecodeError, json.JSONDecodeError, ReceiptError) as exc:
                raise HarnessInfrastructureError(f"invalid public scenario transfer: {exc}") from exc
            nodes = None
            if options.node_per_agent:
                agents = scenario.get("agents")
                if not isinstance(agents, list) or len(agents) < 2:
                    raise HarnessInfrastructureError("one node per agent needs a scenario with at least two agents")
                nodes = len(agents)

            binary = options.swarm_binary.expanduser().resolve(strict=True)
            if not binary.is_file():
                raise HarnessInfrastructureError(f"swarm binary is not a file: {binary}")
            if not binary.stat().st_mode & 0o111:
                raise HarnessInfrastructureError(f"swarm binary is not executable: {binary}")
            binary_sha256 = _sha256_file(binary)
            argv = _swarm_argv(options, binary, scenario_path, metrics_path, trace_path, nodes_dir, nodes)
            _write_json_new(argv_path, argv)
            process_timeout = host_deadline_seconds(
                options.timeout_ms, options.request_timeout_ms, options.node_per_agent
            )
            try:
                process = await run_child(
                    argv,
                    cwd=Path.cwd(),
                    timeout_seconds=process_timeout,
                    stdout_path=stdout_path,
                    stderr_path=stderr_path,
                    receipt_path=execution_path,
                )
            except OSError as exc:
                raise HarnessInfrastructureError(f"could not start Rust swarm: {exc}") from exc
            execution = receipt_dict(process)
            if process.timed_out or process.exit_code not in {0, 2}:
                raise HarnessInfrastructureError("Rust swarm exceeded its host deadline or exited abnormally")

            if not metrics_path.is_file():
                raise HarnessInfrastructureError(
                    "Rust swarm produced no RunSummary; see swarm.stderr.log"
                )
            traces = _trace_files(trace_path, nodes_dir, nodes)
            try:
                summary = json.loads(metrics_path.read_bytes())
                runtime = summary_receipt(summary, task_id)
            except (OSError, UnicodeDecodeError, json.JSONDecodeError, ReceiptError) as exc:
                raise HarnessInfrastructureError(f"invalid Rust RunSummary: {exc}") from exc
            if runtime["runtime_backend"] != options.backend:
                raise HarnessInfrastructureError("runtime backend differs from the requested backend")
            if nodes is not None and (
                runtime["runtime_transport"] == "local-process" or len(summary.get("nodes") or []) != nodes
            ):
                raise HarnessInfrastructureError("the run did not place one network node per agent")

            provenance = {
                "requested_backend": options.backend,
                "runtime_backend": runtime["runtime_backend"],
                "runtime_transport": runtime["runtime_transport"],
                "communication_policy": options.comm_policy,
                "adapter_socket_configured": options.adapter_socket is not None,
            }
            answer = runtime["answer"]
            submission = {"task_id": task_id, "answer": answer}
            submission_bytes = _write_json_new(submission_path, submission)

            run_receipt = {
                "arm": options.arm,
                "input_sha256": input_sha256,
                "swarm_binary_sha256": binary_sha256,
                "harbor_agent_version": __version__,
                "source_identity": {
                    "swarm_binary_sha256": binary_sha256,
                    "scenario_sha256": input_sha256,
                },
                "settings": {
                    "backend": options.backend,
                    "comm_policy": options.comm_policy,
                    "budget": options.budget,
                    "timeout_ms": options.timeout_ms,
                    "request_timeout_ms": options.request_timeout_ms,
                    "single_agent": options.single_agent,
                    "node_per_agent": options.node_per_agent,
                    "nodes": nodes or 1,
                    "host_process_timeout_seconds": process_timeout,
                },
                "execution": execution,
                "backend_provenance": provenance,
                "runtime": runtime,
                "traces": [
                    {
                        "path": str(trace.relative_to(self.logs_dir)),
                        "sha256": _sha256_file(trace),
                        "bytes": trace.stat().st_size,
                    }
                    for trace in traces
                ],
                "submission": {"path": submission_path.name, "sha256": _sha256_bytes(submission_bytes)},
                "run_summary": summary,
            }
            _write_json_new(receipt_path, run_receipt)
            context.metadata = {"rwkv_clm_harbor": run_receipt}

            try:
                await environment.upload_file(submission_path, "/workspace/report.json")
            except Exception as exc:
                raise HarnessInfrastructureError(f"could not upload answer artifact: {exc}") from exc
        except BaseException as exc:
            if not execution_path.exists():
                execution = {
                    "argv": json.loads(argv_path.read_text()) if argv_path.exists() else None,
                    "exit_code": None,
                    "timed_out": False,
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                }
                _write_json_new(execution_path, execution)
            context.metadata = {
                "rwkv_clm_harbor": {
                    "status": "infrastructure_error",
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                    "input_sha256": _optional_sha256(scenario_path),
                    "swarm_binary_sha256": _optional_sha256(options.swarm_binary),
                }
            }
            raise


def _swarm_argv(
    options: SwarmOptions,
    binary: Path,
    scenario: Path,
    metrics: Path,
    trace: Path,
    nodes_dir: Path,
    nodes: int | None,
) -> list[str]:
    """`demo local` (one process), or `demo two-process` with one node per agent (`nodes`)."""
    if nodes is None:
        argv = [str(binary), "demo", "local", "--scenario", str(scenario), "--metrics-json", str(metrics),
                "--events-jsonl", str(trace)]
    else:
        argv = [str(binary), "demo", "two-process", "--scenario", str(scenario), "--nodes", str(nodes),
                "--no-kill", "--workdir", str(nodes_dir), "--metrics-json", str(metrics)]
    argv += [
        "--budget",
        str(options.budget),
        "--comm-policy",
        options.comm_policy,
        "--backend",
        options.backend,
        "--timeout-ms",
        str(options.timeout_ms),
        "--request-timeout-ms",
        str(options.request_timeout_ms),
    ]
    if options.adapter_socket is not None:
        argv.extend(("--adapter-socket", str(options.adapter_socket.expanduser().resolve())))
    if options.single_agent:
        argv.append("--single-agent")
    if options.actionable_margin is not None:
        argv.extend(("--actionable-margin", str(options.actionable_margin)))
    if options.commands_for_coordinators:
        argv.append("--commands-for-coordinators")
    return argv


def _trace_files(trace: Path, nodes_dir: Path, nodes: int | None) -> list[Path]:
    """The run's runtime traces: `trace` in one process, else `n1..nK-trace.jsonl` of its node run."""
    if nodes is None:
        files = [trace]
    else:
        runs = sorted(nodes_dir.glob("run-*"))
        if len(runs) != 1:
            raise HarnessInfrastructureError(f"expected one node run directory, found {len(runs)}")
        files = [runs[0] / f"n{i}-trace.jsonl" for i in range(1, nodes + 1)]
    missing = [str(f) for f in files if not f.is_file()]
    if missing:
        raise HarnessInfrastructureError(f"Rust swarm produced no events trace {missing}; see swarm.stderr.log")
    return files


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _optional_sha256(path: Path) -> str | None:
    try:
        return _sha256_file(path) if path.is_file() else None
    except OSError:
        return None


def _write_json_new(path: Path, value: object) -> bytes:
    encoded = (json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode()
    with path.open("xb") as target:
        target.write(encoded)
    return encoded
