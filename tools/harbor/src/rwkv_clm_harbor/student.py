"""A bounded, teacher-free byte-level command actor for Harbor (issue #57).

The actor is deliberately small and local: a trained byte GRU emits one command token at a
time. It does not run commands, consult a corpus, contact an inference service, or fall back to
the teacher. The Harbor environment remains the only production execution boundary.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import os
import shutil
import tempfile
import time
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

try:
    import torch
    from torch import nn
except (ImportError, OSError):  # Harbor's lightweight environment need not load the optional CPU trainer.
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]

from .proposal_prompt import render_proposal_prompt
from .terminal import Proposal


def _source_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


FORMAT = "rwkv-clm-harbor-student-checkpoint/1"
ACTOR_KIND = "byte-gru-command-lm"
VOCAB_SIZE = 257
EOS_TOKEN = 256
MAX_COMMAND_BYTES = 2048
MAX_PROPOSALS = 1
MAX_CONTEXT_BYTES = 4096
MAX_GENERATION_TOKENS = 256
GENERATION_TIMEOUT_SECONDS = 2.0
MAX_STEPS = 30
HISTORY_STEPS = 12
SELF_CHECK_MAX_STEPS = 6
MAX_CHECKPOINT_BYTES = 16 * 1024 * 1024
MAX_MANIFEST_BYTES = 64 * 1024
MAX_WORKER_MESSAGE_BYTES = 8192
WORKER_STARTUP_TIMEOUT_SECONDS = 30.0

DECODER_SPEC: dict[str, Any] = {
    "format": "utf8-byte-greedy-v1",
    "vocab_size": VOCAB_SIZE,
    "eos_token": EOS_TOKEN,
    "max_context_bytes": MAX_CONTEXT_BYTES,
    "max_generation_tokens": MAX_GENERATION_TOKENS,
    "max_command_bytes": MAX_COMMAND_BYTES,
    "max_worker_message_bytes": MAX_WORKER_MESSAGE_BYTES,
    "max_proposals": MAX_PROPOSALS,
    "timeout_ms": int(GENERATION_TIMEOUT_SECONDS * 1000),
    "max_steps": MAX_STEPS,
    "history_steps": HISTORY_STEPS,
    "peer_history": 8,
    "self_check_max_steps": SELF_CHECK_MAX_STEPS,
    "prompt_renderer_sha256": _source_sha256(Path(render_proposal_prompt.__code__.co_filename)),
    "implementation_sha256": _source_sha256(Path(__file__)),
    "worker_implementation_sha256": _source_sha256(Path(__file__).with_name("student_worker.py")),
    "sampling": "argmax-greedy",
    "termination": "eos-required",
    "command_validation": "single-line-valid-utf8-no-controls-v1",
}


class GenerationTimeout(TimeoutError):
    """The bounded token decoder reached its wall-clock deadline."""


class CheckpointError(ValueError):
    """The student checkpoint, revision or sidecar failed closed validation."""


def _canonical(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def decoder_sha256() -> str:
    return sha256_bytes(_canonical(DECODER_SPEC))


def _parameter_sha256(state: dict[str, torch.Tensor]) -> str:
    digest = hashlib.sha256()
    for name, value in sorted(state.items()):
        tensor = value.detach().cpu().contiguous()
        if not torch.isfinite(tensor).all().item():
            raise CheckpointError(f"non-finite actor parameter: {name}")
        digest.update(name.encode("utf-8"))
        digest.update(str(tensor.dtype).encode("ascii"))
        digest.update(_canonical(list(tensor.shape)))
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


if torch is None:
    class ByteGRUActor:
        """Importable placeholder that fails only when optional PyTorch actor use is requested."""

        def __init__(self, *_args: Any, **_kwargs: Any):
            raise RuntimeError("the Harbor student actor requires PyTorch in the selected Python environment")
else:
    class ByteGRUActor(nn.Module):
        """A UTF-8-byte next-token model; only its learned logits author commands."""

        def __init__(self, embedding_dim: int = 32, hidden_dim: int = 64, seed: int = 0):
            super().__init__()
            if not 8 <= embedding_dim <= 128 or not 16 <= hidden_dim <= 256:
                raise ValueError("student actor dimensions are outside the bounded supported range")
            self.embedding_dim = int(embedding_dim)
            self.hidden_dim = int(hidden_dim)
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(int(seed))
                self.embedding = nn.Embedding(VOCAB_SIZE, self.embedding_dim)
                self.gru = nn.GRU(self.embedding_dim, self.hidden_dim, batch_first=True)
                self.output = nn.Linear(self.hidden_dim, VOCAB_SIZE)
            self.cpu().eval()

        def architecture(self) -> dict[str, Any]:
            return {"kind": ACTOR_KIND, "vocab_size": VOCAB_SIZE,
                    "embedding_dim": self.embedding_dim, "hidden_dim": self.hidden_dim}

        def forward(self, tokens: torch.Tensor) -> torch.Tensor:
            hidden, _ = self.gru(self.embedding(tokens))
            return self.output(hidden)

        def parameter_sha256(self) -> str:
            return _parameter_sha256(self.state_dict())

        @torch.inference_mode()
        def generate(self, prompt: str, deadline: float) -> tuple[bytes, bool]:
            """Greedily emit bytes until EOS, an explicit token limit, or the deadline.

            This function only returns bytes. It has no environment or subprocess reference.
            """
            encoded = prompt.encode("utf-8")
            if len(encoded) > MAX_CONTEXT_BYTES:
                raise ValueError("context_too_large")
            if not encoded:
                raise ValueError("empty_context")
            tokens = torch.tensor([list(encoded)], dtype=torch.long, device="cpu")
            hidden, state = self.gru(self.embedding(tokens))
            logits = self.output(hidden[:, -1, :])
            generated = bytearray()
            for _ in range(MAX_GENERATION_TOKENS):
                if time.monotonic() >= deadline:
                    raise GenerationTimeout("generation deadline exceeded")
                token = int(torch.argmax(logits, dim=-1).item())
                if token == EOS_TOKEN:
                    return bytes(generated), True
                if not 0 <= token <= 255:
                    raise ValueError("decoder emitted a token outside the byte vocabulary")
                generated.append(token)
                next_token = torch.tensor([[token]], dtype=torch.long, device="cpu")
                hidden, state = self.gru(self.embedding(next_token), state)
                logits = self.output(hidden[:, -1, :])
                if time.monotonic() >= deadline:
                    raise GenerationTimeout("generation deadline exceeded")
            return bytes(generated), False


def _revision_payload(manifest: dict[str, Any]) -> dict[str, Any]:
    keys = (
        "format", "actor", "decoder_sha256", "weights_sha256", "checkpoint_sha256",
        "data_lineage", "training",
    )
    return {key: manifest[key] for key in keys}


def _revision(manifest: dict[str, Any]) -> str:
    return sha256_bytes(_canonical(_revision_payload(manifest)))


def _sidecar(path: Path) -> Path:
    return Path(f"{path}.json")


def save_checkpoint(
    path: Path,
    actor: ByteGRUActor,
    *,
    data_lineage: dict[str, Any],
    training: dict[str, Any],
    training_teacher_assisted: bool,
) -> dict[str, Any]:
    """Persist actor parameters and a revision sidecar, refusing accidental overwrite."""
    path = Path(path)
    sidecar = _sidecar(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() or sidecar.exists():
        raise FileExistsError(f"student checkpoint output already exists: {path}")
    if not isinstance(data_lineage, dict) or not isinstance(training, dict):
        raise ValueError("student checkpoint lineage and training metadata must be objects")
    if not isinstance(training_teacher_assisted, bool):
        raise ValueError("training_teacher_assisted must be boolean")
    state = {key: value.detach().cpu().contiguous() for key, value in actor.state_dict().items()}
    weights_sha = _parameter_sha256(state)
    temp = path.with_name(path.name + ".tmp")
    torch.save({"state_dict": state}, temp)
    temp.replace(path)
    checkpoint_sha = sha256_file(path)
    manifest: dict[str, Any] = {
        "format": FORMAT,
        "actor": actor.architecture(),
        "decoder": DECODER_SPEC,
        "decoder_sha256": decoder_sha256(),
        "weights_sha256": weights_sha,
        "checkpoint_sha256": checkpoint_sha,
        "data_lineage": data_lineage,
        "training": {**training, "teacher_assisted": training_teacher_assisted},
    }
    manifest["revision"] = _revision(manifest)
    side_temp = sidecar.with_name(sidecar.name + ".tmp")
    side_temp.write_bytes(json.dumps(manifest, indent=2, sort_keys=True).encode("utf-8") + b"\n")
    side_temp.replace(sidecar)
    return manifest


def read_checkpoint_manifest(path: Path, expected_revision: str) -> tuple[Path, dict[str, Any]]:
    """Validate revision/decoder/data identity without importing the optional model runtime."""
    path = Path(path).expanduser().resolve(strict=True)
    if not path.is_file() or path.stat().st_size > MAX_CHECKPOINT_BYTES:
        raise CheckpointError("checkpoint is absent, not regular, or exceeds the size limit")
    sidecar = _sidecar(path)
    if not sidecar.is_file() or sidecar.stat().st_size > MAX_MANIFEST_BYTES:
        raise CheckpointError("checkpoint sidecar is absent or exceeds the size limit")
    try:
        manifest = json.loads(sidecar.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise CheckpointError(f"checkpoint sidecar is invalid: {type(exc).__name__}") from exc
    if not isinstance(manifest, dict) or manifest.get("format") != FORMAT:
        raise CheckpointError("unsupported student checkpoint format")
    if manifest.get("decoder") != DECODER_SPEC or manifest.get("decoder_sha256") != decoder_sha256():
        raise CheckpointError("checkpoint decoder identity does not match this implementation")
    if manifest.get("checkpoint_sha256") != sha256_file(path):
        raise CheckpointError("checkpoint bytes do not match the sidecar digest")
    if not isinstance(manifest.get("data_lineage"), dict) or not isinstance(manifest.get("training"), dict):
        raise CheckpointError("checkpoint lineage and training metadata must be objects")
    if not isinstance(manifest["training"].get("teacher_assisted"), bool):
        raise CheckpointError("checkpoint teacher-assistance provenance must be boolean")
    try:
        computed_revision = _revision(manifest)
    except (KeyError, TypeError, ValueError) as exc:
        raise CheckpointError("checkpoint revision payload is incomplete") from exc
    if manifest.get("revision") != computed_revision:
        raise CheckpointError("checkpoint revision does not bind its manifest fields")
    if not isinstance(expected_revision, str) or manifest["revision"] != expected_revision:
        raise CheckpointError("checkpoint revision differs from the requested revision")
    actor_cfg = manifest.get("actor")
    if (not isinstance(actor_cfg, dict) or actor_cfg.get("kind") != ACTOR_KIND
            or actor_cfg.get("vocab_size") != VOCAB_SIZE):
        raise CheckpointError("checkpoint actor architecture is unsupported")
    if not isinstance(actor_cfg.get("embedding_dim"), int) or not isinstance(actor_cfg.get("hidden_dim"), int):
        raise CheckpointError("checkpoint actor dimensions are malformed")
    if (not 8 <= actor_cfg["embedding_dim"] <= 128 or not 16 <= actor_cfg["hidden_dim"] <= 256):
        raise CheckpointError("checkpoint actor dimensions exceed the supported limits")
    if not isinstance(manifest.get("weights_sha256"), str) or len(manifest["weights_sha256"]) != 64:
        raise CheckpointError("checkpoint parameter digest is malformed")
    return path, manifest


def load_checkpoint(path: Path, expected_revision: str) -> tuple[ByteGRUActor, dict[str, Any]]:
    """Load only a byte-identical, revision-bound, bounded CPU actor checkpoint."""
    path, manifest = read_checkpoint_manifest(path, expected_revision)
    if torch is None:
        raise CheckpointError("the local student model runtime requires PyTorch")
    actor_cfg = manifest["actor"]
    try:
        actor = ByteGRUActor(
            embedding_dim=int(actor_cfg["embedding_dim"]),
            hidden_dim=int(actor_cfg["hidden_dim"]),
            seed=0,
        )
        payload = torch.load(path, map_location="cpu", weights_only=True)
        state = payload["state_dict"]
        if not isinstance(state, dict):
            raise CheckpointError("checkpoint state_dict is not a mapping")
        actor.load_state_dict(state, strict=True)
    except CheckpointError:
        raise
    except Exception as exc:  # noqa: BLE001 - malformed checkpoint payloads fail closed
        raise CheckpointError(f"checkpoint parameters are invalid: {type(exc).__name__}") from exc
    actor.eval()
    if actor.parameter_sha256() != manifest.get("weights_sha256"):
        raise CheckpointError("loaded parameter bytes do not match the bound weights digest")
    return actor, manifest


def _is_under(path: Path, root: Path) -> bool:
    return path == root or root in path.parents


def _has_solution_part(path: Path) -> bool:
    if "solution" in path.parts:
        return True
    try:
        resolved = Path(os.path.realpath(path))
    except OSError:
        return False
    return "solution" in resolved.parts


def _find_bwrap(repo: Path, student_python: Path) -> str:
    env_bwrap = os.environ.get("RWKV_HARBOR_STUDENT_BWRAP") or os.environ.get("OPTPILOT_BWRAP")
    if env_bwrap:
        return env_bwrap
    found = shutil.which("bwrap")
    if found is not None:
        return found
    if getattr(shutil.which, "__module__", "") == "shutil":
        candidates: list[Path] = [repo / ".devenv" / "profile" / "bin" / "bwrap"]
        if len(student_python.parents) > 3:
            candidates.append(student_python.parents[3] / ".devenv" / "profile" / "bin" / "bwrap")
        git_marker = repo / ".git"
        if git_marker.is_file():
            try:
                text = git_marker.read_text(encoding="utf-8")
                for line in text.splitlines():
                    if line.startswith("gitdir:"):
                        gitdir = Path(line.split(":", 1)[1].strip())
                        if not gitdir.is_absolute():
                            gitdir = (repo / gitdir).resolve()
                        if len(gitdir.parents) >= 2:
                            candidates.append(gitdir.parents[2] / ".devenv" / "profile" / "bin" / "bwrap")
            except OSError:
                pass
        for candidate in candidates:
            if candidate.is_file() and os.access(candidate, os.X_OK):
                return str(candidate)
    raise CheckpointError("student worker requires bwrap for filesystem and network isolation")


@dataclass
class StudentProposer:
    """One-proposal, one-command-step actor with explicit failure outcomes and lineage."""

    actor: Any | None
    manifest: dict[str, Any]
    checkpoint_path: Path | None = None
    student_python: Path | None = None
    calls: list[dict[str, Any]] = field(default_factory=list)
    steps: dict[str, int] = field(default_factory=dict)
    max_steps: int = MAX_STEPS
    _worker: asyncio.subprocess.Process | None = field(default=None, init=False, repr=False)
    _worker_lock: asyncio.Lock = field(default_factory=asyncio.Lock, init=False, repr=False)
    _worker_request_id: int = field(default=0, init=False, repr=False)
    _worker_network_isolated: bool = field(default=False, init=False, repr=False)
    _worker_mount_isolated: bool = field(default=False, init=False, repr=False)

    @classmethod
    def from_checkpoint(
        cls, checkpoint: Path, expected_revision: str, student_python: Path | None = None
    ) -> "StudentProposer":
        if student_python is None:
            actor, manifest = load_checkpoint(checkpoint, expected_revision)
            return cls(actor=actor, manifest=manifest)
        checkpoint, manifest = read_checkpoint_manifest(checkpoint, expected_revision)
        python = Path(os.path.abspath(os.path.expanduser(os.fspath(student_python))))
        if not python.is_file() or not os.access(python, os.X_OK):
            raise CheckpointError("student_python does not name an executable interpreter file")
        return cls(actor=None, manifest=manifest, checkpoint_path=checkpoint, student_python=python)

    def _worker_command(self) -> tuple[list[str], dict[str, str]]:
        """Build the read-only, namespace-isolated bubblewrap command for student_worker."""
        if self.checkpoint_path is None or self.student_python is None:
            raise CheckpointError("student model worker configuration is incomplete")
        checkpoint_path = Path(os.path.abspath(os.fspath(self.checkpoint_path)))
        student_python = Path(os.path.abspath(os.fspath(self.student_python)))
        if _has_solution_part(checkpoint_path) or _has_solution_part(student_python):
            raise CheckpointError("refusing to mount a path inside a task solution directory")
        source = Path(__file__).resolve().parents[1]
        repo = Path(__file__).resolve().parents[4]
        real_repo = Path(os.path.realpath(repo))
        python_src = repo / "python" / "src"
        bwrap = _find_bwrap(repo, student_python)

        argv: list[str] = [
            os.path.abspath(bwrap),
            "--unshare-all",
            "--die-with-parent",
            "--proc",
            "/proc",
            "--dev",
            "/dev",
            "--tmpfs",
            "/tmp",
            "--tmpfs",
            "/work",
        ]
        mounted_roots: list[Path] = []
        tmp_root = Path("/tmp")
        real_tmp_root = Path(os.path.realpath(tmp_root))
        for sys_dir in ("/nix", "/usr", "/lib", "/lib64", "/bin", "/etc"):
            if os.path.exists(sys_dir):
                argv.extend(("--ro-bind", sys_dir, sys_dir))
                mounted_roots.append(Path(sys_dir))

        def _add_ro_bind(host_path: Path, sandbox_target: str) -> None:
            if _has_solution_part(host_path):
                raise CheckpointError("refusing to bind task solution directory into student sandbox")
            try:
                real_host = Path(os.path.realpath(host_path))
            except OSError:
                real_host = host_path
            if host_path in (repo, tmp_root) or real_host in (real_repo, real_tmp_root):
                raise CheckpointError("refusing to bind host repo root or host /tmp into student sandbox")
            argv.extend(("--ro-bind", str(host_path), sandbox_target))

        sandbox_harbor_src = "/sandbox/harbor_src" if _is_under(source, tmp_root) else str(source)
        _add_ro_bind(source, sandbox_harbor_src)
        mounted_roots.append(source)

        pythonpath_entries = [sandbox_harbor_src]
        if python_src.is_dir():
            sandbox_python_src = (
                "/sandbox/python_src" if _is_under(python_src, tmp_root) else str(python_src)
            )
            _add_ro_bind(python_src, sandbox_python_src)
            mounted_roots.append(python_src)
            pythonpath_entries.append(sandbox_python_src)

        if student_python.parent.name == "bin" and (student_python.parent.parent / "pyvenv.cfg").is_file():
            venv_root = student_python.parent.parent
            if _is_under(venv_root, tmp_root):
                sandbox_venv = "/sandbox/venv"
                _add_ro_bind(venv_root, sandbox_venv)
                sandbox_python = f"{sandbox_venv}/bin/{student_python.name}"
            else:
                _add_ro_bind(venv_root, str(venv_root))
                sandbox_python = str(student_python)
            mounted_roots.append(venv_root)
        elif any(_is_under(student_python, root) for root in mounted_roots):
            sandbox_python = str(student_python)
        elif _is_under(student_python, tmp_root):
            sandbox_python = f"/sandbox/bin/{student_python.name}"
            _add_ro_bind(student_python, sandbox_python)
        else:
            sandbox_python = str(student_python)
            _add_ro_bind(student_python, str(student_python))

        try:
            real_python = Path(os.path.realpath(student_python))
        except OSError:
            real_python = student_python
        if (
            real_python != student_python
            and real_python.exists()
            and not any(_is_under(real_python, root) for root in mounted_roots)
        ):
            real_prefix = real_python.parent.parent if real_python.parent.name == "bin" else real_python
            if (
                real_prefix.is_dir()
                and real_prefix not in (Path("/"), repo, real_repo, tmp_root, real_tmp_root)
                and not _is_under(repo, real_prefix)
                and not _is_under(real_repo, real_prefix)
                and not _is_under(real_prefix, tmp_root)
                and not _has_solution_part(real_prefix)
            ):
                _add_ro_bind(real_prefix, str(real_prefix))
                mounted_roots.append(real_prefix)
            elif not _is_under(real_python, tmp_root):
                _add_ro_bind(real_python, str(real_python))

        sidecar_path = _sidecar(checkpoint_path)
        sandbox_checkpoint = f"/model/{checkpoint_path.name}"
        sandbox_sidecar = f"/model/{sidecar_path.name}"
        _add_ro_bind(checkpoint_path, sandbox_checkpoint)
        _add_ro_bind(sidecar_path, sandbox_sidecar)

        argv.extend(
            (
                "--chdir",
                "/work",
                "--",
                sandbox_python,
                "-m",
                "rwkv_clm_harbor.student_worker",
                sandbox_checkpoint,
                str(self.manifest["revision"]),
            )
        )
        env = {
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "PYTHONPATH": os.pathsep.join(pythonpath_entries),
            "PYTHONNOUSERSITE": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONHASHSEED": "0",
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "CUDA_VISIBLE_DEVICES": "",
            "ROCR_VISIBLE_DEVICES": "",
            "HIP_VISIBLE_DEVICES": "",
            "HOME": "/nonexistent",
            "TMPDIR": "/tmp",
            "LANG": "C",
            "LC_ALL": "C",
        }
        if os.environ.get("LD_LIBRARY_PATH"):
            env["LD_LIBRARY_PATH"] = os.environ["LD_LIBRARY_PATH"]
        return argv, env

    async def start(self) -> None:
        """Start a persistent worker under the explicitly selected model Python environment."""
        if self.actor is not None:
            return
        if self._worker is not None and self._worker.returncode is None:
            return
        argv, env = self._worker_command()
        try:
            self._worker = await asyncio.create_subprocess_exec(
                *argv,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.DEVNULL,
                cwd=tempfile.gettempdir(),
                env=env,
                limit=MAX_WORKER_MESSAGE_BYTES,
            )
        except OSError as exc:
            raise CheckpointError(f"student worker startup failed: {type(exc).__name__}") from exc
        try:
            if self._worker.stdout is None:
                raise CheckpointError("student worker has no response stream")
            line = await asyncio.wait_for(
                self._worker.stdout.readline(), timeout=WORKER_STARTUP_TIMEOUT_SECONDS
            )
            ready = json.loads(line) if line else {}
            if (not isinstance(ready, dict) or ready.get("status") != "ready"
                    or ready.get("revision") != self.manifest["revision"]
                    or ready.get("checkpoint_sha256") != self.manifest["checkpoint_sha256"]
                    or ready.get("decoder_sha256") != self.manifest["decoder_sha256"]
                    or ready.get("parameter_sha256") != self.manifest["weights_sha256"]):
                raise CheckpointError("student worker did not load the pinned checkpoint revision")
            self._worker_network_isolated = True
            self._worker_mount_isolated = True
        except (asyncio.TimeoutError, json.JSONDecodeError, CheckpointError) as exc:
            await self._stop_worker()
            if isinstance(exc, CheckpointError):
                raise
            raise CheckpointError(f"student worker startup failed: {type(exc).__name__}") from exc

    async def _stop_worker(self) -> None:
        worker = self._worker
        self._worker = None
        if worker is None:
            return
        if worker.returncode is None:
            if worker.stdin is not None:
                worker.stdin.close()
            try:
                await asyncio.wait_for(worker.wait(), timeout=1.0)
            except asyncio.TimeoutError:
                worker.kill()
                await worker.wait()

    async def close(self) -> None:
        """Stop the private generation worker at the end of this Harbor trial."""
        async with self._worker_lock:
            await self._stop_worker()

    async def _generate(self, prompt: str) -> tuple[bytes, bool]:
        if self.actor is not None:
            return self.actor.generate(prompt, deadline=time.monotonic() + GENERATION_TIMEOUT_SECONDS)
        async with self._worker_lock:
            await self.start()
            worker = self._worker
            assert worker is not None and worker.stdin is not None and worker.stdout is not None
            self._worker_request_id += 1
            request_id = self._worker_request_id
            body = json.dumps({"request_id": request_id, "prompt": prompt}, separators=(",", ":"))
            try:
                worker.stdin.write((body + "\n").encode("utf-8"))
                await worker.stdin.drain()
                line = await asyncio.wait_for(
                    worker.stdout.readline(), timeout=GENERATION_TIMEOUT_SECONDS + 0.5
                )
            except asyncio.TimeoutError as exc:
                await self._stop_worker()
                raise GenerationTimeout("student worker generation deadline exceeded") from exc
            except (ConnectionError, ValueError) as exc:
                await self._stop_worker()
                raise ConnectionError("student worker transport failed") from exc
            if not line:
                await self._stop_worker()
                raise ConnectionError("student worker returned no response")
            try:
                response = json.loads(line)
            except json.JSONDecodeError as exc:
                await self._stop_worker()
                raise ConnectionError("student worker response is malformed") from exc
            if not isinstance(response, dict):
                await self._stop_worker()
                raise ConnectionError("student worker response is not an object")
            if response.get("request_id") != request_id:
                await self._stop_worker()
                raise ConnectionError("student worker response id does not match the request")
            if response.get("status") == "timeout":
                raise GenerationTimeout(str(response.get("detail") or "student worker timed out"))
            if response.get("status") != "generated":
                raise ConnectionError(str(response.get("detail") or "student worker generation failed"))
            try:
                raw = base64.b64decode(response["raw_base64"], validate=True)
            except (KeyError, TypeError, ValueError) as exc:
                await self._stop_worker()
                raise ConnectionError("student worker generated bytes are malformed") from exc
            terminated = response.get("terminated")
            if len(raw) > MAX_GENERATION_TOKENS or not isinstance(terminated, bool):
                await self._stop_worker()
                raise ConnectionError("student worker exceeded decoder output bounds")
            return raw, terminated

    def _prompt(self, request: dict[str, Any], observations: list[dict[str, Any]], asked: int) -> str:
        return render_proposal_prompt(
            request,
            observations[-HISTORY_STEPS:],
            max_steps=self.max_steps,
            asked=asked,
            self_check_max_steps=SELF_CHECK_MAX_STEPS,
            self_check_task_prefix="env-selfcheck",
            peer_history=int(DECODER_SPEC["peer_history"]),
            response_cue="\nWhat is the next command?",
        )

    def _record(self, *, task: str, step: int, status: str, started: float,
                prompt: str = "", detail: str | None = None, raw: bytes | None = None) -> None:
        row: dict[str, Any] = {
            "task": task,
            "step": step,
            "status": status,
            "latency_ms": round((time.perf_counter() - started) * 1000, 3),
            "context_bytes": len(prompt.encode("utf-8")),
            "context_sha256": sha256_bytes(prompt.encode("utf-8")) if prompt else None,
            "generated_bytes": len(raw) if raw is not None else 0,
            "generated_sha256": sha256_bytes(raw) if raw is not None else None,
        }
        if detail:
            row["detail"] = detail[:160]
        self.calls.append(row)

    async def propose(self, request: dict[str, Any]) -> list[Proposal]:
        task = str(request.get("task") or "")
        asked = self.steps.get(task, 0)
        started = time.perf_counter()
        ceiling = SELF_CHECK_MAX_STEPS if task.startswith("env-selfcheck") else self.max_steps
        if asked >= ceiling:
            self._record(task=task, step=asked, status="step_limit", started=started)
            return []
        self.steps[task] = asked + 1
        question = request.get("question")
        if not isinstance(question, str) or not question.strip():
            self._record(task=task, step=asked, status="malformed", started=started,
                         detail="request question is missing or empty")
            return []
        observations = request.get("observations") or []
        if not isinstance(observations, list) or any(not isinstance(row, dict) for row in observations):
            self._record(task=task, step=asked, status="malformed", started=started,
                         detail="observations are not a list of objects")
            return []
        try:
            prompt = self._prompt(request, observations, asked)
        except (TypeError, ValueError, UnicodeError) as exc:
            self._record(task=task, step=asked, status="malformed", started=started,
                         detail=f"request rendering failed: {type(exc).__name__}")
            return []
        try:
            prompt_bytes = prompt.encode("utf-8")
        except UnicodeError:
            self._record(task=task, step=asked, status="malformed", started=started,
                         detail="rendered context is not valid UTF-8")
            return []
        if len(prompt_bytes) > MAX_CONTEXT_BYTES:
            self._record(task=task, step=asked, status="context_too_large", started=started,
                         prompt=prompt)
            return []
        try:
            raw, terminated = await self._generate(prompt)
        except GenerationTimeout as exc:
            self._record(task=task, step=asked, status="timeout", started=started,
                         prompt=prompt, detail=str(exc))
            return []
        except CheckpointError as exc:
            self._record(task=task, step=asked, status="worker_error", started=started,
                         prompt=prompt, detail=str(exc))
            return []
        except (ValueError, OSError) as exc:
            status = ("context_too_large" if str(exc) == "context_too_large" else
                      "malformed" if isinstance(exc, ValueError) else "worker_error")
            self._record(task=task, step=asked, status=status, started=started,
                         prompt=prompt, detail=str(exc))
            return []
        if not terminated:
            self._record(task=task, step=asked, status="malformed", started=started,
                         prompt=prompt, raw=raw, detail="generation ended at the token limit without EOS")
            return []
        if len(raw) > MAX_GENERATION_TOKENS:
            self._record(task=task, step=asked, status="malformed", started=started,
                         prompt=prompt, raw=raw, detail="generation exceeded the token limit")
            return []
        if not raw:
            self._record(task=task, step=asked, status="empty", started=started, prompt=prompt, raw=raw)
            return []
        try:
            command = raw.decode("utf-8", errors="strict").strip(" \t")
        except UnicodeDecodeError:
            self._record(task=task, step=asked, status="malformed", started=started,
                         prompt=prompt, raw=raw, detail="generated bytes are not valid UTF-8")
            return []
        if (not command or len(command.encode("utf-8")) > MAX_COMMAND_BYTES
                or any(unicodedata.category(char) == "Cc" for char in command)):
            status = "empty" if not command else "malformed"
            self._record(task=task, step=asked, status=status, started=started,
                         prompt=prompt, raw=raw,
                         detail="command is empty, multi-line, control-bearing, or oversized")
            return []
        metadata = {
            "actor_revision": self.manifest["revision"],
            "checkpoint_sha256": self.manifest["checkpoint_sha256"],
            "decoder_sha256": self.manifest["decoder_sha256"],
            "data_lineage": self.manifest["data_lineage"],
            "training_teacher_assisted": self.manifest["training"]["teacher_assisted"],
            "inference_teacher_calls": 0,
        }
        self._record(task=task, step=asked, status="proposal", started=started,
                     prompt=prompt, raw=raw)
        proposal_id = f"student-{asked}-{sha256_bytes(task.encode('utf-8', errors='replace'))[:8]}"
        return [Proposal(
            id=proposal_id,
            command=command,
            rationale="one greedy command generated by the revision-bound byte actor",
            author="student",
            lineage=metadata,
        )]

    def summary(self) -> dict[str, Any]:
        statuses: dict[str, int] = {}
        for call in self.calls:
            status = str(call["status"])
            statuses[status] = statuses.get(status, 0) + 1
        return {
            "actor": ACTOR_KIND,
            "revision": self.manifest["revision"],
            "checkpoint_sha256": self.manifest["checkpoint_sha256"],
            "decoder_sha256": self.manifest["decoder_sha256"],
            "data_lineage": self.manifest["data_lineage"],
            "training_teacher_assisted": self.manifest["training"]["teacher_assisted"],
            "inference_teacher_calls": 0,
            "teacher_calls": 0,
            "generation_limits": DECODER_SPEC,
            "effective_max_steps": self.max_steps,
            "calls": len(self.calls),
            "outcomes": statuses,
            "steps": dict(self.steps),
            "calls_log": list(self.calls),
            "worker_python": str(self.student_python) if self.student_python is not None else None,
            "worker_network_isolated": self._worker_network_isolated,
            "worker_mount_isolated": self._worker_mount_isolated,
            "worker_process_alive": self._worker is not None and self._worker.returncode is None,
        }
