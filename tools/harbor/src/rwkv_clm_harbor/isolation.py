"""A sandboxed workspace & scratch fork for trial candidates (issues #47, #110).

The environment Harbor gives us exposes `exec`. `WorkspaceFork` builds layered trial isolation
over that surface so rejected candidate commands cannot leak state across proposals or into the
live container:

1. **Workspace copy (`<sandbox>/work`):** `fork()` copies `workspace` into a fresh branch directory
   and checks that the live revision did not move while copying.
2. **Per-branch scratch & XDG environment (`<sandbox>/tmp`, `<sandbox>/home`):** `Branch.exec`
   redirects `TMPDIR`/`TMP`/`TEMP` and `XDG_*` directories into the branch's private scratch area,
   so tools, compilers, package managers and `mktemp` never touch live `/tmp` or `/root/.cache`.
3. **Outside-workdir state isolation (`/tmp`, `/var/tmp`, `extra_dirs`):**
   - When mount namespaces (`unshare -m` / `unshare -rm`) are permitted in the container and the
     target directory does not contain `workspace` or `sandbox`, `fork()` seeds a private copy of
     each state root (`tar` excluding sockets and `.rwkv-fork.*`) and `Branch.exec` bind-mounts it
     over the live path inside a throwaway mount namespace — hardcoded writes to `/tmp` or
     `/var/tmp` never reach the live filesystem at all.
   - Otherwise (e.g. `unshare` blocked by seccomp, or `sandbox` resides inside `/tmp`), `fork()`
     snapshots each state root into `<sandbox>/snapshots` and `discard()` wipes trial-created
     entries and restores the snapshot before deleting `<sandbox>`.

Before an accepted proposal is handed back, `stale()` recomputes the live revision so a trial whose
live state moved underneath it is refused rather than committed.
"""
from __future__ import annotations

import posixpath
import shlex
import time
from dataclasses import dataclass, field
from typing import Any

CONTRACT = "workspace-fork/2"
DEFAULT_CONTAINER_STATE_DIRS = ("/tmp", "/var/tmp")


class IsolationUnavailable(RuntimeError):
    """The workspace cannot be forked, so nothing may be executed as a trial."""


def _ms(started: float) -> float:
    return round((time.perf_counter() - started) * 1e3, 3)


def _norm(path: str) -> str:
    out = posixpath.normpath(path)
    if out.startswith("//"):
        out = "/" + out.lstrip("/")
    return out


def _overlaps(a: str, b: str) -> bool:
    """True when `a` and `b` are the same path or one is inside the other."""
    na, nb = _norm(a), _norm(b)
    if na == nb or na == "/" or nb == "/":
        return True
    return na.startswith(nb + "/") or nb.startswith(na + "/")


@dataclass
class Branch:
    """A throwaway sandbox of the workspace and isolated state roots."""

    root: str
    base_revision: str
    environment: Any
    sandbox: str = ""
    tmp_dir: str = ""
    home_dir: str = ""
    unshare_cmd: str | None = None
    mount_binds: tuple[tuple[str, str], ...] = ()
    snapshots: tuple[tuple[str, str], ...] = ()

    def _env_prefix(self) -> str:
        parts: list[str] = []
        if self.tmp_dir:
            q_tmp = shlex.quote(self.tmp_dir)
            parts.append(f"export TMPDIR={q_tmp} TMP={q_tmp} TEMP={q_tmp};")
        if self.home_dir:
            parts.append(
                f"export XDG_CACHE_HOME={shlex.quote(self.home_dir + '/.cache')} "
                f"XDG_CONFIG_HOME={shlex.quote(self.home_dir + '/.config')} "
                f"XDG_DATA_HOME={shlex.quote(self.home_dir + '/.local/share')} "
                f"XDG_STATE_HOME={shlex.quote(self.home_dir + '/.local/state')} "
                f"XDG_RUNTIME_DIR={shlex.quote(self.home_dir + '/run')};"
            )
        return (" ".join(parts) + " ") if parts else ""

    async def exec(self, command: str, timeout_sec: int | None = None) -> Any:
        inner = f"{self._env_prefix()}cd {shlex.quote(self.root)} && {command}"
        if self.unshare_cmd and self.mount_binds:
            binds = " && ".join(
                f"mount --bind {shlex.quote(src)} {shlex.quote(dst)}"
                for src, dst in self.mount_binds
            )
            script = f"{binds} && {inner}"
            wrapped = f"{self.unshare_cmd} sh -c {shlex.quote(script)}"
            return await self.environment.exec(wrapped, timeout_sec=timeout_sec)
        return await self.environment.exec(inner, timeout_sec=timeout_sec)


@dataclass
class WorkspaceFork:
    """`TrialIsolation` over a workspace copy plus isolated scratch/state roots."""

    environment: Any
    workspace: str = "/workspace"
    fork_root: str | None = None
    #: Additional mutable directories outside `workspace` to isolate/rollback across trials.
    #: `None` = isolate `/tmp` and `/var/tmp` automatically when `workspace` is outside them.
    extra_dirs: tuple[str, ...] | None = None
    use_mount_ns: bool = True
    revision_command: str | None = None
    contract: str = CONTRACT
    #: Per-phase totals, milliseconds; the proposer copies them into its trials.
    timings: dict[str, float] = field(default_factory=dict)
    failed_execs: int = 0
    forks: int = 0
    discarded: int = 0
    stale_refusals: int = 0
    _probed_unshare: str | None = field(default=None, init=False, repr=False)
    _unshare_checked: bool = field(default=False, init=False, repr=False)
    _resolved_fork_root: str | None = field(default=None, init=False, repr=False)

    def _tally(self, name: str, milliseconds: float) -> None:
        self.timings[name] = round(self.timings.get(name, 0.0) + milliseconds, 3)

    def _configured_extra_dirs(self) -> tuple[str, ...]:
        ws = _norm(self.workspace)
        if self.extra_dirs is not None:
            raw = self.extra_dirs
        elif _overlaps(ws, "/tmp") or _overlaps(ws, "/var/tmp"):
            # Host-side TemporaryDirectory tests place `workspace` under `/tmp`; do not touch
            # host `/tmp` or `/var/tmp` unless `extra_dirs` was explicitly requested.
            raw = ()
        else:
            raw = DEFAULT_CONTAINER_STATE_DIRS
        seen: list[str] = []
        for entry in raw:
            if not entry or not entry.startswith("/"):
                continue
            norm = _norm(entry)
            if norm == "/" or _overlaps(norm, ws) or norm in seen:
                continue
            seen.append(norm)
        return tuple(seen)

    def revision_command_for(self) -> str:
        if self.revision_command:
            return self.revision_command
        ws = shlex.quote(self.workspace)
        # Deterministic: sorted names, fixed mtime/owner/group, then one digest. The `test -d ... ||
        # exit` prefix makes a missing workspace a failure: a pipeline's status is the last command's,
        # so without it an absent tree would hash as the digest of an empty stream.
        return (
            f"test -d {ws} || exit 4; "
            f"tar -C {ws} --warning=no-file-ignored -c --sort=name --mtime=@0 "
            f"--owner=0 --group=0 --numeric-owner . | sha256sum"
        )

    async def revision(self) -> str | None:
        started = time.perf_counter()
        try:
            got = await self.environment.exec(self.revision_command_for(), timeout_sec=120)
        except Exception:  # noqa: BLE001 - an unavailable revision is a refusal, not a crash
            self.failed_execs += 1
            self._tally("revision_ms", _ms(started))
            return None
        self._tally("revision_ms", _ms(started))
        if int(getattr(got, "exit_code", 1) or 0) != 0:
            self.failed_execs += 1
            return None
        digest = str(getattr(got, "stdout", "") or "").strip().split()
        return digest[0] if digest else None

    async def _select_fork_root(self) -> str:
        if self.fork_root:
            q = shlex.quote(self.fork_root)
            exists = await self.environment.exec(f"mkdir -p {q}", timeout_sec=60)
            if int(getattr(exists, "exit_code", 1) or 0) != 0:
                raise IsolationUnavailable(f"cannot create the fork root {self.fork_root}")
            return _norm(self.fork_root)
        if self._resolved_fork_root is not None:
            return self._resolved_fork_root
        # Prefer a writable root outside `/tmp` and `/var/tmp` so mount namespaces can bind-mount
        # over `/tmp` and `/var/tmp` without hiding the branch directory itself.
        for candidate in ("/var/cache/rwkv-fork", "/tmp"):
            if _overlaps(candidate, self.workspace) and candidate != "/tmp":
                continue
            q = shlex.quote(candidate)
            probe = await self.environment.exec(
                f"mkdir -p {q} 2>/dev/null && test -w {q}", timeout_sec=30
            )
            if int(getattr(probe, "exit_code", 1) or 0) == 0:
                self._resolved_fork_root = candidate
                return candidate
        raise IsolationUnavailable("cannot create any writable fork root")

    async def _probe_unshare(self, probe_dir: str) -> str | None:
        if not self.use_mount_ns:
            return None
        if self._unshare_checked:
            return self._probed_unshare
        self._unshare_checked = True
        q = shlex.quote(probe_dir)
        for cmd in ("unshare -m", "unshare -rm"):
            try:
                got = await self.environment.exec(
                    f"{cmd} sh -c {shlex.quote(f'mount --bind {q} {q}')} >/dev/null 2>&1",
                    timeout_sec=15,
                )
            except Exception:  # noqa: BLE001
                continue
            if int(getattr(got, "exit_code", 1) or 0) == 0:
                self._probed_unshare = cmd
                return cmd
        return None

    async def fork(self) -> Branch:
        base = await self.revision()
        if base is None:
            raise IsolationUnavailable(
                f"cannot read the revision of {self.workspace}: no isolation contract"
            )
        started = time.perf_counter()
        sandbox = ""
        try:
            chosen_root = await self._select_fork_root()
            made = await self.environment.exec(
                f"mktemp -d {shlex.quote(chosen_root)}/.rwkv-fork.XXXXXX", timeout_sec=60
            )
            sandbox = str(getattr(made, "stdout", "") or "").strip()
            if int(getattr(made, "exit_code", 1) or 0) != 0 or not sandbox:
                raise IsolationUnavailable("mktemp failed for a fork directory")

            work_dir = f"{sandbox}/work"
            tmp_dir = f"{sandbox}/tmp"
            home_dir = f"{sandbox}/home"
            snaps_dir = f"{sandbox}/snapshots"
            mounts_dir = f"{sandbox}/mounts"
            prep = await self.environment.exec(
                "mkdir -p "
                + " ".join(
                    shlex.quote(p)
                    for p in (
                        work_dir,
                        tmp_dir,
                        f"{home_dir}/.cache",
                        f"{home_dir}/.config",
                        f"{home_dir}/.local/share",
                        f"{home_dir}/.local/state",
                        f"{home_dir}/run",
                        snaps_dir,
                        mounts_dir,
                    )
                )
                + f" && chmod 700 {shlex.quote( f'{home_dir}/run' )}",
                timeout_sec=60,
            )
            if int(getattr(prep, "exit_code", 1) or 0) != 0:
                raise IsolationUnavailable("preparing fork scratch directories failed")

            copied = await self.environment.exec(
                f"cp -a {shlex.quote(self.workspace)}/. {shlex.quote(work_dir)}/",
                timeout_sec=600,
            )
            if int(getattr(copied, "exit_code", 1) or 0) != 0:
                raise IsolationUnavailable("copying the workspace into the fork failed")

            extras = self._configured_extra_dirs()
            unshare_cmd = await self._probe_unshare(tmp_dir) if extras else None
            mount_binds: list[tuple[str, str]] = []
            snapshots: list[tuple[str, str]] = []

            for idx, target in enumerate(extras):
                q_target = shlex.quote(target)
                present = await self.environment.exec(f"test -d {q_target}", timeout_sec=30)
                if int(getattr(present, "exit_code", 1) or 0) != 0:
                    continue
                if unshare_cmd is not None and not _overlaps(sandbox, target):
                    stage = f"{mounts_dir}/{idx}"
                    q_stage = shlex.quote(stage)
                    # Host `/tmp` and `/var/tmp` are disposable scratch: mounting an *empty* private
                    # stage for them avoids copying gigabytes per fork (and avoids inheriting other
                    # users' unremovable files). Explicitly requested extra dirs still get a seeded
                    # copy, because their contract is "branch sees the state as of the fork".
                    scratch_only = target in ("/tmp", "/var/tmp") and self.extra_dirs is None
                    if scratch_only:
                        seeded_cmd = f"mkdir -p {q_stage}"
                    else:
                        seeded_cmd = (
                            f"mkdir -p {q_stage} && "
                            f"tar -C {q_target} --exclude='.rwkv-fork.*' --warning=no-file-ignored "
                            f"-cf - . | tar -C {q_stage} -xf - && "
                            # Seeded entries can be mode 0555 or owned by other users; give the branch
                            # owner write access so `discard` can always remove the copy.
                            f"chmod -R u+rwX {q_stage}"
                        )
                    seeded = await self.environment.exec(seeded_cmd, timeout_sec=300)
                    if int(getattr(seeded, "exit_code", 1) or 0) != 0:
                        raise IsolationUnavailable(f"seeding isolated mount for {target} failed")
                    mount_binds.append((stage, target))
                    # When `/tmp` itself is bind-mounted, point `TMPDIR` at the branch's own
                    # stage (the directory mounted at `/tmp`) so tools see the same seeded files
                    # via both `/tmp` and `$TMPDIR`, and the branch scratch stays host-visible.
                    if target == "/tmp":
                        tmp_dir = stage
                else:
                    snap = f"{snaps_dir}/{idx}.tar"
                    q_snap = shlex.quote(snap)
                    saved = await self.environment.exec(
                        f"tar -C {q_target} --exclude='.rwkv-fork.*' --warning=no-file-ignored "
                        f"-cf {q_snap} .",
                        timeout_sec=300,
                    )
                    if int(getattr(saved, "exit_code", 1) or 0) != 0:
                        raise IsolationUnavailable(f"snapshotting {target} failed")
                    snapshots.append((snap, target))
        except IsolationUnavailable:
            if sandbox:
                await self.environment.exec(f"rm -rf {shlex.quote(sandbox)}", timeout_sec=120)
            raise
        except Exception as exc:  # noqa: BLE001
            self.failed_execs += 1
            if sandbox:
                await self.environment.exec(f"rm -rf {shlex.quote(sandbox)}", timeout_sec=120)
            raise IsolationUnavailable(f"fork failed: {type(exc).__name__}: {exc}") from exc
        finally:
            self._tally("fork_ms", _ms(started))

        branch = Branch(
            root=work_dir,
            base_revision=base,
            environment=self.environment,
            sandbox=sandbox,
            tmp_dir=tmp_dir,
            home_dir=home_dir,
            unshare_cmd=unshare_cmd,
            mount_binds=tuple(mount_binds),
            snapshots=tuple(snapshots),
        )
        after = await self.revision()
        if after is None or after != base:
            # The live state moved while the copy was made: the branch is not the state to be committed.
            await self.discard(branch)
            raise IsolationUnavailable("the live workspace changed while forking")
        self.forks += 1
        return branch

    async def stale(self, branch: Branch) -> bool:
        """True when the live workspace no longer matches the revision the branch started from."""
        current = await self.revision()
        if current is None or current != branch.base_revision:
            self.stale_refusals += 1
            return True
        return False

    async def discard(self, branch: Branch | Any) -> None:
        sandbox = getattr(branch, "sandbox", "") or getattr(branch, "root", None)
        if not sandbox:
            return
        snapshots: tuple[tuple[str, str], ...] = tuple(getattr(branch, "snapshots", ()) or ())
        started = time.perf_counter()
        try:
            for snap, target in snapshots:
                q_target = shlex.quote(target)
                q_snap = shlex.quote(snap)
                restored = await self.environment.exec(
                    f"find {q_target} -mindepth 1 -maxdepth 1 ! -name '.rwkv-fork.*' "
                    f"-exec rm -rf -- {{}} + && tar -C {q_target} -xf {q_snap}",
                    timeout_sec=300,
                )
                if int(getattr(restored, "exit_code", 0) or 0) != 0:
                    self.failed_execs += 1
            got = await self.environment.exec(f"rm -rf {shlex.quote(sandbox)}", timeout_sec=120)
            if int(getattr(got, "exit_code", 0) or 0) != 0:
                self.failed_execs += 1
        except Exception:  # noqa: BLE001 - a branch that cannot be removed is reported, not raised
            self.failed_execs += 1
        finally:
            self._tally("discard_ms", _ms(started))
        self.discarded += 1

    def summary(self) -> dict[str, Any]:
        return {
            "contract": self.contract,
            "workspace": self.workspace,
            "extra_dirs": list(self._configured_extra_dirs()),
            "mount_ns": self._probed_unshare,
            "forks": self.forks,
            "discarded": self.discarded,
            "stale_refusals": self.stale_refusals,
            "failed_execs": self.failed_execs,
            "timings_ms": dict(sorted(self.timings.items())),
            "limitation": (
                "isolates workspace, TMPDIR/XDG scratch, and configured state roots (/tmp, /var/tmp); "
                "mutations to untracked system paths outside them require container-level read-only mounts"
            ),
        }
