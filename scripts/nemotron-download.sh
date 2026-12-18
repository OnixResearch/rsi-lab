#!/usr/bin/env bash
# Idempotent, parallel, resumable, cryptographically verified downloader for
# nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16 (~65.85 GB, 30 files, 14 shards).
#
# Verifies ALL 30 files against Hugging Face API metadata:
#   - Exact byte size for every file
#   - Exact SHA-256 against lfs.oid for all LFS files (all 14 safetensors shards, tokenizer.json, etc.)
#   - Exact Git blob SHA-1 against oid for all non-LFS files (config.json, chat_template.jinja, etc.)
#
# Usage:
#   ./scripts/nemotron-download.sh [--dest DIR] [--jobs N] [--revision REV] [--verify-only]
#   ./scripts/nemotron-download.sh --remote-host 192.0.2.10 [--jump workstation-host] [options...]
#   ./scripts/nemotron-download.sh --sync-to-fork [--parent-host 192.0.2.10] [--fork-host 192.0.2.11]
#
# Never uses `rsync --delete` (AGENTS.md §5).

set -euo pipefail

REPO="${NEMOTRON_REPO:-nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16}"
REVISION="${NEMOTRON_REVISION:-main}"
DEST="${NEMOTRON_MODEL_DIR:-/workspace/models/nemotron-3.5-lightning-30b-a3b-bf16}"
JOBS="${NEMOTRON_DOWNLOAD_JOBS:-4}"
VERIFY_ONLY=0
REMOTE_HOST=""
REMOTE_USER="${NEMOTRON_SSH_USER:-brittonr}"
SSH_JUMP="${NEMOTRON_SSH_JUMP:-workstation-host}"
SYNC_TO_FORK=0
PARENT_HOST="${NEMOTRON_PARENT_HOST:-192.0.2.10}"
FORK_HOST="${NEMOTRON_FORK_HOST:-192.0.2.11}"

usage() {
  cat <<'EOF'
Usage: scripts/nemotron-download.sh [OPTIONS]

Options:
  --dest DIR            Destination model directory (default: /workspace/models/nemotron-3.5-lightning-30b-a3b-bf16)
  --repo REPO           HuggingFace model repo (default: nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16)
  --revision REV        HuggingFace git revision/branch (default: main)
  --jobs N              Parallel curl download workers (default: 4)
  --verify-only         Verify existing files without downloading
  --remote-host HOST    Run this script remotely over SSH on HOST
  --remote-user USER    SSH user (default: brittonr)
  --jump HOST           SSH ProxyJump host (default: workstation-host; pass "" to disable)
  --sync-to-fork        Fast-LAN rsync verified model from parent host to fork host (NO --delete)
  --parent-host HOST    Parent Spark IP/host for --sync-to-fork (default: 192.0.2.10)
  --fork-host HOST      Fork Spark IP/host for --sync-to-fork (default: 192.0.2.11)
  -h, --help            Show this help
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dest) DEST="$2"; shift 2 ;;
    --repo) REPO="$2"; shift 2 ;;
    --revision) REVISION="$2"; shift 2 ;;
    --jobs) JOBS="$2"; shift 2 ;;
    --verify-only) VERIFY_ONLY=1; shift ;;
    --remote-host) REMOTE_HOST="$2"; shift 2 ;;
    --remote-user) REMOTE_USER="$2"; shift 2 ;;
    --jump) SSH_JUMP="$2"; shift 2 ;;
    --sync-to-fork) SYNC_TO_FORK=1; shift ;;
    --parent-host) PARENT_HOST="$2"; shift 2 ;;
    --fork-host) FORK_HOST="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "ERROR: unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
done

ssh_opts=(-o BatchMode=yes -o StrictHostKeyChecking=accept-new -o ConnectTimeout=15)
if [[ -n "$SSH_JUMP" ]]; then
  ssh_opts+=(-J "$SSH_JUMP")
fi

if [[ "$SYNC_TO_FORK" -eq 1 ]]; then
  echo "[nemotron-download] Fast-LAN syncing ${DEST} from ${PARENT_HOST} -> ${FORK_HOST} (no --delete)..."
  # Ensure destination directory exists on fork host
  ssh "${ssh_opts[@]}" "${REMOTE_USER}@${FORK_HOST}" "mkdir -p '${DEST}'"
  # Push directly over Spark-to-Spark LAN if SSH works between Sparks, else inform cleanly
  ssh "${ssh_opts[@]}" -A "${REMOTE_USER}@${PARENT_HOST}" \
    "rsync -av --partial --info=progress2 -e 'ssh -o StrictHostKeyChecking=accept-new -o BatchMode=yes' --exclude='*.part' --exclude='.hf_tree.json' '${DEST}/' '${REMOTE_USER}@${FORK_HOST}:${DEST}/'"
  echo "[nemotron-download] Verifying synced files on ${FORK_HOST}..."
  exec "$0" --remote-host "$FORK_HOST" --remote-user "$REMOTE_USER" --jump "$SSH_JUMP" \
    --dest "$DEST" --repo "$REPO" --revision "$REVISION" --verify-only
fi

if [[ -n "$REMOTE_HOST" ]]; then
  remote_args=(--dest "$DEST" --repo "$REPO" --revision "$REVISION" --jobs "$JOBS")
  if [[ "$VERIFY_ONLY" -eq 1 ]]; then
    remote_args+=(--verify-only)
  fi
  echo "[nemotron-download] Executing on ${REMOTE_USER}@${REMOTE_HOST} (jump=${SSH_JUMP:-none})..."
  exec ssh "${ssh_opts[@]}" "${REMOTE_USER}@${REMOTE_HOST}" \
    "bash -s -- $(printf '%q ' "${remote_args[@]}")" < "$0"
fi

mkdir -p "$DEST"

python3 - "$REPO" "$REVISION" "$DEST" "$JOBS" "$VERIFY_ONLY" <<'PYEOF'
import concurrent.futures
import hashlib
import json
import os
import subprocess
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

repo, revision, dest_str, jobs_str, verify_only_str = sys.argv[1:6]
dest = Path(dest_str)
jobs = max(1, int(jobs_str))
verify_only = bool(int(verify_only_str))

hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
if not hf_token:
    token_path = Path.home() / ".cache" / "huggingface" / "token"
    if token_path.is_file():
        hf_token = token_path.read_text(encoding="utf-8").strip()

api_url = f"https://huggingface.co/api/models/{repo}/tree/{urllib.parse.quote(revision, safe='')}?recursive=true"
req = urllib.request.Request(api_url, headers={"User-Agent": "rsi-lab-nemotron-download/1.0"})
if hf_token:
    req.add_header("Authorization", f"Bearer {hf_token}")

tree_cache = dest / ".hf_tree.json"
try:
    with urllib.request.urlopen(req, timeout=30) as resp:
        raw_tree = resp.read()
    tree_cache.write_bytes(raw_tree)
except Exception as exc:
    if verify_only and tree_cache.is_file():
        print(f"[warn] HF API fetch failed ({exc}); using cached {tree_cache}", flush=True)
        raw_tree = tree_cache.read_bytes()
    else:
        raise

entries = [e for e in json.loads(raw_tree) if e.get("type") == "file"]
entries.sort(key=lambda e: (e.get("size", 0), e["path"]))
total_bytes = sum(int(e.get("size", 0)) for e in entries)
print(
    f"[nemotron-download] repo={repo} rev={revision} files={len(entries)} "
    f"total={total_bytes:,} bytes ({total_bytes / 1e9:.2f} GB) dest={dest} jobs={jobs}",
    flush=True,
)


def compute_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(8 * 1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def compute_git_blob_sha1(path: Path) -> str:
    size = path.stat().st_size
    h = hashlib.sha1()
    h.update(f"blob {size}\0".encode("ascii"))
    with path.open("rb") as f:
        while True:
            chunk = f.read(8 * 1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def verify_file(path: Path, entry: dict) -> tuple[bool, str, str]:
    expected_size = int(entry["size"])
    if not path.is_file():
        return False, "missing", ""
    actual_size = path.stat().st_size
    if actual_size != expected_size:
        return False, f"size_mismatch({actual_size}!={expected_size})", ""
    lfs = entry.get("lfs")
    if lfs and lfs.get("oid"):
        expected_sha256 = lfs["oid"]
        actual_sha256 = compute_sha256(path)
        if actual_sha256 != expected_sha256:
            return False, f"sha256_mismatch({actual_sha256[:12]}!={expected_sha256[:12]})", actual_sha256
        return True, "ok(lfs-sha256)", actual_sha256
    expected_oid = entry.get("oid", "")
    actual_oid = compute_git_blob_sha1(path)
    actual_sha256 = compute_sha256(path)
    if expected_oid and actual_oid != expected_oid:
        return False, f"git_sha1_mismatch({actual_oid[:12]}!={expected_oid[:12]})", actual_sha256
    return True, "ok(git-sha1)", actual_sha256


def download_and_verify(entry: dict) -> dict:
    rel_path = entry["path"]
    expected_size = int(entry["size"])
    final_path = dest / rel_path
    final_path.parent.mkdir(parents=True, exist_ok=True)
    part_path = final_path.with_name(final_path.name + ".part")

    # Fast check if final file already exists and passes exact size + cryptographic hash
    if final_path.is_file() and final_path.stat().st_size == expected_size:
        ok, status, sha256 = verify_file(final_path, entry)
        if ok:
            print(f"[skip] {rel_path} ({expected_size:,} B) {status}", flush=True)
            return {"path": rel_path, "bytes": expected_size, "sha256": sha256, "status": status}
        print(f"[re-fetch] {rel_path}: existing file failed verification ({status})", flush=True)
        final_path.unlink(missing_ok=True)

    if verify_only:
        ok, status, sha256 = verify_file(final_path, entry)
        raise RuntimeError(f"VERIFY_FAILED {rel_path}: {status}")

    encoded_path = urllib.parse.quote(rel_path, safe="/")
    url = f"https://huggingface.co/{repo}/resolve/{urllib.parse.quote(revision, safe='')}/{encoded_path}"

    max_attempts = 6
    for attempt in range(1, max_attempts + 1):
        t0 = time.monotonic()
        # If partial file is somehow larger than expected, reset it
        if part_path.is_file() and part_path.stat().st_size > expected_size:
            part_path.unlink(missing_ok=True)

        cmd = [
            "curl",
            "-fSL",
            "--connect-timeout", "30",
            "--speed-limit", "10240",
            "--speed-time", "60",
            "--retry", "5",
            "--retry-delay", "5",
            "--retry-all-errors",
            "-C", "-",
            "-o", str(part_path),
        ]
        if hf_token:
            cmd.extend(["-H", f"Authorization: Bearer {hf_token}"])
        cmd.append(url)

        print(f"[dl {attempt}/{max_attempts}] {rel_path} ({expected_size / 1e6:.2f} MB)", flush=True)
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        if res.returncode != 0:
            err = (res.stderr or "").strip().splitlines()[-1:] or ["curl failed"]
            print(f"[warn] {rel_path} attempt {attempt} failed (rc={res.returncode}): {err[0]}", flush=True)
            time.sleep(min(30, 5 * attempt))
            continue

        ok, status, sha256 = verify_file(part_path, entry)
        dt = max(time.monotonic() - t0, 1e-3)
        mbps = (expected_size / 1e6) / dt
        if ok:
            os.replace(part_path, final_path)
            print(
                f"[ok]   {rel_path} ({expected_size / 1e6:.2f} MB in {dt:.1f}s, {mbps:.1f} MB/s) {status}",
                flush=True,
            )
            return {"path": rel_path, "bytes": expected_size, "sha256": sha256, "status": status}
        print(f"[warn] {rel_path} failed hash/size verify ({status}); removing corrupt partial", flush=True)
        part_path.unlink(missing_ok=True)
        time.sleep(min(30, 5 * attempt))

    raise RuntimeError(f"FAILED to download and verify {rel_path} after {max_attempts} attempts")


t_start = time.monotonic()
results = []
errors = []

if verify_only:
    with concurrent.futures.ThreadPoolExecutor(max_workers=jobs) as ex:
        futs = {ex.submit(verify_file, dest / e["path"], e): e for e in entries}
        for fut in concurrent.futures.as_completed(futs):
            e = futs[fut]
            ok, status, sha256 = fut.result()
            if ok:
                print(f"[ok]   {e['path']} ({e['size']:,} B) {status}", flush=True)
                results.append({"path": e["path"], "bytes": int(e["size"]), "sha256": sha256, "status": status})
            else:
                print(f"[FAIL] {e['path']}: {status}", flush=True)
                errors.append((e["path"], status))
else:
    with concurrent.futures.ThreadPoolExecutor(max_workers=jobs) as ex:
        futs = {ex.submit(download_and_verify, e): e for e in entries}
        for fut in concurrent.futures.as_completed(futs):
            e = futs[fut]
            try:
                results.append(fut.result())
            except Exception as exc:
                print(f"[FAIL] {e['path']}: {exc}", flush=True)
                errors.append((e["path"], str(exc)))

if errors:
    print(f"[nemotron-download] ERROR: {len(errors)} file(s) failed:", file=sys.stderr)
    for p, err in errors:
        print(f"  - {p}: {err}", file=sys.stderr)
    sys.exit(1)

results.sort(key=lambda r: r["path"])
manifest_path = dest / "MANIFEST.json"
manifest_tmp = dest / "MANIFEST.json.tmp"
manifest = {
    "repo": repo,
    "revision": revision,
    "file_count": len(results),
    "total_bytes": sum(r["bytes"] for r in results),
    "verified_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    "files": results,
}
manifest_tmp.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
os.replace(manifest_tmp, manifest_path)

sha_lines = [f"{r['sha256']}  {r['path']}\n" for r in results]
sha_tmp = dest / "MANIFEST.sha256.tmp"
sha_tmp.write_text("".join(sha_lines), encoding="utf-8")
os.replace(sha_tmp, dest / "MANIFEST.sha256")

dt_all = time.monotonic() - t_start
print(
    f"[nemotron-download] COMPLETE: {len(results)}/{len(entries)} files verified "
    f"({manifest['total_bytes'] / 1e9:.2f} GB) in {dt_all:.1f}s -> {manifest_path}",
    flush=True,
)
PYEOF
