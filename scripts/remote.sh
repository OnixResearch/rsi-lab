#!/usr/bin/env bash
# Build/run helper for the remote build/run host ($REMOTE_HOST: linux-host-a by default; bonsai and
# the DGX Sparks gb10-node-3 / gb10-node-2 / gb10-node-1 are known too). See docs/ENVIRONMENT.md.
set -euo pipefail

usage() {
  cat >&2 <<'EOF'
usage: scripts/remote.sh sync
       scripts/remote.sh run <cmd...>
       scripts/remote.sh fetch <remote-path> <local-path>
       scripts/remote.sh job start <name> [--budget D] [--grace D] -- <cmd...>
       scripts/remote.sh job status <name> | job log <name> [-n N] | job kill <name>

sync   Mirror this repo (including .git/) to $REMOTE_HOST:$REMOTE_DIR. Remote files
       that no longer exist locally are deleted, EXCEPT excluded paths, which are
       never touched remotely: target/ .venv/ __pycache__/ *.pyc /models/ /runs/
       /.cache/ /.devenv* .direnv/ /result*, generated data (/data/ /python/data/
       /python/runs/) and node keys (/configs/**/keys/ /configs/**/run/ *.key):
       never sent, never deleted. Remotely generated lockfiles (/Cargo.lock,
       uv.lock, /devenv.lock) are kept when absent locally.
run    sync, then run <cmd> in $REMOTE_DIR under a bash login shell (NixOS profile,
       nix, devenv, uv on PATH). One argument is a bash snippet
       ('cargo build && cargo test'); several arguments are an exact argv
       (python -c 'print(1)'). Exits with the remote status; 255 = ssh failure.
fetch  Copy <remote-path> (relative to $REMOTE_DIR unless absolute) to <local-path>
       with rsync semantics (a trailing / copies directory contents). Never deletes.
job    Detached jobs that survive a dropped connection. `start` syncs, then runs
       <cmd> (snippet/argv as for run) inside `devenv shell` under a supervisor in its
       own session (setsid), logging to runs/jobs/<name>/log; it fails if devenv is not
       installed on the remote (nothing is installed for you). --budget D (90, 90s, 15m,
       4h, 2d) bounds the job's total wall time, setup included: the supervisor records
       the deadline before anything runs and, when it passes, stops the job's processes
       (SIGTERM, then SIGKILL after --grace D, default 30s) and records budget_exhausted.
       Without --budget the job is unbounded. runs/jobs/<name>/status.json holds state
       (running|exited|killed|expired|interrupted), reason (completed|failed|cancelled|
       budget_exhausted|interrupted), cleanup (settled|unverified), attempt, budget,
       deadline, pid, git, start/end time and exit code. It refuses while <name> is
       running; an older run of <name> is kept as runs/jobs/<name>.<timestamp>.
       `status` prints status.json and the last 10 log lines, marking a record whose
       supervisor is gone `interrupted`; `log` prints the log (last N lines with -n);
       `kill` has the supervisor stop the job (SIGTERM, grace, SIGKILL) and record
       cancelled.

Environment (defaults in brackets):
  REMOTE_HOST [linux-host-a]  REMOTE_USER [brittonr]  REMOTE_DIR [repo path relative to $HOME]
  REMOTE_ADDR             [per host: 192.0.2.11 for gb10-node-2, 192.0.2.10 for gb10-node-1,
                          REMOTE_HOST otherwise] address ssh connects to
  REMOTE_JUMP             [per host: workstation-host for gb10-node-2 and gb10-node-1, none
                          otherwise] ssh ProxyJump; set empty to disable
  REMOTE_HOST_KEY_ALIAS   [per host: linux-host-a for linux-host-a, 192.0.2.12 for gb10-node-3, none
                          otherwise] name the host key is pinned under in a known_hosts file;
                          set empty to disable
  REMOTE_IDENTITY [~/.ssh/framework]  REMOTE_CONNECT_TIMEOUT [180]  REMOTE_RETRIES [5]
  REMOTE_MUX [1]          share one ControlMaster connection (idle timeout 2 h)
  REMOTE_TTY [auto]       allocate a tty when stdin and stdout are terminals (1/0 to force)
  REMOTE_RSYNC_PATH [rsync]  rsync command on the remote host
  REMOTE_NIX_CONFIG       exported as NIX_CONFIG for `run`/`job`. Unset: computed on the remote
                          at run time as its own substituters minus every URL containing one of
                          REMOTE_DROP_SUBSTITUTERS (nothing exported when none match); set
                          empty to disable
  REMOTE_DROP_SUBSTITUTERS [100.100.103.95]  space-separated URL fragments; the default is
                          the offline linux-host-0 cache, which costs up to ~30 s of timeouts per
                          nix/devenv call on hosts that still list it
EOF
  exit 2
}

REPO_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)

REMOTE_HOST=${REMOTE_HOST:-linux-host-a}
REMOTE_USER=${REMOTE_USER:-brittonr}
if [[ $REPO_ROOT == "$HOME"/* ]]; then
  REMOTE_DIR=${REMOTE_DIR:-${REPO_ROOT#"$HOME"/}}
else
  REMOTE_DIR=${REMOTE_DIR:-git/rwkv-clm}
fi
# Per-host defaults; hosts not listed need none, and the environment overrides them.
# HostKeyAlias is needed when ssh would look the key up under a name the pin does not list:
# linux-host-a is pinned by clan as `100.82.25.30,10.10.10.2,linux-host-a`, and gb10-node-3 (reached over
# Tailscale) under its LAN address in ~/.ssh/known_hosts. bonsai resolves to its ~/.ssh/config
# HostName 100.126.162.16, which is pinned as it is. gb10-node-2 and gb10-node-1 are not on the
# tailnet: they are reached on the home LAN through workstation-host, with keys pinned under
# their LAN addresses.
declare -A HOST_KEY_ALIASES=([linux-host-a]=linux-host-a [gb10-node-3]=192.0.2.12)
declare -A HOST_ADDRS=([gb10-node-2]=192.0.2.11 [gb10-node-1]=192.0.2.10)
declare -A HOST_JUMPS=([gb10-node-2]=workstation-host [gb10-node-1]=workstation-host)
REMOTE_ADDR=${REMOTE_ADDR:-${HOST_ADDRS[$REMOTE_HOST]-$REMOTE_HOST}}
REMOTE_JUMP=${REMOTE_JUMP-${HOST_JUMPS[$REMOTE_HOST]-}}
REMOTE_HOST_KEY_ALIAS=${REMOTE_HOST_KEY_ALIAS-${HOST_KEY_ALIASES[$REMOTE_HOST]-}}
REMOTE_DROP_SUBSTITUTERS=${REMOTE_DROP_SUBSTITUTERS-100.100.103.95}
REMOTE_IDENTITY=${REMOTE_IDENTITY:-$HOME/.ssh/framework}
REMOTE_CONNECT_TIMEOUT=${REMOTE_CONNECT_TIMEOUT:-180}
REMOTE_RETRIES=${REMOTE_RETRIES:-5}
REMOTE_MUX=${REMOTE_MUX:-1}
REMOTE_TTY=${REMOTE_TTY:-auto}
REMOTE_RSYNC_PATH=${REMOTE_RSYNC_PATH:-rsync}

TARGET=$REMOTE_USER@$REMOTE_ADDR
# Control sockets and locks: not under /tmp (the local /tmp tmpfs fills up).
CTL_DIR=${XDG_RUNTIME_DIR:-$HOME/.cache}/rwkv-clm-ssh
mkdir -p -- "$CTL_DIR"
chmod 700 -- "$CTL_DIR"

SSH_OPTS=(
  -o BatchMode=yes
  -o StrictHostKeyChecking=yes
  -o ConnectTimeout="$REMOTE_CONNECT_TIMEOUT"
  -o ConnectionAttempts=1
  -o ServerAliveInterval=10
  -o ServerAliveCountMax=12
  -o Compression=yes
)
[[ -r $REMOTE_IDENTITY ]] && SSH_OPTS+=(-o IdentitiesOnly=yes -i "$REMOTE_IDENTITY")
[[ -n $REMOTE_HOST_KEY_ALIAS ]] && SSH_OPTS+=(-o HostKeyAlias="$REMOTE_HOST_KEY_ALIAS")
[[ -n $REMOTE_JUMP ]] && SSH_OPTS+=(-J "$REMOTE_JUMP")
if [[ $REMOTE_MUX == 1 ]]; then
  # ControlMaster=no: use the shared master when it is up, else connect directly.
  SSH_OPTS+=(-o ControlPath="$CTL_DIR/%C" -o ControlMaster=no)
fi

# rsync -e takes one string; it splits on spaces and honours single quotes.
RSH=ssh
for opt in "${SSH_OPTS[@]}"; do RSH+=" '${opt//\'/\'\\\'\'}'"; done

log() { printf 'remote.sh: %s\n' "$*" >&2; }

# Exit statuses worth retrying: ssh transport (255) and rsync socket/protocol/
# timeout errors (10 12 30 35) or files vanishing during a concurrent edit (24).
transient() { case $1 in 10 | 12 | 24 | 30 | 35 | 255) return 0 ;; *) return 1 ;; esac; }

# retry <description> <cmd...>: rerun <cmd> on transient failure with backoff.
retry() {
  local what=$1 attempt=1 delay=5 rc
  shift
  while :; do
    rc=0
    "$@" || rc=$?
    ((rc == 0)) && return 0
    if ((attempt >= REMOTE_RETRIES)) || ! transient "$rc"; then
      log "$what failed (exit $rc) after $attempt attempt(s)"
      return "$rc"
    fi
    log "$what failed (exit $rc), attempt $attempt/$REMOTE_RETRIES; retrying in ${delay}s"
    sleep "$delay"
    attempt=$((attempt + 1))
    delay=$((delay * 2 > 60 ? 60 : delay * 2))
  done
}

start_master() {
  local err="$CTL_DIR/master.err" rc=0
  # -f -N with all std streams detached, so a backgrounded master never holds
  # the caller's pipes open. ssh keeps the first value given for an option, so
  # ControlMaster=yes must precede SSH_OPTS (which says ControlMaster=no).
  ssh -o ControlMaster=yes -o ControlPersist=2h "${SSH_OPTS[@]}" -f -N "$TARGET" \
    </dev/null >/dev/null 2>"$err" || rc=$?
  ((rc == 0)) || cat -- "$err" >&2
  return "$rc"
}

# Bring up the shared connection once (serialised across concurrent callers).
connect() {
  if [[ $REMOTE_MUX != 1 ]]; then return 0; fi
  (
    flock 9
    ssh "${SSH_OPTS[@]}" -O check "$TARGET" >/dev/null 2>&1 || retry "connect to $TARGET" start_master
  ) 9>"$CTL_DIR/master.lock"
}

# remote_bash <script> [ssh flags...]: run <script> with `bash -l` on the remote
# host. The script travels base64-encoded, so the remote login shell (fish on
# these hosts) never has to parse it.
remote_bash() {
  local script=$1 b64
  shift
  b64=$(printf '%s' "$script" | base64 -w0)
  # shellcheck disable=SC2029 # $b64 is meant to expand locally.
  ssh "${SSH_OPTS[@]}" "$@" "$TARGET" "bash -lc 'eval \"\$(printf %s $b64 | base64 -d)\"'"
}

cmd_sync() {
  connect
  retry "mkdir $REMOTE_DIR" remote_bash "mkdir -p -- $(printf '%q' "$REMOTE_DIR")" -n
  # Excluded paths are neither sent nor deleted (no --delete-excluded), so generated
  # data and node identities (configs/README.md) stay on the host that made them.
  # Mirrors .gitignore; unlike gitignore, rsync's `/configs/**/keys/` needs at least
  # one directory in between, hence both forms.
  local filters=(
    --filter='P /Cargo.lock' --filter='P uv.lock' --filter='P /devenv.lock'
    --exclude=target/ --exclude=.venv/ --exclude=__pycache__/ --exclude='*.pyc'
    --exclude=/models/ --exclude=/runs/ --exclude=/.cache/
    --exclude='/.devenv*' --exclude=.direnv/ --exclude='/result' --exclude='/result-*'
    --exclude=/data/ --exclude=/python/data/ --exclude=/python/runs/
    --exclude='/configs/keys/' --exclude='/configs/**/keys/'
    --exclude='/configs/run/' --exclude='/configs/**/run/' --exclude='*.key'
  )
  (
    flock 8
    retry "sync to $TARGET:$REMOTE_DIR" rsync -a -s --delete --partial --timeout=120 \
      --rsync-path="$REMOTE_RSYNC_PATH" "${filters[@]}" -e "$RSH" \
      "$REPO_ROOT/" "$TARGET:$REMOTE_DIR/"
  ) 8>"$CTL_DIR/sync.lock"
  log "synced $REPO_ROOT -> $TARGET:$REMOTE_DIR"
}

cmd_run() {
  (($# >= 1)) || usage
  cmd_sync
  local tty=() rc=0
  case $REMOTE_TTY in
    1) tty=(-t) ;;
    auto) [[ -t 0 && -t 1 ]] && tty=(-t) ;;
  esac
  # Newline, not &&: a snippet ending in `&` must not pull the cd into a subshell.
  remote_bash "$(remote_prelude)"$'\n'"$(snippet "$@")" "${tty[@]}" || rc=$?
  exit "$rc"
}

# snippet <cmd...>: one argument is a bash snippet, several are an exact argv.
snippet() {
  if (($# == 1)); then printf '%s' "$1"; else printf '%q ' "$@"; fi
}

# Remote script prologue: enter the repo, set NIX_CONFIG (REMOTE_NIX_CONFIG, or the host's
# substituters minus REMOTE_DROP_SUBSTITUTERS), and turn a missing devenv into a clear error.
remote_prelude() {
  local pats=()
  printf 'cd -- %q || exit\n' "$REMOTE_DIR"
  printf '%s\n' "$PRELUDE_LIB"
  if [[ -n ${REMOTE_NIX_CONFIG+set} ]]; then
    [[ -z $REMOTE_NIX_CONFIG ]] || printf 'export NIX_CONFIG=%q\n' "$REMOTE_NIX_CONFIG"
  else
    read -ra pats <<<"$REMOTE_DROP_SUBSTITUTERS"
    if ((${#pats[@]})); then
      printf 'drop_substituters'
      printf ' %q' "${pats[@]}"
      printf '\n'
    fi
  fi
  printf 'type -P devenv >/dev/null || devenv() { require_devenv; }\n'
}

# Remote half of the prologue, evaluated by bash on the remote before every command.
read -r -d '' PRELUDE_LIB <<'EOF' || true
# drop_substituters <fragment...>: export NIX_CONFIG with the host's substituters minus every
# URL that contains one of <fragment>; nothing changes when no URL matches.
drop_substituters() {
  local subs url frag kept=() dropped=0 nl=$'\n'
  subs=$(nix config show substituters 2>/dev/null) || return 0
  for url in $subs; do
    for frag in "$@"; do
      if [[ $url == *"$frag"* ]]; then dropped=1; continue 2; fi
    done
    kept+=("$url")
  done
  ((dropped)) || return 0
  NIX_CONFIG="${NIX_CONFIG:+$NIX_CONFIG$nl}substituters = ${kept[*]}"
  export NIX_CONFIG
}
# require_devenv: fail with a clear message if devenv is not installed (never install it).
require_devenv() {
  type -P devenv >/dev/null && return 0
  printf 'remote.sh: devenv is not installed on %s (not on the PATH of a bash login shell); install it first, see docs/ENVIRONMENT.md\n' "$HOSTNAME" >&2
  return 127
}
EOF

# Remote half of `job`, evaluated by bash in the remote repo root. status.json is
# written one key per line by write_status, which `field` relies on.
read -r -d '' JOB_LIB <<'EOF' || true
json_str() {
  local s=$1
  s=${s//\\/\\\\}
  s=${s//\"/\\\"}
  s=${s//$'\n'/\\n}
  s=${s//$'\r'/\\r}
  s=${s//$'\t'/\\t}
  printf '"%s"' "$s"
}
field() { sed -n "s/^  \"$2\": //p" "$1" | sed 's/,$//; s/^"//; s/"$//'; }
# alive <pid> [attempt]: the job's supervisor still runs: a session leader (sid == pid) whose command
# line names the attempt, so a reused pid is never taken for it. A record from before attempts names
# none, and the session check alone decides.
alive() {
  [[ -n ${1-} && $1 != null && $(ps -o sid= -p "$1" 2>/dev/null | tr -d ' ') == "$1" ]] || return 1
  [[ -z ${2-} ]] || tr '\0' ' ' <"/proc/$1/cmdline" 2>/dev/null | grep -qF -- " $2 "
}

# attempt_pids <command session> <attempt>: the attempt's live processes. That is the command's session,
# plus any process that left it but still carries the attempt's marker in its environment; an unrelated
# process carries neither. Zombies are already dead and are left to their parents.
attempt_pids() {
  { ps -o pid=,stat= -s "$1" 2>/dev/null | awk '$2 !~ /^Z/ {print $1}'
    grep -lsz -- "^RWKV_CLM_JOB_ATTEMPT=$2\$" /proc/[0-9]*/environ 2>/dev/null | cut -d/ -f3
  } | sort -un
}

# stop_attempt <command session> <attempt> <grace s>: SIGTERM the attempt's processes, wait up to the
# grace, SIGKILL what is left. Prints `settled` when none is left, else `unverified`.
stop_attempt() {
  local pids i
  pids=$(attempt_pids "$1" "$2")
  # shellcheck disable=SC2086 # one pid per word
  [[ -z $pids ]] || kill -TERM $pids 2>/dev/null
  for ((i = 0; i < $3 * 10; i++)); do [[ -n $(attempt_pids "$1" "$2") ]] || break; sleep 0.1; done
  pids=$(attempt_pids "$1" "$2")
  if [[ -n $pids ]]; then
    # shellcheck disable=SC2086
    kill -KILL $pids 2>/dev/null
    for ((i = 0; i < 50; i++)); do [[ -n $(attempt_pids "$1" "$2") ]] || break; sleep 0.1; done
  fi
  if [[ -z $(attempt_pids "$1" "$2") ]]; then echo settled; else echo unverified; fi
}

write_status() { # <state> <exit_code|null> <ended_at json|null> <reason json|null> <cleanup json|null>
  {
    printf '{\n'
    printf '  "name": %s,\n' "$(json_str "$JOB_NAME")"
    printf '  "state": %s,\n' "$(json_str "$1")"
    printf '  "reason": %s,\n' "$4"
    printf '  "cleanup": %s,\n' "$5"
    printf '  "attempt": %s,\n' "$(json_str "$JOB_ATTEMPT")"
    printf '  "pid": %s,\n' "$JOB_PID"
    printf '  "command_sid": %s,\n' "$JOB_CMD_SID"
    printf '  "budget_s": %s,\n' "$JOB_BUDGET"
    printf '  "grace_s": %s,\n' "$JOB_GRACE"
    printf '  "deadline": %s,\n' "$JOB_DEADLINE"
    printf '  "host": %s,\n' "$(json_str "$HOSTNAME")"
    printf '  "cwd": %s,\n' "$(json_str "$PWD")"
    printf '  "git": %s,\n' "$(json_str "$JOB_GIT")"
    printf '  "command": %s,\n' "$(json_str "$JOB_CMD")"
    printf '  "started_at": %s,\n' "$(json_str "$JOB_STARTED")"
    printf '  "ended_at": %s,\n' "$3"
    printf '  "exit_code": %s,\n' "$2"
    printf '  "log": %s\n' "$(json_str "$JOB_DIR/log")"
    printf '}\n'
  } >"$JOB_DIR/status.json.tmp" && mv -f -- "$JOB_DIR/status.json.tmp" "$JOB_DIR/status.json"
}

# Body of runs/jobs/<name>/wrapper.sh, the job's supervisor. It records the attempt, its budget and
# its deadline before anything runs, then runs the command inside devenv in a session of its own with
# RWKV_CLM_JOB_ATTEMPT set. It stops the attempt's processes (stop_attempt) when the deadline passes,
# when it is cancelled (`job kill` sends it SIGTERM), and after the command exits, for whatever the
# command left running. The terminal reason is recorded apart from whether that cleanup is settled.
job_main() { # <name> <dir> <attempt> <budget s, 0 = none> <grace s>
  JOB_NAME=$1 JOB_DIR=$2 JOB_ATTEMPT=$3 JOB_GRACE=$5 JOB_PID=$$ JOB_CMD_SID=null
  JOB_BUDGET=null JOB_DEADLINE=null
  JOB_STARTED=$(date -Is)
  local budget=$4 deadline=0 cancelled='' rc reason='' cleanup state ended cpid st
  if ((budget > 0)); then
    JOB_BUDGET=$budget
    deadline=$(($(date +%s) + budget))
    JOB_DEADLINE=$(json_str "$(date -Is -d "@$deadline")")
  fi
  JOB_GIT=$(git describe --always --dirty 2>/dev/null || echo unknown)
  JOB_CMD=$(<"$JOB_DIR/cmd.sh")
  trap 'cancelled=1' TERM INT
  write_status running null null null null
  printf '[job %s] %s start (git %s, attempt %s, budget %s, grace %s s)\n' "$JOB_NAME" "$JOB_STARTED" \
    "$JOB_GIT" "$JOB_ATTEMPT" "$( ((budget > 0)) && echo "$budget s" || echo none)" "$JOB_GRACE" >>"$JOB_DIR/log"
  # Not a process-group leader, so setsid starts a new session without forking: its sid is $!.
  RWKV_CLM_JOB_ATTEMPT=$JOB_ATTEMPT setsid devenv shell -- bash "$JOB_DIR/cmd.sh" >>"$JOB_DIR/log" 2>&1 </dev/null &
  cpid=$!
  JOB_CMD_SID=$cpid
  write_status running null null null null
  while :; do
    st=$(ps -o stat= -p "$cpid" 2>/dev/null)
    st=${st// /}
    [[ -n $st && $st != Z* ]] || break                  # exited (a zombie until it is waited for)
    if [[ -n $cancelled ]]; then reason=cancelled; break; fi
    if ((deadline > 0 && $(date +%s) >= deadline)); then reason=budget_exhausted; break; fi
    sleep 1 &
    wait $! 2>/dev/null                                   # a trapped SIGTERM ends the wait at once
  done
  [[ -z $reason ]] || printf '[job %s] %s %s: stopping the attempt (grace %s s)\n' "$JOB_NAME" "$(date -Is)" \
    "$reason" "$JOB_GRACE" >>"$JOB_DIR/log"
  cleanup=$(stop_attempt "$cpid" "$JOB_ATTEMPT" "$JOB_GRACE")
  while :; do wait "$cpid" 2>/dev/null; rc=$?; kill -0 "$cpid" 2>/dev/null || break; done
  [[ -n $reason ]] || { reason=completed; ((rc == 0)) || reason=failed; }
  case $reason in
    completed | failed) state=exited ;;
    cancelled) state=killed ;;
    *) state=expired ;;
  esac
  ended=$(date -Is)
  printf '[job %s] %s %s (%s), exit code %s, cleanup %s\n' "$JOB_NAME" "$ended" "$state" "$reason" "$rc" \
    "$cleanup" >>"$JOB_DIR/log"
  write_status "$state" "$rc" "$(json_str "$ended")" "$(json_str "$reason")" "$(json_str "$cleanup")"
}

# reconcile <dir>: a `running` record whose supervisor is gone (killed, host rebooted) becomes
# `interrupted`. Its cleanup is never claimed settled; the attempt's processes still running are counted.
reconcile() {
  local s=$1/status.json pid attempt sid left=unknown
  [[ -f $s && $(field "$s" state) == running ]] || return 0
  pid=$(field "$s" pid) attempt=$(field "$s" attempt) sid=$(field "$s" command_sid)
  ! alive "$pid" "$attempt" || return 0
  if [[ -n $attempt && -n $sid && $sid != null ]]; then left=$(attempt_pids "$sid" "$attempt" | wc -l); fi
  sed -i -e 's/^  "state": "running",$/  "state": "interrupted",/' \
    -e 's/^  "reason": null,$/  "reason": "interrupted",/' \
    -e 's/^  "cleanup": null,$/  "cleanup": "unverified",/' \
    -e "s/^  \"ended_at\": null,\$/  \"ended_at\": \"$(date -Is)\",/" "$s"
  echo "job $(field "$s" name): supervisor pid $pid is gone with no recorded end; marked interrupted," \
    "cleanup unverified ($left of its processes still running)" >&2
}

job_start() { # <name> <command> <budget s, 0 = none> <grace s>
  local name=$1 dir=runs/jobs/$1 attempt state i
  require_devenv || return
  # The supervisor finds the job's processes by session (ps -s) and by the attempt marker in their
  # environment (/proc); a host without both could not keep the promise of a deadline or a cleanup.
  if ! type -P ps setsid >/dev/null || [[ ! -r /proc/self/environ ]]; then
    echo "this host cannot track a job's processes (needs ps, setsid and /proc); not starting" >&2
    return 2
  fi
  mkdir -p runs/jobs
  exec 9>"runs/jobs/.$name.lock"
  flock 9
  if [[ -f $dir/status.json ]]; then
    reconcile "$dir"
    state=$(field "$dir/status.json" state)
    if [[ $state == running ]]; then
      echo "job $name is already running (pid $(field "$dir/status.json" pid)); not starting another" >&2
      return 1
    fi
    mv -- "$dir" "$dir.$(date +%Y%m%d-%H%M%S)"
  fi
  mkdir -p -- "$dir"
  attempt=$(</proc/sys/kernel/random/uuid)
  printf '%s\n' "$2" >"$dir/cmd.sh"
  { declare -f json_str write_status attempt_pids stop_attempt job_main; echo 'job_main "$@"'; } >"$dir/wrapper.sh"
  setsid nohup bash "$dir/wrapper.sh" "$name" "$dir" "$attempt" "$3" "$4" </dev/null >/dev/null 2>&1 9>&- &
  for ((i = 0; i < 100; i++)); do [[ -f $dir/status.json ]] && break; sleep 0.1; done
  cat -- "$dir/status.json"
}

job_status() { # <name>
  local dir=runs/jobs/$1 s=runs/jobs/$1/status.json
  [[ -f $s ]] || { echo "no job $1 ($s missing)" >&2; return 1; }
  reconcile "$dir"
  cat -- "$s"
  if [[ $(field "$s" state) == running ]]; then
    echo "state: running (supervisor pid $(field "$s" pid) alive, deadline $(field "$s" deadline))"
  else
    echo "state: $(field "$s" state), reason $(field "$s" reason), exit code $(field "$s" exit_code)," \
      "cleanup $(field "$s" cleanup)"
  fi
  echo "--- last 10 lines of $dir/log"
  tail -n 10 -- "$dir/log" 2>/dev/null || true
}

job_log() { # <name> [lines]
  local log=runs/jobs/$1/log
  [[ -f $log ]] || { echo "no job $1 ($log missing)" >&2; return 1; }
  if [[ -n ${2-} ]]; then tail -n "$2" -- "$log"; else cat -- "$log"; fi
}

job_kill() { # <name>
  local dir=runs/jobs/$1 s=runs/jobs/$1/status.json pid attempt grace i
  [[ -f $s ]] || { echo "no job $1 ($s missing)" >&2; return 1; }
  reconcile "$dir"
  if [[ $(field "$s" state) != running ]]; then
    echo "job $1 is not running (state $(field "$s" state))"
    return 0
  fi
  pid=$(field "$s" pid) attempt=$(field "$s" attempt) grace=$(field "$s" grace_s)
  [[ $grace =~ ^[0-9]+$ ]] || grace=30
  if [[ -z $attempt ]]; then # a record from before supervisors: stop its session, as then
    pkill -TERM -s "$pid" || true
    for ((i = 0; i < 100; i++)); do pgrep -s "$pid" >/dev/null || break; sleep 0.1; done
    if pgrep -s "$pid" >/dev/null; then pkill -KILL -s "$pid" || true; sleep 1; fi
  else # the supervisor stops the attempt (SIGTERM, grace, SIGKILL) and records `cancelled`
    kill -TERM "$pid" 2>/dev/null || true
    for ((i = 0; i < (grace + 15) * 10; i++)); do alive "$pid" "$attempt" || break; sleep 0.1; done
    if alive "$pid" "$attempt"; then
      echo "job $1: its supervisor did not finish within $((grace + 15)) s; killing it" >&2
      kill -KILL "$pid" 2>/dev/null || true
      sleep 0.5
    fi
  fi
  reconcile "$dir"
  job_status "$1"
}
EOF

# duration <90 | 90s | 15m | 4h | 2d>: whole seconds; zero and anything else are refused.
duration() {
  local n
  [[ $1 =~ ^([0-9]+)([smhd]?)$ ]] || { log "invalid duration: $1 (whole seconds, or with s, m, h or d)"; exit 2; }
  n=$((10#${BASH_REMATCH[1]}))
  case ${BASH_REMATCH[2]} in m) n=$((n * 60)) ;; h) n=$((n * 3600)) ;; d) n=$((n * 86400)) ;; esac
  ((n > 0)) || { log "a duration must be positive: $1"; exit 2; }
  echo "$n"
}

cmd_job() {
  (($# >= 2)) || usage
  local action=$1 name=$2 call budget=0 grace=30
  shift 2
  [[ $name =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]] || { log "invalid job name: $name"; exit 2; }
  case $action in
    start)
      while (($# >= 2)) && [[ $1 == --budget || $1 == --grace ]]; do
        if [[ $1 == --budget ]]; then budget=$(duration "$2") || exit 2; else grace=$(duration "$2") || exit 2; fi
        shift 2
      done
      [[ ${1-} == -- ]] || usage
      shift
      (($# >= 1)) || usage
      cmd_sync
      call="job_start $(printf '%q' "$name") $(printf '%q' "$(snippet "$@")") $budget $grace"
      ;;
    status | kill)
      (($# == 0)) || usage
      connect
      call="job_$action $(printf '%q' "$name")"
      ;;
    log)
      if (($# == 2)) && [[ $1 == -n && $2 =~ ^[0-9]+$ ]]; then
        call="job_log $(printf '%q' "$name") $2"
      elif (($# == 0)); then
        call="job_log $(printf '%q' "$name")"
      else
        usage
      fi
      connect
      ;;
    *) usage ;;
  esac
  local rc=0
  remote_bash "$(remote_prelude)"$'\n'"$JOB_LIB"$'\n'"$call" -n || rc=$?
  exit "$rc"
}

cmd_fetch() {
  (($# == 2)) || usage
  local src=${1#\~/} dst=$2
  [[ $src == /* ]] || src=$REMOTE_DIR/$src
  mkdir -p -- "$(dirname -- "$dst")"
  connect
  retry "fetch $TARGET:$src" rsync -a -s --partial --timeout=120 \
    --rsync-path="$REMOTE_RSYNC_PATH" -e "$RSH" "$TARGET:$src" "$dst"
}

(($# >= 1)) || usage
sub=$1
shift
case $sub in
  sync) (($# == 0)) || usage; cmd_sync ;;
  run) cmd_run "$@" ;;
  fetch) cmd_fetch "$@" ;;
  job) cmd_job "$@" ;;
  -h | --help | help) usage ;;
  *) usage ;;
esac
