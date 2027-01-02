# OnixResearch/rsi-lab (`rwkv-clm`) unified diff-routed shift-left pre-commit DAG (Lattice V5 / `ac8b8e40`).
#
# Auto-discovered and executed by `lattice pre-commit --fix` (installed into
# `.git/hooks/pre-commit` via `cargo xtask install-hooks`).
#
# Routes staged changes concurrently across specialized shift-left gates:
#   - Always: fast No-New-Python ratchet (`python_ratchet.json`) -> zero-Nix & Mantle manifest gate (`mantle eval`) -> `lattice pre-commit hygiene` (host paths, lockfile SSH, secrets, vault policy)
#   - `*.rs`                                 -> `vein pre-commit` + fail-closed `cargo-octet guard --stdin --fail-on-errors`
#   - `*.nssa`, `*.nsrc`                     -> `noble guard-nssa --stdin --file <rel> --fastvc` (`.nssa`) + `noble playground --file <blob> --json` / offline syntax check (`.nsrc`)
#   - `docs/architecture.mneme`, `.cairn/**` -> `cairn validate --strict` + `mneme check docs/architecture.mneme --strict` + `.cairn/claim-units.ncl` Nickel check
#   - `docs/vault/*.adoc`, `AGENTS.md`       -> `AGENTS.md` 22 KB size-cap/mandate check + Mneme vault AsciiDoc hygiene
#   - `tools/nemotron-rsi/*.py`              -> shift-left Python compile + AST undefined-name (`NameError`) gate on staged blobs
#
# Validate:  lattice import --check workflows/pre-commit.ncl
# Lint:      lattice lint --strict workflows/pre-commit.ncl
# Simulate:  lattice sim --all-branches workflows/pre-commit.ncl
let Port = { id | Number, label | String, type_tag | String } in
let Node = {
  id | Number,
  label | String,
  x | Number,
  y | Number,
  input_ports | Array Port,
  output_ports | Array Port,
} in
let Edge = { source | Number, target | Number } in
let EnvVar = { key | String, value | String } in
let SecretEnvVar = {
  name | String,
  provider | String,
  key | String,
  field | Array String,
} in
let ConditionBranch = { label | String, predicate | String } in
let NodeConfig = {
  node_id | Number,
  kind | String,
  command | String,
  cwd | Array String,
  env | Array EnvVar,
  secret_env | Array SecretEnvVar,
  http_method | String,
  url | String,
  headers | Array EnvVar,
  body | Array String,
  file_operation | String,
  file_path | String,
  file_content | Array String,
  overwrite | Bool,
  allowed_roots | Array String,
  timeout_secs | Number,
  pipe_stdin | Bool,
  condition_branches | Array ConditionBranch | default = [],
  merge_policy | String | default = "",
  merge_required_inputs | Array String | default = [],
} in
let Meta = {
  name | String,
  description | String,
  created | String,
  modified | String,
} in
let Workflow = {
  meta | Meta,
  nodes | Array Node,
  edges | Array Edge,
  configs | Array NodeConfig,
} in

let root_shell_node = fun nid node_label px py => {
  id = nid,
  label = node_label,
  x = px,
  y = py,
  input_ports = [],
  output_ports = [
    { id = nid * 10 + 1, label = "stdout", type_tag = "string" },
    { id = nid * 10 + 2, label = "stderr", type_tag = "string" },
    { id = nid * 10 + 3, label = "exit", type_tag = "exitcode" },
  ],
} in

let routed_shell_node = fun nid node_label px py => {
  id = nid,
  label = node_label,
  x = px,
  y = py,
  input_ports = [
    { id = nid * 10, label = "stdin", type_tag = "string" },
  ],
  output_ports = [
    { id = nid * 10 + 1, label = "stdout", type_tag = "string" },
    { id = nid * 10 + 2, label = "stderr", type_tag = "string" },
    { id = nid * 10 + 3, label = "exit", type_tag = "exitcode" },
  ],
} in

let route_node = fun nid node_label px py branch_label => {
  id = nid,
  label = node_label,
  x = px,
  y = py,
  input_ports = [
    { id = nid * 10, label = "value", type_tag = "string" },
  ],
  output_ports = [
    { id = nid * 10 + 1, label = branch_label, type_tag = "string" },
  ],
} in

let shell_config = fun nid timeout env_vars cmd => {
  node_id = nid,
  kind = "shell",
  command = cmd,
  cwd = [],
  env = env_vars,
  secret_env = [],
  http_method = "",
  url = "",
  headers = [],
  body = [],
  file_operation = "",
  file_path = "",
  file_content = [],
  overwrite = false,
  allowed_roots = [],
  timeout_secs = timeout,
  pipe_stdin = false,
  condition_branches = [],
  merge_policy = "",
  merge_required_inputs = [],
} in

let route_config = fun nid branch_label pred => {
  node_id = nid,
  kind = "condition",
  command = "",
  cwd = [],
  env = [],
  secret_env = [],
  http_method = "",
  url = "",
  headers = [],
  body = [],
  file_operation = "",
  file_path = "",
  file_content = [],
  overwrite = false,
  allowed_roots = [],
  timeout_secs = 0,
  pipe_stdin = false,
  condition_branches = [
    { label = branch_label, predicate = pred },
  ],
  merge_policy = "",
  merge_required_inputs = [],
} in

let staged_worktree_env = [
  { key = "LATTICE_STAGED_WORKTREE", value = "1" },
] in

let classify = 1 in
let hygiene = 2 in
let route_rust = 3 in
let route_nssa = 4 in
let route_contracts = 5 in
let route_vault_agents = 6 in
let route_nemotron_py = 7 in
let python_ratchet = 8 in
let zero_nix_mantle = 9 in
let check_rust = 10 in
let check_nssa = 11 in
let check_contracts = 12 in
let check_vault_agents = 13 in
let check_nemotron_py = 14 in
let merge_settled = 20 in

(
  {
    meta = {
      name = "rsi-lab-pre-commit",
      description = "Unified Lattice ac8b8e40 diff-routed shift-left pre-commit DAG for OnixResearch/rsi-lab: zero-compile-latency No-New-Python ratchet, zero-Nix + Mantle eval validation gate, hygiene shield, Rust vein pre-commit + fail-closed Octet guard, staged-blob .nssa FastVC + .nsrc Noble validation, Cairn + Mneme architecture contract validation, AGENTS.md 22 KB size-cap + Mneme vault AsciiDoc hygiene, and shift-left Python compile + AST undefined-name gate for legacy tools/nemotron-rsi/*.py.",
      created = "2026-12-29T00:00:00Z",
      modified = "2027-01-02T03:15:00Z",
    },
    nodes = [
      root_shell_node classify "classify-staged" 0 200,
      root_shell_node python_ratchet "python-ratchet-gate" 0 0,
      routed_shell_node zero_nix_mantle "zero-nix-mantle-gate" 220 0,
      routed_shell_node hygiene "hygiene-shield" 480 0,
      route_node route_rust "route-rust" 220 120 "run_rust",
      route_node route_nssa "route-nssa" 220 220 "run_nssa",
      route_node route_contracts "route-contracts" 220 320 "run_contracts",
      route_node route_vault_agents "route-vault-agents" 220 420 "run_vault_agents",
      route_node route_nemotron_py "route-nemotron-py" 220 520 "run_nemotron_py",
      routed_shell_node check_rust "vein-and-octet-rust-gate" 480 120,
      routed_shell_node check_nssa "guard-noble-nssa-nsrc-gate" 480 220,
      routed_shell_node check_contracts "cairn-mneme-contract-gate" 480 320,
      routed_shell_node check_vault_agents "vault-and-agents-hygiene-gate" 480 420,
      routed_shell_node check_nemotron_py "nemotron-py-shift-left-gate" 480 520,
      {
        id = merge_settled,
        label = "merge-pre-commit-settled",
        x = 760,
        y = 220,
        input_ports = [
          { id = 200, label = "hygiene", type_tag = "string" },
          { id = 201, label = "rust", type_tag = "string" },
          { id = 202, label = "nssa", type_tag = "string" },
          { id = 203, label = "contracts", type_tag = "string" },
          { id = 204, label = "vault_agents", type_tag = "string" },
          { id = 205, label = "nemotron_py", type_tag = "string" },
        ],
        output_ports = [
          { id = 209, label = "merged", type_tag = "string" },
        ],
      },
    ],
    edges = [
      { source = classify * 10 + 1, target = route_rust * 10 },
      { source = classify * 10 + 1, target = route_nssa * 10 },
      { source = classify * 10 + 1, target = route_contracts * 10 },
      { source = classify * 10 + 1, target = route_vault_agents * 10 },
      { source = classify * 10 + 1, target = route_nemotron_py * 10 },
      { source = route_rust * 10 + 1, target = check_rust * 10 },
      { source = route_nssa * 10 + 1, target = check_nssa * 10 },
      { source = route_contracts * 10 + 1, target = check_contracts * 10 },
      { source = route_vault_agents * 10 + 1, target = check_vault_agents * 10 },
      { source = route_nemotron_py * 10 + 1, target = check_nemotron_py * 10 },
      { source = python_ratchet * 10 + 1, target = zero_nix_mantle * 10 },
      { source = zero_nix_mantle * 10 + 1, target = hygiene * 10 },
      { source = hygiene * 10 + 1, target = 200 },
      { source = check_rust * 10 + 1, target = 201 },
      { source = check_nssa * 10 + 1, target = 202 },
      { source = check_contracts * 10 + 1, target = 203 },
      { source = check_vault_agents * 10 + 1, target = 204 },
      { source = check_nemotron_py * 10 + 1, target = 205 },
    ],
    configs = [
      shell_config
        classify
        30
        []
        "lattice pre-commit classify --rule rust=*.rs --rule nssa=*.nssa,*.nsrc --rule contracts=docs/architecture.mneme,.cairn/** --rule vault_agents=docs/vault/*.adoc,AGENTS.md --rule nemotron_py=tools/nemotron-rsi/*.py --json",
      shell_config
        python_ratchet
        30
        []
        m%%"
set -eu
if [ -x ./target/release/xtask ] && ./target/release/xtask python-ratchet --help >/dev/null 2>&1; then
  ./target/release/xtask python-ratchet
  exit 0
fi
if [ -x ./target/debug/xtask ] && ./target/debug/xtask python-ratchet --help >/dev/null 2>&1; then
  ./target/debug/xtask python-ratchet
  exit 0
fi
tmp_dir="$(mktemp -d)"
trap 'rm -rf "$tmp_dir"' EXIT
has_head_cfg=0
if git cat-file -e HEAD:python_ratchet.json 2>/dev/null; then
  git show HEAD:python_ratchet.json > "$tmp_dir/head_ratchet.json"
  has_head_cfg=1
fi
if git cat-file -e :python_ratchet.json 2>/dev/null; then
  git show :python_ratchet.json > "$tmp_dir/staged_ratchet.json"
elif [ "$has_head_cfg" -eq 1 ]; then
  echo "python-ratchet FAILED: python_ratchet.json was removed from the git index (self-tamper blocked)" >&2
  exit 1
elif [ -f python_ratchet.json ]; then
  cp python_ratchet.json "$tmp_dir/staged_ratchet.json"
else
  echo "python-ratchet FAILED: missing python_ratchet.json at repo root" >&2
  exit 1
fi
parse_cfg_field() {
  cfg_file="$1"
  field="$2"
  if command -v jq >/dev/null 2>&1; then
    jq -er ".$field" "$cfg_file"
  else
    sed -n "s/.*\"$field\"[[:space:]]*:[[:space:]]*\([0-9][0-9]*\).*/\1/p" "$cfg_file" | head -n 1
  fi
}
parse_banned_csv() {
  cfg_file="$1"
  if command -v jq >/dev/null 2>&1; then
    jq -er '.banned_new_extensions | if type != "array" or length == 0 then error("empty") else map(ascii_downcase | ltrimstr(".")) | join(",") end' "$cfg_file"
  else
    awk '
      /"banned_new_extensions"/ { in_arr=1 }
      in_arr {
        line=$0
        while (match(line, /"[^"]+"/)) {
          tok=substr(line, RSTART+1, RLENGTH-2)
          line=substr(line, RSTART+RLENGTH)
          if (tok != "banned_new_extensions") {
            sub(/^\./, "", tok)
            out = (out == "" ? tolower(tok) : out "," tolower(tok))
          }
        }
        if ($0 ~ /\]/) { in_arr=0 }
      }
      END { print out }
    ' "$cfg_file"
  fi
}
max_files="$(parse_cfg_field "$tmp_dir/staged_ratchet.json" max_py_files)"
max_loc="$(parse_cfg_field "$tmp_dir/staged_ratchet.json" max_py_loc)"
staged_banned="$(parse_banned_csv "$tmp_dir/staged_ratchet.json")"
if [ -z "$max_files" ] || [ -z "$max_loc" ] || [ -z "$staged_banned" ]; then
  echo "python-ratchet FAILED: unable to parse staged python_ratchet.json" >&2
  exit 1
fi
violations=0
staged_banned_csv=",$staged_banned,"
effective_banned_csv=",py,pyi,ipynb,$staged_banned,"
for req in py pyi ipynb; do
  case "$staged_banned_csv" in
    *",$req,"*) ;;
    *)
      echo "python-ratchet FAILED [BannedExtensionRemoved]: required extension '$req' missing from banned_new_extensions" >&2
      violations=$((violations + 1))
      ;;
  esac
done
if [ "$has_head_cfg" -eq 1 ]; then
  head_max_files="$(parse_cfg_field "$tmp_dir/head_ratchet.json" max_py_files)"
  head_max_loc="$(parse_cfg_field "$tmp_dir/head_ratchet.json" max_py_loc)"
  head_banned="$(parse_banned_csv "$tmp_dir/head_ratchet.json")"
  if [ -z "$head_max_files" ] || [ -z "$head_max_loc" ] || [ -z "$head_banned" ]; then
    echo "python-ratchet FAILED: unable to parse HEAD:python_ratchet.json" >&2
    exit 1
  fi
  if [ "$max_files" -gt "$head_max_files" ]; then
    echo "python-ratchet FAILED [RatchetCeilingRaised]: staged max_py_files ($max_files) exceeds HEAD ($head_max_files)" >&2
    violations=$((violations + 1))
  fi
  if [ "$max_loc" -gt "$head_max_loc" ]; then
    echo "python-ratchet FAILED [RatchetCeilingRaised]: staged max_py_loc ($max_loc) exceeds HEAD ($head_max_loc)" >&2
    violations=$((violations + 1))
  fi
  effective_banned_csv="${effective_banned_csv}${head_banned},"
  old_ifs="$IFS"
  IFS=','
  for ext in $head_banned; do
    IFS="$old_ifs"
    [ -n "$ext" ] || continue
    case "$ext" in
      py|pyi|ipynb) continue ;;
    esac
    case "$staged_banned_csv" in
      *",$ext,"*) ;;
      *)
        echo "python-ratchet FAILED [BannedExtensionRemoved]: HEAD banned extension '$ext' removed from python_ratchet.json" >&2
        violations=$((violations + 1))
        ;;
    esac
  done
  IFS="$old_ifs"
fi
export RSI_RATCHET_BANNED="$effective_banned_csv"
git -c core.quotepath=false -c diff.renames=false diff --cached --no-renames --diff-filter=A --name-only -z > "$tmp_dir/added.nul"
if [ -s "$tmp_dir/added.nul" ]; then
  added_bad="$(xargs -0 sh -eu -c '
    for rel in "$@"; do
      base="${rel##*/}"
      case "$base" in
        ?*.*) ext="$(printf "%s" "${base##*.}" | tr "[:upper:]" "[:lower:]")" ;;
        *) ext="" ;;
      esac
      case "$RSI_RATCHET_BANNED" in
        *",$ext,"*)
          echo "python-ratchet FAILED [NewPythonFileForbidden]: $rel (new Python files are banned; use .rs, .nssa, .nsrc, or .ncl)" >&2
          echo "1"
          ;;
      esac
    done
  ' _ < "$tmp_dir/added.nul" | wc -l | tr -d '[:space:]')"
  violations=$((violations + added_bad))
fi
git -c core.quotepath=false ls-files -z -s > "$tmp_dir/index.nul"
cur_files=0
cur_loc=0
if [ -s "$tmp_dir/index.nul" ]; then
  xargs -0 sh -eu -c '
    tab="$(printf "\t")"
    for rec in "$@"; do
      meta="${rec%%"$tab"*}"
      rel="${rec#*"$tab"}"
      mode="${meta%% *}"
      rest="${meta#* }"
      oid="${rest%% *}"
      if [ "$mode" = "160000" ]; then
        continue
      fi
      base="${rel##*/}"
      case "$base" in
        ?*.*) ext="$(printf "%s" "${base##*.}" | tr "[:upper:]" "[:lower:]")" ;;
        *) ext="" ;;
      esac
      case "$RSI_RATCHET_BANNED" in
        *",$ext,"*)
          printf "%s %s\n" "$oid" "$rel"
          ;;
      esac
    done
  ' _ < "$tmp_dir/index.nul" | awk '{ oid=$1; sub(/^[^ ]+ /, ""); if (!seen[$0]++) print oid }' > "$tmp_dir/oids.txt"
  if [ -s "$tmp_dir/oids.txt" ]; then
    cur_files="$(wc -l < "$tmp_dir/oids.txt" | tr -d '[:space:]')"
    non_blobs="$(git cat-file --batch-check='%(objecttype)' < "$tmp_dir/oids.txt" | grep -vc '^blob$' || true)"
    if [ "$non_blobs" -gt 0 ]; then
      echo "python-ratchet FAILED: indexed Python entry resolved to missing/non-blob git object" >&2
      exit 1
    fi
    raw_nl="$(git cat-file --batch < "$tmp_dir/oids.txt" | tr -cd '\n' | wc -c | tr -d '[:space:]')"
    cur_loc=$((raw_nl - 2 * cur_files))
  fi
fi
if [ "$cur_files" -gt "$max_files" ]; then
  echo "python-ratchet FAILED [PyFileCountExceeded]: indexed Python files $cur_files > ceiling $max_files" >&2
  violations=$((violations + 1))
fi
if [ "$cur_loc" -gt "$max_loc" ]; then
  echo "python-ratchet FAILED [PyLocExceeded]: indexed Python LOC $cur_loc > ceiling $max_loc" >&2
  violations=$((violations + 1))
fi
if [ "$violations" -gt 0 ]; then
  exit 1
fi
echo "python-ratchet: PASS (py_files=${cur_files}/${max_files}, py_loc=${cur_loc}/${max_loc}, staged_new_py=0)"
"%%,
      shell_config
        zero_nix_mantle
        30
        []
        m%%"
set -eu
tmp_dir="$(mktemp -d)"
trap 'rm -rf "$tmp_dir"' EXIT
git -c core.quotepath=false ls-files -z > "$tmp_dir/index.nul"
git -c core.quotepath=false -c diff.renames=false diff --cached --no-renames --diff-filter=ACMT --name-only -z > "$tmp_dir/staged.nul"
check_nul_for_nix() {
  nul_file="$1"
  if [ -s "$nul_file" ]; then
    xargs -0 sh -eu -c '
      for rel in "$@"; do
        base="${rel##*/}"
        lower="$(printf "%s" "$base" | tr "[:upper:]" "[:lower:]")"
        case "$lower" in
          *.nix|flake.lock|devenv.lock|devenv.yaml)
            printf "%s\n" "$rel"
            ;;
        esac
      done
    ' _ < "$nul_file"
  fi
}
{
  check_nul_for_nix "$tmp_dir/index.nul"
  check_nul_for_nix "$tmp_dir/staged.nul"
} | sort -u > "$tmp_dir/nix_bad.txt"
if [ -s "$tmp_dir/nix_bad.txt" ]; then
  while IFS= read -r rel; do
    echo "zero-nix-gate FAILED [NixFileForbidden]: $rel (zero-Nix policy: *.nix, flake.lock, devenv.lock, and devenv.yaml are forbidden; use mantle.ncl / mantle.devshell.ncl)" >&2
  done < "$tmp_dir/nix_bad.txt"
  exit 1
fi
for req in mantle.ncl mantle.devshell.ncl; do
  if ! git cat-file -e ":$req" 2>/dev/null; then
    echo "zero-nix-gate FAILED [MissingMantleManifest]: $req is missing from the git index (required zero-Nix Mantle manifest cannot be deleted)" >&2
    exit 1
  fi
  mode="$(git ls-files --stage -- "$req" | awk 'NR==1 {print $1}')"
  if [ "$mode" = "120000" ]; then
    echo "zero-nix-gate FAILED [ManifestIsSymlink]: $req is a git symlink (mode 120000); regular file required" >&2
    exit 1
  fi
done
git -c core.quotepath=false -c diff.renames=false diff --cached --no-renames --diff-filter=ACMT --name-only -z -- mantle.ncl mantle.devshell.ncl > "$tmp_dir/mantle_staged.nul"
if [ -s "$tmp_dir/mantle_staged.nul" ]; then
  git show ":mantle.devshell.ncl" > "$tmp_dir/mantle.devshell.ncl"
  git show ":mantle.ncl" > "$tmp_dir/mantle.ncl"
  if command -v mantle >/dev/null 2>&1; then
    eval_tool="mantle"
    mantle eval "$tmp_dir/mantle.devshell.ncl" >/dev/null
    mantle eval "$tmp_dir/mantle.ncl" >/dev/null
  elif command -v nickel >/dev/null 2>&1; then
    eval_tool="nickel"
    nickel eval "$tmp_dir/mantle.devshell.ncl" >/dev/null
    nickel eval "$tmp_dir/mantle.ncl" >/dev/null
  else
    echo "zero-nix-gate FAILED [MissingEvaluator]: staged Mantle manifests require 'mantle' or 'nickel' on PATH to evaluate mantle.devshell.ncl and mantle.ncl" >&2
    exit 1
  fi
  echo "zero-nix-mantle-gate: PASS (zero-Nix + required manifests verified; ${eval_tool} eval passed for mantle.devshell.ncl and mantle.ncl)"
else
  echo "zero-nix-mantle-gate: PASS (zero-Nix + required manifests verified)"
fi
"%%,
      shell_config
        hygiene
        30
        []
        "lattice pre-commit hygiene --ban-host-paths --ban-lock-ssh --ban-secrets --check-vault-policy",
      route_config route_rust "run_rust" "json_eq:/has_rust=true",
      route_config route_nssa "run_nssa" "json_eq:/has_nssa=true",
      route_config route_contracts "run_contracts" "json_eq:/has_contracts=true",
      route_config route_vault_agents "run_vault_agents" "json_eq:/has_vault_agents=true",
      route_config route_nemotron_py "run_nemotron_py" "json_eq:/has_nemotron_py=true",
      shell_config
        check_rust
        180
        []
        m%"
set -eu
if ! command -v vein >/dev/null 2>&1; then
  echo "pre-commit: vein not found on PATH" >&2
  exit 1
fi
if ! command -v cargo-octet >/dev/null 2>&1; then
  echo "pre-commit: cargo-octet not found on PATH" >&2
  exit 1
fi
vein pre-commit
tmp_dir="$(mktemp -d)"
trap 'rm -rf "$tmp_dir"' EXIT
export RSI_OCTET_TMP="$tmp_dir"
export RSI_OCTET_SOCK="/run/user/$(id -u)/octet-guardd.sock"
git -c core.quotepath=false -c diff.renames=false diff --cached --name-only --no-renames --diff-filter=ACMT -z -- '*.rs' > "$tmp_dir/rs_files.nul"
if [ -s "$tmp_dir/rs_files.nul" ]; then
  xargs -0 -r -n 1 sh -eu -c '
    rel="$1"
    blob="$RSI_OCTET_TMP/blob.rs"
    git show ":$rel" > "$blob"
    if [ -S "$RSI_OCTET_SOCK" ]; then
      cargo-octet guard "$rel" --stdin --daemon-socket "$RSI_OCTET_SOCK" --fail-on-errors < "$blob"
    else
      cargo-octet guard "$rel" --stdin --fail-on-errors < "$blob"
    fi
  ' _ < "$tmp_dir/rs_files.nul"
fi
echo "rust-gate: PASS (vein pre-commit + cargo-octet guard)"
"%,
      shell_config
        check_nssa
        120
        staged_worktree_env
        m%%"
set -eu
tmp_dir="$(mktemp -d)"
trap 'rm -rf "$tmp_dir"' EXIT
export RSI_NSSA_TMP="$tmp_dir"
if [ -z "${NOBLE_LEAN_BIN_DIR:-}" ] && [ -x "$HOME/.local/share/noble-lean-4.35.0/bin/lean" ] && [ -x "$HOME/.local/share/noble-lean-4.35.0/bin/leanexport" ]; then
  export NOBLE_LEAN_BIN_DIR="$HOME/.local/share/noble-lean-4.35.0/bin"
fi
if [ -z "${NOBLE_REPO_ROOT:-}" ]; then
  if [ -d "$HOME/git/noble" ]; then
    export NOBLE_REPO_ROOT="$HOME/git/noble"
  elif [ -d "$HOME/git/OnixResearch/noble-lang" ]; then
    export NOBLE_REPO_ROOT="$HOME/git/OnixResearch/noble-lang"
  fi
fi
git -c core.quotepath=false -c diff.renames=false diff --cached --name-only --no-renames --diff-filter=ACMT -z -- '*.nssa' > "$tmp_dir/nssa_files.nul"
git -c core.quotepath=false -c diff.renames=false diff --cached --name-only --no-renames --diff-filter=ACMT -z -- '*.nsrc' > "$tmp_dir/nsrc_files.nul"
if [ ! -s "$tmp_dir/nssa_files.nul" ] && [ ! -s "$tmp_dir/nsrc_files.nul" ]; then
  echo "guard-noble: 0 staged .nssa/.nsrc files"
  exit 0
fi
if [ -s "$tmp_dir/nssa_files.nul" ]; then
  if ! command -v noble >/dev/null 2>&1; then
    if [ "${RSI_REQUIRE_NOBLE:-0}" = "1" ]; then
      echo "guard-nssa FAILED: RSI_REQUIRE_NOBLE=1 but noble binary not installed on PATH" >&2
      exit 1
    fi
    echo "guard-nssa: noble binary not installed on PATH; skipping FastVC pre-check"
  else
    xargs -0 -r -n 1 sh -eu -c '
      rel="$1"
      blob="$RSI_NSSA_TMP/blob.nssa"
      git show ":$rel" > "$blob"
      noble guard-nssa --stdin --file "$rel" --fastvc < "$blob"
    ' _ < "$tmp_dir/nssa_files.nul"
    echo "guard-nssa: PASS"
  fi
fi
if [ -s "$tmp_dir/nsrc_files.nul" ]; then
  cat <<'EOF_NSRC_AWK' > "$tmp_dir/check_nsrc.awk"
BEGIN {
  in_block_comment = 0
  in_str = 0
  in_char = 0
  braces = 0
  parens = 0
  brackets = 0
  stripped = ""
  err = ""
}
{
  line = $0
  n = length(line)
  i = 1
  out = ""
  while (i <= n) {
    c = substr(line, i, 1)
    c2 = (i < n) ? substr(line, i, 2) : ""
    if (in_block_comment) {
      if (c2 == "*/") {
        in_block_comment = 0
        out = out " "
        i += 2
      } else {
        i++
      }
      continue
    }
    if (in_str) {
      if (c == "\\" && i < n) {
        i += 2
      } else if (c == "\"") {
        in_str = 0
        out = out " \"\" "
        i++
      } else {
        i++
      }
      continue
    }
    if (in_char) {
      if (c == "\\" && i < n) {
        i += 2
      } else if (c == "'") {
        in_char = 0
        out = out " '' "
        i++
      } else {
        i++
      }
      continue
    }
    if (c2 == "//") {
      break
    }
    if (c2 == "/*") {
      in_block_comment = 1
      out = out " "
      i += 2
      continue
    }
    if (c == "\"") {
      in_str = 1
      i++
      continue
    }
    if (c == "'") {
      in_char = 1
      i++
      continue
    }
    if (c == "{") braces++
    else if (c == "}") braces--
    else if (c == "(") parens++
    else if (c == ")") parens--
    else if (c == "[") brackets++
    else if (c == "]") brackets--
    if (braces < 0 || parens < 0 || brackets < 0) {
      err = "unbalanced closing delimiter"
      exit 1
    }
    out = out c
    i++
  }
  if (in_str) {
    err = "unterminated string literal"
    exit 1
  }
  if (in_char) {
    err = "unterminated char literal"
    exit 1
  }
  stripped = stripped out "\n"
}
END {
  if (err != "") {
    print "ERR:" err > "/dev/stderr"
    exit 1
  }
  if (in_block_comment) {
    print "ERR:unterminated block comment" > "/dev/stderr"
    exit 1
  }
  if (braces != 0 || parens != 0 || brackets != 0) {
    print "ERR:unbalanced delimiters (braces=" braces " parens=" parens " brackets=" brackets ")" > "/dev/stderr"
    exit 1
  }
  flat = stripped
  gsub(/[ \t\r\n]+/, " ", flat)
  sub(/^ /, "", flat)
  sub(/ $/, "", flat)
  if (flat == "") {
    print "ERR:empty .nsrc source after stripping comments" > "/dev/stderr"
    exit 1
  }
  if (flat !~ /^(pub[ ]+)?(fn|struct|enum|const|type|use|mod)[ ]/ && flat !~ /^[#@]/) {
    print "ERR:unexpected top-level token (expected fn, struct, enum, #[...], or @...)" > "/dev/stderr"
    exit 1
  }
  if (!match(flat, /(^|[ ;})\]])fn[ ]+[A-Za-z_][A-Za-z0-9_]*[ ]*\([^()]*\)[^{]*\{/)) {
    print "ERR:missing valid `fn <ident>(...) { ... }` declaration" > "/dev/stderr"
    exit 1
  }
  sig = substr(flat, RSTART, RLENGTH)
  p1 = index(sig, "(")
  p2 = index(sig, ")")
  params = substr(sig, p1 + 1, p2 - p1 - 1)
  sub(/^ /, "", params)
  sub(/ $/, "", params)
  arg_count = 0
  if (params != "") {
    n_parts = split(params, parts, ",")
    for (k = 1; k <= n_parts; k++) {
      part = parts[k]
      sub(/^ /, "", part)
      sub(/ $/, "", part)
      if (part == "") continue
      if (part !~ /^[A-Za-z_][A-Za-z0-9_]*([ ]*:[ ]*[^,]+)?$/) {
        print "ERR:invalid parameter syntax `" part "`" > "/dev/stderr"
        exit 1
      }
      arg_count++
    }
  }
  print arg_count
}
EOF_NSRC_AWK
  xargs -0 -r -n 1 sh -eu -c '
    rel="$1"
    blob="$RSI_NSSA_TMP/blob.nsrc"
    err_log="$RSI_NSSA_TMP/nsrc.err"
    awk_err="$RSI_NSSA_TMP/nsrc_awk.err"
    git show ":$rel" > "$blob"
    if [ ! -s "$blob" ]; then
      echo "guard-nsrc FAILED: empty .nsrc file $rel" >&2
      exit 1
    fi
    awk_ok=0
    arg_count=0
    if parsed_args="$(awk -f "$RSI_NSSA_TMP/check_nsrc.awk" "$blob" 2>"$awk_err")"; then
      awk_ok=1
      arg_count="$parsed_args"
    fi
    if command -v noble >/dev/null 2>&1; then
      args_csv=""
      i=0
      while [ "$i" -lt "$arg_count" ]; do
        if [ -z "$args_csv" ]; then
          args_csv="0"
        else
          args_csv="${args_csv},0"
        fi
        i=$((i + 1))
      done
      if [ -n "$args_csv" ]; then
        if noble playground --file "$blob" --args "$args_csv" --json >"$RSI_NSSA_TMP/nsrc.out" 2>"$err_log"; then
          echo "guard-nsrc: PASS (noble playground --args $args_csv: $rel)"
          exit 0
        fi
      else
        if noble playground --file "$blob" --json >"$RSI_NSSA_TMP/nsrc.out" 2>"$err_log"; then
          echo "guard-nsrc: PASS (noble playground: $rel)"
          exit 0
        fi
      fi
      if ! grep -q "E_PLAYGROUND_BASE_ENV" "$err_log" 2>/dev/null; then
        cat "$err_log" >&2
        echo "guard-nsrc FAILED: noble playground rejected $rel" >&2
        exit 1
      fi
      if [ "${RSI_REQUIRE_NOBLE:-0}" = "1" ]; then
        cat "$err_log" >&2
        echo "guard-nsrc FAILED: RSI_REQUIRE_NOBLE=1 and Lean base-env unavailable for $rel" >&2
        exit 1
      fi
      echo "guard-nsrc: noble playground offline base-env unavailable for $rel; enforcing strict structural .nsrc syntax check"
    else
      if [ "${RSI_REQUIRE_NOBLE:-0}" = "1" ]; then
        echo "guard-nsrc FAILED: RSI_REQUIRE_NOBLE=1 but noble binary not installed on PATH" >&2
        exit 1
      fi
      echo "guard-nsrc: noble binary not installed on PATH; enforcing strict structural .nsrc syntax check for $rel"
    fi
    if [ "$awk_ok" -ne 1 ]; then
      cat "$awk_err" >&2
      echo "guard-nsrc FAILED: invalid .nsrc syntax in $rel" >&2
      exit 1
    fi
    echo "guard-nsrc: strict structural syntax check PASS ($rel, args=$arg_count)"
  ' _ < "$tmp_dir/nsrc_files.nul"
fi
echo "guard-noble: PASS (.nssa/.nsrc)"
"%%,
      shell_config
        check_contracts
        60
        staged_worktree_env
        m%"
set -eu
if ! command -v cairn >/dev/null 2>&1; then
  echo "pre-commit: cairn not found on PATH" >&2
  exit 1
fi
cairn validate --strict >/dev/null
if [ -f docs/architecture.mneme ]; then
  if ! command -v mneme >/dev/null 2>&1; then
    echo "pre-commit: mneme not found on PATH (required to validate docs/architecture.mneme)" >&2
    exit 1
  fi
  mneme check docs/architecture.mneme --strict >/dev/null
fi
if [ -f .cairn/claim-units.ncl ]; then
  if command -v mantle >/dev/null 2>&1; then
    mantle eval .cairn/claim-units.ncl >/dev/null
  elif command -v nickel >/dev/null 2>&1; then
    nickel eval .cairn/claim-units.ncl >/dev/null
  else
    echo "pre-commit: neither mantle nor nickel found on PATH (required to validate .cairn/claim-units.ncl)" >&2
    exit 1
  fi
fi
echo "contracts-gate: PASS (cairn validate --strict + mneme check --strict + claim-units.ncl)"
"%,
      shell_config
        check_vault_agents
        60
        staged_worktree_env
        m%"
set -eu
if [ -f AGENTS.md ]; then
  bytes="$(wc -c < AGENTS.md | tr -d '[:space:]')"
  if [ "$bytes" -gt 22000 ]; then
    echo "AGENTS.md size ratchet FAILED: ${bytes} bytes > 22000 byte limit" >&2
    exit 1
  fi
  prefix="$(head -c 22000 AGENTS.md)"
  for marker in \
    "Cross-Repo Rising-Tide Mandate" \
    "Lattice-First Orchestration Mandate" \
    "Upstream Friction:" \
    "docs/CAMPAIGN_GOVERNANCE.md"; do
    case "$prefix" in
      *"$marker"*) ;;
      *)
        echo "AGENTS.md missing required mandate marker within first 22,000 bytes: $marker" >&2
        exit 1
        ;;
    esac
  done
  echo "agents-md-ratchet: PASS (${bytes}/22000 bytes)"
fi
tmp_dir="$(mktemp -d)"
trap 'rm -rf "$tmp_dir"' EXIT
git -c core.quotepath=false -c diff.renames=false diff --cached --name-only --no-renames --diff-filter=ACMT -z -- 'docs/vault/*.adoc' > "$tmp_dir/vault_files.nul"
if [ -s "$tmp_dir/vault_files.nul" ]; then
  export RSI_VAULT_TMP="$tmp_dir"
  xargs -0 -r -n 1 sh -eu -c '
    rel="$1"
    blob="$RSI_VAULT_TMP/note.adoc"
    git show ":$rel" > "$blob"
    if grep -nE "(/home/[a-zA-Z0-9._-]+/|/Users/[a-zA-Z0-9._-]+/|/root/)" "$blob"; then
      echo "vault-hygiene FAILED: host-local absolute path found in $rel" >&2
      exit 1
    fi
    if ! grep -qE "^= " "$blob"; then
      echo "vault-hygiene FAILED: missing AsciiDoc document title (^= ) in $rel" >&2
      exit 1
    fi
  ' _ < "$tmp_dir/vault_files.nul"
  echo "vault-hygiene: PASS"
fi
"%,
      shell_config
        check_nemotron_py
        60
        staged_worktree_env
        m%"
set -eu
PY_BIN=""
if [ -n "${RSI_PYTHON_BIN:-}" ] && [ -x "${RSI_PYTHON_BIN:-}" ]; then
  PY_BIN="$RSI_PYTHON_BIN"
elif command -v python3 >/dev/null 2>&1; then
  PY_BIN="$(command -v python3)"
else
  for cand in /mantle/store/*python3-3.*-env/bin/python3 /mantle/store/*python3-3.*/bin/python3 /nix/store/*python3-3.*-env/bin/python3 /nix/store/*python3-3.*/bin/python3; do
    if [ -x "$cand" ]; then
      PY_BIN="$cand"
      break
    fi
  done
fi
if [ -z "$PY_BIN" ]; then
  echo "nemotron-py-gate: python3 not installed on PATH (set RSI_PYTHON_BIN); skipping syntax pre-check"
  exit 0
fi
tmp_dir="$(mktemp -d)"
trap 'rm -rf "$tmp_dir"' EXIT
git -c core.quotepath=false -c diff.renames=false diff --cached --name-only --no-renames --diff-filter=ACMT -z -- 'tools/nemotron-rsi/*.py' > "$tmp_dir/py_files.nul"
if [ ! -s "$tmp_dir/py_files.nul" ]; then
  echo "nemotron-py-gate: 0 staged tools/nemotron-rsi/*.py files"
  exit 0
fi
cat <<'EOF_AST_CHECK' > "$tmp_dir/check_nemotron_py.py"
import ast
import builtins
import os
import subprocess
import sys

BUILTINS = frozenset(dir(builtins)) | frozenset({
    "__name__", "__file__", "__doc__", "__package__", "__spec__",
    "__loader__", "__cached__", "__builtins__", "__annotations__",
    "__all__", "__path__", "__class__",
})
AGY_WORKFLOW_GLOBALS = frozenset({
    "args", "agent", "parallel", "pipeline", "phase", "log", "call_tool", "result",
})


def _target_names(node):
    if node is None:
        return set()
    if isinstance(node, ast.Name):
        return {node.id}
    if isinstance(node, (ast.Tuple, ast.List)):
        out = set()
        for elt in node.elts:
            out |= _target_names(elt)
        return out
    if isinstance(node, ast.Starred):
        return _target_names(node.value)
    return set()


def _pattern_names(pat):
    if pat is None:
        return set()
    out = set()
    if isinstance(pat, ast.MatchAs) and pat.name:
        out.add(pat.name)
    if isinstance(pat, ast.MatchStar) and pat.name:
        out.add(pat.name)
    if isinstance(pat, ast.MatchMapping) and pat.rest:
        out.add(pat.rest)
    for child in ast.iter_child_nodes(pat):
        if isinstance(child, ast.pattern):
            out |= _pattern_names(child)
    return out


def _arg_names(args):
    out = {a.arg for a in (*args.posonlyargs, *args.args, *args.kwonlyargs)}
    if args.vararg:
        out.add(args.vararg.arg)
    if args.kwarg:
        out.add(args.kwarg.arg)
    return out


def _type_param_names(node):
    return {tp.name for tp in (getattr(node, "type_params", ()) or ()) if getattr(tp, "name", None)}


def _collect_walrus_in_comp(node):
    return {
        child.target.id
        for child in ast.walk(node)
        if isinstance(child, ast.NamedExpr) and isinstance(child.target, ast.Name)
    }


def _collect_scope_bindings(stmts, is_class=False):
    bound = set()
    has_star = False
    stack = list(stmts)
    while stack:
        n = stack.pop()
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            bound.add(n.name)
            stack.extend(n.decorator_list)
            continue
        if isinstance(n, ast.Lambda):
            stack.extend(n.args.defaults)
            stack.extend(x for x in n.args.kw_defaults if x is not None)
            continue
        if isinstance(n, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            bound |= _collect_walrus_in_comp(n)
            continue
        if isinstance(n, ast.Import):
            for al in n.names:
                bound.add(al.asname or al.name.split(".")[0])
            continue
        if isinstance(n, ast.ImportFrom):
            for al in n.names:
                if al.name == "*":
                    has_star = True
                else:
                    bound.add(al.asname or al.name)
            continue
        if isinstance(n, (ast.Global, ast.Nonlocal)):
            continue
        if isinstance(n, ast.Assign):
            for t in n.targets:
                bound |= _target_names(t)
            stack.append(n.value)
            continue
        if isinstance(n, ast.AugAssign):
            stack.append(n.value)
            continue
        if isinstance(n, ast.AnnAssign):
            if n.value is not None or is_class:
                bound |= _target_names(n.target)
            if n.value is not None:
                stack.append(n.value)
            continue
        if isinstance(n, (ast.For, ast.AsyncFor)):
            bound |= _target_names(n.target)
            stack.append(n.iter)
            stack.extend(n.body)
            stack.extend(n.orelse)
            continue
        if isinstance(n, (ast.With, ast.AsyncWith)):
            for item in n.items:
                stack.append(item.context_expr)
                if item.optional_vars is not None:
                    bound |= _target_names(item.optional_vars)
            stack.extend(n.body)
            continue
        if isinstance(n, ast.ExceptHandler):
            if n.type is not None:
                stack.append(n.type)
            stack.extend(n.body)
            continue
        if isinstance(n, ast.NamedExpr):
            bound |= _target_names(n.target)
            stack.append(n.value)
            continue
        if isinstance(n, ast.match_case):
            bound |= _pattern_names(n.pattern)
            if n.guard is not None:
                stack.append(n.guard)
            stack.extend(n.body)
            continue
        for child in ast.iter_child_nodes(n):
            stack.append(child)
    return bound, has_star


def check_source(raw, rel):
    is_agy_wf = os.path.basename(rel).startswith("agy_") and rel.endswith("_workflow.py")
    flags = ast.PyCF_ALLOW_TOP_LEVEL_AWAIT if is_agy_wf else 0
    compile(raw, rel, "exec", flags=flags)
    tree = ast.parse(raw, filename=rel)
    future_ann = any(
        isinstance(s, ast.ImportFrom)
        and s.module == "__future__"
        and any(a.name == "annotations" for a in s.names)
        for s in tree.body
    )
    mod_globals, mod_star = _collect_scope_bindings(tree.body)
    if is_agy_wf:
        mod_globals |= AGY_WORKFLOW_GLOBALS
    for child in ast.walk(tree):
        if isinstance(child, ast.Global):
            mod_globals.update(child.names)
    errors = []

    def visit_expr(node, env, class_env, has_star):
        if node is None:
            return
        if isinstance(node, ast.Name):
            if isinstance(node.ctx, ast.Load):
                if not has_star and node.id not in env and node.id not in class_env and node.id not in BUILTINS:
                    errors.append(f"{rel}:{node.lineno}: undefined name '{node.id}'")
            return
        if isinstance(node, ast.Lambda):
            for d in node.args.defaults:
                visit_expr(d, env, class_env, has_star)
            for d in node.args.kw_defaults:
                visit_expr(d, env, class_env, has_star)
            visit_expr(node.body, env | _arg_names(node.args), set(), has_star)
            return
        if isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            visit_expr(node.generators[0].iter, env, class_env, has_star)
            c_env = env | _target_names(node.generators[0].target) | _collect_walrus_in_comp(node)
            for cond in node.generators[0].ifs:
                visit_expr(cond, c_env, set(), has_star)
            for gen in node.generators[1:]:
                visit_expr(gen.iter, c_env, set(), has_star)
                c_env = c_env | _target_names(gen.target)
                for cond in gen.ifs:
                    visit_expr(cond, c_env, set(), has_star)
            if isinstance(node, ast.DictComp):
                visit_expr(node.key, c_env, set(), has_star)
                visit_expr(node.value, c_env, set(), has_star)
            else:
                visit_expr(node.elt, c_env, set(), has_star)
            return
        if isinstance(node, ast.NamedExpr):
            visit_expr(node.value, env, class_env, has_star)
            return
        if isinstance(node, ast.Attribute):
            visit_expr(node.value, env, class_env, has_star)
            return
        for child in ast.iter_child_nodes(node):
            visit_expr(child, env, class_env, has_star)

    def visit_stmts(stmts, env, class_env, has_star):
        for stmt in stmts:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                for dec in stmt.decorator_list:
                    visit_expr(dec, env, class_env, has_star)
                sig_env = env | _type_param_names(stmt)
                for d in stmt.args.defaults:
                    visit_expr(d, sig_env, class_env, has_star)
                for d in stmt.args.kw_defaults:
                    visit_expr(d, sig_env, class_env, has_star)
                if not future_ann:
                    for a in (*stmt.args.posonlyargs, *stmt.args.args, *stmt.args.kwonlyargs):
                        visit_expr(a.annotation, sig_env, class_env, has_star)
                    if stmt.args.vararg:
                        visit_expr(stmt.args.vararg.annotation, sig_env, class_env, has_star)
                    if stmt.args.kwarg:
                        visit_expr(stmt.args.kwarg.annotation, sig_env, class_env, has_star)
                    visit_expr(stmt.returns, sig_env, class_env, has_star)
                f_bound, f_star = _collect_scope_bindings(stmt.body)
                f_env = sig_env | _arg_names(stmt.args) | f_bound
                visit_stmts(stmt.body, f_env, set(), has_star or f_star)
            elif isinstance(stmt, ast.ClassDef):
                for dec in stmt.decorator_list:
                    visit_expr(dec, env, class_env, has_star)
                cls_outer = env | _type_param_names(stmt)
                for b in stmt.bases:
                    visit_expr(b, cls_outer, class_env, has_star)
                for kw in stmt.keywords:
                    visit_expr(kw.value, cls_outer, class_env, has_star)
                c_bound, c_star = _collect_scope_bindings(stmt.body, is_class=True)
                c_bound |= {"__module__", "__qualname__", "__class__"}
                visit_stmts(stmt.body, cls_outer, c_bound, has_star or c_star)
            elif isinstance(stmt, ast.AnnAssign):
                if not isinstance(stmt.target, ast.Name):
                    visit_expr(stmt.target, env, class_env, has_star)
                if not future_ann:
                    visit_expr(stmt.annotation, env, class_env, has_star)
                visit_expr(stmt.value, env, class_env, has_star)
            elif isinstance(stmt, ast.Assign):
                for t in stmt.targets:
                    if not isinstance(t, ast.Name):
                        visit_expr(t, env, class_env, has_star)
                visit_expr(stmt.value, env, class_env, has_star)
            elif isinstance(stmt, ast.AugAssign):
                if isinstance(stmt.target, ast.Name):
                    if not has_star and stmt.target.id not in env and stmt.target.id not in class_env and stmt.target.id not in BUILTINS:
                        errors.append(f"{rel}:{stmt.target.lineno}: undefined name '{stmt.target.id}'")
                else:
                    visit_expr(stmt.target, env, class_env, has_star)
                visit_expr(stmt.value, env, class_env, has_star)
            elif isinstance(stmt, (ast.For, ast.AsyncFor)):
                if not isinstance(stmt.target, ast.Name):
                    visit_expr(stmt.target, env, class_env, has_star)
                visit_expr(stmt.iter, env, class_env, has_star)
                visit_stmts(stmt.body, env, class_env, has_star)
                visit_stmts(stmt.orelse, env, class_env, has_star)
            elif isinstance(stmt, ast.While):
                visit_expr(stmt.test, env, class_env, has_star)
                visit_stmts(stmt.body, env, class_env, has_star)
                visit_stmts(stmt.orelse, env, class_env, has_star)
            elif isinstance(stmt, ast.If):
                visit_expr(stmt.test, env, class_env, has_star)
                visit_stmts(stmt.body, env, class_env, has_star)
                visit_stmts(stmt.orelse, env, class_env, has_star)
            elif isinstance(stmt, (ast.With, ast.AsyncWith)):
                for item in stmt.items:
                    visit_expr(item.context_expr, env, class_env, has_star)
                    if item.optional_vars is not None and not isinstance(item.optional_vars, ast.Name):
                        visit_expr(item.optional_vars, env, class_env, has_star)
                visit_stmts(stmt.body, env, class_env, has_star)
            elif isinstance(stmt, (ast.Try, getattr(ast, "TryStar", ast.Try))):
                visit_stmts(stmt.body, env, class_env, has_star)
                for h in stmt.handlers:
                    visit_expr(h.type, env, class_env, has_star)
                    h_env = env | ({h.name} if h.name else set())
                    visit_stmts(h.body, h_env, class_env, has_star)
                visit_stmts(stmt.orelse, env, class_env, has_star)
                visit_stmts(stmt.finalbody, env, class_env, has_star)
            elif isinstance(stmt, ast.Match):
                visit_expr(stmt.subject, env, class_env, has_star)
                for c in stmt.cases:
                    visit_expr(c.pattern, env, class_env, has_star)
                    visit_expr(c.guard, env, class_env, has_star)
                    visit_stmts(c.body, env, class_env, has_star)
            elif isinstance(stmt, (ast.Import, ast.ImportFrom, ast.Global, ast.Nonlocal, ast.Pass, ast.Break, ast.Continue)):
                pass
            else:
                for child in ast.iter_child_nodes(stmt):
                    visit_expr(child, env, class_env, has_star)

    visit_stmts(tree.body, mod_globals, set(), mod_star)
    return errors


def main(argv):
    all_errors = []
    if len(argv) >= 2 and argv[0] == "--nul":
        raw_list = open(argv[1], "rb").read()
        rels = [p.decode("utf-8", errors="surrogateescape") for p in raw_list.split(b"\x00") if p]
        for rel in rels:
            blob = subprocess.check_output(["git", "show", f":{rel}"])
            all_errors.extend(check_source(blob, rel))
    else:
        for path in argv:
            blob = open(path, "rb").read()
            all_errors.extend(check_source(blob, path))
    if all_errors:
        for err in all_errors:
            print(err, file=sys.stderr)
        return 1
    return 0


raise SystemExit(main(sys.argv[1:]))
EOF_AST_CHECK
"$PY_BIN" "$tmp_dir/check_nemotron_py.py" --nul "$tmp_dir/py_files.nul"
echo "nemotron-py-gate: PASS (shift-left compile + AST undefined-name check)"
"%,
      {
        node_id = merge_settled,
        kind = "merge",
        command = "",
        cwd = [],
        env = [],
        secret_env = [],
        http_method = "",
        url = "",
        headers = [],
        body = [],
        file_operation = "",
        file_path = "",
        file_content = [],
        overwrite = false,
        allowed_roots = [],
        timeout_secs = 0,
        pipe_stdin = false,
        condition_branches = [],
        merge_policy = "settled",
        merge_required_inputs = [
          "hygiene",
          "rust",
          "nssa",
          "contracts",
          "vault_agents",
          "nemotron_py",
        ],
      },
    ],
  } | Workflow
)
