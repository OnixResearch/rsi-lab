# rsi-lab Lattice workflow helpers (MIT OR Apache-2.0).
#
# Independently written typed builders for Lattice's portable workflow format
# (`lattice import` / `lattice export`). Field names follow the documented
# `PortableNodeConfig` interface; no AGPL example text is copied.
#
# Notes on `OnixResearch/lattice` portable workflow format (`@ ac8b8e40+`):
# * Node and port IDs are authored in canonical 0-based order so expression
#   references `{{ node:N:port:P|trim }}` match imported IDs directly.
# * Pass `{{ ... }}` references into shell nodes via `shell_with_env` (`env`
#   bindings) instead of interpolating into `command` strings to keep
#   `lattice lint --strict` free of `shell_injection_hazard` diagnostics.
# * Upstream Rising-Tide landings (`2c661898`, `e25965be`, `fb2775ee`,
#   `202b72c9`, `5decafba`, `ac8b8e40`) provide:
#   `--data-dir <PATH>` on `--init`/`import`/`run`, `ne:`, `in:`, `json_eq:`,
#   and `else` condition predicates, `--progress text|jsonl` live stderr
#   streaming, `\\{{`/`\\}}` literal escapes, and `Merge(All|First|Last|Collect|Settled)`.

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
let ConditionBranch = { label | String, predicate | String } in
let NodeConfig = {
  node_id | Number,
  kind | String,
  command | String,
  cwd | Array String,
  env | Array EnvVar,
  timeout_secs | Number,
  pipe_stdin | Bool,
  condition_branches | Array ConditionBranch | optional,
  merge_policy | String | optional,
  merge_required_inputs | Array String | optional,
} in
let Meta = { name | String, description | String, created | String, modified | String } in
let _Workflow = { meta | Meta, nodes | Array Node, edges | Array Edge, configs | Array NodeConfig } in

# Shell node `i` owns ports 4*i .. 4*i+3 only when every preceding node is a
# shell node; callers pass the explicit first port id instead to stay honest.
let _shell_node = fun node_id node_label first_port column row =>
  {
    id = node_id,
    label = node_label,
    x = column * 28,
    y = row * 8,
    input_ports = [ { id = first_port, label = "stdin", type_tag = "string" } ],
    output_ports = [
      { id = first_port + 1, label = "stdout", type_tag = "string" },
      { id = first_port + 2, label = "stderr", type_tag = "string" },
      { id = first_port + 3, label = "exit", type_tag = "exitcode" },
    ],
  }
in
let _condition_node = fun node_id node_label first_port branch_labels column row =>
  {
    id = node_id,
    label = node_label,
    x = column * 28,
    y = row * 8,
    input_ports = [ { id = first_port, label = "value", type_tag = "any" } ],
    output_ports =
      std.array.map_with_index
        (fun i branch => { id = first_port + 1 + i, label = branch, type_tag = "any" })
        branch_labels,
  }
in
let _merge_node = fun node_id node_label first_port input_labels column row =>
  let n = std.array.length input_labels in
  {
    id = node_id,
    label = node_label,
    x = column * 28,
    y = row * 8,
    input_ports =
      std.array.map_with_index
        (fun i input => { id = first_port + i, label = input, type_tag = "any" })
        input_labels,
    output_ports = [ { id = first_port + n, label = "merged", type_tag = "any" } ],
  }
in
# Every portable config must carry command/cwd/env/timeout/pipe_stdin, even
# for pure control-flow nodes (Lattice decodes them as required fields).
let base_config = fun nid => {
  node_id = nid,
  command = "",
  cwd = [],
  env = [],
  timeout_secs = 60,
  pipe_stdin = true,
} in
let _pred_eq = fun expected => "eq:" ++ expected in
let _pred_ne = fun expected => "ne:" ++ expected in
let _pred_contains = fun needle => "contains:" ++ needle in
let _pred_in = fun items => "in:" ++ std.string.join "," items in
let _pred_json_exists = fun pointer => "json_exists:" ++ pointer in
let _pred_json_eq = fun pointer json_literal => "json_eq:" ++ pointer ++ "=" ++ json_literal in
let _pred_json_eq_bool = fun pointer flag =>
  "json_eq:" ++ pointer ++ "=" ++ (if flag then "true" else "false")
in
let _pred_json_eq_str = fun pointer expected =>
  "json_eq:" ++ pointer ++ "=" ++ std.serialize 'Json expected
in
let _pred_else = "else" in
let _branch = fun lbl pred => { label = lbl, predicate = pred } in
let _else_branch = fun lbl => { label = lbl, predicate = _pred_else } in
let _merge_with_policy = fun policy nid inputs =>
  base_config nid & { kind = "merge", merge_policy = policy, merge_required_inputs = inputs }
in
{
  # Core contracts (100% backwards-compatible with existing DAGs).
  Port = Port,
  Node = Node,
  Edge = Edge,
  EnvVar = EnvVar,
  ConditionBranch = ConditionBranch,
  NodeConfig = NodeConfig,
  Meta = Meta,
  Workflow = _Workflow,

  # Graph & node constructors.
  edge = fun src dst => { source = src, target = dst },
  env_var = fun k v => { key = k, value = v },
  shell_node = _shell_node,
  condition_node = _condition_node,
  merge_node = _merge_node,
  shell = fun nid timeout cmd =>
    base_config nid & { kind = "shell", timeout_secs | force = timeout, command | force = cmd },
  shell_with_env = fun nid timeout env_vars cmd =>
    base_config nid
    & {
      kind = "shell",
      timeout_secs | force = timeout,
      env | force = env_vars,
      command | force = cmd,
    },
  condition = fun nid branches =>
    base_config nid & { kind = "condition", condition_branches = branches },
  merge = fun nid policy inputs =>
    _merge_with_policy policy nid inputs,

  # Lattice ac8b8e40 condition predicate & fail-closed branch builders (`json_eq` + `else`).
  pred_eq = _pred_eq,
  pred_ne = _pred_ne,
  pred_contains = _pred_contains,
  pred_in = _pred_in,
  pred_json_exists = _pred_json_exists,
  pred_json_eq = _pred_json_eq,
  pred_json_eq_bool = _pred_json_eq_bool,
  pred_json_eq_str = _pred_json_eq_str,
  pred_else = _pred_else,
  branch = _branch,
  else_branch = _else_branch,
  eq_else_branches = fun expected match_lbl else_lbl => [
    _branch match_lbl (_pred_eq expected),
    _else_branch else_lbl,
  ],
  json_eq_else_branches = fun pointer json_literal match_lbl else_lbl => [
    _branch match_lbl (_pred_json_eq pointer json_literal),
    _else_branch else_lbl,
  ],
  json_eq_bool_branches = fun pointer pass_lbl fail_lbl => [
    _branch pass_lbl (_pred_json_eq_bool pointer true),
    _else_branch fail_lbl,
  ],
  json_eq_str_branches = fun pointer expected_str pass_lbl fail_lbl => [
    _branch pass_lbl (_pred_json_eq_str pointer expected_str),
    _else_branch fail_lbl,
  ],
  fail_closed_branches = [
    _branch "pass" (_pred_json_eq_bool "/passed" true),
    _else_branch "fail",
  ],

  # Lattice ac8b8e40 typed MergePolicy helpers (`all`, `first`, `last`, `collect`, `settled`).
  # Use `merge_collect` for fan-in evidence collection; reserve `merge_settled` strictly
  # for unconditional cleanup/`finally` custody joins that must fire even on upstream failure.
  merge_all = _merge_with_policy "all",
  merge_first = _merge_with_policy "first",
  merge_last = _merge_with_policy "last",
  merge_collect = _merge_with_policy "collect",
  merge_settled = _merge_with_policy "settled",

  # POSIX-sh prologue shared by every shell node: strict mode, repo root, and
  # the workspace path read from stdin (passed node-to-node along DAG edges).
  prologue = "set -eu; cd \"${RSI_LAB_ROOT:-$PWD}\"; RSI=tools/nemotron-rsi; STEPS=workflows/steps; ",
}
