#!/usr/bin/env python3
"""Positive, negative red-team, and live integration tests for `workflow_shell_linter.py`."""

from __future__ import annotations

import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from contextlib import redirect_stdout


_REPO_ROOT = Path(__file__).resolve().parents[1]
_TOOLS_DIR = _REPO_ROOT / "tools" / "nemotron-rsi"
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))

import neon_bootstrap_corpus as nbc  # noqa: E402
import workflow_shell_linter as wsl  # noqa: E402


def _write_jsonl(path: Path, rows: list[object]) -> Path:
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")
    return path


def _make_minimal_ncl(shell_commands: list[tuple[str, str, list[tuple[str, str]]]]) -> str:
    """Build a self-contained valid Lattice portable Nickel workflow with the given shell nodes."""
    nodes_ncl: list[str] = []
    configs_ncl: list[str] = []
    for idx, (label, cmd, env_pairs) in enumerate(shell_commands):
        fp = idx * 4
        nodes_ncl.append(
            "    {\n"
            f"      id = {idx},\n"
            f"      label = {json.dumps(label)},\n"
            f"      x = {idx * 28},\n"
            "      y = 8,\n"
            f"      input_ports = [ {{ id = {fp}, label = \"stdin\", type_tag = \"string\" }} ],\n"
            "      output_ports = [\n"
            f"        {{ id = {fp + 1}, label = \"stdout\", type_tag = \"string\" }},\n"
            f"        {{ id = {fp + 2}, label = \"stderr\", type_tag = \"string\" }},\n"
            f"        {{ id = {fp + 3}, label = \"exit\", type_tag = \"exitcode\" }},\n"
            "      ],\n"
            "    },"
        )
        env_ncl = ", ".join(
            f"{{ key = {json.dumps(k)}, value = {json.dumps(v)} }}" for k, v in env_pairs
        )
        configs_ncl.append(
            "    {\n"
            f"      node_id = {idx},\n"
            "      kind = \"shell\",\n"
            f"      command = {json.dumps(cmd)},\n"
            "      cwd = [],\n"
            f"      env = [{env_ncl}],\n"
            "      timeout_secs = 60,\n"
            "      pipe_stdin = true,\n"
            "    },"
        )
    return (
        "{\n"
        "  meta = {\n"
        "    name = \"synthetic-lint-test\",\n"
        "    description = \"Synthetic test workflow\",\n"
        "    created = \"2027-01-02T00:00:00Z\",\n"
        "    modified = \"2027-01-02T00:00:00Z\",\n"
        "  },\n"
        "  nodes = [\n"
        + "\n".join(nodes_ncl)
        + "\n  ],\n"
        "  edges = [],\n"
        "  configs = [\n"
        + "\n".join(configs_ncl)
        + "\n  ],\n"
        "}\n"
    )


class TestWorkflowShellLintRules(unittest.TestCase):
    """Positive and negative red-team tests for all 5 workflow shell lint rules."""

    # --- Rule 1: E_SHELL_SYNTAX ---

    def test_rule1_shell_syntax_positive_with_lattice_templates_and_heredocs(self) -> None:
        cmd = (
            'set -eu; W="{{node.output}}"; W2="{{ node:0:port:1|trim }}"; '
            'IMG="vllm:latest"; RH="${RSI_REMOTE_HOME:-}"; '
            'ssh -o BatchMode=yes "$H" bash -s -- "$IMG" "${RH:-_}" <<\'EOF_REM\'\n'
            'set -eu\n'
            'echo "ok $1 $2"\n'
            'EOF_REM\n'
            'python3 - <<\'EOF_PY\'\n'
            'print("python heredoc is not bash-linted: if x: pass")\n'
            'EOF_PY\n'
            'printf "%s" "$W"'
        )
        findings = wsl.lint_shell_command(cmd)
        self.assertEqual(findings, [])

    def test_rule1_shell_syntax_negative_outer_and_heredoc_bash_errors(self) -> None:
        bad_outer = 'set -eu; if [ "$A" = "1" ]; then echo "missing fi"'
        findings_outer = wsl.lint_shell_command(bad_outer)
        codes_outer = {f.code for f in findings_outer}
        self.assertIn(wsl.LintErrorCode.E_SHELL_SYNTAX, codes_outer)

        bad_heredoc = (
            'set -eu; ssh "$H" bash -s -- "ok" <<\'EOF_BAD\'\n'
            'set -eu\n'
            'if [ "$1" = "ok" ]; then\n'
            '  echo "unterminated if inside remote bash heredoc"\n'
            'EOF_BAD\n'
        )
        findings_hd = wsl.lint_shell_command(bad_heredoc)
        codes_hd = {f.code for f in findings_hd}
        self.assertIn(wsl.LintErrorCode.E_SHELL_SYNTAX, codes_hd)

    # --- Rule 2: E_SSH_UNGUARDED_EMPTY_ARG ---

    def test_rule2_ssh_unguarded_empty_arg_positive_guarded_and_non_empty(self) -> None:
        cmd = (
            'set -eu; '
            'IMG="${RSI_VLLM_IMAGE:-vllm/vllm-openai:v0.27.1}"; '
            'BASE_MODEL="${RSI_BASE_MODEL_NAME:-nemotron}"; '
            'RH="${RSI_REMOTE_HOME:-}"; MDIR="${RSI_BASE_MODEL_DIR:-}"; '
            'boot() { _H="$1"; _C="$2"; '
            'ssh -o BatchMode=yes "$JOPT" "$_H" bash -s -- "$_C" "$IMG" "${RH:-_}" "${MDIR:-_}" "$BASE_MODEL" "$RH/models" "${REQ:?must set}" <<\'EOF\'\n'
            'set -eu\n'
            'echo "$1 $2 $3 $4 $5 $6 $7"\n'
            'EOF\n'
            '}; boot host1 c1'
        )
        findings = wsl.lint_shell_command(cmd)
        self.assertEqual(findings, [])

    def test_rule2_ssh_unguarded_empty_arg_negative_wave1c_and_variants(self) -> None:
        # Exact Wave 1c regression: RH and MDIR initialized to empty default and passed unguarded
        wave1c_bug = (
            'set -eu; '
            'IMG="${RSI_VLLM_IMAGE:-vllm:v0.27.1}"; '
            'BASE_MODEL="${RSI_BASE_MODEL_NAME:-nemotron}"; '
            'RH="${RSI_REMOTE_HOME:-}"; '
            'MDIR="${RSI_BASE_MODEL_DIR:-}"; '
            'ssh -o BatchMode=yes $JOPT "$H1" bash -s -- "nemotron" "8101" "$IMG" "$RH" "$MDIR" "$BASE_MODEL" <<\'EOF\'\n'
            'set -eu\n'
            'CNAME="$1"; PORT="$2"; IMG="$3"; RH="$4"; MDIR="$5"; BNAME="$6"\n'
            'EOF\n'
        )
        findings = wsl.lint_shell_command(wave1c_bug)
        ssh_findings = [f for f in findings if f.code is wsl.LintErrorCode.E_SSH_UNGUARDED_EMPTY_ARG]
        self.assertEqual(len(ssh_findings), 2)
        joined_msgs = " ".join(f.message for f in ssh_findings)
        self.assertIn("RH", joined_msgs)
        self.assertIn("MDIR", joined_msgs)

        # Empty default `${RH:-}` is still empty!
        empty_default = 'set -eu; ssh "$H" bash -s -- "${RH:-}" <<\'EOF\'\nset -eu\necho "$1"\nEOF\n'
        self.assertTrue(
            any(f.code is wsl.LintErrorCode.E_SSH_UNGUARDED_EMPTY_ARG for f in wsl.lint_shell_command(empty_default))
        )

        # Unassigned ambient variable passed to `sh -s`
        unassigned_var = 'set -eu; ssh "$H" sh -s "$AMBIENT_OPT" <<\'EOF\'\nset -eu\necho "$1"\nEOF\n'
        self.assertTrue(
            any(f.code is wsl.LintErrorCode.E_SSH_UNGUARDED_EMPTY_ARG for f in wsl.lint_shell_command(unassigned_var))
        )

        # Literal empty string arg `""`
        literal_empty = 'set -eu; ssh "$H" bash -s -- "ok" "" "tail" <<\'EOF\'\nset -eu\necho "$3"\nEOF\n'
        self.assertTrue(
            any(f.code is wsl.LintErrorCode.E_SSH_UNGUARDED_EMPTY_ARG for f in wsl.lint_shell_command(literal_empty))
        )

    # --- Rule 3: E_EXIT_CODE_MASKED_TAIL ---

    def test_rule3_exit_code_masked_tail_positive_safe_patterns(self) -> None:
        safe_cases = [
            # Top-level protected by `set -eu`
            'set -eu; "$PY" script.py > out.log 2> err.log; printf "%s" "$W"',
            # Legitimate `if ...; fi; printf` even without `set -e`
            'if [ "$MODE" = "gpu" ]; then python3 run.py; fi; printf "done"',
            # Legitimate `for ...; done; printf`
            'for ARM in a b; do python3 eval.py --arm "$ARM"; done; printf "vllm_done"',
            # Chained with `&&` without `set -e`
            'ssh "$H" "run_job" && printf "ok"',
            # Intentional `|| true` cleanup inside remote ssh string
            'set -eu; ssh "$H" \'docker stop old 2>/dev/null || true; docker rm -f c 2>/dev/null || true; echo FREED\'',
            # Remote ssh string enables `set -e` before fallible command
            'set -eu; ssh "$H" \'set -e; docker run img; echo DONE\'',
            # `||`-guarded subshell properly chains with `&&`
            'set -eu; ( ssh "$H" "cmd" && printf "ok" ) || B0_OK=false',
        ]
        for idx, cmd in enumerate(safe_cases):
            with self.subTest(case=idx, cmd=cmd):
                findings = wsl.lint_shell_command(cmd)
                masked = [f for f in findings if f.code is wsl.LintErrorCode.E_EXIT_CODE_MASKED_TAIL]
                self.assertEqual(masked, [], f"Unexpected false positive on safe case #{idx}: {masked}")

    def test_rule3_exit_code_masked_tail_negative_red_team(self) -> None:
        unsafe_cases = [
            ('ssh_no_set_e', 'ssh "$H" "run_job"; printf "ok"'),
            ('scp_no_set_e', 'scp a.json "$H:/tmp/a.json"; echo "copied"'),
            ('docker_no_set_e', 'docker run --rm myimg; printf "done"'),
            ('python_no_set_e', 'python3 train.py; echo "trained"'),
            ('py_var_set_plus_e', 'set -eu; set +e; "$PY" train.py; printf "%s" "$W"'),
            ('remote_ssh_no_set_e', 'set -eu; ssh "$H" \'docker run --rm myimg; echo DONE\''),
            ('or_guarded_subshell', 'set -eu; ( ssh "$H" "test -f x"; printf "ok" ) || OK=false'),
            (
                'heredoc_missing_set_e',
                'set -eu; ssh "$H" bash -s -- "ok" <<\'EOF\'\ndocker run --rm myimg; echo DONE\nEOF\n',
            ),
        ]
        for name, cmd in unsafe_cases:
            with self.subTest(name=name):
                findings = wsl.lint_shell_command(cmd)
                masked = [f for f in findings if f.code is wsl.LintErrorCode.E_EXIT_CODE_MASKED_TAIL]
                self.assertTrue(len(masked) >= 1, f"Expected E_EXIT_CODE_MASKED_TAIL for {name}, got {findings}")

    # --- Rule 4: E_HARDCODED_HOST_HOME ---

    def test_rule4_hardcoded_host_home_positive_and_negative(self) -> None:
        safe_cmd = 'set -eu; RH="${RSI_REMOTE_HOME:-$HOME}"; echo "$RH/models" "/home/$USER/work"'
        self.assertEqual(wsl.lint_shell_command(safe_cmd), [])

        fake_home = "/home/" + "alice/nemotron-rsi-work"
        bad_cmd = f'set -eu; ls "{fake_home}"'
        findings_cmd = wsl.lint_shell_command(bad_cmd)
        self.assertTrue(any(f.code is wsl.LintErrorCode.E_HARDCODED_HOST_HOME for f in findings_cmd))

        # Also caught inside node env bindings
        findings_env = wsl.lint_shell_command("set -eu; echo ok", env=[("WORK_DIR", fake_home)])
        self.assertTrue(any(f.code is wsl.LintErrorCode.E_HARDCODED_HOST_HOME for f in findings_env))

    # --- Rule 5: E_LATTICE_GO_TEMPLATE_COLLISION ---

    def test_rule5_lattice_go_template_collision_positive_and_negative(self) -> None:
        safe_cmds = [
            'set -eu; W="{{node.output}}"; W2="{{ node:0:port:1|trim }}"; echo "$W" "$W2"',
            r'set -eu; docker ps --format "\{{.Names\}} \{{.Status\}}"',
            'set -eu; echo "{{ input }}" "{{ env.RSI_WS }}"',
        ]
        for cmd in safe_cmds:
            findings = wsl.lint_shell_command(cmd)
            go_hits = [f for f in findings if f.code is wsl.LintErrorCode.E_LATTICE_GO_TEMPLATE_COLLISION]
            self.assertEqual(go_hits, [], f"False positive on {cmd}: {go_hits}")

        bad_cmds = [
            "set -eu; docker inspect --format '{{json .Args}}' my_container",
            "set -eu; docker ps --format '{{.Names}}'",
            "set -eu; docker inspect --format '{{ .State.Running }}' my_container",
            "set -eu; docker ps --format 'table {{.ID}}\\t{{.Status}}'",
        ]
        for cmd in bad_cmds:
            findings = wsl.lint_shell_command(cmd)
            go_hits = [f for f in findings if f.code is wsl.LintErrorCode.E_LATTICE_GO_TEMPLATE_COLLISION]
            self.assertTrue(len(go_hits) >= 1, f"Missed Go-template collision in {cmd}")

        # Also caught in env var bindings
        env_hits = wsl.lint_shell_command("set -eu; echo ok", env=[("FMT", "{{.Names}}")])
        self.assertTrue(any(f.code is wsl.LintErrorCode.E_LATTICE_GO_TEMPLATE_COLLISION for f in env_hits))


class TestEndToEndNickelAndCLI(unittest.TestCase):
    """End-to-end Nickel workflow extraction, CLI, and live repo workflow verification."""

    def test_live_neon_bootstrap_nemotron_3spark_zero_false_positives(self) -> None:
        wf_path = _REPO_ROOT / "workflows" / "neon_bootstrap_nemotron_3spark.ncl"
        self.assertTrue(wf_path.is_file(), f"Expected workflow file at {wf_path}")

        report = wsl.lint_workflow_file(wf_path)
        self.assertTrue(report.passed, f"Unexpected findings on {wf_path}: {[f.to_dict() for f in report.findings]}")
        self.assertEqual(report.workflow_name, "neon-bootstrap-nemotron-3spark")
        self.assertEqual(report.shell_nodes_checked, 13)
        self.assertEqual(report.findings, ())

        # Verify CLI subcommand returns exit code 0 and valid JSON
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = wsl.main(["lint-workflows", str(wf_path)])
        self.assertEqual(rc, 0)
        parsed = json.loads(buf.getvalue())
        self.assertTrue(parsed["passed"])
        self.assertEqual(parsed["total_findings"], 0)
        self.assertEqual(parsed["reports"][0]["shell_nodes_checked"], 13)

    def test_synthetic_ncl_clean_and_all_five_red_team_rules(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            clean_ncl = tmp_dir / "clean.ncl"
            clean_ncl.write_text(
                _make_minimal_ncl(
                    [
                        ("step-a", 'set -eu; printf "hello"', []),
                        ("step-b", 'set -eu; W="{{ node:0:port:1|trim }}"; printf "%s" "$W"', []),
                    ]
                ),
                encoding="utf-8",
            )
            clean_report = wsl.lint_workflow_file(clean_ncl)
            self.assertTrue(clean_report.passed, f"Unexpected findings: {clean_report.findings}")
            self.assertEqual(clean_report.shell_nodes_checked, 2)

            fake_home = "/home/" + "example_user/work"
            bad_ncl = tmp_dir / "bad.ncl"
            bad_ncl.write_text(
                _make_minimal_ncl(
                    [
                        ("bad-syntax", 'set -eu; if [ "$A" = "1" ]; then echo nope', []),
                        (
                            "bad-ssh-arg",
                            'set -eu; RH="${RSI_REMOTE_HOME:-}"; ssh "$H" bash -s -- "$RH" <<\'EOF\'\nset -eu\necho "$1"\nEOF\n',
                            [],
                        ),
                        ("bad-tail", 'ssh "$H" "run_job"; printf "ok"', []),
                        ("bad-home", f'set -eu; ls "{fake_home}"', []),
                        ("bad-go-tpl", "set -eu; docker inspect --format '{{json .Args}}' c", []),
                    ]
                ),
                encoding="utf-8",
            )
            bad_report = wsl.lint_workflow_file(bad_ncl)
            self.assertFalse(bad_report.passed)
            found_codes = {f.code for f in bad_report.findings}
            self.assertEqual(
                found_codes,
                {
                    wsl.LintErrorCode.E_SHELL_SYNTAX,
                    wsl.LintErrorCode.E_SSH_UNGUARDED_EMPTY_ARG,
                    wsl.LintErrorCode.E_EXIT_CODE_MASKED_TAIL,
                    wsl.LintErrorCode.E_HARDCODED_HOST_HOME,
                    wsl.LintErrorCode.E_LATTICE_GO_TEMPLATE_COLLISION,
                },
            )

            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = wsl.main(["lint-workflows", str(bad_ncl)])
            self.assertEqual(rc, 1)
            payload = json.loads(buf.getvalue())
            self.assertFalse(payload["passed"])
            self.assertGreaterEqual(payload["total_findings"], 5)

    def test_linter_source_has_zero_hardcoded_host_home_paths(self) -> None:
        linter_src = (_TOOLS_DIR / "workflow_shell_linter.py").read_text(encoding="utf-8")
        # Ignore regex/docstring mentions of `/home/<username>` or `/home/$USER`
        hits = [
            m.group(0)
            for line in linter_src.splitlines()
            if not line.lstrip().startswith("#") and "/home/<" not in line and "/home/$" not in line
            for m in wsl._RE_HARDCODED_HOME.finditer(line)
        ]
        self.assertEqual(hits, [], f"Hardcoded host home path leaked into linter source: {hits}")


class TestCorpusRowInvariants(unittest.TestCase):
    """Positive, negative red-team, CLI, and live replay-builder corpus invariant tests."""

    def _valid_row(self, **overrides: object) -> dict[str, object]:
        row: dict[str, object] = {
            "task_id": "DEV_W1_py_0001",
            "pool_id": "DEV_W1",
            "domain": "python_engineering",
            "system_prompt": "Solve the task cleanly.",
            "prompt": "Write a function add(a, b) returning a + b.",
            "completion": "```python\ndef add(a, b):\n    return a + b\n```",
            "source": "self_play_verified",
            "teacher_calls": 0,
        }
        row.update(overrides)
        return row

    def test_corpus_positive_clean_jsonl_and_cli(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = _write_jsonl(
                Path(tmp) / "sft_dev.jsonl",
                [
                    self._valid_row(task_id="DEV_W1_py_0001"),
                    self._valid_row(task_id="DEV_W1_py_0002", teacher_calls=0),
                ],
            )
            report = wsl.audit_corpus_jsonl_invariants(
                [p],
                require_non_empty_completion=True,
                require_zero_teacher=True,
            )
            self.assertTrue(report.passed, f"Unexpected findings: {report.findings}")
            self.assertEqual(report.rows_checked, 2)

            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = wsl.main(["audit-corpus", "--require-zero-teacher", str(p)])
            self.assertEqual(rc, 0)
            parsed = json.loads(buf.getvalue())
            self.assertTrue(parsed["passed"])
            self.assertEqual(parsed["rows_checked"], 2)

    def test_corpus_allow_empty_completion_option(self) -> None:
        rows = [self._valid_row(completion="")]
        rep_strict = wsl.audit_corpus_rows(rows, require_non_empty_completion=True)
        self.assertFalse(rep_strict.passed)
        self.assertEqual({f.code for f in rep_strict.findings}, {wsl.CorpusErrorCode.E_CORPUS_EMPTY_COMPLETION})

        rep_relaxed = wsl.audit_corpus_rows(rows, require_non_empty_completion=False)
        self.assertTrue(rep_relaxed.passed)

    def test_corpus_negative_red_team_all_row_and_file_invariants(self) -> None:
        bad_rows = [
            # 1. Empty prompt
            self._valid_row(task_id="DEV_W1_bad_prompt", prompt="   "),
            # 2. Empty completion (OOF_36 bug variant A: empty string)
            self._valid_row(task_id="oof-anchor-00", domain="oof_36_chat_replay", source="oof_36_chat_replay", completion=""),
            # 3. OOF_36 bug variant B: `str(item.get("expected") or [])` -> `"[]"`
            self._valid_row(task_id="oof-anchor-01", domain="oof_36_chat_replay", source="oof_36_chat_replay", completion="[]"),
            # 4. Invalid system_prompt types (None, int, list)
            self._valid_row(task_id="DEV_W1_bad_sys_none", system_prompt=None),
            self._valid_row(task_id="DEV_W1_bad_sys_list", system_prompt=["not", "a", "str"]),
            # 5. VAL_ and LOCKBOX_ leakage via pool_id and task_id
            self._valid_row(task_id="DEV_W1_ok_id", pool_id="VAL_W1"),
            self._valid_row(task_id="LOCKBOX_ARENA_0007", pool_id="DEV_W1"),
            # 6. Non-zero / bool / missing teacher_calls under require_zero_teacher=True
            self._valid_row(task_id="DEV_W1_teacher_1", teacher_calls=1),
            self._valid_row(task_id="DEV_W1_teacher_bool", teacher_calls=False),
        ]
        # Remove teacher_calls from a 10th row
        missing_tc = self._valid_row(task_id="DEV_W1_teacher_missing")
        del missing_tc["teacher_calls"]
        bad_rows.append(missing_tc)

        report = wsl.audit_corpus_rows(
            bad_rows,
            require_non_empty_completion=True,
            require_zero_teacher=True,
        )
        self.assertFalse(report.passed)
        codes = [f.code for f in report.findings]
        self.assertEqual(codes.count(wsl.CorpusErrorCode.E_CORPUS_EMPTY_PROMPT), 1)
        self.assertEqual(codes.count(wsl.CorpusErrorCode.E_CORPUS_EMPTY_COMPLETION), 2)
        self.assertEqual(codes.count(wsl.CorpusErrorCode.E_CORPUS_INVALID_SYSTEM_PROMPT), 2)
        self.assertEqual(codes.count(wsl.CorpusErrorCode.E_CORPUS_POOL_LEAKAGE), 2)
        self.assertEqual(codes.count(wsl.CorpusErrorCode.E_CORPUS_NONZERO_TEACHER_CALLS), 3)

        # When require_zero_teacher=False, teacher_calls=1 is permitted (teacher bootstrap waves)
        rep_teacher_allowed = wsl.audit_corpus_rows(
            [self._valid_row(teacher_calls=1)],
            require_zero_teacher=False,
        )
        self.assertTrue(rep_teacher_allowed.passed)

        # File-level error codes: missing, empty, malformed JSON, non-object JSON
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            missing_p = tmp_dir / "does_not_exist.jsonl"
            empty_p = tmp_dir / "empty.jsonl"
            empty_p.write_text("\n   \n", encoding="utf-8")
            corrupt_p = tmp_dir / "corrupt.jsonl"
            corrupt_p.write_text("{not valid json}\n[1, 2, 3]\n", encoding="utf-8")

            file_rep = wsl.audit_corpus_jsonl_invariants([missing_p, empty_p, corrupt_p])
            self.assertFalse(file_rep.passed)
            file_codes = {f.code for f in file_rep.findings}
            self.assertIn(wsl.CorpusErrorCode.E_CORPUS_FILE_MISSING, file_codes)
            self.assertIn(wsl.CorpusErrorCode.E_CORPUS_EMPTY_FILE, file_codes)
            self.assertIn(wsl.CorpusErrorCode.E_CORPUS_INVALID_JSON, file_codes)
            self.assertIn(wsl.CorpusErrorCode.E_CORPUS_ROW_NOT_OBJECT, file_codes)

            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = wsl.main(["audit-corpus", str(corrupt_p)])
            self.assertEqual(rc, 1)

    def test_live_oof36_and_v58_dev_noble_replay_rows(self) -> None:
        oof_rows = nbc.build_oof36_chat_replay_rows()
        v58_rows = nbc.build_v58_dev_noble_replay_rows()
        self.assertEqual(len(oof_rows), 36)
        self.assertGreater(len(v58_rows), 0)

        # In-memory audit (zero teacher calls, non-empty completion, zero VAL/LOCKBOX leakage)
        oof_mem = wsl.audit_corpus_rows(
            oof_rows,
            source_name="oof36_in_memory",
            require_non_empty_completion=True,
            require_zero_teacher=True,
        )
        self.assertTrue(oof_mem.passed, f"OOF_36 invariant violations: {oof_mem.findings}")
        self.assertEqual(oof_mem.rows_checked, 36)

        v58_mem = wsl.audit_corpus_rows(
            v58_rows,
            source_name="v58_dev_noble_in_memory",
            require_non_empty_completion=True,
            require_zero_teacher=True,
        )
        self.assertTrue(v58_mem.passed, f"v58 DEV replay invariant violations: {v58_mem.findings}")
        self.assertEqual(v58_mem.rows_checked, len(v58_rows))

        # Serialized JSONL end-to-end audit + CLI audit-corpus check
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            oof_p = _write_jsonl(tmp_dir / "oof36.jsonl", oof_rows)
            v58_p = _write_jsonl(tmp_dir / "v58_dev_noble.jsonl", v58_rows)

            disk_rep = wsl.audit_corpus_jsonl_invariants(
                [oof_p, v58_p],
                require_non_empty_completion=True,
                require_zero_teacher=True,
            )
            self.assertTrue(disk_rep.passed, f"Disk replay audit failed: {disk_rep.findings}")
            self.assertEqual(disk_rep.rows_checked, len(oof_rows) + len(v58_rows))

            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = wsl.main(["audit-corpus", "--require-zero-teacher", str(oof_p), str(v58_p)])
            self.assertEqual(rc, 0)
            payload = json.loads(buf.getvalue())
            self.assertTrue(payload["passed"])
            self.assertEqual(payload["rows_checked"], len(oof_rows) + len(v58_rows))


if __name__ == "__main__":
    unittest.main(verbosity=2)
