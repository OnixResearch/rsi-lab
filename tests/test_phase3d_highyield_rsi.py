"""Unit, AST-parity, and exact `E_*` red-team tests for Phase-3d (`AGENTS.md §7.2`)."""

from __future__ import annotations

import ast
import inspect
import json
from pathlib import Path
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parent.parent
TOOLS_DIR = REPO_ROOT / "tools" / "nemotron-rsi"
for p in (str(TOOLS_DIR), str(TOOLS_DIR / "lab_bridges"), str(TOOLS_DIR / "weight_editor")):
    if p not in sys.path:
        sys.path.insert(0, p)

import clone_manager as cm  # noqa: E402
import held_out_retention as hor  # noqa: E402
import lab_bridges.env_lockbox_bridge as elb  # noqa: E402
import live_fork_rsi_runner as lfr  # noqa: E402
import lora_trainer as lt  # noqa: E402
import phase3d_stage as p3ds  # noqa: E402
import phase3d_synthesis_tasks as p3d  # noqa: E402
from swarm_comm.noble_ssa_verifier import verify_noble_ssa  # noqa: E402


class TestPhase3dHighYieldRsi(unittest.TestCase):
    def test_368_tasks_unique_valid_oof_disjoint_and_rule_kill_zero(self) -> None:
        splits = {
            "g1": p3d.build_p3d_dev_rsi_g1(96),
            "g2": p3d.build_p3d_dev_rsi_g2(96),
            "grd": p3d.build_p3d_dev_guard(48),
            "evc": p3d.build_p3d_eval_confirm(128),
        }
        all_tasks = [t for lst in splits.values() for t in lst]
        self.assertEqual(len(all_tasks), 368)
        # Verify strictly held-out OOF families never appear in DEV mining splits
        dev_fams = {t.family for t in splits["g1"] + splits["g2"]}
        self.assertTrue(dev_fams.isdisjoint(set(p3d.P3D_OOF_FAMILIES)))
        oof_in_eval = [t for t in splits["evc"] if t.family in set(p3d.P3D_OOF_FAMILIES)]
        self.assertEqual(len(oof_in_eval), 32)

        specs = set()
        alphas = set()
        for t in all_tasks:
            v = verify_noble_ssa(
                t.case.fixed_ssa,
                t.case.spec_fn,
                expected_params=t.num_params,
                public_vectors=t.pub_vecs,
                hidden_vectors=t.hid_vecs,
            )
            self.assertTrue(v.ok, f"{t.task_id}: {v.err_code} {v.detail}")
            specs.add((t.family, t.tier, t.spec_text))
            alphas.add(p3ds._alpha_ssa_sha(t.case.fixed_ssa))
        self.assertEqual(len(specs), 368)
        self.assertEqual(len(alphas), 368)
        for name, lst in splits.items():
            rk = p3d.run_rule_kill_control(lst)
            self.assertEqual(rk["passed"], 0, name)

    def test_single_cap_and_ast_kwarg_parity(self) -> None:
        self.assertEqual(p3d.P3D_UNIFIED_MAX_TOKENS, 768)
        self.assertFalse(p3d.P3D_UNIFIED_ENABLE_THINKING)
        src = (TOOLS_DIR / "phase3d_stage.py").read_text(encoding="utf-8")
        tree = ast.parse(src)
        direct_completes = [
            n.lineno
            for n in ast.walk(tree)
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "complete"
        ]
        self.assertEqual(len(direct_completes), 1, f"Direct client.complete calls: {direct_completes}")
        mod_map = {"lfr": lfr, "elb": elb, "hor": hor}
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id in mod_map:
                self.assertTrue(hasattr(mod_map[node.value.id], node.attr), f"{node.value.id} missing {node.attr}")
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id in mod_map
            ):
                fn = getattr(mod_map[node.func.value.id], node.func.attr)
                sig = inspect.signature(fn)
                if not any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
                    for kw in node.keywords:
                        if kw.arg is not None:
                            self.assertIn(kw.arg, sig.parameters, f"{node.func.value.id}.{node.func.attr} bad kw {kw.arg!r}")

    def test_red_team_gram_cache_exact_error_codes(self) -> None:
        key_a = lt.build_gram_cache_key_dict(
            parent_content_sha256="a" * 64,
            anchor_set_sha256="b" * 64,
            target_names=["m.w"],
            max_anchor_samples=36,
            anchor_max_seq_len=512,
            tokenizer_chat_template_sha256="c" * 64,
        )
        key_b = lt.build_gram_cache_key_dict(
            parent_content_sha256="d" * 64,
            anchor_set_sha256="b" * 64,
            target_names=["m.w"],
            max_anchor_samples=36,
            anchor_max_seq_len=512,
            tokenizer_chat_template_sha256="c" * 64,
        )
        with tempfile.TemporaryDirectory() as td:
            pt = Path(td) / "grams.pt"
            # Missing cache under require_hit -> exact E_GRAM_CACHE_MISS
            with self.assertRaises(lt.TrainerError) as ctx1:
                lt.validate_gram_cache_files(pt, key_a, require_hit=True)
            self.assertEqual(ctx1.exception.code, "E_GRAM_CACHE_MISS")

            # Write valid meta for key_a, validate with key_b -> exact E_GRAM_CACHE_KEY_MISMATCH
            pt.write_bytes(b"stub")
            meta = pt.with_suffix(".meta.json")
            meta.write_text(json.dumps({"key": key_a, "key_sha256": lt.gram_cache_key_sha256(key_a)}), encoding="utf-8")
            hit_ok, _ = lt.validate_gram_cache_files(pt, key_a, require_hit=True)
            self.assertTrue(hit_ok)
            with self.assertRaises(lt.TrainerError) as ctx2:
                lt.validate_gram_cache_files(pt, key_b, require_hit=True)
            self.assertEqual(ctx2.exception.code, "E_GRAM_CACHE_KEY_MISMATCH")

    def test_red_team_cross_family_placebo_and_exact_error_code(self) -> None:
        t_list = p3d.build_p3d_dev_rsi_g2(96)[:16]
        t_by_id = {t.task_id: t for t in t_list}
        recs = [
            {
                "id": f"p3d-g2-{t.task_id}",
                "family": t.family,
                "messages": [
                    {"role": "system", "content": p3d.SOLO_SYNTH_SYSTEM_PROMPT},
                    {"role": "user", "content": t.format_solo_prompt()},
                    {"role": "assistant", "content": t.case.fixed_ssa},
                ],
            }
            for t in t_list
        ]
        deranged, meta = p3ds.build_cross_family_deranged_placebo(recs, task_by_id=t_by_id)
        self.assertEqual(len(deranged), 16)
        self.assertEqual(meta["same_family_rate"], 0.0)
        for orig, new in zip(recs, deranged):
            self.assertNotEqual(orig["family"], new["donor_family"])

        # Single-family input -> exact E_PLACEBO_SAME_FAMILY
        single_fam = [r for r in recs if r["family"] == recs[0]["family"]]
        with self.assertRaises(p3ds.Phase3dError) as ctx:
            p3ds.build_cross_family_deranged_placebo(single_fam, task_by_id=t_by_id)
        self.assertEqual(ctx.exception.code, "E_PLACEBO_SAME_FAMILY")

    def test_clone_manager_does_not_hardlink_train_receipt(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            parent = Path(td) / "parent"
            clone = Path(td) / "clone"
            parent.mkdir()
            (parent / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": {"w": "s1.safetensors"}}), encoding="utf-8"
            )
            (parent / "s1.safetensors").write_bytes(b"\x00" * 16)
            (parent / "train_receipt.json").write_text('{"arm": "parent"}\n', encoding="utf-8")
            (parent / "clone_manifest.json").write_text('{"arm": "parent"}\n', encoding="utf-8")
            cm.fork_checkpoint(parent, clone)
            self.assertTrue((clone / "s1.safetensors").exists())
            self.assertFalse((clone / "train_receipt.json").exists())
            self.assertFalse((clone / "clone_manifest.json").exists())


if __name__ == "__main__":
    unittest.main()
