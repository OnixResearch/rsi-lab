"""Comprehensive unit tests for Nemotron-3.5 surgical weight-space editor & hardlink clone manager.

Runs cleanly on CPU with zero external dependencies (pure Python 3 stdlib), and also
interoperates transparently when NumPy or PyTorch are installed.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import os
import random
import shutil
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

try:
    from . import clone_manager, edit_plan, lora_trainer, pnull_wiseft
except ImportError:
    import clone_manager  # type: ignore[no-redef]
    import edit_plan  # type: ignore[no-redef]
    import lora_trainer  # type: ignore[no-redef]
    import pnull_wiseft  # type: ignore[no-redef]


def _sha256_hex(label: str) -> str:
    return hashlib.sha256(label.encode("utf-8")).hexdigest()


def _rand_matrix(rows: int, cols: int, seed: int, scale: float = 0.5) -> list[list[float]]:
    rng = random.Random(seed)
    return [[rng.uniform(-scale, scale) for _ in range(cols)] for _ in range(rows)]


def _build_synthetic_mini_nemotron_checkpoint(root: Path) -> dict[str, list[list[float]]]:
    """Create a realistic 4-shard synthetic mini-NemotronH BF16 checkpoint.

    Includes Attention (`L=5, 42`), Mamba-2 (`L=44`), MoE shared + routed experts (`L=43`),
    plus strictly frozen tensors (`mtp.*` co-located in a touched shard AND in an untouched shard,
    `backbone.embeddings.weight`, `lm_head.weight`, `backbone.norm_f.weight`, `layers.42.norm.weight`).
    """
    root.mkdir(parents=True, exist_ok=True)
    raw_weights: dict[str, list[list[float]]] = {
        # Shard 1: embeddings + early attn L=5
        "backbone.embeddings.weight": _rand_matrix(32, 16, seed=101, scale=0.4),
        "backbone.layers.5.mixer.q_proj.weight": _rand_matrix(16, 16, seed=102, scale=0.4),
        "backbone.layers.5.mixer.o_proj.weight": _rand_matrix(16, 16, seed=103, scale=0.4),
        # Shard 2: upper attn L=42 + norm + co-located MTP tensor
        "backbone.layers.42.norm.weight": _rand_matrix(1, 16, seed=201, scale=1.0),
        "backbone.layers.42.mixer.o_proj.weight": _rand_matrix(16, 16, seed=202, scale=0.5),
        "mtp.layers.0.mixer.o_proj.weight": _rand_matrix(16, 16, seed=203, scale=0.5),
        # Shard 3: upper MoE L=43 (shared + routed experts 0, 7) + upper Mamba L=44
        "backbone.layers.43.mixer.shared_experts.up_proj.weight": _rand_matrix(24, 16, seed=301, scale=0.4),
        "backbone.layers.43.mixer.shared_experts.down_proj.weight": _rand_matrix(16, 24, seed=302, scale=0.4),
        "backbone.layers.43.mixer.experts.0.up_proj.weight": _rand_matrix(12, 16, seed=303, scale=0.4),
        "backbone.layers.43.mixer.experts.0.down_proj.weight": _rand_matrix(16, 12, seed=304, scale=0.4),
        "backbone.layers.43.mixer.experts.7.up_proj.weight": _rand_matrix(12, 16, seed=305, scale=0.4),
        "backbone.layers.43.mixer.experts.7.down_proj.weight": _rand_matrix(16, 12, seed=306, scale=0.4),
        "backbone.layers.44.mixer.out_proj.weight": _rand_matrix(16, 16, seed=307, scale=0.5),
        "backbone.layers.44.mixer.norm.weight": _rand_matrix(1, 16, seed=308, scale=1.0),
        # Shard 4: final norm, lm_head, and second MTP tensor (untouched shard)
        "backbone.norm_f.weight": _rand_matrix(1, 16, seed=401, scale=1.0),
        "lm_head.weight": _rand_matrix(32, 16, seed=402, scale=0.4),
        "mtp.layers.1.mixer.o_proj.weight": _rand_matrix(16, 16, seed=403, scale=0.5),
    }

    shard_assignment: dict[str, list[str]] = {
        "model-00001-of-00004.safetensors": [
            "backbone.embeddings.weight",
            "backbone.layers.5.mixer.q_proj.weight",
            "backbone.layers.5.mixer.o_proj.weight",
        ],
        "model-00002-of-00004.safetensors": [
            "backbone.layers.42.norm.weight",
            "backbone.layers.42.mixer.o_proj.weight",
            "mtp.layers.0.mixer.o_proj.weight",
        ],
        "model-00003-of-00004.safetensors": [
            "backbone.layers.43.mixer.shared_experts.up_proj.weight",
            "backbone.layers.43.mixer.shared_experts.down_proj.weight",
            "backbone.layers.43.mixer.experts.0.up_proj.weight",
            "backbone.layers.43.mixer.experts.0.down_proj.weight",
            "backbone.layers.43.mixer.experts.7.up_proj.weight",
            "backbone.layers.43.mixer.experts.7.down_proj.weight",
            "backbone.layers.44.mixer.out_proj.weight",
            "backbone.layers.44.mixer.norm.weight",
        ],
        "model-00004-of-00004.safetensors": [
            "backbone.norm_f.weight",
            "lm_head.weight",
            "mtp.layers.1.mixer.o_proj.weight",
        ],
    }

    weight_map: dict[str, str] = {}
    bf16_exact_weights: dict[str, list[list[float]]] = {}
    for shard_name, tensor_names in shard_assignment.items():
        shard_tensors: dict[str, tuple[str, tuple[int, ...], bytes]] = {}
        for tname in tensor_names:
            mat = raw_weights[tname]
            shape = (len(mat), len(mat[0]))
            raw_bytes = clone_manager.encode_bf16_tensor_bytes(mat, shape)
            shard_tensors[tname] = ("BF16", shape, raw_bytes)
            bf16_exact_weights[tname] = clone_manager.decode_bf16_tensor_2d(raw_bytes, shape)
            weight_map[tname] = shard_name
        clone_manager.write_safetensors_atomic(
            root / shard_name, shard_tensors, metadata={"format": "pt", "arch": "NemotronHForCausalLM"}
        )

    index_obj = {"metadata": {"total_size": 0}, "weight_map": weight_map}
    (root / "model.safetensors.index.json").write_text(
        json.dumps(index_obj, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (root / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["NemotronHForCausalLM"],
                "hybrid_override_pattern": edit_plan.HYBRID_OVERRIDE_PATTERN,
                "num_hidden_layers": 52,
                "hidden_size": 16,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    (root / "tokenizer.json").write_text('{"version":"1.0"}\n', encoding="utf-8")
    return bf16_exact_weights


class TestNemotronArchitectureAndEditPlan(unittest.TestCase):
    def test_exact_52_layer_hybrid_layout(self) -> None:
        self.assertEqual(edit_plan.NUM_LAYERS, 52)
        self.assertEqual(edit_plan.ATTN_LAYERS, (5, 12, 19, 26, 33, 42))
        self.assertEqual(len(edit_plan.MAMBA_LAYERS), 23)
        self.assertEqual(len(edit_plan.MOE_LAYERS), 23)
        all_layers = set(edit_plan.ATTN_LAYERS) | set(edit_plan.MAMBA_LAYERS) | set(edit_plan.MOE_LAYERS)
        self.assertEqual(all_layers, set(range(52)))
        self.assertEqual(edit_plan.layer_kind(42), "attn")
        self.assertEqual(edit_plan.layer_kind(44), "mamba")
        self.assertEqual(edit_plan.layer_kind(43), "moe")

    def test_all_six_presets_validate_and_roundtrip(self) -> None:
        p_sha = _sha256_hex("parent-nemotron-3.5-g0")
        d_sha = _sha256_hex("noble-ssa0-dev-repairs-g0")
        a_sha = _sha256_hex("generic-chat-anchors-72")

        for preset in edit_plan.VALID_TARGET_PRESETS:
            plan = edit_plan.build_preset_plan(
                plan_id=f"nemotron-noble-ssa0-{preset}",
                target_preset=preset,
                parent_model_sha256=p_sha,
                dataset_sha256=d_sha,
                anchor_set_sha256=a_sha,
                notes="Autonomous noble-ssa/0 consolidation edit",
            )
            self.assertEqual(plan.merge_scale, 0.5)
            self.assertEqual(plan.pnull_energy_keep, 0.90)
            self.assertEqual(plan.pnull_max_rows, 16)
            targets = edit_plan.validate_edit_plan(plan)
            self.assertGreater(len(targets), 0)

            # JSON round-trip preserves exact SHA-256
            reloaded = edit_plan.EditPlan.from_dict(json.loads(plan.to_json()))
            self.assertEqual(reloaded.sha256(), plan.sha256())

        # Glob pattern & integer routed_expert_ids keys resolve cleanly
        glob_plan = edit_plan.EditPlan(
            plan_id="nemotron-noble-ssa0-glob",
            parent_model_sha256=p_sha,
            target_preset="hybrid_surgical",
            layer_indices=[42, 43, 44],
            target_tensor_patterns=[
                "backbone.layers.*.mixer.o_proj.weight",
                "backbone.layers.*.mixer.out_proj.weight",
                "backbone.layers.{L}.mixer.experts.{E}.down_proj.weight",
            ],
            routed_expert_ids={43: [7, 0]},  # type: ignore[dict-item]
            dataset_sha256=d_sha,
            anchor_set_sha256=a_sha,
        )
        self.assertEqual(
            edit_plan.validate_edit_plan(glob_plan),
            [
                "backbone.layers.42.mixer.o_proj.weight",
                "backbone.layers.43.mixer.experts.0.down_proj.weight",
                "backbone.layers.43.mixer.experts.7.down_proj.weight",
                "backbone.layers.44.mixer.out_proj.weight",
            ],
        )

    def test_frozen_tensors_hard_rejected_with_exact_error_code(self) -> None:
        frozen_candidates = [
            "mtp.layers.0.mixer.o_proj.weight",
            "mtp.layers.1.norm.weight",
            "backbone.embeddings.weight",
            "lm_head.weight",
            "backbone.norm_f.weight",
            "backbone.layers.42.norm.weight",
            "backbone.layers.44.mixer.norm.weight",
            "backbone.layers.44.mixer.A_log",
            "backbone.layers.44.mixer.D",
            "backbone.layers.44.mixer.conv1d.weight",
            "backbone.layers.43.mixer.gate.e_score_correction_bias",
            "backbone.layers.43.mixer.gate.weight",
            "backbone.layers.*.mixer.*",
        ]
        for bad_target in frozen_candidates:
            with self.subTest(bad_target=bad_target):
                plan = edit_plan.EditPlan(
                    plan_id="redteam-frozen",
                    parent_model_sha256=_sha256_hex("parent"),
                    target_preset="hybrid_surgical",
                    layer_indices=[42, 43, 44],
                    target_tensor_patterns=[bad_target],
                    dataset_sha256=_sha256_hex("ds"),
                    anchor_set_sha256=_sha256_hex("anc"),
                )
                with self.assertRaises(edit_plan.EditPlanValidationError) as ctx:
                    edit_plan.validate_edit_plan(plan)
                self.assertEqual(ctx.exception.code, "E_FROZEN_TENSOR")

    def test_unsafe_caps_and_schema_violations_rejected(self) -> None:
        base_kwargs = dict(
            plan_id="nemotron-noble-ssa0-safety",
            parent_model_sha256=_sha256_hex("parent"),
            target_preset="attn_o_proj",
            layer_indices=[42],
            target_tensor_patterns=["backbone.layers.{L}.mixer.o_proj.weight"],
            dataset_sha256=_sha256_hex("ds"),
            anchor_set_sha256=_sha256_hex("anc"),
        )

        # Unsafe merge_scale > 1.0 or <= 0.0
        for bad_scale in (1.01, 2.0, 0.0, -0.5, float("nan"), float("inf")):
            p = edit_plan.EditPlan(**base_kwargs, merge_scale=bad_scale)
            with self.assertRaises(edit_plan.EditPlanValidationError) as ctx:
                edit_plan.validate_edit_plan(p)
            self.assertEqual(ctx.exception.code, "E_UNSAFE_MERGE_SCALE")

        # Unsafe Frobenius budget
        p_frob = edit_plan.EditPlan(**base_kwargs, max_delta_frob_budget=25.0)
        with self.assertRaises(edit_plan.EditPlanValidationError) as ctx:
            edit_plan.validate_edit_plan(p_frob)
        self.assertEqual(ctx.exception.code, "E_EXCEEDS_FROB_BUDGET")

        # Unsafe relative drift cap
        p_drift = edit_plan.EditPlan(**base_kwargs, max_rel_param_drift=0.50)
        with self.assertRaises(edit_plan.EditPlanValidationError) as ctx:
            edit_plan.validate_edit_plan(p_drift)
        self.assertEqual(ctx.exception.code, "E_EXCEEDS_REL_DRIFT")

        # Layer type mismatch (Mamba layer 44 in attn_o_proj)
        p_mismatch = edit_plan.EditPlan(
            **{**base_kwargs, "layer_indices": [44]}
        )
        with self.assertRaises(edit_plan.EditPlanValidationError) as ctx:
            edit_plan.validate_edit_plan(p_mismatch)
        self.assertEqual(ctx.exception.code, "E_LAYER_TYPE_MISMATCH")

        # Out-of-range expert id 128
        p_exp = edit_plan.EditPlan(
            plan_id="bad-expert",
            parent_model_sha256=_sha256_hex("parent"),
            target_preset="routed_experts_topk",
            layer_indices=[43],
            target_tensor_patterns=["backbone.layers.{L}.mixer.experts.{E}.down_proj.weight"],
            routed_expert_ids={"43": [0, 128]},
            dataset_sha256=_sha256_hex("ds"),
            anchor_set_sha256=_sha256_hex("anc"),
        )
        with self.assertRaises(edit_plan.EditPlanValidationError) as ctx:
            edit_plan.validate_edit_plan(p_exp)
        self.assertEqual(ctx.exception.code, "E_INVALID_EXPERT_ID")

        # Wildcard over all 128 experts forbidden
        p_wild = edit_plan.EditPlan(
            plan_id="wild-expert",
            parent_model_sha256=_sha256_hex("parent"),
            target_preset="routed_experts_topk",
            layer_indices=[43],
            target_tensor_patterns=["backbone.layers.{L}.mixer.experts.*.down_proj.weight"],
            routed_expert_ids={"43": [0]},
            dataset_sha256=_sha256_hex("ds"),
            anchor_set_sha256=_sha256_hex("anc"),
        )
        with self.assertRaises(edit_plan.EditPlanValidationError) as ctx:
            edit_plan.validate_edit_plan(p_wild)
        self.assertEqual(ctx.exception.code, "E_INVALID_EXPERT_ID")


class TestPNullAndWiseFT(unittest.TestCase):
    def test_bf16_rne_rounding_and_bytes_roundtrip(self) -> None:
        # Exact representable values
        for v in (0.0, -0.0, 1.0, -1.0, 0.5, 1.5, 256.0, -0.0078125):
            u16 = pnull_wiseft.float_to_bf16_u16(v)
            self.assertEqual(pnull_wiseft.bf16_u16_to_float(u16), v)

        # Ties-to-even check: 1.0 is 0x3F80 (even), next representable is 1.0078125 (0x3F81, odd).
        # Midpoint 1.00390625 should round to even (0x3F80 -> 1.0).
        self.assertEqual(pnull_wiseft.float_to_bf16_u16(1.0 + 2.0 ** -8), 0x3F80)
        # Midpoint between 0x3F81 (odd) and 0x3F82 (even) should round UP to 0x3F82.
        self.assertEqual(pnull_wiseft.float_to_bf16_u16(1.0 + 3.0 * (2.0 ** -8)), 0x3F82)

        # NaN and Inf
        self.assertTrue(math.isnan(pnull_wiseft.bf16_u16_to_float(pnull_wiseft.float_to_bf16_u16(float("nan")))))
        self.assertTrue(math.isinf(pnull_wiseft.bf16_u16_to_float(pnull_wiseft.float_to_bf16_u16(float("inf")))))

        # Bulk byte round-trip
        vals = [pnull_wiseft.cast_bf16_scalar(x) for x in (-3.25, -0.125, 0.0, 0.25, 1.75, 42.0)]
        raw = pnull_wiseft.floats_to_bf16_bytes(vals)
        self.assertEqual(len(raw), len(vals) * 2)
        self.assertEqual(pnull_wiseft.bf16_bytes_to_floats(raw), vals)

    def test_pnull_orthogonality_and_gram_equivalence(self) -> None:
        # Build rank-4 synthetic anchor activations embedded in R^16 (N=10 < d_in=16 and N=28 > d_in=16).
        rng = random.Random(2026)
        d_in = 16
        d_out = 12
        latent_dirs = _rand_matrix(4, d_in, seed=77, scale=1.0)

        for n_samples in (10, 28):
            with self.subTest(n_samples=n_samples):
                coeffs = [[rng.gauss(0.0, 1.0) for _ in range(4)] for _ in range(n_samples)]
                activations = [
                    [
                        sum(coeffs[i][r] * latent_dirs[r][c] for r in range(4))
                        + rng.gauss(0.0, 1e-4)
                        for c in range(d_in)
                    ]
                    for i in range(n_samples)
                ]

                pca = pnull_wiseft.build_pca_basis(
                    activations, max_rows=16, energy_keep=0.999999, backend="pure"
                )
                self.assertGreaterEqual(pca.rank, 4)
                self.assertLessEqual(pca.max_orthonormality_err, 1e-12)
                self.assertGreaterEqual(pca.retained_energy / pca.total_energy, 0.999)

                # Equivalent Gram matrix G = A^T A must produce identical projection
                gram = [
                    [sum(activations[n][i] * activations[n][j] for n in range(n_samples)) for j in range(d_in)]
                    for i in range(d_in)
                ]
                pca_gram = pnull_wiseft.build_pca_basis_from_gram(
                    gram, max_rows=16, energy_keep=0.999999, backend="pure"
                )
                self.assertEqual(pca_gram.rank, pca.rank)
                for s1, s2 in zip(pca.singular_values, pca_gram.singular_values):
                    self.assertAlmostEqual(s1, s2, places=8)

                delta_w = _rand_matrix(d_out, d_in, seed=99, scale=0.3)
                proj_a = pnull_wiseft.project_delta_right_nullspace(delta_w, pca, backend="pure")
                proj_g = pnull_wiseft.project_delta_right_nullspace(delta_w, pca_gram, backend="pure")

                # Check ΔW_proj @ B^T == 0 (< 1e-12, far tighter than < 1e-5 bar)
                max_ortho = 0.0
                for row in proj_a:
                    for b_row in pca.basis:
                        max_ortho = max(max_ortho, abs(sum(x * y for x, y in zip(row, b_row))))
                self.assertLess(max_ortho, 1e-12)

                # Both direct SVD and Gram paths produce identical projected ΔW
                max_diff = max(
                    abs(proj_a[r][c] - proj_g[r][c]) for r in range(d_out) for c in range(d_in)
                )
                self.assertLess(max_diff, 1e-10)

                # Idempotence: P_null(P_null(ΔW)) == P_null(ΔW)
                proj_twice = pnull_wiseft.project_delta_right_nullspace(proj_a, pca, backend="pure")
                max_idem = max(
                    abs(proj_a[r][c] - proj_twice[r][c]) for r in range(d_out) for c in range(d_in)
                )
                self.assertLess(max_idem, 1e-12)

    def test_wiseft_half_scale_halves_norm_and_enforces_budgets(self) -> None:
        w_base = _rand_matrix(16, 16, seed=11, scale=0.5)
        delta_w = _rand_matrix(16, 16, seed=22, scale=0.08)
        anchors = _rand_matrix(6, 16, seed=33, scale=1.0)
        pca = pnull_wiseft.build_pca_basis(anchors, max_rows=4, energy_keep=0.90, backend="pure")

        _, stats_full = pnull_wiseft.wiseft_merge_bf16(
            w_base, delta_w, pca, merge_scale=1.0, tensor_name="t", backend="pure"
        )
        _, stats_half = pnull_wiseft.wiseft_merge_bf16(
            w_base, delta_w, pca, merge_scale=0.5, tensor_name="t", backend="pure"
        )

        # Pre-cast scaled norm is exact 0.5x
        self.assertAlmostEqual(
            stats_half.pre_cast_scaled_frob, 0.5 * stats_full.pre_cast_scaled_frob, places=12
        )
        # Realized BF16 delta Frobenius norm halves within BF16 rounding tolerance
        ratio = stats_half.delta_frob / stats_full.delta_frob
        self.assertGreater(ratio, 0.48)
        self.assertLess(ratio, 0.52)
        self.assertLess(stats_half.max_abs_ortho_err, 1e-12)
        self.assertGreater(stats_half.changed_bf16_count, 0)
        self.assertGreater(stats_half.retained_energy_frac, 0.0)
        self.assertLess(stats_half.retained_energy_frac, 1.0)

        # Budget enforcement fails closed
        with self.assertRaises(pnull_wiseft.SafetyBudgetError) as ctx:
            pnull_wiseft.wiseft_merge_bf16(
                w_base, delta_w, pca, merge_scale=0.5, max_delta_frob=1e-4, backend="pure"
            )
        self.assertEqual(ctx.exception.code, "E_EXCEEDS_FROB_BUDGET")

        with self.assertRaises(pnull_wiseft.SafetyBudgetError) as ctx2:
            pnull_wiseft.wiseft_merge_bf16(
                w_base, delta_w, pca, merge_scale=1.2, backend="pure"
            )
        self.assertEqual(ctx2.exception.code, "E_UNSAFE_MERGE_SCALE")


class TestCloneManagerSyntheticNemotronShards(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="nemotron_we_test_"))
        self.parent_dir = self.tmp / "parent_g0"
        self.clone_dir = self.tmp / "clone_g1"
        self.parent_weights = _build_synthetic_mini_nemotron_checkpoint(self.parent_dir)

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_pure_python_bf16_safetensors_roundtrip(self) -> None:
        shard2 = self.parent_dir / "model-00002-of-00004.safetensors"
        header, _ = clone_manager.read_safetensors_header(shard2)
        self.assertIn("backbone.layers.42.mixer.o_proj.weight", header)
        self.assertIn("mtp.layers.0.mixer.o_proj.weight", header)

        dtype, shape, raw = clone_manager.read_safetensors_tensor_bytes(
            shard2, "backbone.layers.42.mixer.o_proj.weight"
        )
        self.assertEqual(dtype, "BF16")
        self.assertEqual(shape, (16, 16))
        decoded = clone_manager.decode_bf16_tensor_2d(raw, (16, 16))
        self.assertEqual(decoded, self.parent_weights["backbone.layers.42.mixer.o_proj.weight"])
        re_encoded = clone_manager.encode_bf16_tensor_bytes(decoded, (16, 16))
        self.assertEqual(re_encoded, raw)

    def test_hardlink_fork_isolation_wiseft_apply_verify_and_rollback(self) -> None:
        # 1. Fork checkpoint via zero-copy hardlinks
        rcpt = clone_manager.fork_checkpoint(self.parent_dir, self.clone_dir)
        self.assertEqual(len(rcpt.hardlinked_shards), 4)
        self.assertLess(rcpt.elapsed_ms, 500.0)
        for s in rcpt.hardlinked_shards:
            self.assertEqual(
                (self.parent_dir / s).stat().st_ino,
                (self.clone_dir / s).stat().st_ino,
            )

        # 2. Build a hybrid_surgical EditPlan targeting L=42 o_proj + L=43 expert 7 down_proj + L=44 out_proj
        # (touches shards 2 and 3 ONLY; shards 1 and 4 stay zero-copy hardlinked!)
        plan = edit_plan.EditPlan(
            plan_id="nemotron-noble-ssa0-g0-to-g1",
            parent_model_sha256=_sha256_hex("parent-g0"),
            target_preset="hybrid_surgical",
            layer_indices=[42, 43, 44],
            target_tensor_patterns=[
                "backbone.layers.42.mixer.o_proj.weight",
                "backbone.layers.43.mixer.experts.{E}.down_proj.weight",
                "backbone.layers.44.mixer.out_proj.weight",
            ],
            routed_expert_ids={"43": [7]},
            merge_scale=0.5,
            pnull_energy_keep=0.90,
            pnull_max_rows=4,
            max_delta_frob_budget=2.0,
            max_rel_param_drift=0.20,
            dataset_sha256=_sha256_hex("noble-ssa0-dev"),
            anchor_set_sha256=_sha256_hex("chat-anchors"),
        )
        resolved = edit_plan.validate_edit_plan(plan)
        self.assertEqual(
            resolved,
            [
                "backbone.layers.42.mixer.o_proj.weight",
                "backbone.layers.43.mixer.experts.7.down_proj.weight",
                "backbone.layers.44.mixer.out_proj.weight",
            ],
        )

        # Record parent pre-edit SHA-256s & inodes across ALL 4 shards
        all_shards = [f"model-0000{i}-of-00004.safetensors" for i in range(1, 5)]
        pre_parent_shas = {s: clone_manager.sha256_file(self.parent_dir / s) for s in all_shards}
        pre_parent_inos = {s: (self.parent_dir / s).stat().st_ino for s in all_shards}

        # 3. Compute P_null + WiSE-FT 0.5 edits for all 3 target tensors
        edited_tensors: dict[str, list[list[float]]] = {}
        stats_list: list[pnull_wiseft.MergeStats] = []
        for idx, tname in enumerate(resolved):
            w_base = self.parent_weights[tname]
            d_out, d_in = len(w_base), len(w_base[0])
            anchors = _rand_matrix(8, d_in, seed=500 + idx, scale=1.0)
            basis = pnull_wiseft.build_pca_basis(anchors, max_rows=4, energy_keep=0.90, backend="pure")
            delta_w = _rand_matrix(d_out, d_in, seed=600 + idx, scale=0.05)
            w_new, m_stats = pnull_wiseft.wiseft_merge_bf16(
                w_base,
                delta_w,
                basis,
                merge_scale=plan.merge_scale,
                tensor_name=tname,
                backend="pure",
            )
            edited_tensors[tname] = w_new
            stats_list.append(m_stats)

        compiler_summary = pnull_wiseft.summarize_and_check_budgets(
            stats_list,
            max_delta_frob_budget=plan.max_delta_frob_budget,
            max_rel_param_drift=plan.max_rel_param_drift,
        )

        # 4. Apply atomic COW shard edits
        manifest = clone_manager.apply_shard_edits(
            self.parent_dir,
            self.clone_dir,
            edited_tensors,
            plan,
            frob_stats=compiler_summary,
            verify_parent=True,
        )

        # Only shards 2 and 3 were rewritten; shards 1 and 4 remain zero-copy hardlinked!
        self.assertEqual(
            manifest["edited_shards"],
            ["model-00002-of-00004.safetensors", "model-00003-of-00004.safetensors"],
        )
        self.assertEqual(
            manifest["untouched_hardlinked_shards"],
            ["model-00001-of-00004.safetensors", "model-00004-of-00004.safetensors"],
        )
        self.assertTrue(manifest["parent_untouched"])
        self.assertTrue(manifest["mtp_untouched"])
        self.assertEqual(manifest["mtp_colocated_tensors_verified"], 1)
        self.assertTrue(manifest["frozen_tensors_untouched"])

        # Verify parent 100% untouched (all 4 shards: exact inode & exact SHA-256)
        for s in all_shards:
            self.assertEqual((self.parent_dir / s).stat().st_ino, pre_parent_inos[s])
            self.assertEqual(clone_manager.sha256_file(self.parent_dir / s), pre_parent_shas[s])

        # Verify untouched shards share inode; touched shards broke hardlink
        for s in manifest["untouched_hardlinked_shards"]:
            self.assertEqual((self.clone_dir / s).stat().st_ino, pre_parent_inos[s])
        for s in manifest["edited_shards"]:
            self.assertNotEqual((self.clone_dir / s).stat().st_ino, pre_parent_inos[s])
            self.assertNotEqual(clone_manager.sha256_file(self.clone_dir / s), pre_parent_shas[s])

        # Verify edited tensor bytes in clone match exact WiSE-FT result, while parent retains original!
        _, shape42, c_raw42 = clone_manager.read_safetensors_tensor_bytes(
            self.clone_dir / "model-00002-of-00004.safetensors",
            "backbone.layers.42.mixer.o_proj.weight",
        )
        _, _, p_raw42 = clone_manager.read_safetensors_tensor_bytes(
            self.parent_dir / "model-00002-of-00004.safetensors",
            "backbone.layers.42.mixer.o_proj.weight",
        )
        self.assertEqual(
            clone_manager.decode_bf16_tensor_2d(c_raw42, (16, 16)),
            edited_tensors["backbone.layers.42.mixer.o_proj.weight"],
        )
        self.assertEqual(
            clone_manager.decode_bf16_tensor_2d(p_raw42, (16, 16)),
            self.parent_weights["backbone.layers.42.mixer.o_proj.weight"],
        )
        self.assertEqual(shape42, (16, 16))

        # Verify co-located MTP tensor in touched shard 2 is bit-identical to parent!
        _, _, p_mtp = clone_manager.read_safetensors_tensor_bytes(
            self.parent_dir / "model-00002-of-00004.safetensors", "mtp.layers.0.mixer.o_proj.weight"
        )
        _, _, c_mtp = clone_manager.read_safetensors_tensor_bytes(
            self.clone_dir / "model-00002-of-00004.safetensors", "mtp.layers.0.mixer.o_proj.weight"
        )
        self.assertEqual(p_mtp, c_mtp)

        # Verify manifest verifier passes
        ver = clone_manager.verify_clone_manifest(self.clone_dir, self.parent_dir)
        self.assertEqual(ver["status"], "VERIFIED")

        # Tampering with clone shard triggers E_SHARD_HASH_MISMATCH
        with open(self.clone_dir / "model-00002-of-00004.safetensors", "ab") as fh:
            fh.write(b"\x00")
        with self.assertRaises(clone_manager.CloneManagerError) as ctx_tamper:
            clone_manager.verify_clone_manifest(self.clone_dir, self.parent_dir)
        self.assertEqual(ctx_tamper.exception.code, "E_SHARD_HASH_MISMATCH")

        # 5. Rollback clone cleanly; parent remains 100% intact
        with self.assertRaises(clone_manager.CloneManagerError) as ctx_self:
            clone_manager.rollback_clone(self.parent_dir, self.parent_dir)
        self.assertEqual(ctx_self.exception.code, "E_UNSAFE_ROLLBACK")

        rb = clone_manager.rollback_clone(self.clone_dir, self.parent_dir)
        self.assertTrue(rb["clone_removed"])
        self.assertTrue(rb["parent_intact"])
        self.assertFalse(self.clone_dir.exists())
        for s in all_shards:
            self.assertEqual(clone_manager.sha256_file(self.parent_dir / s), pre_parent_shas[s])

    def test_apply_rejects_unauthorized_frozen_and_overbudget_edits(self) -> None:
        plan = edit_plan.EditPlan(
            plan_id="strict-single-target",
            parent_model_sha256=_sha256_hex("parent"),
            target_preset="attn_o_proj",
            layer_indices=[42],
            target_tensor_patterns=["backbone.layers.42.mixer.o_proj.weight"],
            max_delta_frob_budget=0.20,
            max_rel_param_drift=0.05,
            dataset_sha256=_sha256_hex("ds"),
            anchor_set_sha256=_sha256_hex("anc"),
        )

        # Frozen tensor injected directly into edited_tensors_by_name
        with self.assertRaises(edit_plan.EditPlanValidationError) as ctx_f:
            clone_manager.apply_shard_edits(
                self.parent_dir,
                self.tmp / "clone_frozen",
                {"mtp.layers.0.mixer.o_proj.weight": _rand_matrix(16, 16, seed=1)},
                plan,
            )
        self.assertEqual(ctx_f.exception.code, "E_FROZEN_TENSOR")
        self.assertFalse((self.tmp / "clone_frozen").exists())

        # Valid tensor NOT authorized by plan (L=5 not in layer_indices=[42])
        with self.assertRaises(edit_plan.EditPlanValidationError) as ctx_u:
            clone_manager.apply_shard_edits(
                self.parent_dir,
                self.tmp / "clone_unauth",
                {"backbone.layers.5.mixer.o_proj.weight": _rand_matrix(16, 16, seed=2)},
                plan,
            )
        self.assertEqual(ctx_u.exception.code, "E_UNAUTHORIZED_TENSOR")
        self.assertFalse((self.tmp / "clone_unauth").exists())

        # Over-budget weight delta rejected BEFORE writing clone
        huge_w = [[v + 10.0 for v in row] for row in self.parent_weights["backbone.layers.42.mixer.o_proj.weight"]]
        with self.assertRaises(pnull_wiseft.SafetyBudgetError) as ctx_b:
            clone_manager.apply_shard_edits(
                self.parent_dir,
                self.tmp / "clone_overbudget",
                {"backbone.layers.42.mixer.o_proj.weight": huge_w},
                plan,
            )
        self.assertEqual(ctx_b.exception.code, "E_EXCEEDS_REL_DRIFT")
        self.assertFalse((self.tmp / "clone_overbudget").exists())


class TestLoraTrainerCPUHelpers(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="nemotron_lora_test_"))
        self.parent_dir = self.tmp / "parent_g0"
        _build_synthetic_mini_nemotron_checkpoint(self.parent_dir)

        self.dataset_path = self.tmp / "noble_ssa0_dev.jsonl"
        self.dataset_path.write_text(
            json.dumps(
                {
                    "prompt": "Synthesize noble-ssa/0 function computing (a * 5) ^ b:",
                    "completion": "fn f(%a: i64, %b: i64) -> i64 {\n  %t0 = i64.mul %a, 5\n  %t1 = i64.xor %t0, %b\n  ret %t1\n}",
                }
            )
            + "\n",
            encoding="utf-8",
        )
        self.anchor_path = self.tmp / "chat_anchors.jsonl"
        self.anchor_path.write_text(
            json.dumps({"text": "Explain how binary search maintains its loop invariant."}) + "\n",
            encoding="utf-8",
        )

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_completion_only_mask_and_cosine_lr(self) -> None:
        inp, lbl = lora_trainer.build_completion_only_labels(
            prompt_ids=[10, 11, 12, 13],
            completion_ids=[20, 21, 22],
            max_seq_len=16,
            eos_token_id=2,
        )
        self.assertEqual(inp, [10, 11, 12, 13, 20, 21, 22, 2])
        self.assertEqual(lbl, [-100, -100, -100, -100, 20, 21, 22, 2])

        # Long prompt trims from left while keeping completion 100% intact
        inp2, lbl2 = lora_trainer.build_completion_only_labels(
            prompt_ids=[1, 2, 3, 4, 5, 6],
            completion_ids=[90, 91],
            max_seq_len=5,
            eos_token_id=99,
        )
        self.assertEqual(inp2, [5, 6, 90, 91, 99])
        self.assertEqual(lbl2, [-100, -100, 90, 91, 99])

        # Cosine schedule with warmup
        self.assertAlmostEqual(lora_trainer.cosine_lr_multiplier(0, 10, warmup_steps=2, min_lr_ratio=0.1), 0.5)
        self.assertAlmostEqual(lora_trainer.cosine_lr_multiplier(1, 10, warmup_steps=2, min_lr_ratio=0.1), 1.0)
        self.assertAlmostEqual(lora_trainer.cosine_lr_multiplier(2, 10, warmup_steps=2, min_lr_ratio=0.1), 1.0)
        self.assertAlmostEqual(lora_trainer.cosine_lr_multiplier(10, 10, warmup_steps=2, min_lr_ratio=0.1), 0.1)

    def test_multiturn_chat_supervises_all_assistant_turns_and_masks_prompts(self) -> None:
        # Mock ChatML / Nemotron tokenizer with word/char-deterministic vocabulary and special tokens.
        class _MockChatTokenizer:
            def __init__(self, *, think_on_gen_only: bool = False) -> None:
                self.eos_token_id = 2
                self.think_on_gen_only = think_on_gen_only
                self._specials = {
                    "<|im_start|>": 1,
                    "<|im_end|>": 2,
                    "<think>": 3,
                    "</think>": 4,
                    "\n": 5,
                }
                self._vocab: dict[str, int] = dict(self._specials)
                self._rev: dict[int, str] = {v: k for k, v in self._specials.items()}
                self._next_id = 10

            def _tok_id(self, tok: str) -> int:
                if tok not in self._vocab:
                    self._vocab[tok] = self._next_id
                    self._rev[self._next_id] = tok
                    self._next_id += 1
                return self._vocab[tok]

            def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
                del add_special_tokens
                ids: list[int] = []
                i = 0
                n = len(text)
                specials = ("<|im_start|>", "<|im_end|>", "<think>", "</think>", "\n")
                while i < n:
                    matched = None
                    for sp in specials:
                        if text.startswith(sp, i):
                            matched = sp
                            break
                    if matched is not None:
                        ids.append(self._specials[matched])
                        i += len(matched)
                    else:
                        ids.append(self._tok_id(text[i]))
                        i += 1
                return ids

            def decode(self, ids: list[int]) -> str:
                return "".join(self._rev[t] for t in ids)

            def apply_chat_template(
                self,
                messages: list[dict[str, str]],
                tokenize: bool = False,
                add_generation_prompt: bool = False,
                enable_thinking: bool = True,
            ) -> str:
                assert not tokenize
                out: list[str] = []
                for m in messages:
                    out.append(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n")
                if add_generation_prompt:
                    if not enable_thinking and self.think_on_gen_only:
                        out.append("<|im_start|>assistant\n<think></think>")
                    else:
                        out.append("<|im_start|>assistant\n")
                return "".join(out)

        # Realistic 6-turn Track-A NWSP-1 conversation (CLAIM -> DIAG -> COUNTEREXAMPLE -> PATCH_HINT -> VERIFY_HASH -> VERDICT).
        asst_turns = [
            '{"v":1,"op":"CLAIM","role":"scout","task":"t0","scope":"a.nssa","nonce":"n0"}',
            '{"v":1,"op":"DIAG","role":"verifier","task":"t0","err":"E_SSA_PUBLIC_FAIL","test_idx":0,"cause":"sub","summary":"bad"}',
            '{"v":1,"op":"COUNTEREXAMPLE","role":"verifier","task":"t0","input":"(1,2)","expected":"4","actual":"-4"}',
            '{"v":1,"op":"PATCH_HINT","role":"patcher","task":"t0","target":"%out","action":"replace","old":"sub %c","new":"sub %t"}',
            '{"v":1,"op":"VERIFY_HASH","role":"verifier","task":"t0","passed":true,"sha256":"' + ("a" * 64) + '","hidden_ok":true}',
            '{"v":1,"op":"VERDICT","role":"coordinator","task":"t0","decision":"PROMOTE","reason":"SSA_PASS"}',
        ]
        user_turns = [
            "USER_HOP_0_CLAIM_PROMPT",
            "USER_HOP_1_DIAG_PROMPT",
            "USER_HOP_2_CEX_PROMPT",
            "USER_HOP_3_PATCH_PROMPT",
            "USER_HOP_4_VERIFY_PROMPT",
            "USER_HOP_5_VERDICT_PROMPT",
        ]
        messages: list[dict[str, str]] = [{"role": "system", "content": "SYS_NWSP1_RULE"}]
        for u, a in zip(user_turns, asst_turns):
            messages.append({"role": "user", "content": u})
            messages.append({"role": "assistant", "content": a})

        for think_mode in (False, True):
            with self.subTest(think_on_gen_only=think_mode):
                tok = _MockChatTokenizer(think_on_gen_only=think_mode)
                inp, lbl = lora_trainer._tokenize_train_record(tok, {"messages": messages}, max_seq_len=2048)
                self.assertEqual(len(inp), len(lbl))

                # Extract contiguous supervised spans (where lbl != -100).
                sup_spans: list[str] = []
                unsup_chunks: list[str] = []
                cur: list[int] = []
                cur_sup: bool | None = None
                for tid, lid in zip(inp, lbl):
                    is_sup = lid != lora_trainer.IGNORE_INDEX
                    if is_sup:
                        self.assertEqual(lid, tid)
                    if cur_sup is None or is_sup == cur_sup:
                        cur.append(tid)
                        cur_sup = is_sup
                    else:
                        decoded = tok.decode(cur)
                        if cur_sup:
                            sup_spans.append(decoded)
                        else:
                            unsup_chunks.append(decoded)
                        cur = [tid]
                        cur_sup = is_sup
                if cur:
                    decoded = tok.decode(cur)
                    if cur_sup:
                        sup_spans.append(decoded)
                    else:
                        unsup_chunks.append(decoded)

                # ALL 6 assistant turns MUST be supervised (each with content + <|im_end|> EOS)!
                self.assertEqual(len(sup_spans), 6)
                for expected_asst, actual_sup in zip(asst_turns, sup_spans):
                    self.assertEqual(actual_sup, expected_asst + "<|im_end|>")

                # ALL system, user, and assistant-header tokens MUST be strictly masked to -100!
                full_unsup = "".join(unsup_chunks)
                self.assertIn("SYS_NWSP1_RULE", full_unsup)
                for u in user_turns:
                    self.assertIn(u, full_unsup)
                full_sup = "".join(sup_spans)
                self.assertNotIn("SYS_NWSP1_RULE", full_sup)
                self.assertNotIn("<|im_start|>", full_sup)
                self.assertNotIn("<think>", full_sup)
                for u in user_turns:
                    self.assertNotIn(u, full_sup)

                # Single-turn parity check (enable_thinking=False preserved verbatim).
                single_rec = {
                    "messages": [
                        {"role": "system", "content": "SYS_SINGLE"},
                        {"role": "user", "content": "USER_SINGLE"},
                        {"role": "assistant", "content": asst_turns[0]},
                    ]
                }
                s_inp, s_lbl = lora_trainer._tokenize_train_record(tok, single_rec, max_seq_len=512)
                sup_only = tok.decode([t for t, l in zip(s_inp, s_lbl) if l != lora_trainer.IGNORE_INDEX])
                unsup_only = tok.decode([t for t, l in zip(s_inp, s_lbl) if l == lora_trainer.IGNORE_INDEX])
                self.assertEqual(sup_only, asst_turns[0] + "<|im_end|>")
                self.assertIn("SYS_SINGLE", unsup_only)
                self.assertIn("USER_SINGLE", unsup_only)
                if think_mode:
                    self.assertIn("<think></think>", unsup_only)

        # Direct helper test: right-truncation preserves early supervised turns, left-fallback preserves tail.
        m_inp, m_lbl = lora_trainer.build_multiturn_completion_labels(
            [([10, 11], False), ([20, 21], True), ([30, 31], False), ([40, 41], True)],
            max_seq_len=6,
            eos_token_id=2,
        )
        self.assertEqual(m_inp, [10, 11, 20, 21, 30, 31])
        self.assertEqual(m_lbl, [-100, -100, 20, 21, -100, -100])

        m_inp2, m_lbl2 = lora_trainer.build_multiturn_completion_labels(
            [([10, 11, 12, 13, 14, 15], False), ([20, 21], True)],
            max_seq_len=4,
            eos_token_id=2,
        )
        self.assertEqual(m_inp2, [15, 20, 21, 2])
        self.assertEqual(m_lbl2, [-100, 20, 21, 2])

    def test_module_path_and_preflight_hash_verification(self) -> None:
        self.assertEqual(
            lora_trainer.tensor_name_to_module_path("backbone.layers.43.mixer.experts.7.down_proj.weight"),
            "backbone.layers.43.mixer.experts.7.down_proj",
        )
        with self.assertRaises(edit_plan.EditPlanValidationError) as ctx:
            lora_trainer.tensor_name_to_module_path("lm_head.weight")
        self.assertEqual(ctx.exception.code, "E_FROZEN_TENSOR")

        ds_sha = clone_manager.sha256_file(self.dataset_path)
        anc_sha = clone_manager.sha256_file(self.anchor_path)
        plan = edit_plan.EditPlan(
            plan_id="nemotron-noble-ssa0-preflight",
            parent_model_sha256=_sha256_hex("parent-g0"),
            target_preset="attn_o_proj",
            layer_indices=[42],
            target_tensor_patterns=["backbone.layers.42.mixer.o_proj.weight"],
            dataset_sha256=ds_sha,
            anchor_set_sha256=anc_sha,
        )
        plan_file = plan.save(self.tmp / "plan.json")

        # CLI preflight-only succeeds
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = lora_trainer._cli(
                [
                    "--plan",
                    str(plan_file),
                    "--parent-dir",
                    str(self.parent_dir),
                    "--clone-dir",
                    str(self.tmp / "unused_clone"),
                    "--dataset",
                    str(self.dataset_path),
                    "--anchors",
                    str(self.anchor_path),
                    "--preflight-only",
                ]
            )
        self.assertEqual(rc, 0)
        out_json = json.loads(buf.getvalue())
        self.assertEqual(out_json["status"], "PREFLIGHT_OK")
        self.assertEqual(out_json["touched_shards"], ["model-00002-of-00004.safetensors"])

        # Tampered dataset fails closed with E_DATASET_HASH_MISMATCH
        self.dataset_path.write_text('{"prompt":"tampered","completion":"ret 0"}\n', encoding="utf-8")
        with self.assertRaises(lora_trainer.TrainerError) as ctx_ds:
            lora_trainer.verify_plan_inputs(plan, self.parent_dir, self.dataset_path, self.anchor_path)
        self.assertEqual(ctx_ds.exception.code, "E_DATASET_HASH_MISMATCH")

        # CLI validate on EditPlan
        buf_v = io.StringIO()
        with redirect_stdout(buf_v):
            rc_v = edit_plan._cli(["validate", str(plan_file)])
        self.assertEqual(rc_v, 0)
        self.assertEqual(json.loads(buf_v.getvalue())["status"], "VALID")

        # CLI inspect-index on synthetic checkpoint
        buf_i = io.StringIO()
        with redirect_stdout(buf_i):
            rc_i = clone_manager._cli(["inspect-index", "--model-dir", str(self.parent_dir)])
        self.assertEqual(rc_i, 0)
        idx_out = json.loads(buf_i.getvalue())
        self.assertEqual(idx_out["num_shards"], 4)
        self.assertEqual(idx_out["num_mtp_tensors"], 2)

        # Bad plan CLI returns exit code 2 with exact JSON error code
        bad_plan_file = self.tmp / "bad_plan.json"
        bad_dict = plan.to_dict()
        bad_dict["target_tensor_patterns"] = ["mtp.layers.0.mixer.o_proj.weight"]
        bad_plan_file.write_text(json.dumps(bad_dict), encoding="utf-8")
        err_buf = io.StringIO()
        with redirect_stderr(err_buf):
            rc_bad = edit_plan._cli(["validate", str(bad_plan_file)])
        self.assertEqual(rc_bad, 2)
        self.assertEqual(json.loads(err_buf.getvalue())["error_code"], "E_FROZEN_TENSOR")


if __name__ == "__main__":
    unittest.main()
