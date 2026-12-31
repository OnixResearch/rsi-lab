"""Unit tests for 100x RSI v4 (Shift-Left Edition): Batched In-VRAM Probe & Antipattern-First Early-Prune Surgery."""

from __future__ import annotations

import ast
import builtins
from contextlib import nullcontext
import inspect
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "tools" / "nemotron-rsi"))

from logit_margin_probe import LogitProbePair, ProbeVerdict
import routed_skill_trainer as rst


def _unbatched_mean_logp_fp32(logits_t_v: np.ndarray, ids_t: np.ndarray, prompt_len: int) -> float:
    """Reference unbatched per-sequence mean completion log-prob mirroring `_seq_logprobs`."""
    seq_len = int(ids_t.shape[0])
    start_idx = max(0, int(prompt_len) - 1)
    if seq_len - 1 <= start_idx:
        return -100.0
    comp_logits = logits_t_v[start_idx : seq_len - 1, :].astype(np.float32)
    comp_targets = ids_t[start_idx + 1 : seq_len].astype(np.int64)
    lps: list[float] = []
    for pos in range(comp_targets.shape[0]):
        row = comp_logits[pos]
        m = float(np.max(row))
        lse = m + float(np.log(np.sum(np.exp(row - m))))
        lps.append(float(row[int(comp_targets[pos])]) - lse)
    return float(sum(lps) / len(lps))


def _make_probe_pairs() -> list[LogitProbePair]:
    return [
        LogitProbePair("dev_t0", "prompt_0", "good_0", "bad_0", is_antipattern=False),
        LogitProbePair("dev_t1", "prompt_1", "good_1", "bad_1", is_antipattern=False),
        LogitProbePair("dev_t2", "prompt_2", "good_2", "bad_2", is_antipattern=False),
        LogitProbePair("anti_for_while", "anti_p0", "anti_good_0", "anti_bad_0", is_antipattern=True),
        LogitProbePair("anti_bitand", "anti_p1", "anti_good_1", "anti_bad_1", is_antipattern=True),
    ]


class _FakeTensor:
    """Minimal NumPy-backed tensor shim to test `_seq_logprobs_batch` without PyTorch."""

    def __init__(self, arr: np.ndarray) -> None:
        self._arr = np.asarray(arr)

    @property
    def shape(self) -> tuple[int, ...]:
        return tuple(self._arr.shape)

    @property
    def dtype(self) -> Any:
        return self._arr.dtype

    @property
    def ndim(self) -> int:
        return int(self._arr.ndim)

    def reshape(self, *shape: int) -> _FakeTensor:
        return _FakeTensor(self._arr.reshape(*shape))

    def to(self, *_args: Any, **_kwargs: Any) -> _FakeTensor:
        return self

    def cpu(self) -> _FakeTensor:
        return self

    def numel(self) -> int:
        return int(self._arr.size)

    def mean(self) -> _FakeTensor:
        return _FakeTensor(np.array(float(np.mean(self._arr)), dtype=np.float32))

    def item(self) -> float:
        return float(self._arr.item())

    def __getitem__(self, key: Any) -> _FakeTensor:
        return _FakeTensor(self._arr[key])

    def __setitem__(self, key: Any, value: Any) -> None:
        self._arr[key] = value._arr if isinstance(value, _FakeTensor) else value

    def __array__(self, dtype: Any = None, copy: Any = None) -> np.ndarray:
        return np.asarray(self._arr, dtype=dtype)


class _FakeTorch:
    long = np.int64
    float32 = np.float32

    class cuda:
        cleared = 0

        @classmethod
        def is_available(cls) -> bool:
            return True

        @classmethod
        def empty_cache(cls) -> None:
            cls.cleared += 1

    @staticmethod
    def no_grad() -> Any:
        return nullcontext()

    @staticmethod
    def full(shape: tuple[int, ...], fill_value: int, *, dtype: Any, device: Any = None) -> _FakeTensor:
        return _FakeTensor(np.full(shape, fill_value, dtype=dtype))

    @staticmethod
    def zeros(shape: tuple[int, ...], *, dtype: Any, device: Any = None) -> _FakeTensor:
        return _FakeTensor(np.zeros(shape, dtype=dtype))


class TestShiftLeftV4BatchedLogprobs(unittest.TestCase):
    def test_batched_completion_mean_logprobs_matches_unbatched_exact_and_ignores_right_pad(self) -> None:
        rng = np.random.default_rng(20261231)
        vocab = 97
        seq_lens = [5, 19, 42, 7, 13]
        prompt_lens = [2, 10, 1, 0, 12]
        max_t = max(seq_lens) + 6  # Extra right padding even beyond the longest sequence
        pad_id = vocab + 999  # Deliberately out-of-vocab pad id to prove right-pad slots are never indexed

        unbatched_logits = [rng.normal(0.0, 1.5, size=(sl, vocab)).astype(np.float32) for sl in seq_lens]
        unbatched_ids = [rng.integers(0, vocab, size=(sl,), dtype=np.int64) for sl in seq_lens]

        # Poison all right-pad slots with NaN logits and out-of-vocab token IDs
        batched_logits = np.full((len(seq_lens), max_t, vocab), np.nan, dtype=np.float32)
        batched_ids = np.full((len(seq_lens), max_t), pad_id, dtype=np.int64)
        for i, (sl, l_i, id_i) in enumerate(zip(seq_lens, unbatched_logits, unbatched_ids)):
            batched_logits[i, :sl, :] = l_i
            batched_ids[i, :sl] = id_i

        batched_scores = rst.compute_batched_completion_mean_logprobs(
            batched_logits,
            batched_ids,
            seq_lens,
            prompt_lens,
        )
        expected_scores = [
            _unbatched_mean_logp_fp32(l_i, id_i, pl)
            for l_i, id_i, pl in zip(unbatched_logits, unbatched_ids, prompt_lens)
        ]

        self.assertEqual(len(batched_scores), len(expected_scores))
        max_abs_diff = max(abs(a - b) for a, b in zip(batched_scores, expected_scores))
        self.assertLess(max_abs_diff, 1e-5, msg=f"max_abs_diff={max_abs_diff:.3e} >= 1e-5")

    def test_batched_completion_mean_logprobs_empty_and_validation_edge_cases(self) -> None:
        self.assertEqual(
            rst.compute_batched_completion_mean_logprobs(
                np.zeros((0, 4, 8), dtype=np.float32),
                np.zeros((0, 4), dtype=np.int64),
                [],
                [],
            ),
            [],
        )
        # Degenerate sequences with 0 completion tokens -> fallback -100.0
        logits = np.zeros((2, 6, 11), dtype=np.float32)
        ids = np.zeros((2, 6), dtype=np.int64)
        scores = rst.compute_batched_completion_mean_logprobs(logits, ids, seq_lens=[4, 1], prompt_lens=[4, 0])
        self.assertEqual(scores, [-100.0, -100.0])

        with self.assertRaises(ValueError):
            rst.compute_batched_completion_mean_logprobs(logits, ids, seq_lens=[4], prompt_lens=[1, 2])
        with self.assertRaises(ValueError):
            rst.compute_batched_completion_mean_logprobs(logits, ids, seq_lens=[4], prompt_lens=[1])

    def test_seq_logprobs_batch_attention_mask_order_restoration_and_runtime_fallback(self) -> None:
        rng = np.random.default_rng(7)
        vocab = 31
        embed_table = rng.normal(0.0, 0.8, size=(vocab, vocab)).astype(np.float32)

        def _make_logits_for_ids(ids_b_t: np.ndarray, attn_b_t: np.ndarray) -> np.ndarray:
            # Causal toy model: logits at pos t depend ONLY on token id at pos t (masked by attn_mask)
            b, t = ids_b_t.shape
            out = np.zeros((b, t, vocab), dtype=np.float32)
            for bi in range(b):
                for ti in range(t):
                    if attn_b_t[bi, ti] == 1:
                        out[bi, ti, :] = embed_table[int(ids_b_t[bi, ti]) % vocab]
                    else:
                        out[bi, ti, :] = np.nan  # Prove padded logits are never touched
            return out

        recorded_masks: list[np.ndarray] = []
        recorded_pad_checks: list[bool] = []
        fail_batched = [False]

        class _FakeModel:
            device = "cpu"

            def __call__(
                self,
                *,
                input_ids: _FakeTensor,
                attention_mask: _FakeTensor | None = None,
                use_cache: bool = False,
            ) -> Any:
                if attention_mask is not None:
                    if fail_batched[0]:
                        raise RuntimeError("simulated hybrid Mamba OOM")
                    recorded_masks.append(attention_mask._arr.copy())
                    # Verify every zero-mask position received pad_token_id=29
                    pad_positions = attention_mask._arr == 0
                    recorded_pad_checks.append(bool(np.all(input_ids._arr[pad_positions] == 29)))
                    logits = _make_logits_for_ids(input_ids._arr, attention_mask._arr)
                else:
                    ones = np.ones_like(input_ids._arr)
                    logits = _make_logits_for_ids(input_ids._arr, ones)
                return SimpleNamespace(logits=logits)

        sess = object.__new__(rst._ResidentTrainerSession)
        sess._torch = _FakeTorch
        sess.tokenizer = SimpleNamespace(pad_token_id=29, eos_token_id=2)
        sess.model = _FakeModel()
        sess._use_chunked_backbone = False

        seq_calls: list[int] = []

        def _fake_seq_logprobs(input_ids: _FakeTensor, comp_start: int) -> _FakeTensor:
            seq_calls.append(int(input_ids.shape[1]))
            out = sess.model(input_ids=input_ids, use_cache=False)
            sc = _unbatched_mean_logp_fp32(out.logits[0], input_ids._arr[0], comp_start)
            return _FakeTensor(np.array([sc], dtype=np.float32))

        sess._seq_logprobs = _fake_seq_logprobs  # type: ignore[method-assign]

        # 5 varying-length sequences (unsorted order!) to verify sorting + remainder + order restoration
        raw_seqs = [
            (rng.integers(0, vocab - 2, size=(1, 18), dtype=np.int64), 6),
            (rng.integers(0, vocab - 2, size=(1, 5), dtype=np.int64), 2),
            (rng.integers(0, vocab - 2, size=(1, 25), dtype=np.int64), 10),
            (rng.integers(0, vocab - 2, size=(1, 9), dtype=np.int64), 3),
            (rng.integers(0, vocab - 2, size=(1, 12), dtype=np.int64), 5),
        ]
        items = [(_FakeTensor(arr), plen) for arr, plen in raw_seqs]

        # Ground-truth sequential via batch_size=1
        seq_scores = sess._seq_logprobs_batch(items, batch_size=1)
        self.assertEqual(len(seq_calls), 5)

        # Batched with batch_size=3 -> chunks of [5, 9, 12] (batched) and [18, 25] (batched)
        seq_calls.clear()
        batched_scores = sess._seq_logprobs_batch(items, batch_size=3)
        self.assertEqual(len(seq_calls), 0)
        self.assertEqual(len(recorded_masks), 2)
        self.assertTrue(all(recorded_pad_checks))
        self.assertEqual(recorded_masks[0].shape, (3, 12))
        self.assertEqual(recorded_masks[0].sum(axis=1).tolist(), [5, 9, 12])
        self.assertEqual(recorded_masks[1].shape, (2, 25))
        self.assertEqual(recorded_masks[1].sum(axis=1).tolist(), [18, 25])
        max_diff = max(abs(a - b) for a, b in zip(seq_scores, batched_scores))
        self.assertLess(max_diff, 1e-5)

        # Simulated RuntimeError -> clean fallback to sequential with identical scores
        fail_batched[0] = True
        _FakeTorch.cuda.cleared = 0
        seq_calls.clear()
        fallback_scores = sess._seq_logprobs_batch(items, batch_size=3)
        self.assertEqual(len(seq_calls), 5)
        self.assertGreaterEqual(_FakeTorch.cuda.cleared, 2)
        max_fb_diff = max(abs(a - b) for a, b in zip(seq_scores, fallback_scores))
        self.assertLess(max_fb_diff, 1e-6)

        # Chunked-backbone path (Nemotron-3.5): verify hidden slicing matches sequential scores
        fail_batched[0] = False
        recorded_bb_masks: list[np.ndarray] = []

        def _fake_backbone(
            *,
            input_ids: _FakeTensor,
            attention_mask: _FakeTensor | None = None,
            use_cache: bool = False,
        ) -> Any:
            assert attention_mask is not None
            recorded_bb_masks.append(attention_mask._arr.copy())
            logits = _make_logits_for_ids(input_ids._arr, attention_mask._arr)
            return SimpleNamespace(last_hidden_state=_FakeTensor(logits))

        def _fake_chunked_ce(comp_hidden: _FakeTensor, comp_targets: _FakeTensor) -> _FakeTensor:
            # comp_hidden is (1, K, V) logits directly in this toy test; compute exact per-token logp
            h = comp_hidden._arr[0].astype(np.float32)
            t = comp_targets._arr[0].astype(np.int64)
            m = np.max(h, axis=-1, keepdims=True)
            lse = m[:, 0] + np.log(np.sum(np.exp(h - m), axis=-1))
            lps = h[np.arange(t.shape[0]), t] - lse
            return _FakeTensor(lps.reshape(1, -1))

        sess._use_chunked_backbone = True
        sess.backbone = _fake_backbone
        sess._chunked_ce_from_hidden = _fake_chunked_ce  # type: ignore[method-assign]
        seq_calls.clear()
        bb_scores = sess._seq_logprobs_batch(items, batch_size=3)
        self.assertEqual(len(seq_calls), 0)
        self.assertEqual(len(recorded_bb_masks), 2)
        max_bb_diff = max(abs(a - b) for a, b in zip(seq_scores, bb_scores))
        self.assertLess(max_bb_diff, 1e-5)


class TestShiftLeftV4AntipatternEarlyPruneSurgery(unittest.TestCase):
    def test_early_prune_skips_task_pairs_on_poisoned_and_selects_highest_clean(self) -> None:
        pairs = _make_probe_pairs()
        parent_scores = {
            ("prompt_0", "good_0"): -1.0,
            ("prompt_0", "bad_0"): -1.0,
            ("prompt_1", "good_1"): -1.0,
            ("prompt_1", "bad_1"): -1.0,
            ("prompt_2", "good_2"): -1.0,
            ("prompt_2", "bad_2"): -1.0,
            ("anti_p0", "anti_good_0"): -0.5,
            ("anti_p0", "anti_bad_0"): -2.0,
            ("anti_p1", "anti_good_1"): -0.5,
            ("anti_p1", "anti_bad_1"): -2.0,
        }
        # Candidate score table:
        # - raw_trained: inflates anti_bad_0 by +0.40 (> 0.15) -> POISONED (even with huge fake task margin!)
        # - scale_0.75: clean on antipatterns, task delta +0.15
        # - ortho_stack_b1.0: clean on antipatterns, task delta +0.35 (WINNER!)
        # - svd_denoise_0.92: inflates anti_bad_1 by +0.22 (> 0.15) -> POISONED
        cand_table: dict[str, dict[tuple[str, str], float]] = {
            "raw_trained": parent_scores
            | {
                ("anti_p0", "anti_bad_0"): -1.60,  # +0.40 shift -> early pruned
                ("prompt_0", "good_0"): -0.1,
                ("prompt_1", "good_1"): -0.1,
                ("prompt_2", "good_2"): -0.1,
            },
            "scale_0.75": parent_scores
            | {
                ("anti_p0", "anti_bad_0"): -2.05,
                ("anti_p1", "anti_bad_1"): -1.95,
                ("prompt_0", "good_0"): -0.85,
                ("prompt_1", "good_1"): -0.85,
                ("prompt_2", "good_2"): -0.85,
            },
            "ortho_stack_b1.0": parent_scores
            | {
                ("anti_p0", "anti_bad_0"): -2.10,
                ("anti_p1", "anti_bad_1"): -2.05,
                ("prompt_0", "good_0"): -0.65,
                ("prompt_1", "good_1"): -0.65,
                ("prompt_2", "good_2"): -0.65,
            },
            "svd_denoise_0.92": parent_scores
            | {
                ("anti_p1", "anti_bad_1"): -1.78,  # +0.22 shift -> early pruned
                ("prompt_0", "good_0"): -0.2,
                ("prompt_1", "good_1"): -0.2,
                ("prompt_2", "good_2"): -0.2,
            },
        }
        calls: list[tuple[str, list[tuple[str, str]]]] = []

        def _score(cname: str, keys: list[tuple[str, str]] | tuple[tuple[str, str], ...]) -> dict[tuple[str, str], float]:
            key_list = list(keys)
            calls.append((cname, key_list))
            return {k: cand_table[cname][k] for k in key_list}

        res = rst.evaluate_surgery_candidates_antipattern_first(
            ["raw_trained", "scale_0.75", "ortho_stack_b1.0", "svd_denoise_0.92"],
            pairs,
            parent_scores,
            _score,
            min_mean_delta_margin=0.02,
            max_antipattern_logp_shift=0.15,
        )

        self.assertEqual(res.best_name, "ortho_stack_b1.0")
        self.assertEqual(res.selection_reason, "selected_highest_margin_non_poisoned")
        self.assertFalse(res.all_early_pruned_fallback)
        self.assertEqual(res.best_summary.antipattern_inflations, 0)
        self.assertEqual(res.best_summary.verdict, ProbeVerdict.PASS)
        self.assertEqual(res.best_summary.pair_count, 5)

        pruned_map = {name: ep for name, _summ, ep in res.candidate_results}
        self.assertEqual(
            pruned_map,
            {
                "raw_trained": True,
                "scale_0.75": False,
                "ortho_stack_b1.0": False,
                "svd_denoise_0.92": True,
            },
        )

        # Verify task_pairs were NEVER scored for poisoned candidates!
        task_prompts = {"prompt_0", "prompt_1", "prompt_2"}
        for cname, key_list in calls:
            scored_task = any(p in task_prompts for p, _ in key_list)
            if cname in ("raw_trained", "svd_denoise_0.92"):
                self.assertFalse(scored_task, msg=f"Poisoned candidate {cname} should have skipped task_pairs!")
        # Verify anti_pairs were scored FIRST for clean candidates
        scale_calls = [klist for cn, klist in calls if cn == "scale_0.75"]
        self.assertEqual(len(scale_calls), 2)
        self.assertTrue(all(p.startswith("anti_") for p, _ in scale_calls[0]))
        self.assertTrue(all(p in task_prompts for p, _ in scale_calls[1]))

    def test_all_candidates_poisoned_triggers_fallback_only_on_min_inflation_contenders(self) -> None:
        pairs = _make_probe_pairs()
        parent_scores = {
            ("prompt_0", "good_0"): -1.0,
            ("prompt_0", "bad_0"): -1.0,
            ("prompt_1", "good_1"): -1.0,
            ("prompt_1", "bad_1"): -1.0,
            ("prompt_2", "good_2"): -1.0,
            ("prompt_2", "bad_2"): -1.0,
            ("anti_p0", "anti_good_0"): -0.5,
            ("anti_p0", "anti_bad_0"): -2.0,
            ("anti_p1", "anti_good_1"): -0.5,
            ("anti_p1", "anti_bad_1"): -2.0,
        }
        # All 4 candidates inflate antipatterns:
        # - raw_trained: 2 inflations
        # - scale_0.75: 1 inflation, task delta +0.10
        # - ortho_stack_b1.0: 1 inflation, task delta +0.40 (FALLBACK WINNER!)
        # - svd_denoise_0.92: 2 inflations
        cand_table: dict[str, dict[tuple[str, str], float]] = {
            "raw_trained": parent_scores
            | {
                ("anti_p0", "anti_bad_0"): -1.5,
                ("anti_p1", "anti_bad_1"): -1.5,
                ("prompt_0", "good_0"): -0.1,
            },
            "scale_0.75": parent_scores
            | {
                ("anti_p0", "anti_bad_0"): -1.7,  # +0.30 -> 1 inflation
                ("anti_p1", "anti_bad_1"): -2.0,
                ("prompt_0", "good_0"): -0.9,
                ("prompt_1", "good_1"): -0.9,
                ("prompt_2", "good_2"): -0.9,
            },
            "ortho_stack_b1.0": parent_scores
            | {
                ("anti_p0", "anti_bad_0"): -1.7,  # +0.30 -> 1 inflation
                ("anti_p1", "anti_bad_1"): -2.0,
                ("prompt_0", "good_0"): -0.6,
                ("prompt_1", "good_1"): -0.6,
                ("prompt_2", "good_2"): -0.6,
            },
            "svd_denoise_0.92": parent_scores
            | {
                ("anti_p0", "anti_bad_0"): -1.4,
                ("anti_p1", "anti_bad_1"): -1.4,
                ("prompt_0", "good_0"): -0.1,
            },
        }
        task_scored_cands: list[str] = []
        task_prompts = {"prompt_0", "prompt_1", "prompt_2"}

        def _score(cname: str, keys: list[tuple[str, str]] | tuple[tuple[str, str], ...]) -> dict[tuple[str, str], float]:
            if any(p in task_prompts for p, _ in keys):
                task_scored_cands.append(cname)
            return {k: cand_table[cname][k] for k in keys}

        res = rst.evaluate_surgery_candidates_antipattern_first(
            ["raw_trained", "scale_0.75", "ortho_stack_b1.0", "svd_denoise_0.92"],
            pairs,
            parent_scores,
            _score,
            min_mean_delta_margin=0.02,
            max_antipattern_logp_shift=0.15,
        )

        self.assertTrue(res.all_early_pruned_fallback)
        self.assertEqual(res.best_name, "ortho_stack_b1.0")
        self.assertEqual(res.selection_reason, "all_candidates_poisoned_fallback")
        self.assertEqual(res.best_summary.verdict, ProbeVerdict.REJECT_POISONED)
        self.assertEqual(res.best_summary.antipattern_inflations, 1)
        # Winner MUST have valid task_pairs scored (full 5 pairs, not just 2 antipattern pairs)
        self.assertEqual(res.best_summary.pair_count, 5)
        self.assertEqual(sum(1 for it in res.best_summary.items if not it.is_antipattern), 3)
        # Only min-inflation contenders had task_pairs scored; 2-inflation candidates stayed pruned!
        self.assertEqual(task_scored_cands, ["scale_0.75", "ortho_stack_b1.0"])
        pruned_map = {name: ep for name, _summ, ep in res.candidate_results}
        self.assertEqual(
            pruned_map,
            {
                "raw_trained": True,
                "scale_0.75": False,
                "ortho_stack_b1.0": False,
                "svd_denoise_0.92": True,
            },
        )


class TestShiftLeftV4CapabilitiesAndStaticHygiene(unittest.TestCase):
    def test_trainer_capabilities_advertise_v4_batched_and_early_prune(self) -> None:
        self.assertIn("logit_margin_probe_in_vram", rst.TRAINER_CAPABILITIES)
        self.assertIn("weight_surgery_margin_sweep", rst.TRAINER_CAPABILITIES)
        self.assertIn("batched_logit_margin_probe", rst.TRAINER_CAPABILITIES)
        self.assertIn("antipattern_early_prune_surgery", rst.TRAINER_CAPABILITIES)

    def test_run_manifest_wires_v4_batching_clamping_and_early_prune(self) -> None:
        rm_src = inspect.getsource(rst._ResidentTrainerSession.run_manifest)
        self.assertIn("_seq_logprobs_batch", rm_src)
        self.assertIn("probe_batch_size", rm_src)
        self.assertIn('max(1, min(8, int(manifest.get("probe_max_pairs", 6))))', rm_src)
        self.assertIn("evaluate_surgery_candidates_antipattern_first", rm_src)
        self.assertIn('"early_pruned"', rm_src)
        self.assertIn('"probe_batch_size"', rm_src)
        self.assertIn("data_path=pos_path", rm_src)

    def test_routed_skill_trainer_has_zero_undefined_names(self) -> None:
        src_path = REPO_ROOT / "tools" / "nemotron-rsi" / "routed_skill_trainer.py"
        tree = ast.parse(src_path.read_text(encoding="utf-8"), filename=str(src_path))
        builtin_names = set(dir(builtins)) | {"__file__", "__name__", "__doc__", "__package__"}
        undefined: list[tuple[int, str]] = []

        def _collect_targets(node: ast.AST, out: set[str]) -> None:
            if isinstance(node, ast.Name):
                out.add(node.id)
            elif isinstance(node, (ast.Tuple, ast.List)):
                for elt in node.elts:
                    _collect_targets(elt, out)
            elif isinstance(node, ast.Starred):
                _collect_targets(node.value, out)

        def _local_bindings(stmts: list[ast.stmt]) -> set[str]:
            bound: set[str] = set()
            for st in stmts:
                for sub in ast.walk(st):
                    if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                        if sub is not st:
                            continue
                        bound.add(sub.name)
                    elif isinstance(sub, ast.Import):
                        for alias in sub.names:
                            bound.add(alias.asname or alias.name.split(".")[0])
                    elif isinstance(sub, ast.ImportFrom):
                        for alias in sub.names:
                            bound.add(alias.asname or alias.name)
                    elif isinstance(sub, ast.Assign):
                        for t in sub.targets:
                            _collect_targets(t, bound)
                    elif isinstance(sub, ast.AnnAssign):
                        _collect_targets(sub.target, bound)
                    elif isinstance(sub, ast.AugAssign):
                        _collect_targets(sub.target, bound)
                    elif isinstance(sub, (ast.For, ast.AsyncFor)):
                        _collect_targets(sub.target, bound)
                    elif isinstance(sub, (ast.With, ast.AsyncWith)):
                        for item in sub.items:
                            if item.optional_vars is not None:
                                _collect_targets(item.optional_vars, bound)
                    elif isinstance(sub, ast.ExceptHandler) and sub.name:
                        bound.add(sub.name)
                    elif isinstance(sub, ast.NamedExpr):
                        _collect_targets(sub.target, bound)
            return bound

        def _check_expr(expr: ast.AST | None, env: set[str]) -> None:
            if expr is None:
                return
            if isinstance(expr, ast.Name):
                if isinstance(expr.ctx, ast.Load) and expr.id not in env:
                    undefined.append((expr.lineno, expr.id))
                return
            if isinstance(expr, ast.Lambda):
                args = {a.arg for a in expr.args.posonlyargs + expr.args.args + expr.args.kwonlyargs}
                if expr.args.vararg:
                    args.add(expr.args.vararg.arg)
                if expr.args.kwarg:
                    args.add(expr.args.kwarg.arg)
                for d in expr.args.defaults + expr.args.kw_defaults:
                    _check_expr(d, env)
                _check_expr(expr.body, env | args)
                return
            if isinstance(expr, (ast.ListComp, ast.SetComp, ast.GeneratorExp, ast.DictComp)):
                comp_env = set(env)
                for gen in expr.generators:
                    _check_expr(gen.iter, comp_env)
                    _collect_targets(gen.target, comp_env)
                    for cond in gen.ifs:
                        _check_expr(cond, comp_env)
                if isinstance(expr, ast.DictComp):
                    _check_expr(expr.key, comp_env)
                    _check_expr(expr.value, comp_env)
                else:
                    _check_expr(expr.elt, comp_env)
                return
            for child in ast.iter_child_nodes(expr):
                _check_expr(child, env)

        def _check_block(stmts: list[ast.stmt], outer_env: set[str], *, is_class: bool = False) -> None:
            block_env = set(outer_env) | _local_bindings(stmts)
            for st in stmts:
                if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    for dec in st.decorator_list:
                        _check_expr(dec, block_env)
                    for d in st.args.defaults + st.args.kw_defaults:
                        _check_expr(d, block_env)
                    fn_args = {a.arg for a in st.args.posonlyargs + st.args.args + st.args.kwonlyargs}
                    if st.args.vararg:
                        fn_args.add(st.args.vararg.arg)
                    if st.args.kwarg:
                        fn_args.add(st.args.kwarg.arg)
                    # Class bodies are not enclosing scopes for methods
                    base_env = outer_env if is_class else block_env
                    _check_block(st.body, base_env | fn_args)
                elif isinstance(st, ast.ClassDef):
                    for dec in st.decorator_list:
                        _check_expr(dec, block_env)
                    for base in st.bases:
                        _check_expr(base, block_env)
                    _check_block(st.body, block_env, is_class=True)
                elif isinstance(st, (ast.If, ast.While)):
                    _check_expr(st.test, block_env)
                    _check_block(st.body, block_env)
                    _check_block(st.orelse, block_env)
                elif isinstance(st, (ast.For, ast.AsyncFor)):
                    _check_expr(st.iter, block_env)
                    _check_block(st.body, block_env)
                    _check_block(st.orelse, block_env)
                elif isinstance(st, (ast.With, ast.AsyncWith)):
                    for item in st.items:
                        _check_expr(item.context_expr, block_env)
                    _check_block(st.body, block_env)
                elif isinstance(st, ast.Try):
                    _check_block(st.body, block_env)
                    for h in st.handlers:
                        _check_expr(h.type, block_env)
                        h_env = block_env | ({h.name} if h.name else set())
                        _check_block(h.body, h_env)
                    _check_block(st.orelse, block_env)
                    _check_block(st.finalbody, block_env)
                elif isinstance(st, (ast.Import, ast.ImportFrom)):
                    continue
                elif isinstance(st, ast.AnnAssign):
                    # Under `from __future__ import annotations`, annotations are postponed strings
                    _check_expr(st.value, block_env)
                else:
                    _check_expr(st, block_env)

        _check_block(tree.body, builtin_names)
        self.assertEqual(undefined, [], msg=f"Undefined names in routed_skill_trainer.py: {undefined}")


if __name__ == "__main__":
    unittest.main()
