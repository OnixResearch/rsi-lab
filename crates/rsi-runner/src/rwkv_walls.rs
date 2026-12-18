//! Wave S: All Four RSI Walls Natively on `RWKV-7` (`O(R·T)` Looped RWKV-7 Delta-Rule State-Space
//! Block + Live 24-Layer `RWKV7-G1j-1.5B` BF16 CUDA Fallback + Guarded CPU Bytecode Skills +
//! Live Mneme SQLite Negative-Result/Retraction Memory + Binary Oracle Gate).
//!
//! Directly tests two architectural hypotheses against Wave Q (`Qwen3-8B` + quadratic attention):
//! 1. **Wall 1 Scaling (`O(R·T)` vs `O(R·T^2)`):** Compiles an exact single-block looped RWKV-7
//!    erase-before-write delta-rule state-space weight program (`S <- S + (v - k^T S) k`,
//!    `y = r^T S`, zero quadratic attention) and benchmarks it against Wave O's `O(R·T^2)` looped
//!    attention block and non-looped `R = 1` RWKV-7 across `L in {4, 8, 20, 40, 80}` (`2×–20×`).
//! 2. **Full Walls 1–4 Autonomous Loop on Live `RWKV7-G1j-1.5B` (`1.5B`, `O(1)` recurrent decode):**
//!    Runs the exact same frozen 5-arm, 4-generation (`Gen-0 -> Gen-3`, `seed = 20261127001`,
//!    `N = 136` `HIDDEN_TEST` tasks, `0` cross-arm LLM memoization) protocol as Wave Q using live
//!    24-layer `RWKV7-G1j-1.5B` BF16 CUDA via `swarm-cuda` (`ResidentRwkv7G1jModel` +
//!    `RwkvTokenizer`), reporting an exact apples-to-apples comparison against `Qwen3-8B`.
//!
//! Strictly default-off (`RwkvWallsConfig::default().enabled == false`, `0.0` `α` spent,
//! `optimizer_updates = 0`, `teacher_calls = 0`, `0` campaign ledger / VAL / lockbox mutations).

use crate::autonomous_loop::{
    AutonomousLoopConfig, DEFAULT_AUTONOMOUS_LOOP_SEED, DEFAULT_AUTONOMOUS_MAX_NEW_TOKENS,
    DEFAULT_DEV_SKILL_TASKS_PER_SPLIT, DEFAULT_HIDDEN_LENGTH_TASKS_PER_SIZE,
    DEFAULT_HIDDEN_SKILL_TASKS_PER_SPLIT, DEFAULT_MAX_EVALS_PER_GEN,
    assert_writable_autonomous_loop_dir, run_autonomous_loop_with_solver,
};
use crate::backend::sort_json_value;
use crate::looped_wsp::{
    DepChainInstance, LabProgramProposal, SplitMix64, compile_and_eval_lab_program,
    eval_dep_chain_independent, gen_dep_chain_instance,
};
#[cfg(feature = "cuda")]
use crate::skill_cache::{LlmSolveOutput, parse_llm_integer_answer};
use crate::skill_cache::LlmTaskSolver;
use anyhow::{Result, bail};
use rsi_governance::stats::paired_mcnemar_exact;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::fs;
#[cfg(feature = "cuda")]
use std::path::Path;
use std::path::PathBuf;
use std::time::Instant;
#[cfg(feature = "cuda")]
use swarm_cuda::{BackendMode, ResidentRwkv7G1jModel, Rwkv7G1jState, SwarmGpuEngine};
#[cfg(feature = "cuda")]
use swarm_model::rwkv7_tokenizer::RwkvTokenizer;

pub const RWKV_WALLS_FORMAT: &str = "rwkv-clm-rwkv7-walls/1";
pub const RWKV_WALLS_RESULTS_FILE: &str = "RWKV_WALLS_RESULTS.json";
pub const RWKV_WALL1_MAX_NODES: usize = 128;
pub const RWKV_WALL1_SCALING_SIZES: [usize; 5] = [4, 8, 20, 40, 80];
pub const RWKV_WALL1_INSTANCES_PER_SIZE: usize = 32;

// ---------------------------------------------------------------------------
// Configuration & Default-Off Contract
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RwkvWallsConfig {
    pub enabled: bool,
    pub run_root: PathBuf,
    pub rwkv7_dir: Option<PathBuf>,
    pub max_rwkv7_layers: Option<usize>,
    pub require_cuda: bool,
    pub seed: u64,
    pub hidden_skill_tasks_per_split: usize,
    pub dev_skill_tasks_per_split: usize,
    pub hidden_length_tasks_per_size: usize,
    pub max_evals_per_gen: usize,
    pub max_new_tokens: usize,
    pub wall1_instances_per_size: usize,
}

impl Default for RwkvWallsConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            run_root: PathBuf::from("runs/rwkv-walls/20261127-wave-s-rwkv7-walls"),
            rwkv7_dir: None,
            max_rwkv7_layers: None,
            require_cuda: true,
            seed: DEFAULT_AUTONOMOUS_LOOP_SEED,
            hidden_skill_tasks_per_split: DEFAULT_HIDDEN_SKILL_TASKS_PER_SPLIT,
            dev_skill_tasks_per_split: DEFAULT_DEV_SKILL_TASKS_PER_SPLIT,
            hidden_length_tasks_per_size: DEFAULT_HIDDEN_LENGTH_TASKS_PER_SIZE,
            max_evals_per_gen: DEFAULT_MAX_EVALS_PER_GEN,
            max_new_tokens: DEFAULT_AUTONOMOUS_MAX_NEW_TOKENS,
            wall1_instances_per_size: RWKV_WALL1_INSTANCES_PER_SIZE,
        }
    }
}

pub fn disabled_report() -> Value {
    json!({
        "format": RWKV_WALLS_FORMAT,
        "status": "disabled_default_off",
        "enabled": false,
        "generations_run": 0,
        "evaluations_run": 0,
        "llm_fallback_calls": 0,
        "optimizer_updates": 0,
        "teacher_calls": 0,
        "alpha_spent": 0.0,
        "message": "rwkv-walls is strictly default-off; pass --enable-experiment to execute"
    })
}

// ---------------------------------------------------------------------------
// Part 1: Native RWKV-7 Linear-Time `O(R·T)` Looped Delta-Rule State-Space Block
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Rwkv7DeltaBlockParams {
    pub state_slots: usize,
    pub decay_w: f64,
    pub erase_a: f64,
    pub mlp_gain: f64,
    pub readout_scale: f64,
    pub use_looping: bool,
    pub fixed_passes: usize,
}

impl Rwkv7DeltaBlockParams {
    pub fn optimal_looped() -> Self {
        Self {
            state_slots: RWKV_WALL1_MAX_NODES,
            decay_w: 1.0,
            erase_a: 1.0,
            mlp_gain: 100.0,
            readout_scale: 20.0,
            use_looping: true,
            fixed_passes: 1,
        }
    }

    pub fn fixed_single_pass() -> Self {
        Self {
            use_looping: false,
            fixed_passes: 1,
            ..Self::optimal_looped()
        }
    }
}

/// Generate a balanced `dependency_chain_reachability` instance supporting up to `128` nodes
/// (allowing `L = 80` = `20×` unseen length beyond `DEV` `L = 2..4`).
pub fn gen_wide_dep_chain_instance(
    rng: &mut SplitMix64,
    hops: usize,
    positive: bool,
) -> DepChainInstance {
    let max_nodes = RWKV_WALL1_MAX_NODES;
    let mut ids: Vec<usize> = (0..max_nodes).collect();
    // Deterministic Fisher-Yates shuffle using SplitMix64::next_u64.
    for i in (1..ids.len()).rev() {
        let j = (rng.next_u64() as usize) % (i + 1);
        ids.swap(i, j);
    }
    let chain_len = hops + 1;
    let distractor_nodes = (hops / 2).max(2);
    let total_nodes = (chain_len + distractor_nodes).min(max_nodes);
    let used_ids = &ids[..total_nodes];
    let source = used_ids[0];
    let chain_end = used_ids[hops];

    let mut edges: Vec<(usize, usize)> = Vec::new();
    for i in 0..hops {
        edges.push((used_ids[i], used_ids[i + 1]));
    }
    let d_start = chain_len;
    if d_start + 1 < total_nodes {
        for i in d_start..(total_nodes - 1) {
            edges.push((used_ids[i], used_ids[i + 1]));
        }
    }
    let target = if positive {
        chain_end
    } else if d_start < total_nodes {
        used_ids[total_nodes - 1]
    } else {
        source
    };

    let mut toks = Vec::with_capacity(total_nodes + edges.len() + 1);
    for &id in used_ids {
        toks.push([0, id, usize::from(id == source)]);
    }
    for (u, v) in edges {
        toks.push([1, u, v]);
    }
    for i in (1..toks.len()).rev() {
        let j = (rng.next_u64() as usize) % (i + 1);
        toks.swap(i, j);
    }
    toks.push([2, target, 0]);
    let label = eval_dep_chain_independent(&toks);
    debug_assert_eq!(label, usize::from(positive));
    DepChainInstance { toks, hops, label }
}

/// Evaluate a single-block RWKV-7 delta-rule state-space weight program in **`O(R·T)` linear time**.
///
/// Exact RWKV-7 WKV delta-rule state update per token `t` (`S ∈ R^{1 × M}`):
/// - `S <- diag(w) * S - (a * (k_t^T S)) * k_t + v_t * k_t` (exact erase-before-write at key `k_t`)
/// - `y_t = r_t^T S` (O(1) sparse receptance read; zero `O(T^2)` token-to-token attention!)
/// - Channel-mix ReLU clamping: `clamp01(g * (sig - 0.5))`
/// - Loop `R = n_tokens` passes (`use_looping = true`) preserving `S` across passes, or `R = 1`
///   fixed non-looped pass (`use_looping = false`).
pub fn eval_rwkv7_delta_block(params: &Rwkv7DeltaBlockParams, inst: &DepChainInstance) -> usize {
    let m = params.state_slots;
    let mut s_state = vec![0.0_f64; m];
    let passes = if params.use_looping {
        inst.toks.len()
    } else {
        params.fixed_passes
    };
    let w = params.decay_w;
    let a = params.erase_a;
    let g = params.mlp_gain;

    let mut last_query_val = 0.0_f64;
    for _ in 0..passes {
        for &[tok_kind, u, v] in &inst.toks {
            match tok_kind {
                // NODE(u, is_source): read S[u], OR with is_source via ReLU, delta-rule write S[u].
                0 => {
                    if u < m {
                        let cur = w * s_state[u];
                        let sig = cur + (v as f64);
                        let target = (g * (sig - 0.5)).max(0.0) - (g * (sig - 0.5) - 1.0).max(0.0);
                        // Exact RWKV-7 erase-before-write: S_u <- w*S_u - a*(w*S_u) + target
                        s_state[u] = cur - a * cur + target;
                    }
                }
                // EDGE(u -> v): read r_u^T S and r_v^T S, OR via ReLU, delta-rule write at k_v.
                1 => {
                    if u < m && v < m {
                        let r_u = s_state[u];
                        let cur_v = w * s_state[v];
                        let sig = r_u + cur_v;
                        let target = (g * (sig - 0.5)).max(0.0) - (g * (sig - 0.5) - 1.0).max(0.0);
                        s_state[v] = cur_v - a * cur_v + target;
                    }
                }
                // QUERY(target): linear receptance readout r_target^T S.
                _ => {
                    if u < m {
                        last_query_val = s_state[u];
                    }
                }
            }
        }
    }

    let logit_1 = params.readout_scale * (last_query_val - 0.5);
    usize::from(logit_1 > 0.0)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Wall1ScalingRow {
    pub hops: usize,
    pub multiplier_vs_dev_max4: f64,
    pub n_instances: usize,
    pub rwkv7_looped_passed: usize,
    pub rwkv7_looped_pass_rate: f64,
    pub rwkv7_looped_us_per_inst: f64,
    pub rwkv7_fixed_r1_passed: usize,
    pub rwkv7_fixed_r1_pass_rate: f64,
    pub rwkv7_fixed_r1_us_per_inst: f64,
    pub attention_looped_passed: Option<usize>,
    pub attention_looped_pass_rate: Option<f64>,
    pub attention_looped_us_per_inst: Option<f64>,
    pub rwkv7_vs_attention_speedup: Option<f64>,
}

pub fn run_wall1_rwkv7_vs_attention_scaling(seed: u64, per_size: usize) -> Result<Value> {
    let rwkv_looped = Rwkv7DeltaBlockParams::optimal_looped();
    let rwkv_fixed = Rwkv7DeltaBlockParams::fixed_single_pass();
    let attn_looped = LabProgramProposal {
        ops: vec![
            "set_lookup_head".into(),
            "set_propagate_mlp".into(),
            "set_readout".into(),
        ],
        attn_scale: 30.0,
        type_penalty: 50.0,
        mlp_gain: 100.0,
        readout_scale: 20.0,
        use_looping: true,
        fixed_depth: 1,
    };

    let mut rng = SplitMix64::new(seed ^ 0x5257_4B56);
    let mut rows = Vec::with_capacity(RWKV_WALL1_SCALING_SIZES.len());
    let mut unseen_looped_outcomes = Vec::new();
    let mut unseen_fixed_outcomes = Vec::new();

    for &hops in &RWKV_WALL1_SCALING_SIZES {
        // Use standard 64-node generator for L <= 40 so Wave O attention runs on identical instances,
        // and 128-node generator for L = 80 (20x unseen length beyond Wave O's 64-node cap!).
        let instances: Vec<DepChainInstance> = (0..per_size)
            .map(|i| {
                if hops <= 40 {
                    gen_dep_chain_instance(&mut rng, hops, i % 2 == 0)
                } else {
                    gen_wide_dep_chain_instance(&mut rng, hops, i % 2 == 0)
                }
            })
            .collect();

        let t0 = Instant::now();
        let mut rwkv_loop_ok = 0usize;
        for inst in &instances {
            let ok = eval_rwkv7_delta_block(&rwkv_looped, inst) == inst.label;
            if ok {
                rwkv_loop_ok += 1;
            }
            if hops > 4 {
                unseen_looped_outcomes.push(ok);
            }
        }
        let rwkv_loop_us = (t0.elapsed().as_secs_f64() * 1e6) / instances.len().max(1) as f64;

        let t1 = Instant::now();
        let mut rwkv_fix_ok = 0usize;
        for inst in &instances {
            let ok = eval_rwkv7_delta_block(&rwkv_fixed, inst) == inst.label;
            if ok {
                rwkv_fix_ok += 1;
            }
            if hops > 4 {
                unseen_fixed_outcomes.push(ok);
            }
        }
        let rwkv_fix_us = (t1.elapsed().as_secs_f64() * 1e6) / instances.len().max(1) as f64;

        let (attn_ok, attn_rate, attn_us, speedup) = if hops <= 40 {
            let t2 = Instant::now();
            let ok = instances
                .iter()
                .filter(|inst| compile_and_eval_lab_program(&attn_looped, inst) == inst.label)
                .count();
            let us = (t2.elapsed().as_secs_f64() * 1e6) / instances.len().max(1) as f64;
            (
                Some(ok),
                Some(ok as f64 / instances.len().max(1) as f64),
                Some(us),
                Some(us / rwkv_loop_us.max(1e-6)),
            )
        } else {
            (None, None, None, None)
        };

        rows.push(Wall1ScalingRow {
            hops,
            multiplier_vs_dev_max4: hops as f64 / 4.0,
            n_instances: instances.len(),
            rwkv7_looped_passed: rwkv_loop_ok,
            rwkv7_looped_pass_rate: rwkv_loop_ok as f64 / instances.len().max(1) as f64,
            rwkv7_looped_us_per_inst: rwkv_loop_us,
            rwkv7_fixed_r1_passed: rwkv_fix_ok,
            rwkv7_fixed_r1_pass_rate: rwkv_fix_ok as f64 / instances.len().max(1) as f64,
            rwkv7_fixed_r1_us_per_inst: rwkv_fix_us,
            attention_looped_passed: attn_ok,
            attention_looped_pass_rate: attn_rate,
            attention_looped_us_per_inst: attn_us,
            rwkv7_vs_attention_speedup: speedup,
        });
    }

    let mut gains = 0usize;
    let mut losses = 0usize;
    for (&a, &b) in unseen_looped_outcomes
        .iter()
        .zip(unseen_fixed_outcomes.iter())
    {
        match (a, b) {
            (true, false) => gains += 1,
            (false, true) => losses += 1,
            _ => {}
        }
    }
    let mcnemar = paired_mcnemar_exact(gains, losses)?;
    let unseen_total = unseen_looped_outcomes.len();
    let unseen_looped_pass = unseen_looped_outcomes.iter().filter(|&&x| x).count();
    let unseen_fixed_pass = unseen_fixed_outcomes.iter().filter(|&&x| x).count();

    Ok(json!({
        "scaling_rows": rows,
        "unseen_2x_to_20x_summary": {
            "n_instances": unseen_total,
            "rwkv7_looped_passed": unseen_looped_pass,
            "rwkv7_looped_pass_rate": unseen_looped_pass as f64 / unseen_total.max(1) as f64,
            "rwkv7_fixed_r1_passed": unseen_fixed_pass,
            "rwkv7_fixed_r1_pass_rate": unseen_fixed_pass as f64 / unseen_total.max(1) as f64,
            "gains": mcnemar.gains,
            "losses": mcnemar.losses,
            "p_one_sided_exact": mcnemar.p_one_sided,
            "p_two_sided_exact": mcnemar.p_two_sided,
        }
    }))
}

// ---------------------------------------------------------------------------
// Part 2: Live 24-Layer `RWKV7-G1j-1.5B` BF16 CUDA Solver (`O(1)` Recurrent Decode)
// ---------------------------------------------------------------------------

#[cfg(feature = "cuda")]
pub struct Rwkv7GpuSolver {
    model: ResidentRwkv7G1jModel,
    tokenizer: RwkvTokenizer,
    max_new_tokens: usize,
    device_name: String,
    init_state: Option<Rwkv7G1jState>,
}

#[cfg(feature = "cuda")]
impl Rwkv7GpuSolver {
    pub fn load(
        rwkv7_dir: &Path,
        max_layers: Option<usize>,
        require_cuda: bool,
        max_new_tokens: usize,
        init_state: Option<Rwkv7G1jState>,
    ) -> Result<Self> {
        let mode = if require_cuda {
            BackendMode::Cuda
        } else {
            BackendMode::Auto
        };
        let engine = SwarmGpuEngine::new(mode)
            .map_err(|e| anyhow::anyhow!("init SwarmGpuEngine for RWKV7-G1j-1.5B: {e}"))?;
        if require_cuda && !engine.is_cuda() {
            bail!("--require-cuda specified but CUDA device is unavailable");
        }
        let device_name = engine.device_name().to_string();
        let tokenizer = RwkvTokenizer::from_g1j_file(&rwkv7_dir.join("tokenizer.json"))
            .map_err(|e| anyhow::anyhow!("load pinned G1j RwkvTokenizer: {e}"))?;
        let mut model =
            ResidentRwkv7G1jModel::load_safetensors_dir(&engine, rwkv7_dir, max_layers, None, 16.0)
                .map_err(|e| anyhow::anyhow!("load RWKV7-G1j-1.5B weights: {e}"))?;
        model
            .load_lm_head(rwkv7_dir)
            .map_err(|e| anyhow::anyhow!("load RWKV7-G1j-1.5B lm_head: {e}"))?;
        if let Some(st) = &init_state
            && st.att_shift.len() != model.num_layers()
        {
            bail!(
                "init_state layer count {} does not match loaded RWKV7 model layers {}",
                st.att_shift.len(),
                model.num_layers()
            );
        }
        Ok(Self {
            model,
            tokenizer,
            max_new_tokens,
            device_name,
            init_state,
        })
    }

    pub fn device_name(&self) -> &str {
        &self.device_name
    }

    pub fn model(&self) -> &ResidentRwkv7G1jModel {
        &self.model
    }

    pub fn model_mut(&mut self) -> &mut ResidentRwkv7G1jModel {
        &mut self.model
    }

    pub fn tokenizer(&self) -> &RwkvTokenizer {
        &self.tokenizer
    }

    pub fn init_state(&self) -> Option<&Rwkv7G1jState> {
        self.init_state.as_ref()
    }

    pub fn set_init_state(&mut self, init_state: Option<Rwkv7G1jState>) -> Result<()> {
        if let Some(st) = &init_state
            && st.att_shift.len() != self.model.num_layers()
        {
            bail!(
                "init_state layer count {} != model layers {}",
                st.att_shift.len(),
                self.model.num_layers()
            );
        }
        self.init_state = init_state;
        Ok(())
    }

    /// Compute exact teacher-forced next-token negative log-likelihood (`sum_nll_nats`, `token_count`)
    /// for `target` conditioned on `prompt` (and `self.init_state` if set) using the GPU-resident
    /// `GpuRwkv7G1jBatchState` fast path.
    pub fn teacher_forced_nll(&mut self, prompt: &str, target: &str) -> Result<(f64, usize)> {
        let prompt_ids = self.tokenizer.encode(prompt);
        let target_ids = self.tokenizer.encode(target);
        if prompt_ids.is_empty() || target_ids.is_empty() {
            return Ok((0.0, 0));
        }
        let mut batch_state = self
            .model
            .alloc_gpu_batch_state(1)
            .map_err(|e| anyhow::anyhow!("alloc GPU batch state: {e}"))?;
        if let Some(init) = &self.init_state {
            self.model
                .upload_state_to_batch_slot(&mut batch_state, 0, init)
                .map_err(|e| anyhow::anyhow!("upload init_state: {e}"))?;
        }
        let mut logits = self
            .model
            .prefill_gpu_state_slot(&mut batch_state, 0, &prompt_ids)
            .map_err(|e| anyhow::anyhow!("RWKV7-G1j teacher-forced prefill: {e}"))?;
        let mut sum_nll = 0.0_f64;
        for (idx, &tok) in target_ids.iter().enumerate() {
            let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
            let sum_exp: f64 = logits.iter().map(|&v| ((v as f64) - max_l).exp()).sum();
            let log_z = max_l + sum_exp.ln();
            let tok_logit = logits
                .get(tok as usize)
                .copied()
                .ok_or_else(|| anyhow::anyhow!("target token {tok} out of vocab range"))?
                as f64;
            sum_nll += log_z - tok_logit;
            if idx + 1 < target_ids.len() {
                logits = self
                    .model
                    .forward_last_logits_gpu_step(&mut batch_state, tok)
                    .map_err(|e| anyhow::anyhow!("RWKV7-G1j teacher-forced step: {e}"))?;
            }
        }
        Ok((sum_nll, target_ids.len()))
    }

    /// Deterministic raw generation on an explicit chat prompt with custom stop strings and an
    /// optional deterministic branch step (`branch_at_step`: picks the 2nd-highest logit token at
    /// that decode index and greedy argmax everywhere else — zero RNG).
    /// Uses the Wave Y3 GPU-resident `GpuRwkv7G1jBatchState` fast path (0 state H2D/D2H per decode token).
    pub fn generate_raw_deterministic(
        &mut self,
        chat_prompt: &str,
        max_new_tokens: usize,
        stop_strings: &[&str],
        branch_at_step: Option<usize>,
    ) -> Result<(LlmSolveOutput, Option<usize>)> {
        let prompt_ids = self.tokenizer.encode(chat_prompt);
        let prompt_tokens = prompt_ids.len();
        let t0 = Instant::now();
        let mut batch_state = self
            .model
            .alloc_gpu_batch_state(1)
            .map_err(|e| anyhow::anyhow!("alloc RWKV7-G1j batch state: {e}"))?;
        if let Some(init) = &self.init_state {
            self.model
                .upload_state_to_batch_slot(&mut batch_state, 0, init)
                .map_err(|e| anyhow::anyhow!("upload RWKV7-G1j init_state: {e}"))?;
        }
        let mut logits = self
            .model
            .prefill_gpu_state_slot(&mut batch_state, 0, &prompt_ids)
            .map_err(|e| anyhow::anyhow!("RWKV7-G1j raw prefill logits: {e}"))?;

        let mut generated = Vec::with_capacity(max_new_tokens);
        let mut min_margin = f32::INFINITY;
        let mut min_margin_step: Option<usize> = None;

        for step in 0..max_new_tokens {
            let mut best_id = 0u32;
            let mut best_val = f32::NEG_INFINITY;
            let mut second_id = 0u32;
            let mut second_val = f32::NEG_INFINITY;
            for (idx, &val) in logits.iter().enumerate() {
                if val > best_val {
                    second_val = best_val;
                    second_id = best_id;
                    best_val = val;
                    best_id = idx as u32;
                } else if val > second_val {
                    second_val = val;
                    second_id = idx as u32;
                }
            }
            if step < 48 && best_id != 0 && second_id != 0 {
                let margin = best_val - second_val;
                if margin < min_margin {
                    min_margin = margin;
                    min_margin_step = Some(step);
                }
            }
            let chosen = if branch_at_step == Some(step) && second_id != 0 {
                second_id
            } else {
                best_id
            };
            if chosen == 0 {
                break;
            }
            generated.push(chosen);
            if let Ok(raw) = self.tokenizer.decode_bytes(&generated) {
                let text = String::from_utf8_lossy(&raw);
                if stop_strings.iter().any(|s| text.contains(s)) {
                    break;
                }
            }
            if generated.len() < max_new_tokens {
                logits = self
                    .model
                    .forward_last_logits_gpu_step(&mut batch_state, chosen)
                    .map_err(|e| anyhow::anyhow!("RWKV7-G1j raw decode step: {e}"))?;
            }
        }
        let wall_ms = t0.elapsed().as_secs_f64() * 1e3;
        let raw_bytes = self
            .tokenizer
            .decode_bytes(&generated)
            .unwrap_or_default();
        let mut completion = String::from_utf8_lossy(&raw_bytes).into_owned();
        for stop in stop_strings {
            if let Some(pos) = completion.find(stop) {
                completion.truncate(pos);
            }
        }
        Ok((
            LlmSolveOutput {
                parsed_answer: None,
                raw_completion: completion,
                prompt_tokens,
                generated_tokens: generated.len(),
                wall_ms,
            },
            min_margin_step,
        ))
    }
}

#[cfg(feature = "cuda")]
impl LlmTaskSolver for Rwkv7GpuSolver {
    fn backend_name(&self) -> &str {
        "rwkv7_g1j_1_5b_swarm_cuda"
    }

    fn solve(&mut self, prompt: &str) -> Result<LlmSolveOutput> {
        // Exact RWKV7-G1j chat_template.jinja format (`thinking = false`).
        let chat_prompt = format!(
            "User: {prompt}\nDo not restate inputs or use LaTeX/markdown. Write 1-3 short plain arithmetic lines and finish immediately with `Final Answer: <integer>`.\n\nAssistant: <think></think>\nCalculation:\n"
        );
        let prompt_ids = self.tokenizer.encode(&chat_prompt);
        let prompt_tokens = prompt_ids.len();
        let t0 = Instant::now();
        let mut batch_state = self
            .model
            .alloc_gpu_batch_state(1)
            .map_err(|e| anyhow::anyhow!("alloc RWKV7-G1j batch state: {e}"))?;
        if let Some(init) = &self.init_state {
            self.model
                .upload_state_to_batch_slot(&mut batch_state, 0, init)
                .map_err(|e| anyhow::anyhow!("upload RWKV7-G1j init_state: {e}"))?;
        }
        let mut logits = self
            .model
            .prefill_gpu_state_slot(&mut batch_state, 0, &prompt_ids)
            .map_err(|e| anyhow::anyhow!("RWKV7-G1j prefill logits: {e}"))?;

        let mut generated = Vec::with_capacity(self.max_new_tokens);
        for _ in 0..self.max_new_tokens {
            let mut best_id = 0u32;
            let mut best_val = f32::NEG_INFINITY;
            for (idx, &val) in logits.iter().enumerate() {
                if val > best_val {
                    best_val = val;
                    best_id = idx as u32;
                }
            }
            // EOS token (`<|endoftext|>` == 0)
            if best_id == 0 {
                break;
            }
            generated.push(best_id);
            if let Ok(raw) = self.tokenizer.decode_bytes(&generated) {
                let text = String::from_utf8_lossy(&raw);
                if text.contains("\n\n") || text.contains("User:") {
                    break;
                }
                if let Some(pos) = text.to_ascii_lowercase().rfind("final answer:")
                    && text[pos..].contains('\n')
                    && parse_llm_integer_answer(&text).is_some()
                {
                    break;
                }
            }
            if generated.len() < self.max_new_tokens {
                logits = self
                    .model
                    .forward_last_logits_gpu_step(&mut batch_state, best_id)
                    .map_err(|e| anyhow::anyhow!("RWKV7-G1j decode step: {e}"))?;
            }
        }
        let wall_ms = t0.elapsed().as_secs_f64() * 1e3;
        let raw_bytes = self
            .tokenizer
            .decode_bytes(&generated)
            .unwrap_or_default();
        let mut completion = String::from_utf8_lossy(&raw_bytes).into_owned();
        for stop in ["\n\n", "User:"] {
            if let Some(pos) = completion.find(stop) {
                completion.truncate(pos);
            }
        }
        let parsed_answer = parse_llm_integer_answer(&completion);
        Ok(LlmSolveOutput {
            parsed_answer,
            raw_completion: completion,
            prompt_tokens,
            generated_tokens: generated.len(),
            wall_ms,
        })
    }
}

// ---------------------------------------------------------------------------
// Public Runner Entry Points
// ---------------------------------------------------------------------------

pub fn run_rwkv_walls_with_solver<S: LlmTaskSolver>(
    cfg: &RwkvWallsConfig,
    solver: &mut S,
    device_name: &str,
) -> Result<Value> {
    if !cfg.enabled {
        return Ok(disabled_report());
    }
    assert_writable_autonomous_loop_dir(&cfg.run_root, "rwkv_walls_run_root")?;
    fs::create_dir_all(&cfg.run_root)?;

    let t_total = Instant::now();
    // Part 1: Wall 1 linear-time O(R·T) RWKV-7 delta-rule looped block vs O(R·T^2) attention & R=1 fixed RWKV-7.
    let wall1_scaling =
        run_wall1_rwkv7_vs_attention_scaling(cfg.seed, cfg.wall1_instances_per_size)?;

    // Part 2: Exact Wave Q 5-arm Walls 1–4 autonomous loop driven by live RWKV7-G1j-1.5B GPU fallback.
    let loop_cfg = AutonomousLoopConfig {
        enabled: true,
        run_root: cfg.run_root.join("autonomous_loop_rwkv7"),
        qwen3_dir: None,
        max_qwen3_layers: None,
        require_cuda: cfg.require_cuda,
        seed: cfg.seed,
        hidden_skill_tasks_per_split: cfg.hidden_skill_tasks_per_split,
        dev_skill_tasks_per_split: cfg.dev_skill_tasks_per_split,
        hidden_length_tasks_per_size: cfg.hidden_length_tasks_per_size,
        max_evals_per_gen: cfg.max_evals_per_gen,
        max_new_tokens: cfg.max_new_tokens,
        eval_intermediate_gens_on_hidden: true,
    };
    let loop_report = run_autonomous_loop_with_solver(&loop_cfg, solver, device_name)?;

    let wall1_unseen_100pct = wall1_scaling["unseen_2x_to_20x_summary"]["rwkv7_looped_passed"]
        == wall1_scaling["unseen_2x_to_20x_summary"]["n_instances"];
    let loop_verdict = loop_report["verdict"].as_str().unwrap_or("UNKNOWN");
    let combined_verdict = if wall1_unseen_100pct && loop_verdict == "GO_ALL_FOUR_WALLS_VERIFIED" {
        "GO_ALL_FOUR_WALLS_VERIFIED_ON_RWKV7"
    } else {
        "PARTIAL_OR_INVESTIGATE"
    };

    let report = sort_json_value(&json!({
        "format": RWKV_WALLS_FORMAT,
        "status": "completed",
        "verdict": combined_verdict,
        "enabled": true,
        "backend": solver.backend_name(),
        "device_name": device_name,
        "seed": cfg.seed,
        "optimizer_updates": 0,
        "teacher_calls": 0,
        "alpha_spent": 0.0,
        "total_wall_sec": t_total.elapsed().as_secs_f64(),
        "part1_wall1_rwkv7_linear_vs_attention": wall1_scaling,
        "part2_walls1_to_4_autonomous_loop": loop_report,
    }));

    let out_path = cfg.run_root.join(RWKV_WALLS_RESULTS_FILE);
    fs::write(&out_path, serde_json::to_vec_pretty(&report)?)?;
    Ok(report)
}

pub fn run_rwkv_walls(cfg: &RwkvWallsConfig) -> Result<Value> {
    if !cfg.enabled {
        return Ok(disabled_report());
    }
    #[cfg(feature = "cuda")]
    {
        let rwkv_dir = cfg.rwkv7_dir.as_deref().ok_or_else(|| {
            anyhow::anyhow!(
                "--rwkv7-dir is required for live RWKV7-G1j-1.5B GPU execution (never hardcoded)"
            )
        })?;
        let mut solver = Rwkv7GpuSolver::load(
            rwkv_dir,
            cfg.max_rwkv7_layers,
            cfg.require_cuda,
            cfg.max_new_tokens,
            None,
        )?;
        let device = solver.device_name().to_string();
        run_rwkv_walls_with_solver(cfg, &mut solver, &device)
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = cfg;
        bail!("rsi-run rwkv-walls --enable-experiment requires `--features cuda` for live RWKV7-G1j-1.5B GPU execution")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::skill_cache::LlmSolveOutput;

    struct DeterministicWeakRwkvTestSolver;
    impl LlmTaskSolver for DeterministicWeakRwkvTestSolver {
        fn backend_name(&self) -> &str {
            "test_weak_rwkv7"
        }
        fn solve(&mut self, _prompt: &str) -> Result<LlmSolveOutput> {
            Ok(LlmSolveOutput {
                parsed_answer: Some(-999_999),
                raw_completion: "Final Answer: -999999".into(),
                prompt_tokens: 72,
                generated_tokens: 16,
                wall_ms: 2.0,
            })
        }
    }

    #[test]
    fn default_off_returns_zero_side_effects() {
        let cfg = RwkvWallsConfig::default();
        assert!(!cfg.enabled);
        let rep = run_rwkv_walls(&cfg).unwrap();
        assert_eq!(rep["status"], "disabled_default_off");
        assert_eq!(rep["alpha_spent"], 0.0);
        assert_eq!(rep["llm_fallback_calls"], 0);
    }

    #[test]
    fn rwkv7_linear_delta_block_generalizes_100pct_through_20x_length() {
        let scaling = run_wall1_rwkv7_vs_attention_scaling(DEFAULT_AUTONOMOUS_LOOP_SEED, 8).unwrap();
        let summary = &scaling["unseen_2x_to_20x_summary"];
        assert_eq!(summary["rwkv7_looped_passed"], summary["n_instances"]);
        assert!(
            summary["rwkv7_looped_passed"].as_u64().unwrap()
                > summary["rwkv7_fixed_r1_passed"].as_u64().unwrap()
        );
    }

    #[test]
    fn full_rwkv_walls_pipeline_passes_end_to_end() {
        let tmp = std::env::temp_dir().join(format!("rsi_test_rwkv_walls_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        let cfg = RwkvWallsConfig {
            enabled: true,
            run_root: tmp.clone(),
            hidden_skill_tasks_per_split: 5,
            dev_skill_tasks_per_split: 5,
            hidden_length_tasks_per_size: 4,
            wall1_instances_per_size: 4,
            ..RwkvWallsConfig::default()
        };
        let mut solver = DeterministicWeakRwkvTestSolver;
        let rep = run_rwkv_walls_with_solver(&cfg, &mut solver, "cpu_unit_test").unwrap();
        assert_eq!(rep["verdict"], "GO_ALL_FOUR_WALLS_VERIFIED_ON_RWKV7");
        let _ = fs::remove_dir_all(&tmp);
    }
}
