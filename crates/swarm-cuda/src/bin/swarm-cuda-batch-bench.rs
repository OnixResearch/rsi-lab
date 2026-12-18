//! Parity & throughput verification benchmark for Wave Y3 CUDA batched decode:
//! - RWKV7-G1j-1.5B: legacy B=1 (`Rwkv7G1jState` per-token H2D/D2H) vs GPU-resident B=1 vs
//!   GPU-resident B=8 batched (`GpuRwkv7G1jBatchState` + `rwkv7_wkv_batch_step_hd64_f32`).
//! - Qwen3-8B: legacy B=1 no-cache (`O(T^2)` re-prefill) vs GPU-resident KV-cached B=1 vs
//!   GPU-resident KV-cached B=8 batched (`GpuQwen3KvCache` + `qwen3_attn_kv_decode_f32`).

use std::path::{Path, PathBuf};
use std::time::Instant;

use serde::Serialize;
use swarm_cuda::{
    BackendMode, ResidentQwen3Encoder, ResidentRwkv7G1jModel, SwarmGpuEngine, cosine_similarity,
    max_abs_diff,
};

#[derive(Serialize)]
struct ModelBatchBenchReport {
    model: String,
    num_layers: usize,
    batch_size: usize,
    max_new_tokens: usize,
    prompt_lens: Vec<usize>,
    legacy_b1_wall_ms: f64,
    legacy_b1_tok_s: f64,
    cached_b1_wall_ms: f64,
    cached_b1_tok_s: f64,
    batched_wall_ms: f64,
    batched_tok_s: f64,
    speedup_b1_vs_legacy: f64,
    speedup_batch_vs_legacy: f64,
    max_abs_logit_diff_b1: f32,
    min_logit_cos_b1: f32,
    max_abs_logit_diff_batch: f32,
    min_logit_cos_batch: f32,
    exact_greedy_match_b1: bool,
    exact_greedy_match_batch: bool,
    exact_greedy_match_cached_b1_vs_batch: bool,
    matched_tokens_b1: usize,
    matched_tokens_batch: usize,
    total_tokens: usize,
    parity_passed: bool,
}

#[derive(Serialize)]
struct BatchBenchOutput {
    device_name: String,
    is_cuda: bool,
    compute_capability: Option<(i32, i32)>,
    rwkv7_g1j: Option<ModelBatchBenchReport>,
    qwen3_8b: Option<ModelBatchBenchReport>,
    all_parity_passed: bool,
}

fn argmax_f32(logits: &[f32]) -> u32 {
    let mut best_id = 0u32;
    let mut best_val = f32::NEG_INFINITY;
    for (idx, &v) in logits.iter().enumerate() {
        if v > best_val {
            best_val = v;
            best_id = idx as u32;
        }
    }
    best_id
}

fn count_matched_tokens(a: &[Vec<u32>], b: &[Vec<u32>]) -> usize {
    a.iter()
        .zip(b.iter())
        .map(|(sa, sb)| {
            sa.iter()
                .zip(sb.iter())
                .filter(|(ta, tb)| ta == tb)
                .count()
        })
        .sum()
}

fn bench_rwkv7(
    engine: &SwarmGpuEngine,
    dir: &Path,
    batch_size: usize,
    max_new_tokens: usize,
    prompt_len: usize,
) -> Result<ModelBatchBenchReport, Box<dyn std::error::Error>> {
    let mut model = ResidentRwkv7G1jModel::load_safetensors_dir(engine, dir, None, None, 16.0)?;
    model.load_lm_head(dir)?;

    // Build B distinct variable-length prompts in valid vocab range
    let vocab_cap = model.config.vocab_size.min(30_000);
    let mut prompts: Vec<Vec<u32>> = Vec::with_capacity(batch_size);
    for b in 0..batch_size {
        let len = (prompt_len.saturating_sub(batch_size) + 4 + (b * 3) % (batch_size.max(1) * 2))
            .max(4);
        let toks: Vec<u32> = (0..len)
            .map(|i| (((b * 997 + i * 31 + 101) % (vocab_cap - 10)) + 10) as u32)
            .collect();
        prompts.push(toks);
    }
    let prompt_lens: Vec<usize> = prompts.iter().map(Vec::len).collect();

    // Warmup GPU kernels
    let _ = model.generate_greedy(&prompts[0], 2, &[])?;

    // 1. Legacy B=1 path across all B prompts (measures real legacy wall clock + reference logits/tokens)
    let mut legacy_gens: Vec<Vec<u32>> = Vec::with_capacity(batch_size);
    let mut legacy_step_logits: Vec<Vec<Vec<f32>>> = Vec::with_capacity(batch_size);
    let t_leg = Instant::now();
    for p in &prompts {
        let mut st = model.zero_state();
        let mut logits = model.forward_last_logits_step(&mut st, p)?;
        let mut gen_toks = Vec::with_capacity(max_new_tokens);
        let mut step_ls = Vec::with_capacity(max_new_tokens.min(4));
        for step in 0..max_new_tokens {
            if step < 4 {
                step_ls.push(logits.clone());
            }
            let tok = argmax_f32(&logits);
            gen_toks.push(tok);
            if step + 1 < max_new_tokens {
                logits = model.forward_last_logits_step(&mut st, &[tok])?;
            }
        }
        legacy_gens.push(gen_toks);
        legacy_step_logits.push(step_ls);
    }
    let legacy_b1_wall_ms = t_leg.elapsed().as_secs_f64() * 1e3;
    let total_gen_tokens = (batch_size * max_new_tokens) as f64;
    let legacy_b1_tok_s = total_gen_tokens / (legacy_b1_wall_ms * 1e-3);

    // 2. GPU-resident B=1 path across all B prompts
    let mut cached_b1_gens: Vec<Vec<u32>> = Vec::with_capacity(batch_size);
    let t_b1 = Instant::now();
    for p in &prompts {
        cached_b1_gens.push(model.generate_greedy(p, max_new_tokens, &[])?);
    }
    let cached_b1_wall_ms = t_b1.elapsed().as_secs_f64() * 1e3;
    let cached_b1_tok_s = total_gen_tokens / (cached_b1_wall_ms * 1e-3);

    // 3. GPU-resident B=batch_size batched path
    let t_bat = Instant::now();
    let batched_gens = model.generate_greedy_batch(&prompts, max_new_tokens, &[])?;
    let batched_wall_ms = t_bat.elapsed().as_secs_f64() * 1e3;
    let batched_tok_s = total_gen_tokens / (batched_wall_ms * 1e-3);

    // 4. Exact logit error audit (first 4 decode steps) for B=1 GPU-resident and B=batch_size
    let mut max_diff_b1 = 0.0_f32;
    let mut min_cos_b1 = 1.0_f32;
    {
        let mut st = model.alloc_gpu_batch_state(1)?;
        let mut logits = model.prefill_gpu_state_slot(&mut st, 0, &prompts[0])?;
        let audit_steps = max_new_tokens.min(4);
        for (step, ref_logits) in legacy_step_logits[0].iter().take(audit_steps).enumerate() {
            max_diff_b1 = max_diff_b1.max(max_abs_diff(&logits, ref_logits));
            min_cos_b1 = min_cos_b1.min(cosine_similarity(&logits, ref_logits));
            let tok = argmax_f32(&logits);
            if step + 1 < audit_steps {
                logits = model.forward_last_logits_gpu_step(&mut st, tok)?;
            }
        }
    }

    let mut max_diff_batch = 0.0_f32;
    let mut min_cos_batch = 1.0_f32;
    {
        let mut bst = model.alloc_gpu_batch_state(batch_size)?;
        let mut cur_toks = Vec::with_capacity(batch_size);
        for (slot, p) in prompts.iter().enumerate() {
            let logits = model.prefill_gpu_state_slot(&mut bst, slot, p)?;
            max_diff_batch =
                max_diff_batch.max(max_abs_diff(&logits, &legacy_step_logits[slot][0]));
            min_cos_batch =
                min_cos_batch.min(cosine_similarity(&logits, &legacy_step_logits[slot][0]));
            cur_toks.push(argmax_f32(&logits));
        }
        for step in 1..max_new_tokens.min(4) {
            let step_logits = model.forward_last_logits_batch_step(&mut bst, &cur_toks)?;
            for (slot, (slot_logits, ref_steps)) in step_logits
                .iter()
                .zip(legacy_step_logits.iter())
                .enumerate()
            {
                max_diff_batch = max_diff_batch.max(max_abs_diff(slot_logits, &ref_steps[step]));
                min_cos_batch = min_cos_batch.min(cosine_similarity(slot_logits, &ref_steps[step]));
                cur_toks[slot] = argmax_f32(slot_logits);
            }
        }
    }

    let exact_greedy_match_b1 = cached_b1_gens == legacy_gens;
    let exact_greedy_match_batch = batched_gens == legacy_gens;
    let exact_greedy_match_cached_b1_vs_batch = batched_gens == cached_b1_gens;
    let matched_tokens_b1 = count_matched_tokens(&cached_b1_gens, &legacy_gens);
    let matched_tokens_batch = count_matched_tokens(&batched_gens, &legacy_gens);
    let total_tokens = batch_size * max_new_tokens;
    let parity_passed = (exact_greedy_match_b1 || max_diff_b1 <= 1e-3 || min_cos_b1 >= 0.9999)
        && (exact_greedy_match_batch || max_diff_batch <= 1e-3 || min_cos_batch >= 0.9999);

    Ok(ModelBatchBenchReport {
        model: "RWKV7-G1j-1.5B".to_string(),
        num_layers: model.num_layers(),
        batch_size,
        max_new_tokens,
        prompt_lens,
        legacy_b1_wall_ms,
        legacy_b1_tok_s,
        cached_b1_wall_ms,
        cached_b1_tok_s,
        batched_wall_ms,
        batched_tok_s,
        speedup_b1_vs_legacy: legacy_b1_wall_ms / cached_b1_wall_ms.max(1e-6),
        speedup_batch_vs_legacy: legacy_b1_wall_ms / batched_wall_ms.max(1e-6),
        max_abs_logit_diff_b1: max_diff_b1,
        min_logit_cos_b1: min_cos_b1,
        max_abs_logit_diff_batch: max_diff_batch,
        min_logit_cos_batch: min_cos_batch,
        exact_greedy_match_b1,
        exact_greedy_match_batch,
        exact_greedy_match_cached_b1_vs_batch,
        matched_tokens_b1,
        matched_tokens_batch,
        total_tokens,
        parity_passed,
    })
}

fn bench_qwen3(
    engine: &SwarmGpuEngine,
    dir: &Path,
    batch_size: usize,
    max_new_tokens: usize,
) -> Result<ModelBatchBenchReport, Box<dyn std::error::Error>> {
    let mut model = ResidentQwen3Encoder::load_safetensors_dir(engine, dir, None)?;
    model.load_lm_head(dir)?;

    let text_prompts: Vec<String> = (0..batch_size)
        .map(|i| {
            format!(
                "User: Compute the exact integer value of ({a} * {b} + {c}) mod {m}. Reply concisely with only the arithmetic steps and Final Answer.\nAssistant:",
                a = 17 + i * 7,
                b = 11 + i * 5,
                c = 23 + i * 13,
                m = 97 + i * 2
            )
        })
        .collect();
    let tokenized: Vec<Vec<u32>> = text_prompts
        .iter()
        .map(|p| model.tokenizer().encode_with_special(p))
        .collect();
    let prompt_lens: Vec<usize> = tokenized.iter().map(Vec::len).collect();

    // Warmup GPU kernels
    let _ = model.generate_greedy_ids_batch(&tokenized[..1], 2, &[])?;

    // 1. Legacy B=1 no-cache path across all B prompts
    let mut legacy_gens: Vec<Vec<u32>> = Vec::with_capacity(batch_size);
    let mut legacy_step_logits: Vec<Vec<Vec<f32>>> = Vec::with_capacity(batch_size);
    let t_leg = Instant::now();
    for p in &tokenized {
        let mut ids = p.clone();
        let mut gen_toks = Vec::with_capacity(max_new_tokens);
        let mut step_ls = Vec::with_capacity(max_new_tokens.min(4));
        for step in 0..max_new_tokens {
            let logits = model.forward_last_logits(&ids)?;
            if step < 4 {
                step_ls.push(logits.clone());
            }
            let tok = argmax_f32(&logits);
            gen_toks.push(tok);
            ids.push(tok);
        }
        legacy_gens.push(gen_toks);
        legacy_step_logits.push(step_ls);
    }
    let legacy_b1_wall_ms = t_leg.elapsed().as_secs_f64() * 1e3;
    let total_gen_tokens = (batch_size * max_new_tokens) as f64;
    let legacy_b1_tok_s = total_gen_tokens / (legacy_b1_wall_ms * 1e-3);

    // 2. GPU-resident KV-cached B=1 path across all B prompts
    let mut cached_b1_gens: Vec<Vec<u32>> = Vec::with_capacity(batch_size);
    let t_b1 = Instant::now();
    for p in &tokenized {
        let mut out = model.generate_greedy_ids_batch(std::slice::from_ref(p), max_new_tokens, &[])?;
        cached_b1_gens.push(out.pop().expect("b=1 output"));
    }
    let cached_b1_wall_ms = t_b1.elapsed().as_secs_f64() * 1e3;
    let cached_b1_tok_s = total_gen_tokens / (cached_b1_wall_ms * 1e-3);

    // 3. GPU-resident KV-cached B=batch_size batched path
    let t_bat = Instant::now();
    let batched_gens = model.generate_greedy_ids_batch(&tokenized, max_new_tokens, &[])?;
    let batched_wall_ms = t_bat.elapsed().as_secs_f64() * 1e3;
    let batched_tok_s = total_gen_tokens / (batched_wall_ms * 1e-3);

    // 4. Logit error audit (first 4 decode steps) for B=1 KV-cached and B=batch_size KV-cached
    let mut max_diff_b1 = 0.0_f32;
    let mut min_cos_b1 = 1.0_f32;
    {
        let mut cache = model.alloc_kv_cache(1, tokenized[0].len() + max_new_tokens)?;
        let mut logits = model
            .prefill_kv_cache_batch_logits(&mut cache, &tokenized[..1])?
            .pop()
            .unwrap();
        let audit_steps = max_new_tokens.min(4);
        for (step, ref_logits) in legacy_step_logits[0].iter().take(audit_steps).enumerate() {
            max_diff_b1 = max_diff_b1.max(max_abs_diff(&logits, ref_logits));
            min_cos_b1 = min_cos_b1.min(cosine_similarity(&logits, ref_logits));
            let tok = argmax_f32(&logits);
            if step + 1 < audit_steps {
                logits = model
                    .forward_last_logits_kv_batch_step(&mut cache, &[tok])?
                    .pop()
                    .unwrap();
            }
        }
    }

    let mut max_diff_batch = 0.0_f32;
    let mut min_cos_batch = 1.0_f32;
    {
        let max_seq = prompt_lens.iter().copied().max().unwrap_or(1) + max_new_tokens;
        let mut cache = model.alloc_kv_cache(batch_size, max_seq)?;
        let prefill_logits = model.prefill_kv_cache_batch_logits(&mut cache, &tokenized)?;
        let mut cur_toks = Vec::with_capacity(batch_size);
        for (slot_logits, ref_steps) in prefill_logits.iter().zip(legacy_step_logits.iter()) {
            max_diff_batch = max_diff_batch.max(max_abs_diff(slot_logits, &ref_steps[0]));
            min_cos_batch = min_cos_batch.min(cosine_similarity(slot_logits, &ref_steps[0]));
            cur_toks.push(argmax_f32(slot_logits));
        }
        for step in 1..max_new_tokens.min(4) {
            let step_logits = model.forward_last_logits_kv_batch_step(&mut cache, &cur_toks)?;
            for (slot, (slot_logits, ref_steps)) in step_logits
                .iter()
                .zip(legacy_step_logits.iter())
                .enumerate()
            {
                max_diff_batch = max_diff_batch.max(max_abs_diff(slot_logits, &ref_steps[step]));
                min_cos_batch = min_cos_batch.min(cosine_similarity(slot_logits, &ref_steps[step]));
                cur_toks[slot] = argmax_f32(slot_logits);
            }
        }
    }

    let exact_greedy_match_b1 = cached_b1_gens == legacy_gens;
    let exact_greedy_match_batch = batched_gens == legacy_gens;
    let exact_greedy_match_cached_b1_vs_batch = batched_gens == cached_b1_gens;
    let matched_tokens_b1 = count_matched_tokens(&cached_b1_gens, &legacy_gens);
    let matched_tokens_batch = count_matched_tokens(&batched_gens, &legacy_gens);
    let total_tokens = batch_size * max_new_tokens;
    let parity_passed = (exact_greedy_match_b1 || max_diff_b1 <= 1e-3 || min_cos_b1 >= 0.9999)
        && (exact_greedy_match_batch || max_diff_batch <= 1e-3 || min_cos_batch >= 0.9999);

    Ok(ModelBatchBenchReport {
        model: "Qwen3-8B".to_string(),
        num_layers: model.num_layers(),
        batch_size,
        max_new_tokens,
        prompt_lens,
        legacy_b1_wall_ms,
        legacy_b1_tok_s,
        cached_b1_wall_ms,
        cached_b1_tok_s,
        batched_wall_ms,
        batched_tok_s,
        speedup_b1_vs_legacy: legacy_b1_wall_ms / cached_b1_wall_ms.max(1e-6),
        speedup_batch_vs_legacy: legacy_b1_wall_ms / batched_wall_ms.max(1e-6),
        max_abs_logit_diff_b1: max_diff_b1,
        min_logit_cos_b1: min_cos_b1,
        max_abs_logit_diff_batch: max_diff_batch,
        min_logit_cos_batch: min_cos_batch,
        exact_greedy_match_b1,
        exact_greedy_match_batch,
        exact_greedy_match_cached_b1_vs_batch,
        matched_tokens_b1,
        matched_tokens_batch,
        total_tokens,
        parity_passed,
    })
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    let mut rwkv7_dir: Option<PathBuf> = None;
    let mut qwen3_dir: Option<PathBuf> = None;
    let mut batch_size = 8usize;
    let mut max_new_tokens = 32usize;
    let mut prompt_len = 64usize;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--rwkv7-dir" => {
                i += 1;
                rwkv7_dir = args.get(i).map(PathBuf::from);
            }
            "--qwen3-dir" => {
                i += 1;
                qwen3_dir = args.get(i).map(PathBuf::from);
            }
            "--batch" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    batch_size = v.parse()?;
                }
            }
            "--max-new-tokens" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    max_new_tokens = v.parse()?;
                }
            }
            "--prompt-len" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    prompt_len = v.parse()?;
                }
            }
            other => {
                eprintln!("Unknown argument: {other}");
                std::process::exit(2);
            }
        }
        i += 1;
    }

    let engine = SwarmGpuEngine::new(BackendMode::Auto)?;
    let rwkv7_g1j = if let Some(ref dir) = rwkv7_dir {
        Some(bench_rwkv7(&engine, dir, batch_size, max_new_tokens, prompt_len)?)
    } else {
        None
    };
    let qwen3_8b = if let Some(ref dir) = qwen3_dir {
        Some(bench_qwen3(&engine, dir, batch_size, max_new_tokens)?)
    } else {
        None
    };

    let all_parity_passed = rwkv7_g1j.as_ref().is_none_or(|r| r.parity_passed)
        && qwen3_8b.as_ref().is_none_or(|r| r.parity_passed);

    let output = BatchBenchOutput {
        device_name: engine.device_name().to_string(),
        is_cuda: engine.is_cuda(),
        compute_capability: engine.compute_capability(),
        rwkv7_g1j,
        qwen3_8b,
        all_parity_passed,
    };

    println!("{}", serde_json::to_string_pretty(&output)?);
    if !all_parity_passed {
        eprintln!("FAIL: Wave Y3 batched CUDA parity check failed");
        std::process::exit(1);
    }
    Ok(())
}
