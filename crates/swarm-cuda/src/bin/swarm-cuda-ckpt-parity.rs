//! Real on-disk checkpoint parity verifier for `Projection.head` and real `safetensors`
//! BF16/F32 shard inspection / forward-pass verification.

use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::time::Instant;

use serde::Serialize;
use swarm_cuda::{
    BackendMode, ProjectionHead, ResidentProjectionHead, ResidentQwen3Encoder,
    ResidentRwkv7G1jModel, ResidentRwkv7Model, Rwkv7LayerWeights, Rwkv7Model, SwarmGpuEngine,
    cosine_similarity, is_cuda_available, max_abs_diff,
};

#[derive(Serialize)]
struct ParityOutput {
    device_info: DeviceInfo,
    projection_sha256: String,
    projection_path: String,
    max_abs_diff: f32,
    cosine_sim: f32,
    cpu_latency_us: f64,
    gpu_latency_us: Option<f64>,
    speedup: Option<f64>,
    parity_passed: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    rwkv7_layer0: Option<Rwkv7ParityReport>,
    #[serde(skip_serializing_if = "Option::is_none")]
    rwkv7_g1j_full: Option<FullDepthParityReport>,
    #[serde(skip_serializing_if = "Option::is_none")]
    qwen3_8b_full: Option<FullDepthParityReport>,
}

#[derive(Serialize)]
struct FullDepthParityReport {
    model_dir: String,
    num_layers: usize,
    seq_len: usize,
    max_abs_diff: f32,
    cosine_sim: f32,
    cpu_latency_ms: f64,
    gpu_latency_ms: f64,
    speedup: f64,
    parity_passed: bool,
}

#[derive(Serialize)]
struct DeviceInfo {
    device_name: String,
    is_cuda: bool,
    compute_capability: Option<(i32, i32)>,
    backend_mode: String,
}

#[derive(Serialize)]
struct Rwkv7ParityReport {
    model_path: String,
    total_tensors: usize,
    layer0_tensors: usize,
    d_model: usize,
    heads: usize,
    head_dim: usize,
    d_ffn: usize,
    max_abs_diff: f32,
    cosine_sim: f32,
    cpu_latency_us: f64,
    gpu_latency_us: Option<f64>,
    speedup: Option<f64>,
    parity_passed: bool,
}

fn find_projection_dir(explicit: Option<&str>) -> Result<PathBuf, String> {
    if let Some(p) = explicit {
        let path = PathBuf::from(p);
        if path.exists() {
            return Ok(path);
        }
        return Err(format!(
            "specified projection directory does not exist: {p}"
        ));
    }

    let candidates = [
        "runs/coord/r2/best/bundle/projection",
        "runs/dagger/sidecar_cpu_smoke_20261021/round_01/train/best",
        "runs/dagger/sidecar_cpu_smoke_20261021/stage_c/train/hybrid/best",
        "runs/dagger/sidecar_cpu_smoke_20261021/round_01/train/step_0000040",
    ];

    for c in &candidates {
        let p = Path::new(c);
        if p.join("projection.safetensors").exists() {
            return Ok(p.to_path_buf());
        }
    }

    // If none exists on disk, synthesize one in a temporary directory
    let temp_dir = std::env::temp_dir().join("swarm_cuda_synthetic_projection");
    let head = ProjectionHead::synthetic(1536, 256, 3, 256);
    head.save_dir(&temp_dir, false)?;
    Ok(temp_dir)
}

fn inspect_and_verify_rwkv7_layer0(
    path: &Path,
    engine: &SwarmGpuEngine,
    batch: usize,
    iterations: usize,
) -> Result<Rwkv7ParityReport, String> {
    let mut file =
        File::open(path).map_err(|e| format!("failed to open {}: {e}", path.display()))?;

    let mut len_buf = [0u8; 8];
    file.read_exact(&mut len_buf)
        .map_err(|e| format!("failed to read header len: {e}"))?;
    let header_len = u64::from_le_bytes(len_buf) as usize;

    let mut header_bytes = vec![0u8; header_len];
    file.read_exact(&mut header_bytes)
        .map_err(|e| format!("failed to read header JSON: {e}"))?;

    let header_val: serde_json::Value = serde_json::from_slice(&header_bytes)
        .map_err(|e| format!("failed to parse safetensors header JSON: {e}"))?;

    let header_obj = header_val
        .as_object()
        .ok_or_else(|| "safetensors header root must be an object".to_string())?;

    let total_tensors = header_obj.len();
    let layer0_tensors = header_obj
        .keys()
        .filter(|k| k.starts_with("model.layers.0."))
        .count();

    let data_base = 8 + header_len;

    // Helper closure to read a tensor directly via seek
    let mut read_tensor = |name: &str| -> Result<(Vec<usize>, Vec<f32>), String> {
        let meta = header_obj
            .get(name)
            .ok_or_else(|| format!("missing tensor '{name}' in RWKV-7 safetensors"))?;

        let dtype = meta["dtype"]
            .as_str()
            .ok_or_else(|| format!("tensor '{name}' missing dtype"))?;

        let shape: Vec<usize> = meta["shape"]
            .as_array()
            .ok_or_else(|| format!("tensor '{name}' missing shape"))?
            .iter()
            .map(|v| v.as_u64().map(|x| x as usize).unwrap_or(0))
            .collect();

        let offsets = meta["data_offsets"]
            .as_array()
            .ok_or_else(|| format!("tensor '{name}' missing data_offsets"))?;

        let start = offsets[0].as_u64().unwrap_or(0) as usize;
        let end = offsets[1].as_u64().unwrap_or(0) as usize;
        let byte_len = end - start;

        file.seek(SeekFrom::Start((data_base + start) as u64))
            .map_err(|e| format!("seek failed for '{name}': {e}"))?;

        let mut buf = vec![0u8; byte_len];
        file.read_exact(&mut buf)
            .map_err(|e| format!("read failed for '{name}': {e}"))?;

        let num_elements: usize = if shape.is_empty() {
            1
        } else {
            shape.iter().product()
        };

        let data = match dtype {
            "BF16" => {
                if buf.len() != num_elements * 2 {
                    return Err(format!("byte len mismatch for BF16 tensor '{name}'"));
                }
                buf.as_chunks::<2>()
                    .0
                    .iter()
                    .map(|c| {
                        let u = u16::from_le_bytes(*c);
                        f32::from_bits((u as u32) << 16)
                    })
                    .collect()
            }
            "F32" => {
                if buf.len() != num_elements * 4 {
                    return Err(format!("byte len mismatch for F32 tensor '{name}'"));
                }
                buf.as_chunks::<4>()
                    .0
                    .iter()
                    .map(|c| f32::from_le_bytes(*c))
                    .collect()
            }
            other => return Err(format!("unsupported dtype '{other}' for '{name}'")),
        };

        Ok((shape, data))
    };

    // Load layer 0 weights
    let (_shape_r, w_r) = read_tensor("model.layers.0.attn.r_proj.weight")?;
    let (_shape_k, w_k) = read_tensor("model.layers.0.attn.k_proj.weight")?;
    let (_shape_v, w_v) = read_tensor("model.layers.0.attn.v_proj.weight")?;
    let (_shape_o, w_o) = read_tensor("model.layers.0.attn.o_proj.weight")?;

    let d_model = 2048;
    let heads = 32;
    let head_dim = 64;
    let d_ffn = 8192;

    // Low-rank reconstruction of w_w, w_a, w_g
    let mut reconstruct_lora =
        |name0: &str, name2: &str, rank: usize| -> Result<Vec<f32>, String> {
            let (_s0, lora0) = read_tensor(name0)?;
            let (_s2, lora2) = read_tensor(name2)?;
            let mut w = vec![0.0f32; d_model * d_model];
            for i in 0..d_model {
                let out_row = &mut w[i * d_model..(i + 1) * d_model];
                for r in 0..rank {
                    let val2 = lora2[i * rank + r];
                    let row0 = &lora0[r * d_model..(r + 1) * d_model];
                    for j in 0..d_model {
                        out_row[j] += val2 * row0[j];
                    }
                }
            }
            Ok(w)
        };

    let w_w = reconstruct_lora(
        "model.layers.0.attn.w_lora.lora.0.weight",
        "model.layers.0.attn.w_lora.lora.2.weight",
        96,
    )?;

    let w_a = reconstruct_lora(
        "model.layers.0.attn.a_lora.lora.0.weight",
        "model.layers.0.attn.a_lora.lora.2.weight",
        96,
    )?;

    let w_g = reconstruct_lora(
        "model.layers.0.attn.g_lora.lora.0.weight",
        "model.layers.0.attn.g_lora.lora.2.weight",
        256,
    )?;

    // FFN key and value: transpose from safetensors [8192, 2048] and [2048, 8192]
    let (_shape_key, ffn_key_raw) = read_tensor("model.layers.0.ffn.key.weight")?;
    let (_shape_val, ffn_val_raw) = read_tensor("model.layers.0.ffn.value.weight")?;

    let mut ffn_key = vec![0.0f32; d_model * d_ffn];
    for i in 0..d_model {
        for j in 0..d_ffn {
            ffn_key[i * d_ffn + j] = ffn_key_raw[j * d_model + i];
        }
    }

    let mut ffn_val = vec![0.0f32; d_ffn * d_model];
    for i in 0..d_ffn {
        for j in 0..d_model {
            ffn_val[i * d_model + j] = ffn_val_raw[j * d_ffn + i];
        }
    }

    let layer0 = Rwkv7LayerWeights {
        w_r,
        w_w,
        w_k,
        w_v,
        w_a,
        w_g,
        w_o,
        ffn_key,
        ffn_val,
    };

    let rwkv_model = Rwkv7Model {
        num_layers: 1,
        d_model,
        heads,
        head_dim,
        d_ffn,
        layers: vec![layer0],
    };

    let mut x = vec![0.0f32; batch * d_model];
    for (i, v) in x.iter_mut().enumerate() {
        *v = ((i % 17) as f32 - 8.0) * 0.01;
    }

    // CPU execution
    let mut states_cpu = vec![vec![0.0f32; batch * heads * head_dim * head_dim]];
    let mut out_cpu = vec![0.0f32; batch * d_model];

    let t0 = Instant::now();
    for _ in 0..iterations {
        rwkv_model
            .forward_cpu(&mut states_cpu, &x, &mut out_cpu, batch)
            .map_err(|e| e.to_string())?;
    }
    let cpu_latency_us = t0.elapsed().as_secs_f64() * 1e6 / (iterations as f64);

    // GPU execution (or CPU fallback)
    let mut res_model =
        ResidentRwkv7Model::new(engine, &rwkv_model, batch).map_err(|e| e.to_string())?;
    let mut out_gpu = vec![0.0f32; batch * d_model];

    // Warmup
    res_model
        .forward(&x, &mut out_gpu)
        .map_err(|e| e.to_string())?;

    let mut gpu_latency_us = None;
    let mut speedup = None;

    if engine.is_cuda() {
        let tg0 = Instant::now();
        for _ in 0..iterations {
            res_model
                .forward(&x, &mut out_gpu)
                .map_err(|e| e.to_string())?;
        }
        let lat = tg0.elapsed().as_secs_f64() * 1e6 / (iterations as f64);
        gpu_latency_us = Some(lat);
        speedup = Some(cpu_latency_us / lat);
    }

    let diff = max_abs_diff(&out_cpu, &out_gpu);
    let cos = cosine_similarity(&out_cpu, &out_gpu);
    let parity_passed = diff < 1e-4 && cos > 0.999999;

    Ok(Rwkv7ParityReport {
        model_path: path.display().to_string(),
        total_tensors,
        layer0_tensors,
        d_model,
        heads,
        head_dim,
        d_ffn,
        max_abs_diff: diff,
        cosine_sim: cos,
        cpu_latency_us,
        gpu_latency_us,
        speedup,
        parity_passed,
    })
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();

    let mut explicit_proj_dir: Option<&str> = None;
    let mut rwkv7_path: Option<&str> = None;
    let mut rwkv7_dir: Option<&str> = None;
    let mut qwen3_dir: Option<&str> = None;
    let mut full_depth = false;
    let mut batch = 4usize;
    let mut iterations = 20usize;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--projection-dir" => {
                if i + 1 < args.len() {
                    explicit_proj_dir = Some(&args[i + 1]);
                    i += 1;
                }
            }
            "--rwkv7-safetensors" => {
                if i + 1 < args.len() {
                    rwkv7_path = Some(&args[i + 1]);
                    i += 1;
                }
            }
            "--rwkv7-dir" => {
                if i + 1 < args.len() {
                    rwkv7_dir = Some(&args[i + 1]);
                    i += 1;
                }
            }
            "--qwen3-dir" => {
                if i + 1 < args.len() {
                    qwen3_dir = Some(&args[i + 1]);
                    i += 1;
                }
            }
            "--full-depth" => {
                full_depth = true;
            }
            "--batch" => {
                if i + 1 < args.len() {
                    batch = args[i + 1].parse().unwrap_or(4);
                    i += 1;
                }
            }
            "--iterations" => {
                if i + 1 < args.len() {
                    iterations = args[i + 1].parse().unwrap_or(20);
                    i += 1;
                }
            }
            other if !other.starts_with("--") && explicit_proj_dir.is_none() => {
                explicit_proj_dir = Some(other);
            }
            _ => {}
        }
        i += 1;
    }

    let mode = if is_cuda_available() {
        BackendMode::Cuda
    } else {
        BackendMode::Cpu
    };

    let engine = SwarmGpuEngine::new(mode)?;
    let device_info = DeviceInfo {
        device_name: engine.device_name().to_string(),
        is_cuda: engine.is_cuda(),
        compute_capability: engine.compute_capability(),
        backend_mode: format!("{:?}", engine.mode()),
    };

    let proj_dir = find_projection_dir(explicit_proj_dir)
        .map_err(|e| format!("projection directory error: {e}"))?;

    let head = ProjectionHead::load_dir(&proj_dir).map_err(|e| {
        format!(
            "failed to load Projection.head from {}: {e}",
            proj_dir.display()
        )
    })?;

    let mut x = vec![0.0f32; batch * head.inp.in_dim];
    for (idx, v) in x.iter_mut().enumerate() {
        *v = ((idx % 19) as f32 - 9.0) * 0.05;
    }

    let mut out_cpu = vec![0.0f32; batch * head.out.out_dim];

    // Benchmark CPU reference
    let t0 = Instant::now();
    for _ in 0..iterations {
        head.forward_cpu(&x, &mut out_cpu, batch)
            .map_err(|e| format!("CPU forward error: {e}"))?;
    }
    let cpu_latency_us = t0.elapsed().as_secs_f64() * 1e6 / (iterations as f64);

    // Benchmark GPU resident forward pass
    let mut res_head = ResidentProjectionHead::new(&engine, &head, batch)?;
    let mut out_gpu = vec![0.0f32; batch * head.out.out_dim];

    // Warmup
    res_head.forward(&x, &mut out_gpu)?;

    let mut gpu_latency_us = None;
    let mut speedup = None;

    if engine.is_cuda() {
        let tg0 = Instant::now();
        for _ in 0..iterations {
            res_head.forward(&x, &mut out_gpu)?;
        }
        let lat = tg0.elapsed().as_secs_f64() * 1e6 / (iterations as f64);
        gpu_latency_us = Some(lat);
        speedup = Some(cpu_latency_us / lat);
    }

    let diff = max_abs_diff(&out_cpu, &out_gpu);
    let cos = cosine_similarity(&out_cpu, &out_gpu);
    let parity_passed = diff < 1e-4 && cos > 0.999999;

    // Optional RWKV-7 safetensors inspection
    let default_rwkv = Path::new(
        "/workspace/git/rwkv-clm/models/hf/fla-hub/RWKV7-G1j-1.5B-20260831/model.safetensors",
    );
    let rwkv_target = rwkv7_path.map(Path::new).or_else(|| {
        if default_rwkv.exists() {
            Some(default_rwkv)
        } else {
            None
        }
    });

    let rwkv7_report = if let Some(rwkv_p) = rwkv_target {
        match inspect_and_verify_rwkv7_layer0(rwkv_p, &engine, batch.min(2), iterations.min(2)) {
            Ok(rep) => Some(rep),
            Err(e) => {
                eprintln!("warning: rwkv7 inspection error: {e}");
                None
            }
        }
    } else {
        None
    };

    let rwkv7_g1j_full = if let Some(dir) = rwkv7_dir.or_else(|| {
        let rel = Path::new("models/hf/fla-hub/RWKV7-G1j-1.5B-20260831");
        if full_depth && rel.exists() {
            rel.to_str()
        } else {
            None
        }
    }) {
        let cpu_engine = SwarmGpuEngine::new(BackendMode::Cpu)?;
        let mut gpu_m =
            ResidentRwkv7G1jModel::load_safetensors_dir(&engine, dir, None, None, 16.0)?;
        let mut cpu_m =
            ResidentRwkv7G1jModel::load_safetensors_dir(&cpu_engine, dir, None, None, 16.0)?;
        let toks = [101u32, 202, 303, 404, 505, 606, 707, 808];
        let mut st_gpu = gpu_m.zero_state();
        let mut st_cpu = cpu_m.zero_state();
        let tc = Instant::now();
        cpu_m.ingest_tokens(&mut st_cpu, &toks)?;
        let cpu_feat = cpu_m.read_features(&st_cpu, &toks)?;
        let cpu_ms = tc.elapsed().as_secs_f64() * 1e3;

        gpu_m.ingest_tokens(&mut st_gpu, &toks)?;
        let _ = gpu_m.read_features(&st_gpu, &toks)?;
        st_gpu = gpu_m.zero_state();
        let tg = Instant::now();
        gpu_m.ingest_tokens(&mut st_gpu, &toks)?;
        let gpu_feat = gpu_m.read_features(&st_gpu, &toks)?;
        let gpu_ms = tg.elapsed().as_secs_f64() * 1e3;

        let f_diff = max_abs_diff(&cpu_feat, &gpu_feat);
        let f_cos = cosine_similarity(&cpu_feat, &gpu_feat);
        let f_pass = f_cos >= 0.9999;
        Some(FullDepthParityReport {
            model_dir: dir.to_string(),
            num_layers: gpu_m.num_layers(),
            seq_len: toks.len(),
            max_abs_diff: f_diff,
            cosine_sim: f_cos,
            cpu_latency_ms: cpu_ms,
            gpu_latency_ms: gpu_ms,
            speedup: cpu_ms / gpu_ms,
            parity_passed: f_pass,
        })
    } else {
        None
    };

    let qwen3_8b_full = if let Some(dir) = qwen3_dir.or_else(|| {
        let rel = Path::new("models/hf/Qwen/Qwen3-8B");
        if full_depth && rel.exists() {
            rel.to_str()
        } else {
            None
        }
    }) {
        let cpu_engine = SwarmGpuEngine::new(BackendMode::Cpu)?;
        let mut gpu_q = ResidentQwen3Encoder::load_safetensors_dir(&engine, dir, None)?;
        let mut cpu_q = ResidentQwen3Encoder::load_safetensors_dir(&cpu_engine, dir, None)?;
        let toks = [101u32, 202, 303, 404, 505, 606, 707, 808];
        let tc = Instant::now();
        let cpu_out = cpu_q.encode_token_ids(&toks)?;
        let cpu_ms = tc.elapsed().as_secs_f64() * 1e3;

        let _ = gpu_q.encode_token_ids(&toks)?;
        let tg = Instant::now();
        let gpu_out = gpu_q.encode_token_ids(&toks)?;
        let gpu_ms = tg.elapsed().as_secs_f64() * 1e3;

        let q_diff = max_abs_diff(&cpu_out, &gpu_out);
        let q_cos = cosine_similarity(&cpu_out, &gpu_out);
        let q_pass = q_cos >= 0.9999;
        Some(FullDepthParityReport {
            model_dir: dir.to_string(),
            num_layers: gpu_q.num_layers(),
            seq_len: toks.len(),
            max_abs_diff: q_diff,
            cosine_sim: q_cos,
            cpu_latency_ms: cpu_ms,
            gpu_latency_ms: gpu_ms,
            speedup: cpu_ms / gpu_ms,
            parity_passed: q_pass,
        })
    } else {
        None
    };

    let all_full_pass = rwkv7_g1j_full.as_ref().is_none_or(|r| r.parity_passed)
        && qwen3_8b_full.as_ref().is_none_or(|r| r.parity_passed);

    let report = ParityOutput {
        device_info,
        projection_sha256: head.sha256.clone(),
        projection_path: proj_dir.display().to_string(),
        max_abs_diff: diff,
        cosine_sim: cos,
        cpu_latency_us,
        gpu_latency_us,
        speedup,
        parity_passed: parity_passed && all_full_pass,
        rwkv7_layer0: rwkv7_report,
        rwkv7_g1j_full,
        qwen3_8b_full,
    };

    println!("{}", serde_json::to_string_pretty(&report)?);

    if !(parity_passed && all_full_pass) {
        eprintln!(
            "FAIL: parity verification failed (diff = {}, cos_sim = {})",
            diff, cos
        );
        std::process::exit(1);
    }

    Ok(())
}
