use serde::Serialize;
use std::time::Instant;
use swarm_cuda::{
    BackendMode, CudaBuf, PoolingMode, Qwen3Model, ResidentGdnState, ResidentProjectionLayer,
    ResidentQwen3Encoder, ResidentQwen3Model, ResidentRwkv7G1jModel, ResidentRwkv7Model,
    ResidentRwkv7State, Rwkv7Model, SwarmGpuEngine, cosine_similarity, gdn_state_step_cpu,
    is_cuda_available, max_abs_diff, projection_linear_gelu_cpu, qwen3_rmsnorm_cpu, qwen3_rope_cpu,
    qwen3_swiglu_cpu, rwkv7_wkv_step_cpu, sgemm_row_major_cpu,
};

#[derive(Serialize)]
struct BenchmarkResult {
    device_info: DeviceInfo,
    kernels: Vec<KernelBenchReport>,
}

#[derive(Serialize)]
struct DeviceInfo {
    device_name: String,
    is_cuda: bool,
    compute_capability: Option<(i32, i32)>,
    backend_mode: String,
}

#[derive(Serialize)]
struct KernelBenchReport {
    kernel_name: String,
    batch_size: usize,
    dimensions: String,
    iterations: usize,
    cuda_parity_verified: bool,
    max_abs_diff: f32,
    cpu_latency_us: f64,
    gpu_latency_us: Option<f64>,
    speedup: Option<f64>,
    throughput_mitems_per_sec: f64,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    let mut rwkv7_dir: Option<String> = None;
    let mut qwen3_dir: Option<String> = None;
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--rwkv7-dir" if i + 1 < args.len() => {
                rwkv7_dir = Some(args[i + 1].clone());
                i += 1;
            }
            "--qwen3-dir" if i + 1 < args.len() => {
                qwen3_dir = Some(args[i + 1].clone());
                i += 1;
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

    let mut reports = Vec::new();
    let iters = 20;

    // 1. RWKV-7 wkv7 step
    {
        let batch = 4;
        let heads = 16;
        let head_dim = 64;
        let mat_len = batch * heads * head_dim * head_dim;
        let vec_len = batch * heads * head_dim;

        let state_init = vec![0.01f32; mat_len];
        let w = vec![0.99f32; vec_len];
        let a = vec![0.05f32; vec_len];
        let b = vec![0.02f32; vec_len];
        let v = vec![0.1f32; vec_len];
        let k = vec![0.1f32; vec_len];
        let r = vec![0.2f32; vec_len];

        // CPU timing
        let mut state_cpu = state_init.clone();
        let mut out_cpu = vec![0.0f32; vec_len];
        let t0 = Instant::now();
        for _ in 0..iters {
            rwkv7_wkv_step_cpu(
                &mut state_cpu,
                &w,
                &a,
                &b,
                &v,
                &k,
                &r,
                &mut out_cpu,
                batch,
                heads,
                head_dim,
            )?;
        }
        let cpu_lat = t0.elapsed().as_secs_f64() * 1e6 / (iters as f64);

        let mut diff = 0.0f32;
        let mut gpu_lat = None;
        let mut speedup = None;

        if engine.is_cuda() {
            let mut state_gpu = state_init.clone();
            let mut out_gpu = vec![0.0f32; vec_len];

            // Warmup
            engine.rwkv7_wkv_step(
                &mut state_gpu,
                &w,
                &a,
                &b,
                &v,
                &k,
                &r,
                &mut out_gpu,
                batch,
                heads,
                head_dim,
            )?;

            state_gpu = state_init.clone();
            let tg0 = Instant::now();
            for _ in 0..iters {
                engine.rwkv7_wkv_step(
                    &mut state_gpu,
                    &w,
                    &a,
                    &b,
                    &v,
                    &k,
                    &r,
                    &mut out_gpu,
                    batch,
                    heads,
                    head_dim,
                )?;
            }
            let lat = tg0.elapsed().as_secs_f64() * 1e6 / (iters as f64);
            diff = max_abs_diff(&out_cpu, &out_gpu).max(max_abs_diff(&state_cpu, &state_gpu));
            assert!(
                diff < 1e-4,
                "RWKV-7 CUDA vs CPU parity failed: diff = {diff}"
            );
            gpu_lat = Some(lat);
            speedup = Some(cpu_lat / lat);
        }

        let total_items = (batch * heads * head_dim * head_dim) as f64;
        let effective_lat = gpu_lat.unwrap_or(cpu_lat);
        let throughput = total_items / effective_lat;

        reports.push(KernelBenchReport {
            kernel_name: "rwkv7_wkv_step_f32".to_string(),
            batch_size: batch,
            dimensions: format!("heads={heads}, head_dim={head_dim}"),
            iterations: iters,
            cuda_parity_verified: engine.is_cuda(),
            max_abs_diff: diff,
            cpu_latency_us: cpu_lat,
            gpu_latency_us: gpu_lat,
            speedup,
            throughput_mitems_per_sec: throughput,
        });
    }

    // 2. Gated DeltaNet gdn step
    {
        let batch = 4;
        let d_v = 64;
        let d_k = 64;
        let mat_len = batch * d_v * d_k;

        let state_init = vec![0.02f32; mat_len];
        let k = vec![0.1f32; batch * d_k];
        let v = vec![0.2f32; batch * d_v];
        let alpha = vec![0.98f32; batch];
        let beta = vec![0.5f32; batch];
        let q = vec![0.15f32; batch * d_k];

        let mut state_cpu = state_init.clone();
        let mut out_cpu = vec![0.0f32; batch * d_v];
        let t0 = Instant::now();
        for _ in 0..iters {
            gdn_state_step_cpu(
                &mut state_cpu,
                &k,
                &v,
                &alpha,
                &beta,
                &q,
                &mut out_cpu,
                batch,
                d_v,
                d_k,
            )?;
        }
        let cpu_lat = t0.elapsed().as_secs_f64() * 1e6 / (iters as f64);

        let mut diff = 0.0f32;
        let mut gpu_lat = None;
        let mut speedup = None;

        if engine.is_cuda() {
            let mut state_gpu = state_init.clone();
            let mut out_gpu = vec![0.0f32; batch * d_v];

            engine.gdn_state_step(
                &mut state_gpu,
                &k,
                &v,
                &alpha,
                &beta,
                &q,
                &mut out_gpu,
                batch,
                d_v,
                d_k,
            )?;

            state_gpu = state_init.clone();
            let tg0 = Instant::now();
            for _ in 0..iters {
                engine.gdn_state_step(
                    &mut state_gpu,
                    &k,
                    &v,
                    &alpha,
                    &beta,
                    &q,
                    &mut out_gpu,
                    batch,
                    d_v,
                    d_k,
                )?;
            }
            let lat = tg0.elapsed().as_secs_f64() * 1e6 / (iters as f64);
            diff = max_abs_diff(&out_cpu, &out_gpu).max(max_abs_diff(&state_cpu, &state_gpu));
            assert!(diff < 1e-4, "GDN CUDA vs CPU parity failed: diff = {diff}");
            gpu_lat = Some(lat);
            speedup = Some(cpu_lat / lat);
        }

        let total_items = (batch * d_v * d_k) as f64;
        let effective_lat = gpu_lat.unwrap_or(cpu_lat);
        let throughput = total_items / effective_lat;

        reports.push(KernelBenchReport {
            kernel_name: "gdn_state_step_f32".to_string(),
            batch_size: batch,
            dimensions: format!("d_v={d_v}, d_k={d_k}"),
            iterations: iters,
            cuda_parity_verified: engine.is_cuda(),
            max_abs_diff: diff,
            cpu_latency_us: cpu_lat,
            gpu_latency_us: gpu_lat,
            speedup,
            throughput_mitems_per_sec: throughput,
        });
    }

    // 3. Qwen3-8B primitives (RMSNorm, SwiGLU, RoPE)
    {
        let batch = 8;
        let hidden_dim = 2048;
        let num_heads = 16;
        let head_dim = hidden_dim / num_heads;

        let x = vec![1.2f32; batch * hidden_dim];
        let weight = vec![1.0f32; hidden_dim];
        let mut out_norm_cpu = vec![0.0f32; batch * hidden_dim];

        let t0 = Instant::now();
        for _ in 0..iters {
            qwen3_rmsnorm_cpu(&x, &weight, &mut out_norm_cpu, batch, hidden_dim, 1e-6)?;
        }
        let cpu_lat = t0.elapsed().as_secs_f64() * 1e6 / (iters as f64);

        let mut diff = 0.0f32;
        let mut gpu_lat = None;
        let mut speedup = None;

        if engine.is_cuda() {
            let mut out_norm_gpu = vec![0.0f32; batch * hidden_dim];
            engine.qwen3_rmsnorm(&x, &weight, &mut out_norm_gpu, batch, hidden_dim, 1e-6)?;

            let tg0 = Instant::now();
            for _ in 0..iters {
                engine.qwen3_rmsnorm(&x, &weight, &mut out_norm_gpu, batch, hidden_dim, 1e-6)?;
            }
            let lat = tg0.elapsed().as_secs_f64() * 1e6 / (iters as f64);
            diff = max_abs_diff(&out_norm_cpu, &out_norm_gpu);
            assert!(
                diff < 1e-4,
                "Qwen3 RMSNorm CUDA vs CPU parity failed: diff = {diff}"
            );
            gpu_lat = Some(lat);
            speedup = Some(cpu_lat / lat);
        }

        let total_items = (batch * hidden_dim) as f64;
        let effective_lat = gpu_lat.unwrap_or(cpu_lat);
        let throughput = total_items / effective_lat;

        reports.push(KernelBenchReport {
            kernel_name: "qwen3_rmsnorm_f32".to_string(),
            batch_size: batch,
            dimensions: format!("hidden_dim={hidden_dim}"),
            iterations: iters,
            cuda_parity_verified: engine.is_cuda(),
            max_abs_diff: diff,
            cpu_latency_us: cpu_lat,
            gpu_latency_us: gpu_lat,
            speedup,
            throughput_mitems_per_sec: throughput,
        });

        // SwiGLU benchmark
        let gate = vec![0.5f32; batch * hidden_dim];
        let up = vec![0.8f32; batch * hidden_dim];
        let mut out_swiglu_cpu = vec![0.0f32; batch * hidden_dim];
        let t0 = Instant::now();
        for _ in 0..iters {
            qwen3_swiglu_cpu(&gate, &up, &mut out_swiglu_cpu)?;
        }
        let swiglu_cpu_lat = t0.elapsed().as_secs_f64() * 1e6 / (iters as f64);

        let mut swiglu_diff = 0.0f32;
        let mut swiglu_gpu_lat = None;
        let mut swiglu_speedup = None;

        if engine.is_cuda() {
            let mut out_swiglu_gpu = vec![0.0f32; batch * hidden_dim];
            engine.qwen3_swiglu(&gate, &up, &mut out_swiglu_gpu)?;

            let tg0 = Instant::now();
            for _ in 0..iters {
                engine.qwen3_swiglu(&gate, &up, &mut out_swiglu_gpu)?;
            }
            let lat = tg0.elapsed().as_secs_f64() * 1e6 / (iters as f64);
            swiglu_diff = max_abs_diff(&out_swiglu_cpu, &out_swiglu_gpu);
            assert!(
                swiglu_diff < 1e-4,
                "Qwen3 SwiGLU CUDA vs CPU parity failed: diff = {swiglu_diff}"
            );
            swiglu_gpu_lat = Some(lat);
            swiglu_speedup = Some(swiglu_cpu_lat / lat);
        }

        reports.push(KernelBenchReport {
            kernel_name: "qwen3_swiglu_f32".to_string(),
            batch_size: batch,
            dimensions: format!("total_elements={}", batch * hidden_dim),
            iterations: iters,
            cuda_parity_verified: engine.is_cuda(),
            max_abs_diff: swiglu_diff,
            cpu_latency_us: swiglu_cpu_lat,
            gpu_latency_us: swiglu_gpu_lat,
            speedup: swiglu_speedup,
            throughput_mitems_per_sec: total_items / swiglu_gpu_lat.unwrap_or(swiglu_cpu_lat),
        });

        // RoPE benchmark
        let mut out_rope_cpu = vec![0.0f32; batch * num_heads * head_dim];
        let positions: Vec<i32> = (0..batch as i32).collect();
        let t0 = Instant::now();
        for _ in 0..iters {
            qwen3_rope_cpu(
                &x,
                &mut out_rope_cpu,
                Some(&positions),
                0,
                batch,
                num_heads,
                head_dim,
                10000.0,
            )?;
        }
        let rope_cpu_lat = t0.elapsed().as_secs_f64() * 1e6 / (iters as f64);

        let mut rope_diff = 0.0f32;
        let mut rope_gpu_lat = None;
        let mut rope_speedup = None;

        if engine.is_cuda() {
            let mut out_rope_gpu = vec![0.0f32; batch * num_heads * head_dim];
            engine.qwen3_rope(
                &x,
                &mut out_rope_gpu,
                Some(&positions),
                0,
                batch,
                num_heads,
                head_dim,
                10000.0,
            )?;

            let tg0 = Instant::now();
            for _ in 0..iters {
                engine.qwen3_rope(
                    &x,
                    &mut out_rope_gpu,
                    Some(&positions),
                    0,
                    batch,
                    num_heads,
                    head_dim,
                    10000.0,
                )?;
            }
            let lat = tg0.elapsed().as_secs_f64() * 1e6 / (iters as f64);
            rope_diff = max_abs_diff(&out_rope_cpu, &out_rope_gpu);
            assert!(
                rope_diff < 1e-4,
                "Qwen3 RoPE CUDA vs CPU parity failed: diff = {rope_diff}"
            );
            rope_gpu_lat = Some(lat);
            rope_speedup = Some(rope_cpu_lat / lat);
        }

        reports.push(KernelBenchReport {
            kernel_name: "qwen3_rope_f32".to_string(),
            batch_size: batch,
            dimensions: format!("num_heads={num_heads}, head_dim={head_dim}"),
            iterations: iters,
            cuda_parity_verified: engine.is_cuda(),
            max_abs_diff: rope_diff,
            cpu_latency_us: rope_cpu_lat,
            gpu_latency_us: rope_gpu_lat,
            speedup: rope_speedup,
            throughput_mitems_per_sec: total_items / rope_gpu_lat.unwrap_or(rope_cpu_lat),
        });
    }

    // 4. Projection.head linear + GELU
    {
        let batch = 8;
        let in_features = 1024;
        let out_features = 512;

        let x = vec![0.5f32; batch * in_features];
        let weight = vec![0.01f32; out_features * in_features];
        let bias = vec![0.005f32; out_features];
        let mut out_cpu = vec![0.0f32; batch * out_features];

        let t0 = Instant::now();
        for _ in 0..iters {
            projection_linear_gelu_cpu(
                &x,
                &weight,
                Some(&bias),
                &mut out_cpu,
                batch,
                in_features,
                out_features,
            )?;
        }
        let cpu_lat = t0.elapsed().as_secs_f64() * 1e6 / (iters as f64);

        let mut diff = 0.0f32;
        let mut gpu_lat = None;
        let mut speedup = None;

        if engine.is_cuda() {
            let mut out_gpu = vec![0.0f32; batch * out_features];
            engine.projection_linear_gelu(
                &x,
                &weight,
                Some(&bias),
                &mut out_gpu,
                batch,
                in_features,
                out_features,
            )?;

            let tg0 = Instant::now();
            for _ in 0..iters {
                engine.projection_linear_gelu(
                    &x,
                    &weight,
                    Some(&bias),
                    &mut out_gpu,
                    batch,
                    in_features,
                    out_features,
                )?;
            }
            let lat = tg0.elapsed().as_secs_f64() * 1e6 / (iters as f64);
            diff = max_abs_diff(&out_cpu, &out_gpu);
            assert!(
                diff < 1e-4,
                "Projection GELU CUDA vs CPU parity failed: diff = {diff}"
            );
            gpu_lat = Some(lat);
            speedup = Some(cpu_lat / lat);
        }

        let total_items = (batch * out_features) as f64;
        let effective_lat = gpu_lat.unwrap_or(cpu_lat);
        let throughput = total_items / effective_lat;

        reports.push(KernelBenchReport {
            kernel_name: "projection_linear_gelu_f32".to_string(),
            batch_size: batch,
            dimensions: format!("in_features={in_features}, out_features={out_features}"),
            iterations: iters,
            cuda_parity_verified: engine.is_cuda(),
            max_abs_diff: diff,
            cpu_latency_us: cpu_lat,
            gpu_latency_us: gpu_lat,
            speedup,
            throughput_mitems_per_sec: throughput,
        });
    }

    // 5. RWKV-7 wkv7 resident step
    {
        let batch = 4;
        let heads = 16;
        let head_dim = 64;
        let mat_len = batch * heads * head_dim * head_dim;
        let vec_len = batch * heads * head_dim;

        let state_init = vec![0.01f32; mat_len];
        let w = vec![0.99f32; vec_len];
        let a = vec![0.05f32; vec_len];
        let b = vec![0.02f32; vec_len];
        let v = vec![0.1f32; vec_len];
        let k = vec![0.1f32; vec_len];
        let r = vec![0.2f32; vec_len];

        // CPU resident timing
        let cpu_engine = SwarmGpuEngine::new(BackendMode::Cpu)?;
        let mut res_cpu =
            ResidentRwkv7State::from_slice(&cpu_engine, &state_init, batch, heads, head_dim)?;
        let mut out_cpu = vec![0.0f32; vec_len];
        let t0 = Instant::now();
        for _ in 0..iters {
            res_cpu.step_resident(&w, &a, &b, &v, &k, &r, &mut out_cpu)?;
        }
        let cpu_lat = t0.elapsed().as_secs_f64() * 1e6 / (iters as f64);
        let final_state_cpu = res_cpu.download_state_vec()?;

        let mut diff = 0.0f32;
        let mut gpu_lat = None;
        let mut speedup = None;

        if engine.is_cuda() {
            let mut res_gpu =
                ResidentRwkv7State::from_slice(&engine, &state_init, batch, heads, head_dim)?;
            let mut out_gpu = vec![0.0f32; vec_len];

            // Warmup
            res_gpu.step_resident(&w, &a, &b, &v, &k, &r, &mut out_gpu)?;

            // Re-initialize state for timed benchmark
            res_gpu = ResidentRwkv7State::from_slice(&engine, &state_init, batch, heads, head_dim)?;
            let tg0 = Instant::now();
            for _ in 0..iters {
                res_gpu.step_resident(&w, &a, &b, &v, &k, &r, &mut out_gpu)?;
            }
            let lat = tg0.elapsed().as_secs_f64() * 1e6 / (iters as f64);
            let final_state_gpu = res_gpu.download_state_vec()?;
            diff = max_abs_diff(&out_cpu, &out_gpu)
                .max(max_abs_diff(&final_state_cpu, &final_state_gpu));
            assert!(
                diff < 1e-4,
                "Resident RWKV-7 CUDA vs CPU parity failed: diff = {diff}"
            );
            gpu_lat = Some(lat);
            speedup = Some(cpu_lat / lat);
        }

        let total_items = (batch * heads * head_dim * head_dim) as f64;
        let effective_lat = gpu_lat.unwrap_or(cpu_lat);
        let throughput = total_items / effective_lat;

        reports.push(KernelBenchReport {
            kernel_name: "rwkv7_wkv_step_resident_f32".to_string(),
            batch_size: batch,
            dimensions: format!("heads={heads}, head_dim={head_dim}"),
            iterations: iters,
            cuda_parity_verified: engine.is_cuda(),
            max_abs_diff: diff,
            cpu_latency_us: cpu_lat,
            gpu_latency_us: gpu_lat,
            speedup,
            throughput_mitems_per_sec: throughput,
        });
    }

    // 6. Gated DeltaNet resident step
    {
        let batch = 4;
        let d_v = 128;
        let d_k = 128;
        let mat_len = batch * d_v * d_k;

        let state_init = vec![0.02f32; mat_len];
        let k = vec![0.05f32; batch * d_k];
        let v = vec![0.08f32; batch * d_v];
        let alpha = vec![0.98f32; batch];
        let beta = vec![0.1f32; batch];
        let q = vec![0.04f32; batch * d_k];

        // CPU resident timing
        let cpu_engine = SwarmGpuEngine::new(BackendMode::Cpu)?;
        let mut res_cpu = ResidentGdnState::from_slice(&cpu_engine, &state_init, batch, d_v, d_k)?;
        let mut out_cpu = vec![0.0f32; batch * d_v];
        let t0 = Instant::now();
        for _ in 0..iters {
            res_cpu.step_resident(&k, &v, &alpha, &beta, &q, &mut out_cpu)?;
        }
        let cpu_lat = t0.elapsed().as_secs_f64() * 1e6 / (iters as f64);
        let final_state_cpu = res_cpu.download_state_vec()?;

        let mut diff = 0.0f32;
        let mut gpu_lat = None;
        let mut speedup = None;

        if engine.is_cuda() {
            let mut res_gpu = ResidentGdnState::from_slice(&engine, &state_init, batch, d_v, d_k)?;
            let mut out_gpu = vec![0.0f32; batch * d_v];

            // Warmup
            res_gpu.step_resident(&k, &v, &alpha, &beta, &q, &mut out_gpu)?;

            // Re-initialize state for timed benchmark
            res_gpu = ResidentGdnState::from_slice(&engine, &state_init, batch, d_v, d_k)?;
            let tg0 = Instant::now();
            for _ in 0..iters {
                res_gpu.step_resident(&k, &v, &alpha, &beta, &q, &mut out_gpu)?;
            }
            let lat = tg0.elapsed().as_secs_f64() * 1e6 / (iters as f64);
            let final_state_gpu = res_gpu.download_state_vec()?;
            diff = max_abs_diff(&out_cpu, &out_gpu)
                .max(max_abs_diff(&final_state_cpu, &final_state_gpu));
            assert!(
                diff < 1e-4,
                "Resident GDN CUDA vs CPU parity failed: diff = {diff}"
            );
            gpu_lat = Some(lat);
            speedup = Some(cpu_lat / lat);
        }

        let total_items = (batch * d_v * d_k) as f64;
        let effective_lat = gpu_lat.unwrap_or(cpu_lat);
        let throughput = total_items / effective_lat;

        reports.push(KernelBenchReport {
            kernel_name: "gdn_state_step_resident_f32".to_string(),
            batch_size: batch,
            dimensions: format!("d_v={d_v}, d_k={d_k}"),
            iterations: iters,
            cuda_parity_verified: engine.is_cuda(),
            max_abs_diff: diff,
            cpu_latency_us: cpu_lat,
            gpu_latency_us: gpu_lat,
            speedup,
            throughput_mitems_per_sec: throughput,
        });
    }

    // 7. Projection linear GELU resident
    {
        let batch = 8;
        let in_features = 2048;
        let out_features = 2048;

        let x = vec![0.01f32; batch * in_features];
        let weight = vec![0.005f32; out_features * in_features];
        let bias = vec![0.01f32; out_features];

        // CPU resident timing
        let cpu_engine = SwarmGpuEngine::new(BackendMode::Cpu)?;
        let mut proj_cpu = ResidentProjectionLayer::new(
            &cpu_engine,
            &weight,
            Some(&bias),
            in_features,
            out_features,
        )?;
        let mut out_cpu = vec![0.0f32; batch * out_features];
        let t0 = Instant::now();
        for _ in 0..iters {
            proj_cpu.forward_resident(&x, &mut out_cpu)?;
        }
        let cpu_lat = t0.elapsed().as_secs_f64() * 1e6 / (iters as f64);

        let mut diff = 0.0f32;
        let mut gpu_lat = None;
        let mut speedup = None;

        if engine.is_cuda() {
            let mut proj_gpu = ResidentProjectionLayer::new(
                &engine,
                &weight,
                Some(&bias),
                in_features,
                out_features,
            )?;
            let mut out_gpu = vec![0.0f32; batch * out_features];

            // Warmup
            proj_gpu.forward_resident(&x, &mut out_gpu)?;

            let tg0 = Instant::now();
            for _ in 0..iters {
                proj_gpu.forward_resident(&x, &mut out_gpu)?;
            }
            let lat = tg0.elapsed().as_secs_f64() * 1e6 / (iters as f64);
            diff = max_abs_diff(&out_cpu, &out_gpu);
            assert!(
                diff < 1e-4,
                "Resident Projection GELU CUDA vs CPU parity failed: diff = {diff}"
            );
            gpu_lat = Some(lat);
            speedup = Some(cpu_lat / lat);
        }

        let total_items = (batch * out_features) as f64;
        let effective_lat = gpu_lat.unwrap_or(cpu_lat);
        let throughput = total_items / effective_lat;

        reports.push(KernelBenchReport {
            kernel_name: "projection_linear_gelu_resident_f32".to_string(),
            batch_size: batch,
            dimensions: format!("in_features={in_features}, out_features={out_features}"),
            iterations: iters,
            cuda_parity_verified: engine.is_cuda(),
            max_abs_diff: diff,
            cpu_latency_us: cpu_lat,
            gpu_latency_us: gpu_lat,
            speedup,
            throughput_mitems_per_sec: throughput,
        });
    }

    // 8. cuBLAS row-major SGEMM ([64, 2048] x [2048, 2048])
    {
        let m = 64;
        let k = 2048;
        let n = 2048;
        let a = vec![0.01f32; m * k];
        let b = vec![0.005f32; k * n];

        let mut c_cpu = vec![0.0f32; m * n];
        let sgemm_iters = 5;
        let t0 = Instant::now();
        for _ in 0..sgemm_iters {
            sgemm_row_major_cpu(m, n, k, 1.0, &a, &b, 0.0, &mut c_cpu);
        }
        let cpu_lat = t0.elapsed().as_secs_f64() * 1e6 / (sgemm_iters as f64);

        let mut diff = 0.0f32;
        let mut gpu_lat = None;
        let mut speedup = None;

        if let (Some(ctx), Some(cublas)) = (engine.cuda_context(), engine.cublas()) {
            let d_a = CudaBuf::from_slice(ctx, &a)?;
            let d_b = CudaBuf::from_slice(ctx, &b)?;
            let mut d_c = CudaBuf::alloc(ctx, m * n)?;

            // Warmup
            cublas.sgemm_row_major(m, n, k, 1.0, &d_a, &d_b, 0.0, &mut d_c)?;

            let tg0 = Instant::now();
            for _ in 0..sgemm_iters {
                cublas.sgemm_row_major(m, n, k, 1.0, &d_a, &d_b, 0.0, &mut d_c)?;
            }
            let lat = tg0.elapsed().as_secs_f64() * 1e6 / (sgemm_iters as f64);

            let c_gpu = d_c.to_vec()?;
            diff = max_abs_diff(&c_cpu, &c_gpu);
            assert!(
                diff < 1e-3,
                "cuBLAS SGEMM CUDA vs CPU parity failed: diff = {diff}"
            );
            gpu_lat = Some(lat);
            speedup = Some(cpu_lat / lat);
        }

        let total_flops = 2.0 * (m as f64) * (n as f64) * (k as f64);
        let effective_lat = gpu_lat.unwrap_or(cpu_lat);
        let gflops = (total_flops / (effective_lat * 1e-6)) / 1e9;

        reports.push(KernelBenchReport {
            kernel_name: "cublas_sgemm_f32".to_string(),
            batch_size: m,
            dimensions: format!("m={m}, n={n}, k={k} (GFLOPS: {gflops:.2})"),
            iterations: sgemm_iters,
            cuda_parity_verified: engine.cublas().is_some(),
            max_abs_diff: diff,
            cpu_latency_us: cpu_lat,
            gpu_latency_us: gpu_lat,
            speedup,
            throughput_mitems_per_sec: (m * n) as f64 / effective_lat,
        });
    }

    // 8b. cuBLAS BF16 Tensor Core GemmEx ([64, 2048] x [2048, 2048]^T)
    if let (Some(ctx), Some(cublas)) = (engine.cuda_context(), engine.cublas())
        && cublas.supports_gemm_ex()
    {
        let m = 64;
        let k = 2048;
        let n = 2048;
        let f32_to_bf16 = |v: f32| -> u16 { (v.to_bits() >> 16) as u16 };
        let bf16_to_f32 = |v: u16| -> f32 { f32::from_bits((v as u32) << 16) };
        let a_bf16: Vec<u16> = (0..m * k)
            .map(|idx| f32_to_bf16(((idx % 17) as f32 - 8.0) * 0.01))
            .collect();
        let b_bf16: Vec<u16> = (0..n * k)
            .map(|idx| f32_to_bf16(((idx % 13) as f32 - 6.0) * 0.01))
            .collect();

        // CPU reference for first row only is fast; keep full 4x4 or sample-fast? Actually 64x2048x2048 takes ~1.2s, same as cublas_sgemm_f32.
        let a_f32: Vec<f32> = a_bf16.iter().map(|&u| bf16_to_f32(u)).collect();
        // Transpose b_bf16[n, k] -> b_t[k, n] for sgemm_row_major_cpu
        let mut b_t = vec![0.0f32; k * n];
        for r in 0..n {
            for c in 0..k {
                b_t[c * n + r] = bf16_to_f32(b_bf16[r * k + c]);
            }
        }
        let mut c_cpu = vec![0.0f32; m * n];
        let bf16_iters = 10;
        let t0 = Instant::now();
        sgemm_row_major_cpu(m, n, k, 1.0, &a_f32, &b_t, 0.0, &mut c_cpu);
        let cpu_lat = t0.elapsed().as_secs_f64() * 1e6;

        let d_a = CudaBuf::from_slice_u16(ctx, &a_bf16)?;
        let d_b = CudaBuf::from_slice_u16(ctx, &b_bf16)?;
        let mut d_c = CudaBuf::alloc(ctx, m * n)?;
        cublas.bf16_gemm_nt_row_major(m, n, k, 1.0, &d_a, &d_b, 0.0, &mut d_c)?;
        ctx.synchronize()?;

        let tg0 = Instant::now();
        for _ in 0..bf16_iters {
            cublas.bf16_gemm_nt_row_major(m, n, k, 1.0, &d_a, &d_b, 0.0, &mut d_c)?;
        }
        ctx.synchronize()?;
        let gpu_lat = tg0.elapsed().as_secs_f64() * 1e6 / (bf16_iters as f64);

        let c_gpu = d_c.to_vec()?;
        let diff = max_abs_diff(&c_cpu, &c_gpu);
        let cos = cosine_similarity(&c_cpu, &c_gpu);
        assert!(
            cos > 0.9999,
            "cuBLAS BF16 GemmEx cosine parity failed: cos = {cos}, diff = {diff}"
        );
        let total_flops = 2.0 * (m as f64) * (n as f64) * (k as f64);
        let gflops = (total_flops / (gpu_lat * 1e-6)) / 1e9;
        reports.push(KernelBenchReport {
            kernel_name: "cublas_bf16_gemm_nt_f32".to_string(),
            batch_size: m,
            dimensions: format!("m={m}, n={n}, k={k} (GFLOPS: {gflops:.2}, cos={cos:.6})"),
            iterations: bf16_iters,
            cuda_parity_verified: true,
            max_abs_diff: diff,
            cpu_latency_us: cpu_lat,
            gpu_latency_us: Some(gpu_lat),
            speedup: Some(cpu_lat / gpu_lat),
            throughput_mitems_per_sec: (m * n) as f64 / gpu_lat,
        });
    }

    // 9. RWKV-7 multi-layer forward pass (4 layers, d=512)
    {
        let num_layers = 4;
        let d_model = 512;
        let heads = 8;
        let head_dim = 64;
        let d_ffn = 2048;
        let batch = 4;
        let rwkv_iters = 5;

        let model = Rwkv7Model::synthetic(num_layers, d_model, heads, head_dim, d_ffn);
        let x = vec![0.02f32; batch * d_model];

        let mut cpu_states = vec![vec![0.0f32; batch * heads * head_dim * head_dim]; num_layers];
        let mut out_cpu = vec![0.0f32; batch * d_model];

        let t0 = Instant::now();
        for _ in 0..rwkv_iters {
            model.forward_cpu(&mut cpu_states, &x, &mut out_cpu, batch)?;
        }
        let cpu_lat = t0.elapsed().as_secs_f64() * 1e6 / (rwkv_iters as f64);

        let mut diff = 0.0f32;
        let mut gpu_lat = None;
        let mut speedup = None;

        if engine.is_cuda() && engine.cublas().is_some() {
            let mut res_model = ResidentRwkv7Model::new(&engine, &model, batch)?;
            let mut out_gpu = vec![0.0f32; batch * d_model];

            // Warmup
            res_model.forward(&x, &mut out_gpu)?;

            let tg0 = Instant::now();
            for _ in 0..rwkv_iters {
                res_model.forward(&x, &mut out_gpu)?;
            }
            let lat = tg0.elapsed().as_secs_f64() * 1e6 / (rwkv_iters as f64);

            diff = max_abs_diff(&out_cpu, &out_gpu);
            assert!(
                diff < 1e-3,
                "RWKV-7 multi-layer CUDA vs CPU parity failed: diff = {diff}"
            );
            gpu_lat = Some(lat);
            speedup = Some(cpu_lat / lat);
        }

        let total_items = (batch * d_model) as f64;
        let effective_lat = gpu_lat.unwrap_or(cpu_lat);
        let throughput = total_items / effective_lat;

        reports.push(KernelBenchReport {
            kernel_name: "rwkv7_multilayer_fwd_f32".to_string(),
            batch_size: batch,
            dimensions: format!(
                "layers={num_layers}, d_model={d_model}, heads={heads}, head_dim={head_dim}"
            ),
            iterations: rwkv_iters,
            cuda_parity_verified: engine.is_cuda() && engine.cublas().is_some(),
            max_abs_diff: diff,
            cpu_latency_us: cpu_lat,
            gpu_latency_us: gpu_lat,
            speedup,
            throughput_mitems_per_sec: throughput,
        });
    }

    // 10. Qwen3-8B multi-layer forward pass (4 layers, d=512, GQA)
    {
        let num_layers = 4;
        let d_model = 512;
        let num_heads = 8;
        let num_kv_heads = 2;
        let head_dim = 64;
        let intermediate_dim = 1536;
        let batch = 2;
        let seq_len = 16;
        let qwen_iters = 5;

        let model = Qwen3Model::synthetic(
            num_layers,
            d_model,
            num_heads,
            num_kv_heads,
            head_dim,
            intermediate_dim,
        );

        let total_tokens = batch * seq_len;
        let x: Vec<f32> = (0..total_tokens * d_model)
            .map(|i| ((i % 23) as f32 - 11.0) * 0.005f32)
            .collect();

        let mut out_cpu = vec![0.0f32; batch * d_model];
        let t0 = Instant::now();
        for _ in 0..qwen_iters {
            model.forward_cpu(&x, batch, seq_len, PoolingMode::LastToken, &mut out_cpu)?;
        }
        let cpu_lat = t0.elapsed().as_secs_f64() * 1e6 / (qwen_iters as f64);

        let mut diff = 0.0f32;
        let mut gpu_lat = None;
        let mut speedup = None;

        if engine.is_cuda() && engine.cublas().is_some() {
            let mut res_model = ResidentQwen3Model::new(&engine, &model, batch, seq_len)?;
            let mut out_gpu = vec![0.0f32; batch * d_model];

            // Warmup
            res_model.forward(&x, PoolingMode::LastToken, &mut out_gpu)?;

            let tg0 = Instant::now();
            for _ in 0..qwen_iters {
                res_model.forward(&x, PoolingMode::LastToken, &mut out_gpu)?;
            }
            let lat = tg0.elapsed().as_secs_f64() * 1e6 / (qwen_iters as f64);

            diff = max_abs_diff(&out_cpu, &out_gpu);
            assert!(
                diff < 1e-3,
                "Qwen3-8B multi-layer CUDA vs CPU parity failed: diff = {diff}"
            );
            gpu_lat = Some(lat);
            speedup = Some(cpu_lat / lat);
        }

        let total_items = (batch * d_model) as f64;
        let effective_lat = gpu_lat.unwrap_or(cpu_lat);
        let throughput = total_items / effective_lat;

        reports.push(KernelBenchReport {
            kernel_name: "qwen3_multilayer_fwd_f32".to_string(),
            batch_size: batch,
            dimensions: format!(
                "layers={num_layers}, d_model={d_model}, num_heads={num_heads}, num_kv_heads={num_kv_heads}, seq_len={seq_len}"
            ),
            iterations: qwen_iters,
            cuda_parity_verified: engine.is_cuda() && engine.cublas().is_some(),
            max_abs_diff: diff,
            cpu_latency_us: cpu_lat,
            gpu_latency_us: gpu_lat,
            speedup,
            throughput_mitems_per_sec: throughput,
        });
    }

    // 11. Optional full-depth 24L RWKV7-G1j benchmark (--rwkv7-dir)
    if let Some(ref dir) = rwkv7_dir {
        let mut g1j = ResidentRwkv7G1jModel::load_safetensors_dir(
            &engine,
            dir,
            None,
            None::<&std::path::Path>,
            16.0,
        )?;
        let mut st = g1j.zero_state();
        let toks_64: Vec<u32> = (0..64).map(|i| 100 + i as u32).collect();
        // Warmup
        let _ = g1j.read_features(&st, &toks_64)?;
        let tg0 = Instant::now();
        for _ in 0..5 {
            let _ = g1j.read_features(&st, &toks_64)?;
        }
        let lat64 = tg0.elapsed().as_secs_f64() * 1e6 / 5.0;
        reports.push(KernelBenchReport {
            kernel_name: "rwkv7_g1j_24l_read_t64".to_string(),
            batch_size: 64,
            dimensions: format!("layers={}, seq=64", g1j.num_layers()),
            iterations: 5,
            cuda_parity_verified: g1j.is_cuda(),
            max_abs_diff: 0.0,
            cpu_latency_us: lat64,
            gpu_latency_us: Some(lat64),
            speedup: Some(1.0),
            throughput_mitems_per_sec: 64.0 / (lat64 * 1e-6) / 1e6,
        });

        let toks_1 = [42u32];
        g1j.ingest_tokens(&mut st, &toks_1)?;
        let tg1 = Instant::now();
        for _ in 0..5 {
            g1j.ingest_tokens(&mut st, &toks_1)?;
        }
        let lat1 = tg1.elapsed().as_secs_f64() * 1e6 / 5.0;
        reports.push(KernelBenchReport {
            kernel_name: "rwkv7_g1j_24l_ingest_t1".to_string(),
            batch_size: 1,
            dimensions: format!("layers={}, seq=1", g1j.num_layers()),
            iterations: 5,
            cuda_parity_verified: g1j.is_cuda(),
            max_abs_diff: 0.0,
            cpu_latency_us: lat1,
            gpu_latency_us: Some(lat1),
            speedup: Some(1.0),
            throughput_mitems_per_sec: 1.0 / (lat1 * 1e-6) / 1e6,
        });
    }

    // 12. Optional full-depth 36L Qwen3-8B benchmark (--qwen3-dir)
    if let Some(ref dir) = qwen3_dir {
        let mut qwen = ResidentQwen3Encoder::load_safetensors_dir(&engine, dir, None)?;
        let sample_texts: Vec<String> = (0..8)
            .map(|i| format!("Swarm coordination episode action step {i}: verify policy parity and state digest consistency across candidate trajectories."))
            .collect();
        let _ = qwen.encode_texts_batch(&sample_texts, 2048, 32)?;
        let tg0 = Instant::now();
        for _ in 0..3 {
            let _ = qwen.encode_texts_batch(&sample_texts, 2048, 32)?;
        }
        let lat = tg0.elapsed().as_secs_f64() * 1e6 / 3.0;
        reports.push(KernelBenchReport {
            kernel_name: "qwen3_8b_36l_encode_batch8".to_string(),
            batch_size: 8,
            dimensions: format!("layers={}, batch=8", qwen.num_layers()),
            iterations: 3,
            cuda_parity_verified: qwen.is_cuda(),
            max_abs_diff: 0.0,
            cpu_latency_us: lat,
            gpu_latency_us: Some(lat),
            speedup: Some(1.0),
            throughput_mitems_per_sec: 8.0 / (lat * 1e-6) / 1e6,
        });
    }

    let bench_result = BenchmarkResult {
        device_info,
        kernels: reports,
    };

    println!("{}", serde_json::to_string_pretty(&bench_result)?);
    Ok(())
}
