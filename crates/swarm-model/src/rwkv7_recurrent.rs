//! Exact *FP32 recurrence formula* of FLA's pinned RWKV-7
//! `fused_recurrent.py`, not an assertion of BF16 CUDA bitwise parity.
//! The projected per-token r/w/k/v/kk/a values are supplied by the caller.

use std::sync::Arc;

use serde::{Deserialize, Serialize};
use swarm_cuda::{BackendMode, CudaError, SwarmGpuEngine};
use thiserror::Error;

#[derive(Debug, Error, PartialEq, Eq)]
pub enum RecurrenceError {
    #[error("RWKV-7 recurrence dimensions overflow or contain zero")]
    Dimensions,
    #[error("RWKV-7 recurrence input/output dimensions do not match state")]
    Shape,
}

/// Hardware accelerator hook for RWKV-7 recurrent steps.
///
/// Defaults to pure-Rust CPU execution unless `SWARM_CUDA=1` is set in the environment,
/// or explicitly constructed with `BackendMode::Auto` or `BackendMode::Cuda`.
#[derive(Clone)]
pub struct Rwkv7Accelerator {
    engine: Arc<SwarmGpuEngine>,
}

impl Default for Rwkv7Accelerator {
    fn default() -> Self {
        Self::from_env()
    }
}

impl Rwkv7Accelerator {
    /// Constructs an accelerator according to environment variables (`SWARM_CUDA=1`).
    pub fn from_env() -> Self {
        let mode = match std::env::var("SWARM_CUDA").as_deref() {
            Ok("1") => BackendMode::Auto,
            _ => BackendMode::Cpu,
        };
        Self::new(mode).unwrap_or_else(|_| {
            Self::new(BackendMode::Cpu).expect("CPU backend initialization is infallible")
        })
    }

    /// Constructs an accelerator with the given `BackendMode`.
    pub fn new(mode: BackendMode) -> Result<Self, CudaError> {
        let engine = SwarmGpuEngine::new(mode)?;
        Ok(Self {
            engine: Arc::new(engine),
        })
    }

    /// Constructs an accelerator with boolean CUDA opt-in.
    pub fn from_use_cuda(use_cuda: bool) -> Result<Self, CudaError> {
        if use_cuda {
            Self::new(BackendMode::Auto)
        } else {
            Self::new(BackendMode::Cpu)
        }
    }

    /// Returns `true` if GPU CUDA execution is active.
    pub fn is_cuda(&self) -> bool {
        self.engine.is_cuda()
    }

    /// Returns the active `BackendMode`.
    pub fn mode(&self) -> BackendMode {
        self.engine.mode()
    }

    /// Returns a reference to the underlying `SwarmGpuEngine`.
    pub fn engine(&self) -> &SwarmGpuEngine {
        &self.engine
    }

    /// Executes a recurrent step accelerated by GPU when active, falling back to CPU reference.
    #[allow(clippy::too_many_arguments)]
    pub fn step(
        &self,
        state: &mut State,
        workspace: &mut [f32],
        r: &[f32],
        w: &[f32],
        k: &[f32],
        v: &[f32],
        kk: &[f32],
        a: &[f32],
        out: &mut [f32],
    ) -> Result<(), RecurrenceError> {
        if !self.is_cuda() || state.key != state.value {
            return state.step(workspace, r, w, k, v, kk, a, out);
        }

        let nk = state.heads * state.key;
        let nv = state.heads * state.value;
        if workspace.len() < state.value
            || [r, w, k, kk, a].iter().any(|s| s.len() != nk)
            || v.len() != nv
            || out.len() != nv
        {
            return Err(RecurrenceError::Shape);
        }

        let heads = state.heads;
        let head_dim = state.key;
        let vec_len = heads * head_dim;
        let mat_len = heads * head_dim * head_dim;

        // Map recurrent parameters to row-parallel CUDA kernel parameters:
        // w_cuda = exp(w), a_cuda = -kk, b_cuda = kk * a, v_cuda = v, k_cuda = k, r_cuda = r
        let mut w_cuda = vec![0.0f32; vec_len];
        let mut a_cuda = vec![0.0f32; vec_len];
        let mut b_cuda = vec![0.0f32; vec_len];
        for i in 0..vec_len {
            w_cuda[i] = w[i].exp();
            a_cuda[i] = -kk[i];
            b_cuda[i] = kk[i] * a[i];
        }

        // Transpose state matrix per-head from [heads, key, value] to [heads, value, key]
        let mut state_cuda = vec![0.0f32; mat_len];
        for h in 0..heads {
            let h_offset = h * head_dim * head_dim;
            for k_idx in 0..head_dim {
                for v_idx in 0..head_dim {
                    state_cuda[h_offset + v_idx * head_dim + k_idx] =
                        state.matrix[h_offset + k_idx * head_dim + v_idx];
                }
            }
        }

        self.engine
            .rwkv7_wkv_step(
                &mut state_cuda,
                &w_cuda,
                &a_cuda,
                &b_cuda,
                v,
                k,
                r,
                out,
                1,
                heads,
                head_dim,
            )
            .map_err(|_| RecurrenceError::Shape)?;

        // Transpose state matrix back to [heads, key, value]
        for h in 0..heads {
            let h_offset = h * head_dim * head_dim;
            for k_idx in 0..head_dim {
                for v_idx in 0..head_dim {
                    state.matrix[h_offset + k_idx * head_dim + v_idx] =
                        state_cuda[h_offset + v_idx * head_dim + k_idx];
                }
            }
        }

        Ok(())
    }
}

#[derive(Clone, Deserialize, Serialize)]
pub struct State {
    heads: usize,
    key: usize,
    value: usize,
    matrix: Vec<f32>,
}

impl State {
    pub fn new(heads: usize, key: usize, value: usize) -> Result<Self, RecurrenceError> {
        let len = heads
            .checked_mul(key)
            .and_then(|n| n.checked_mul(value))
            .filter(|_| heads > 0 && key > 0 && value > 0)
            .ok_or(RecurrenceError::Dimensions)?;
        Ok(Self {
            heads,
            key,
            value,
            matrix: vec![0.; len],
        })
    }

    /// The persistent state is contiguous `[head, key, value]`. `workspace`
    /// requires `value` floats, allocated once by the caller. `w` is the
    /// *log decay* (not exp(w)); `r`, `k`, `kk`, and `a` have `heads*key`
    /// entries, `v`/`out` have `heads*value`. `out` includes no additional
    /// group-norm, residual or output projection.
    #[allow(clippy::too_many_arguments)]
    pub fn step(
        &mut self,
        workspace: &mut [f32],
        r: &[f32],
        w: &[f32],
        k: &[f32],
        v: &[f32],
        kk: &[f32],
        a: &[f32],
        out: &mut [f32],
    ) -> Result<(), RecurrenceError> {
        let nk = self.heads * self.key;
        let nv = self.heads * self.value;
        if workspace.len() < self.value
            || [r, w, k, kk, a].iter().any(|s| s.len() != nk)
            || v.len() != nv
            || out.len() != nv
        {
            return Err(RecurrenceError::Shape);
        }
        for head in 0..self.heads {
            let row =
                &mut self.matrix[head * self.key * self.value..(head + 1) * self.key * self.value];
            let r = &r[head * self.key..(head + 1) * self.key];
            let w = &w[head * self.key..(head + 1) * self.key];
            let k = &k[head * self.key..(head + 1) * self.key];
            let kk = &kk[head * self.key..(head + 1) * self.key];
            let a = &a[head * self.key..(head + 1) * self.key];
            let v = &v[head * self.value..(head + 1) * self.value];
            let out = &mut out[head * self.value..(head + 1) * self.value];
            let scratch = &mut workspace[..self.value];
            scratch.fill(0.);
            // FLA computes sum((-kk)[:,None] * H, 0) against the OLD
            // state. This pass must finish before any matrix element changes.
            for (key, old) in row.chunks_exact(self.value).enumerate() {
                for (sum, old) in scratch.iter_mut().zip(old) {
                    *sum += -kk[key] * old;
                }
            }
            out.fill(0.);
            for (key, row) in row.chunks_exact_mut(self.value).enumerate() {
                let decay = w[key].exp();
                let rank_one = kk[key] * a[key];
                for (((old, output), sum), value) in row
                    .iter_mut()
                    .zip(out.iter_mut())
                    .zip(scratch.iter())
                    .zip(v.iter())
                {
                    *old = decay * *old + rank_one * *sum + k[key] * *value;
                    *output += *old * r[key];
                }
            }
        }
        Ok(())
    }

    pub fn matrix(&self) -> &[f32] {
        &self.matrix
    }

    pub fn dimensions(&self) -> (usize, usize, usize) {
        (self.heads, self.key, self.value)
    }

    /// Executes one recurrent step, delegating to `Rwkv7Accelerator` if provided or falling back to CPU.
    #[allow(clippy::too_many_arguments)]
    pub fn step_accelerated(
        &mut self,
        accelerator: &Rwkv7Accelerator,
        workspace: &mut [f32],
        r: &[f32],
        w: &[f32],
        k: &[f32],
        v: &[f32],
        kk: &[f32],
        a: &[f32],
        out: &mut [f32],
    ) -> Result<(), RecurrenceError> {
        accelerator.step(self, workspace, r, w, k, v, kk, a, out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rank_one_update_uses_previous_state_and_heads_do_not_mix() {
        let mut state = State::new(2, 2, 1).unwrap();
        let mut scratch = [0.];
        let mut out = [0.; 2];
        let r = [1., 2., 4., 5.];
        let w = [0.; 4];
        let k = [1., 3., 2., 0.];
        let v = [2., 7.];
        let kk = [1., 1., 1., 1.];
        let a = [0., 0., 0., 0.];
        state
            .step(&mut scratch, &r, &w, &k, &v, &kk, &a, &mut out)
            .unwrap();
        assert_eq!(state.matrix(), &[2., 6., 14., 0.]);
        assert_eq!(out, [14., 56.]);
        // With zero new key/value and no decay, the old state [2,6] is
        // modified by a rank-one term [-8,-8] in both rows.
        let a = [1., 1., 0., 0.];
        let k = [0.; 4];
        let v = [0.; 2];
        state
            .step(&mut scratch, &r, &w, &k, &v, &kk, &a, &mut out)
            .unwrap();
        assert_eq!(state.matrix(), &[-6., -2., 14., 0.]);
        assert_eq!(out, [-10., 56.]);
    }

    #[test]
    fn bad_dimensions_do_not_change_state() {
        let mut state = State::new(1, 1, 1).unwrap();
        assert_eq!(
            state.step(&mut [], &[1.], &[0.], &[1.], &[1.], &[1.], &[1.], &mut [0.]),
            Err(RecurrenceError::Shape)
        );
        assert_eq!(state.matrix(), &[0.]);
    }

    #[test]
    fn forked_state_replays_identically_and_is_independent() {
        let mut original = State::new(1, 1, 1).unwrap();
        let mut scratch = [0.];
        let mut out = [0.];
        let mut input = |state: &mut State, key| {
            state
                .step(
                    &mut scratch,
                    &[1.],
                    &[-1.],
                    &[key],
                    &[2.],
                    &[1.],
                    &[0.],
                    &mut out,
                )
                .unwrap();
            out[0]
        };
        assert_eq!(input(&mut original, 1.), 2.);
        let mut fork = original.clone();
        let original_out = input(&mut original, 2.);
        assert_eq!(original_out, input(&mut fork, 2.));
        assert_eq!(original.matrix(), fork.matrix());
        input(&mut fork, 3.);
        assert_ne!(original.matrix(), fork.matrix());
    }

    #[test]
    fn test_accelerator_default_cpu_preservation() {
        let acc = Rwkv7Accelerator::default();
        assert!(!acc.is_cuda());
        assert_eq!(acc.mode(), BackendMode::Cpu);

        let mut s1 = State::new(2, 2, 1).unwrap();
        let mut s2 = s1.clone();
        let mut scratch1 = [0.];
        let mut scratch2 = [0.];
        let mut out1 = [0.; 2];
        let mut out2 = [0.; 2];

        let r = [1., 2., 4., 5.];
        let w = [0.; 4];
        let k = [1., 3., 2., 0.];
        let v = [2., 7.];
        let kk = [1., 1., 1., 1.];
        let a = [0., 0., 0., 0.];

        s1.step(&mut scratch1, &r, &w, &k, &v, &kk, &a, &mut out1)
            .unwrap();
        s2.step_accelerated(&acc, &mut scratch2, &r, &w, &k, &v, &kk, &a, &mut out2)
            .unwrap();

        assert_eq!(out1, out2);
        assert_eq!(s1.matrix(), s2.matrix());
    }

    #[test]
    fn test_accelerator_mapping_parity() {
        let heads = 2;
        let head_dim = 4;
        let mut s_step = State::new(heads, head_dim, head_dim).unwrap();
        let mut s_acc = s_step.clone();

        let mut scratch_step = vec![0.0f32; head_dim];
        let mut scratch_acc = vec![0.0f32; head_dim];
        let mut out_step = vec![0.0f32; heads * head_dim];
        let mut out_acc = vec![0.0f32; heads * head_dim];

        let r = vec![0.5f32; heads * head_dim];
        let w = vec![-0.1f32; heads * head_dim];
        let k = vec![0.2f32; heads * head_dim];
        let v = vec![0.8f32; heads * head_dim];
        let kk = vec![0.3f32; heads * head_dim];
        let a = vec![0.4f32; heads * head_dim];

        let acc_auto = Rwkv7Accelerator::from_use_cuda(true).unwrap();

        for _ in 0..3 {
            s_step
                .step(&mut scratch_step, &r, &w, &k, &v, &kk, &a, &mut out_step)
                .unwrap();
            s_acc
                .step_accelerated(
                    &acc_auto,
                    &mut scratch_acc,
                    &r,
                    &w,
                    &k,
                    &v,
                    &kk,
                    &a,
                    &mut out_acc,
                )
                .unwrap();

            for (x, y) in out_step.iter().zip(out_acc.iter()) {
                assert!((x - y).abs() < 1e-4);
            }
            for (x, y) in s_step.matrix().iter().zip(s_acc.matrix().iter()) {
                assert!((x - y).abs() < 1e-4);
            }
        }
    }

    #[test]
    fn test_accelerator_env_and_use_cuda() {
        let acc_cpu = Rwkv7Accelerator::from_use_cuda(false).unwrap();
        assert!(!acc_cpu.is_cuda());
        assert_eq!(acc_cpu.mode(), BackendMode::Cpu);

        let acc_auto = Rwkv7Accelerator::from_use_cuda(true).unwrap();
        assert_eq!(acc_auto.mode(), BackendMode::Auto);

        // Explicit BackendMode construction
        let acc_explicit = Rwkv7Accelerator::new(BackendMode::Cpu).unwrap();
        assert_eq!(acc_explicit.mode(), BackendMode::Cpu);
    }
}
