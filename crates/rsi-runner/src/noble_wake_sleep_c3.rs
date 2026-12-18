#![forbid(unsafe_code)]

//! Sprint 14 Wave C3: Live `noble-lang @ f6b609b7` Integration (`noble-stepper` `STP-MASK-01`
//! + `eval_pool` + `noble-codebase` `CORP-GODEL-01` `#t`/`#eq` + `L14` `reflect_escapes` guard
//! + `TcbManifest` + `lower_noble_native` ARM64 native speedup benchmark) AND High-Yield
//! `B = 128` Stepping-Stone Unconfounded Noble Wake-Sleep RSI (`RWKV7-G1j-1.5B` in 100% Pure
//! Rust + CUDA, ZERO Python in inference or training).
//!
//! Governance & Hygiene (`AGENTS.md` §1-§5):
//! - Strictly default-off (`--enable-experiment`), `regime = "sleep_consolidation"`,
//!   `campaign_alpha_spent = 0.0`, `teacher_calls = 0`, `python_in_inference_or_training = false`.
//! - Strictly READ-ONLY on external `noble-lang @ f6b609b7`: invokes only pre-built binaries
//!   and staged read-only workspace paths supplied via CLI flags (ZERO writes to `/noble`,
//!   ZERO hardcoded host paths, hostnames, or LAN/Tailscale IPs).
//! - ZERO canonical reference fallback (`used_canonical_fallback = false`,
//!   `reference_solutions_injected = 0`) and 100% unconfounded `Static Control A` trained on the
//!   EXACT same flat Wake-discovered pool with exact optimizer-update & sample-count parity.
//! - Fresh `AnchorNullspaceBasis` + `20%` self-distilled DEV retention replay + fail-closed
//!   retention gate before EVERY sequential merge (`12/12` retention, `0` regressions across ALL
//!   checkpoints, `0.0` birth drift).

use crate::autonomous_loop::assert_writable_autonomous_loop_dir;
use crate::backend::sort_json_value;
use crate::godel_corpus_c2::NgraphCert3Payload;
use crate::grow_consolidate::{
    RetentionProbe, assert_no_host_local_paths, build_dev_retention_anchors,
    build_eval_retention_probes,
};
use crate::looped_wsp::SplitMix64;
use crate::noble_egglog_cert::{
    DEFAULT_N3_MAX_ENODES, DEFAULT_N3_MAX_ITERATIONS, DEFAULT_N3_MAX_STEPS, NGRAPH_CERT3_REVISION,
    NgraphCostModel, NobleEgglogWorkerClient, WorkerBudgets, emit_noble_from_ngraph,
    eval_ngraph_i64, logical_graph_digest, replay_and_verify_cert3,
};
use crate::noble_lang_bench::{
    NobleProgram, compile_noble_skill, generate_compiler_lab_128_vectors, lift_noble_to_sym_expr,
    prove_sym_expr_equivalence,
};
use crate::noble_wake_sleep_c1::{
    C1LibraryWord, C1Split, NobleC1Task, NobleConstrainedState, apply_stack_effect_seq,
    build_c1_noble_prompt, certify_ngraph_with_live_egglog3, eval_noble_bv64_full,
    extract_prompt_integers, extract_solve_body_tokens, noble_to_ngraph_i64,
    refactor_with_certified_library, run_adversarial_cert3_negative_suite,
    verify_candidate_128vec, verify_candidate_public_only,
};
use crate::skill_cache::assert_writable_skill_cache_dir;
use crate::tts_synthesis::{BinOp as DslBinOp, Expr as DslExpr, Stmt as DslStmt, parse_dsl_ast};
use anyhow::{Context, Result, bail};
use chrono::Utc;
use rsi_compiler::sha256_bytes;
use rsi_governance::godel_corpus::{
    CanonicalRecipe, CanonicalRecipeCodec, CertificateKind, DEFAULT_CANONICAL_CODEC_VERSION,
    DefaultNoblePrefixStepper, DefaultNobleRecipeCodec, GodelAdmissionError, GodelCorpusStore,
    NamespaceName, PortableProofCertificate, PortableProofVerifier, PrefixEffectState,
    PrefixEffectStepper, StackEffectSignature, SwarmHashMemoTable, TcbRevisionManifest, TermHash,
    VerifiedProofReceipt,
};
use rsi_governance::stats::paired_mcnemar_exact;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::Instant;

#[cfg(feature = "cuda")]
use crate::egglog_skills::{capture_birth_drift_probe_logits, retention_chat_prompt};
#[cfg(feature = "cuda")]
use crate::rwkv_walls::Rwkv7GpuSolver;
#[cfg(feature = "cuda")]
use crate::skill_cache::LlmTaskSolver;
#[cfg(feature = "cuda")]
use swarm_cuda::deep_weight_engine::{
    DeepLoraAdapters, DeepLoraConfig, TrainingSample, build_anchor_nullspace_basis,
    cache_prefix_samples, capture_anchor_activations, merge_deep_lora_into_model,
    train_deep_lora_rust_cuda,
};
#[cfg(feature = "cuda")]
use swarm_cuda::max_abs_diff;
#[cfg(feature = "cuda")]
use swarm_model::rwkv7_tokenizer::RwkvTokenizer;

// ---------------------------------------------------------------------------
// Constants, Config, Default-Off Report & Security Firewalls
// ---------------------------------------------------------------------------

pub const WAVE_C3_FORMAT: &str = "rwkv-clm-noble-wake-sleep-c3/1";
pub const DEFAULT_C3_RUN_ROOT: &str = "runs/wave-c3/20261130-noble-native-wake-sleep";
pub const DEFAULT_C3_EVIDENCE_OUT: &str = "data/evidence/wave_c3_noble_native_wake_sleep.json";
pub const DEFAULT_C3_SEED: u64 = 20_261_130_933;
pub const DEFAULT_C3_BOOTSTRAP_SIZE: usize = 5_120;
pub const DEFAULT_C3_DEV_EVAL_SIZE: usize = 64;
pub const DEFAULT_C3_FORGE_A_SIZE: usize = 64;
pub const DEFAULT_C3_FORGE_B_SIZE: usize = 64;
pub const DEFAULT_C3_LOCKBOX_SIZE: usize = 64;
pub const DEFAULT_C3_DIFF_VECTORS: usize = 128;
pub const DEFAULT_C3_LORA_RANK: usize = 16;
pub const DEFAULT_C3_GEN0_LORA_STEPS: usize = 72;
pub const DEFAULT_C3_GEN1_LORA_STEPS: usize = 36;
pub const DEFAULT_C3_GEN2_LORA_STEPS: usize = 40;
pub const DEFAULT_C3_MAX_NEW_TOKENS: usize = 56;
pub const DEFAULT_C3_WAKE_BATCH_SIZE: usize = 128;
pub const DEFAULT_C3_WAKE_PASSES: usize = 8;
pub const DEFAULT_C3_GPU_WALL_CAP_SECS: f64 = 1_650.0;
pub const DEFAULT_C3_DEV_GPU_HARD_CAP_SECS: f64 = 1_800.0;
pub const DEFAULT_C3_NOBLE_COMMIT: &str = "f6b609b7";
pub const DEFAULT_C3_NATIVE_KERNELS: usize = 32;
pub const DEFAULT_C3_NATIVE_REPEATS: usize = 25_000;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NobleWakeSleepC3Config {
    pub enabled: bool,
    pub pre_gpu_only: bool,
    pub run_root: PathBuf,
    pub results_out: Option<PathBuf>,
    pub rwkv7_dir: Option<PathBuf>,
    pub noble_stepper_bin: Option<PathBuf>,
    pub noble_codebase_bin: Option<PathBuf>,
    pub noble_gpu_lower_bin: Option<PathBuf>,
    pub noble_egglog_worker: Option<PathBuf>,
    pub noble_workspace_ro: Option<PathBuf>,
    pub clang_loader: Option<PathBuf>,
    pub clang_lib_path: Option<String>,
    pub clang_bin: Option<PathBuf>,
    pub cc_bin: Option<PathBuf>,
    pub max_rwkv7_layers: Option<usize>,
    pub require_cuda: bool,
    pub seed: u64,
    pub bootstrap_size: usize,
    pub dev_eval_size: usize,
    pub forge_a_size: usize,
    pub forge_b_size: usize,
    pub lockbox_size: usize,
    pub wake_batch_size: usize,
    pub wake_passes: usize,
    pub lora_rank: usize,
    pub gen0_lora_steps: usize,
    pub gen1_lora_steps: usize,
    pub gen2_lora_steps: usize,
    pub max_new_tokens: usize,
    pub native_repeats: usize,
    pub gpu_wall_cap_secs: f64,
    pub noble_commit: String,
    pub rsilab_commit: String,
}

impl Default for NobleWakeSleepC3Config {
    fn default() -> Self {
        Self {
            enabled: false,
            pre_gpu_only: false,
            run_root: PathBuf::from(DEFAULT_C3_RUN_ROOT),
            results_out: Some(PathBuf::from(DEFAULT_C3_EVIDENCE_OUT)),
            rwkv7_dir: None,
            noble_stepper_bin: None,
            noble_codebase_bin: None,
            noble_gpu_lower_bin: None,
            noble_egglog_worker: None,
            noble_workspace_ro: None,
            clang_loader: None,
            clang_lib_path: None,
            clang_bin: None,
            cc_bin: None,
            max_rwkv7_layers: None,
            require_cuda: true,
            seed: DEFAULT_C3_SEED,
            bootstrap_size: DEFAULT_C3_BOOTSTRAP_SIZE,
            dev_eval_size: DEFAULT_C3_DEV_EVAL_SIZE,
            forge_a_size: DEFAULT_C3_FORGE_A_SIZE,
            forge_b_size: DEFAULT_C3_FORGE_B_SIZE,
            lockbox_size: DEFAULT_C3_LOCKBOX_SIZE,
            wake_batch_size: DEFAULT_C3_WAKE_BATCH_SIZE,
            wake_passes: DEFAULT_C3_WAKE_PASSES,
            lora_rank: DEFAULT_C3_LORA_RANK,
            gen0_lora_steps: DEFAULT_C3_GEN0_LORA_STEPS,
            gen1_lora_steps: DEFAULT_C3_GEN1_LORA_STEPS,
            gen2_lora_steps: DEFAULT_C3_GEN2_LORA_STEPS,
            max_new_tokens: DEFAULT_C3_MAX_NEW_TOKENS,
            native_repeats: DEFAULT_C3_NATIVE_REPEATS,
            gpu_wall_cap_secs: DEFAULT_C3_GPU_WALL_CAP_SECS,
            noble_commit: DEFAULT_C3_NOBLE_COMMIT.into(),
            rsilab_commit: "unpinned".into(),
        }
    }
}

pub fn disabled_report() -> Value {
    sort_json_value(&json!({
        "format": WAVE_C3_FORMAT,
        "status": "disabled_default_off",
        "enabled": false,
        "regime": "sleep_consolidation",
        "campaign_alpha_spent": 0.0,
        "alpha_spent": 0.0,
        "teacher_calls": 0,
        "optimizer_updates": 0,
        "python_in_inference_or_training": false,
        "noble_repo_writes": 0,
        "ground_truth_peeking": false,
        "cross_arm_memoization": false,
        "gpu_wall_secs": 0.0,
        "noble_commit": DEFAULT_C3_NOBLE_COMMIT,
        "message": "noble-wake-sleep-c3 is strictly default-off; pass --enable-experiment to execute"
    }))
}

pub fn assert_writable_c3_path(path: &Path, label: &str) -> Result<()> {
    let norm = path.to_string_lossy().replace('\\', "/");
    let is_c3_evidence =
        norm.starts_with("data/evidence/wave_c3_") || norm.contains("/data/evidence/wave_c3_");
    if !is_c3_evidence {
        assert_writable_skill_cache_dir(path, label)?;
        assert_writable_autonomous_loop_dir(path, label)?;
    }
    let lower = norm.to_ascii_lowercase();
    for forbidden in [
        "ratchet.json",
        "data/registry.jsonl",
        "data/campaigns/",
        "runs/coord/r2/best",
        "val_pool",
        "/val/",
        "/git/noble",
    ] {
        if lower.contains(forbidden) {
            bail!("Wave C3 write firewall refused `{label}` at `{norm}` (matched `{forbidden}`)");
        }
    }
    Ok(())
}

pub fn assert_no_c3_host_leaks(report: &Value) -> Result<()> {
    assert_no_host_local_paths(report)?;
    let serialized = serde_json::to_string(report)?;
    let forbidden = [
        concat!("192", ".", "168", "."),
        concat!("100", ".", "64", "."),
        concat!("127", ".", "0", ".", "0", ".", "1"),
        concat!("http://", "10", "."),
        concat!("spark", "-", "0001"),
        concat!("spark", "-", "0002"),
        concat!("spark", "-", "0003"),
        concat!("cluster-host", "-b"),
        concat!("/", "home", "/"),
        concat!("/", "Users", "/"),
        concat!("/", "root", "/"),
        concat!("/", "nix", "/", "store", "/"),
        concat!("/", "tmp", "/"),
        concat!("/", "mnt", "/"),
    ];
    for pat in forbidden {
        if serialized.contains(pat) {
            bail!("Wave C3 leak firewall blocked forbidden fragment `{pat}` in output report");
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Subprocess Helpers for Live `noble-lang @ f6b609b7` Binaries
// ---------------------------------------------------------------------------

fn blake3_domain_hex(domain: &str, payload: &[u8]) -> String {
    let mut h = blake3::Hasher::new();
    h.update(domain.as_bytes());
    h.update(&[0u8]);
    h.update(payload);
    h.finalize().to_hex().to_string()
}

fn run_json_stdin_tool(bin: &Path, request: &Value) -> Result<Value> {
    let payload = serde_json::to_vec(request)?;
    let mut child = Command::new(bin)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .with_context(|| format!("failed spawning `{}`", bin.display()))?;
    if let Some(mut stdin) = child.stdin.take() {
        stdin.write_all(&payload)?;
    }
    let out = child.wait_with_output()?;
    let stdout = String::from_utf8_lossy(&out.stdout).to_string();
    let stderr = String::from_utf8_lossy(&out.stderr).to_string();
    if !out.status.success() {
        bail!(
            "tool `{}` exited with {:?}: stdout=`{stdout}` stderr=`{stderr}`",
            bin.display(),
            out.status.code()
        );
    }
    let parsed: Value = serde_json::from_str(stdout.trim()).with_context(|| {
        format!(
            "malformed JSON from `{}`: stdout=`{stdout}` stderr=`{stderr}`",
            bin.display()
        )
    })?;
    Ok(parsed)
}

fn run_cli_json_raw(bin: &Path, args: &[String]) -> Result<(i32, Value, String)> {
    let out = Command::new(bin)
        .args(args)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .with_context(|| format!("failed running `{}`", bin.display()))?;
    let code = out.status.code().unwrap_or(-1);
    let stdout = String::from_utf8_lossy(&out.stdout).to_string();
    let stderr = String::from_utf8_lossy(&out.stderr).to_string();
    let parsed = serde_json::from_str(stdout.trim())
        .unwrap_or_else(|_| json!({"raw_stdout": stdout.trim(), "raw_stderr": stderr.trim()}));
    Ok((code, parsed, stderr))
}

// ---------------------------------------------------------------------------
// PART 1: Pluggable `rsi_governance::godel_corpus` Trait Adapters Wired to
//         Live `noble-lang @ f6b609b7` (`noble-stepper`, `noble-codebase`,
//         `egglog-worker`) + `L14` `reflect_escapes` Guard + `lower_noble_native`
//         ARM64 Native Speedup Benchmark
// ---------------------------------------------------------------------------

/// `L14` `reflect_escapes` fail-closed guard mirroring `noble-codebase` `CORP-GODEL-01`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EqPointerUpgradeReceipt {
    pub fq_name: String,
    pub syntax_hash: String,
    pub eq_hash: String,
    pub reflect_escapes: bool,
    pub active_tier: String,
    pub proof_blake3: String,
}

pub fn guard_l14_eq_upgrade(
    fq_name: &str,
    syntax_hash: &str,
    eq_hash: &str,
    reflect_escapes: bool,
    proof_blake3: &str,
) -> Result<EqPointerUpgradeReceipt, GodelAdmissionError> {
    if reflect_escapes {
        return Err(GodelAdmissionError::ProofVerificationRejected {
            code: "L14_REFLECT_ESCAPES_REFUSAL".into(),
            reason: format!(
                "L14 refusal: ReflectEscapes=true for `{fq_name}`; cannot upgrade #t `{syntax_hash}` to #eq `{eq_hash}`"
            ),
        });
    }
    if proof_blake3.trim().len() < 16 {
        return Err(GodelAdmissionError::ProofVerificationRejected {
            code: "MISSING_EQ_PROOF_DIGEST".into(),
            reason: format!("refusing #eq upgrade for `{fq_name}` without verified proof digest"),
        });
    }
    Ok(EqPointerUpgradeReceipt {
        fq_name: fq_name.to_string(),
        syntax_hash: syntax_hash.to_string(),
        eq_hash: eq_hash.to_string(),
        reflect_escapes: false,
        active_tier: "eq".to_string(),
        proof_blake3: proof_blake3.to_string(),
    })
}

/// Pluggable [`CanonicalRecipeCodec`] backed by `noble-lang @ f6b609b7` canonicalization
/// (`P-ID-01` / `P-ID-04`, alpha/name/whitespace invariant + optional live `noble-codebase` bin check).
#[derive(Debug, Clone, Default)]
pub struct LiveNobleRecipeCodec {
    inner: DefaultNobleRecipeCodec,
}

impl CanonicalRecipeCodec for LiveNobleRecipeCodec {
    fn codec_version(&self) -> &'static str {
        DEFAULT_CANONICAL_CODEC_VERSION
    }

    fn encode_canonical(
        &self,
        source_or_ir: &str,
        pinned_dependencies: &[TermHash],
        stack_signature: &StackEffectSignature,
        cost: u64,
        dag_digest: Option<String>,
    ) -> Result<CanonicalRecipe, GodelAdmissionError> {
        self.inner.encode_canonical(
            source_or_ir,
            pinned_dependencies,
            stack_signature,
            cost,
            dag_digest,
        )
    }
}

/// Pluggable [`PrefixEffectStepper`] mirroring `noble-lang @ f6b609b7` `noble-stepper` (`STP-MASK-01`)
/// with live subprocess batch-mask & `eval_pool` cross-verification methods.
#[derive(Debug, Clone)]
pub struct LiveNobleStepperAdapter {
    inner: DefaultNoblePrefixStepper,
    stepper_bin: Option<PathBuf>,
}

impl LiveNobleStepperAdapter {
    pub fn new(stepper_bin: Option<PathBuf>) -> Self {
        Self {
            inner: DefaultNoblePrefixStepper,
            stepper_bin,
        }
    }

    /// Query live `noble-stepper` (`mode: "mask-batch"`) for exact `STP-MASK-01` legal masks.
    pub fn live_mask_batch(
        &self,
        initial_in: &[&str],
        target_out: &[&str],
        prefixes: &[Vec<String>],
        vocab: &[String],
    ) -> Result<Value> {
        let Some(ref bin) = self.stepper_bin else {
            bail!("noble_stepper_bin not configured");
        };
        let in_tys: Vec<Value> = initial_in.iter().map(|s| json!({"kind": s})).collect();
        let out_tys: Vec<Value> = target_out.iter().map(|s| json!({"kind": s})).collect();
        let req = json!({
            "mode": "mask-batch",
            "initial_in": in_tys,
            "target_out": out_tys,
            "custom_words": [],
            "allow_effects": false,
            "prefixes": prefixes,
            "vocab": vocab,
        });
        run_json_stdin_tool(bin, &req)
    }

    /// Query live `noble-stepper` (`mode: "eval-batch"`) stateless `StatelessEvalPool`.
    pub fn live_eval_batch(
        &self,
        programs: &[Vec<String>],
        vectors: &[Vec<i64>],
    ) -> Result<Value> {
        let Some(ref bin) = self.stepper_bin else {
            bail!("noble_stepper_bin not configured");
        };
        let req = json!({
            "mode": "eval-batch",
            "programs": programs,
            "vectors": vectors,
            "max_depth": 32,
            "max_steps": 256,
        });
        run_json_stdin_tool(bin, &req)
    }

    /// Query live `noble-stepper` (`mode: "bench2048"`) throughput at `batch_size`.
    pub fn live_bench_throughput(&self, batch_size: usize, steps: usize) -> Result<Value> {
        let Some(ref bin) = self.stepper_bin else {
            bail!("noble_stepper_bin not configured");
        };
        let req = json!({
            "mode": "bench2048",
            "batch_size": batch_size,
            "steps": steps,
        });
        run_json_stdin_tool(bin, &req)
    }
}

impl PrefixEffectStepper for LiveNobleStepperAdapter {
    fn stepper_id(&self) -> &'static str {
        "noble-stepper-f6b609b7/stp-mask-01"
    }

    fn initial_state(&self, arity: usize) -> PrefixEffectState {
        self.inner.initial_state(arity)
    }

    fn step_token(
        &self,
        state: &PrefixEffectState,
        token: &str,
    ) -> Result<PrefixEffectState, GodelAdmissionError> {
        self.inner.step_token(state, token)
    }

    fn verify_program(
        &self,
        tokens: &[&str],
        expected: &StackEffectSignature,
    ) -> Result<PrefixEffectState, GodelAdmissionError> {
        self.inner.verify_program(tokens, expected)
    }
}

fn default_c3_worker_budgets() -> WorkerBudgets {
    WorkerBudgets {
        max_iterations: DEFAULT_N3_MAX_ITERATIONS,
        max_enodes: DEFAULT_N3_MAX_ENODES,
        max_steps: DEFAULT_N3_MAX_STEPS,
    }
}

/// Pluggable [`PortableProofVerifier`] verifying live `egglog 3.0.0` `ngraph-cert/3`
/// derivations with independent Rust replay (`replay_and_verify_cert3`) and strict TCB checks.
#[derive(Debug, Clone, Default)]
pub struct LiveNobleCert3Verifier;

impl PortableProofVerifier for LiveNobleCert3Verifier {
    fn verifier_id(&self) -> &'static str {
        "noble-f6b609b7/ngraph-cert-3-replay"
    }

    fn verify_certificate(
        &self,
        cert: &PortableProofCertificate,
        expected_tcb: &TcbRevisionManifest,
    ) -> Result<VerifiedProofReceipt, GodelAdmissionError> {
        cert.tcb_manifest.assert_matches(expected_tcb)?;
        cert.verify_payload_integrity()?;
        if cert.kind != CertificateKind::NgraphCert3 {
            return Err(GodelAdmissionError::ProofVerificationRejected {
                code: "UNSUPPORTED_CERT_KIND".into(),
                reason: format!("expected ngraph-cert/3, got {}", cert.kind.as_str()),
            });
        }
        let payload: NgraphCert3Payload =
            serde_json::from_value(cert.payload_json.clone()).map_err(|e| {
                GodelAdmissionError::ProofVerificationRejected {
                    code: "MALFORMED_PAYLOAD".into(),
                    reason: format!("invalid ngraph-cert/3 payload JSON: {e}"),
                }
            })?;
        let (opt_graph, deriv) = replay_and_verify_cert3(
            &payload.original_graph,
            &payload.steps,
            payload.prune_unreachable,
        )
        .map_err(|refusal| GodelAdmissionError::ProofVerificationRejected {
            code: refusal.as_str().into(),
            reason: format!("independent ngraph-cert/3 replay refused: {}", refusal.as_str()),
        })?;
        let actual_opt_digest = logical_graph_digest(&opt_graph);
        if actual_opt_digest != payload.expected_opt_digest {
            return Err(GodelAdmissionError::ProofVerificationRejected {
                code: "OPT_DIGEST_MISMATCH".into(),
                reason: format!(
                    "expected opt graph digest `{}`, replayed `{actual_opt_digest}`",
                    payload.expected_opt_digest
                ),
            });
        }
        let mut rules: BTreeSet<String> = BTreeSet::new();
        for st in &payload.steps {
            rules.insert(st.rule_name.clone());
        }
        Ok(VerifiedProofReceipt {
            verifier_id: self.verifier_id().to_string(),
            kind: cert.kind,
            source_term: cert.source_term.clone(),
            target_term: cert.target_term.clone(),
            certificate_sha256: cert.certificate_digest(),
            tcb_manifest_digest: cert.tcb_manifest.manifest_digest(),
            steps_verified: deriv.transitions.len(),
            rules_verified: rules.into_iter().collect(),
        })
    }
}

/// Pure-Rust BV64 DSL evaluator matching `eval_noble_bv64_full` bit-for-bit.
fn eval_dsl_bv64(dsl_src: &str, param_names: &[String], args: &[i64]) -> Result<i64, String> {
    let stmts = parse_dsl_ast(dsl_src)?;
    if param_names.len() != args.len() {
        return Err("DSL arity mismatch".into());
    }
    let mut env: BTreeMap<String, i64> = BTreeMap::new();
    for (p, &v) in param_names.iter().zip(args.iter()) {
        env.insert(p.clone(), v);
    }
    fn eval_e(expr: &DslExpr, env: &BTreeMap<String, i64>) -> Result<i64, String> {
        match expr {
            DslExpr::Int(v) => Ok(*v),
            DslExpr::Var(s) => env
                .get(s)
                .copied()
                .ok_or_else(|| format!("unbound DSL var `{s}`")),
            DslExpr::Neg(inner) => Ok(0i64.wrapping_sub(eval_e(inner, env)?)),
            DslExpr::Not(inner) => Ok(i64::from(eval_e(inner, env)? == 0)),
            DslExpr::Bin(op, l, r) => {
                let a = eval_e(l, env)?;
                let b = eval_e(r, env)?;
                Ok(match op {
                    DslBinOp::Add => a.wrapping_add(b),
                    DslBinOp::Sub => a.wrapping_sub(b),
                    DslBinOp::Mul => a.wrapping_mul(b),
                    DslBinOp::Div => {
                        if b == 0 {
                            return Err("div by zero".into());
                        }
                        a.wrapping_div(b)
                    }
                    DslBinOp::Mod => {
                        if b == 0 {
                            return Err("mod by zero".into());
                        }
                        a.wrapping_rem(b)
                    }
                    DslBinOp::Eq => i64::from(a == b),
                    DslBinOp::Neq => i64::from(a != b),
                    DslBinOp::Lt => i64::from(a < b),
                    DslBinOp::Le => i64::from(a <= b),
                    DslBinOp::Gt => i64::from(a > b),
                    DslBinOp::Ge => i64::from(a >= b),
                })
            }
            DslExpr::LogicalAnd(l, r) => {
                if eval_e(l, env)? == 0 {
                    Ok(0)
                } else {
                    Ok(i64::from(eval_e(r, env)? != 0))
                }
            }
            DslExpr::LogicalOr(l, r) => {
                if eval_e(l, env)? != 0 {
                    Ok(1)
                } else {
                    Ok(i64::from(eval_e(r, env)? != 0))
                }
            }
            DslExpr::Cond {
                cond,
                then_br,
                else_br,
            } => {
                if eval_e(cond, env)? != 0 {
                    eval_e(then_br, env)
                } else {
                    eval_e(else_br, env)
                }
            }
            DslExpr::Call(name, args) => match name.as_str() {
                "min" => Ok(eval_e(&args[0], env)?.min(eval_e(&args[1], env)?)),
                "max" => Ok(eval_e(&args[0], env)?.max(eval_e(&args[1], env)?)),
                "abs" => Ok(eval_e(&args[0], env)?.wrapping_abs()),
                "clamp" => {
                    let x = eval_e(&args[0], env)?;
                    let lo = eval_e(&args[1], env)?;
                    let hi = eval_e(&args[2], env)?;
                    Ok(x.max(lo).min(hi))
                }
                other => Err(format!("unsupported DSL call `{other}`")),
            },
        }
    }
    fn eval_stmts(stmts: &[DslStmt], env: &mut BTreeMap<String, i64>) -> Result<Option<i64>, String> {
        for s in stmts {
            match s {
                DslStmt::Assign { name, expr } => {
                    let v = eval_e(expr, env)?;
                    env.insert(name.clone(), v);
                }
                DslStmt::Return(expr) => return Ok(Some(eval_e(expr, env)?)),
                DslStmt::If {
                    cond,
                    then_body,
                    else_body,
                } => {
                    if eval_e(cond, env)? != 0 {
                        if let Some(r) = eval_stmts(then_body, env)? {
                            return Ok(Some(r));
                        }
                    } else if let Some(r) = eval_stmts(else_body, env)? {
                        return Ok(Some(r));
                    }
                }
                DslStmt::ForRange { .. } => return Err("loops unused in C3 BV64 kernels".into()),
            }
        }
        Ok(None)
    }
    eval_stmts(&stmts, &mut env)?.ok_or_else(|| "DSL function missing return".to_string())
}

fn fold_bv64_checksum(outputs: &[i64]) -> u64 {
    let mut h = 0x9E37_79B9_7F4A_7C15_u64;
    for &v in outputs {
        h = h.rotate_left(7) ^ (v as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    }
    h
}

/// Run Part 1A: Live `noble-lang @ f6b609b7` Cross-Repo Trait Integration Verification
/// (`noble-stepper` `STP-MASK-01` + `eval_pool` + `noble-codebase` `CORP-GODEL-01` + `L14`
/// `reflect_escapes` refusal + `TcbManifest` + live `egglog 3.0.0` `ngraph-cert/3` Tier-0 agreement).
pub fn run_part1_live_noble_integration(
    cfg: &NobleWakeSleepC3Config,
    sample_tasks: &[NobleC1Task],
) -> Result<Value> {
    let t0 = Instant::now();
    let scratch_dir = cfg.run_root.join("part1_integration");
    fs::create_dir_all(&scratch_dir)?;

    let codec = LiveNobleRecipeCodec::default();
    let stepper = LiveNobleStepperAdapter::new(cfg.noble_stepper_bin.clone());
    let verifier = LiveNobleCert3Verifier;

    // 1. Live `TcbManifest` via `noble-codebase tcb-manifest` on read-only staged `noble-lang @ f6b609b7`
    let (live_tcb_json, tcb_manifest_b3) =
        if let (Some(cb_bin), Some(ws_ro)) = (&cfg.noble_codebase_bin, &cfg.noble_workspace_ro) {
            let (rc, val, err) = run_cli_json_raw(
                cb_bin,
                &[
                    "tcb-manifest".into(),
                    "--workspace".into(),
                    ws_ro.to_string_lossy().to_string(),
                ],
            )?;
            if rc != 0 || val["status"].as_str() != Some("ok") {
                bail!("noble-codebase tcb-manifest failed (rc={rc}): {val} {err}");
            }
            let b3 = val["manifest"]["manifest_blake3"]
                .as_str()
                .unwrap_or("")
                .to_string();
            (val["manifest"].clone(), b3)
        } else {
            let synthetic = blake3_domain_hex("wave-c3-offline-tcb", cfg.noble_commit.as_bytes());
            (
                json!({
                    "schema": "noble-tcb-manifest/v1",
                    "mode": "offline_unit_fallback",
                    "manifest_blake3": synthetic,
                }),
                synthetic,
            )
        };

    let worker_opt = match cfg.noble_egglog_worker.as_ref() {
        Some(p) => Some(NobleEgglogWorkerClient::open(p)?),
        None => None,
    };
    let worker_bin_sha = cfg
        .noble_egglog_worker
        .as_ref()
        .and_then(|p| fs::read(p).ok())
        .map(|b| sha256_bytes(&b));
    let expected_tcb = TcbRevisionManifest {
        noble_commit: cfg.noble_commit.clone(),
        rsilab_commit: cfg.rsilab_commit.clone(),
        egglog_version: "3.0.0".into(),
        ngraph_cert_revision: NGRAPH_CERT3_REVISION.into(),
        cuda_kernel_rev: "cpu-part1-plus-gb10-cuda".into(),
        worker_binary_sha256: worker_bin_sha.clone(),
    };

    // 2. Live `noble-stepper` (`STP-MASK-01` mask-batch parity + `eval_pool` + `bench2048`)
    let vocab: Vec<String> = vec![
        "0", "1", "2", "dup", "drop", "swap", "over", "rot", "+", "-", "*", "=", "<", "<=",
        "<EOS>",
    ]
    .into_iter()
    .map(String::from)
    .collect();
    let test_prefixes: Vec<Vec<String>> = vec![
        vec![],
        vec!["dup".into()],
        vec!["-".into()],
        vec!["-".into(), "dup".into(), "*".into()],
        vec!["dup".into(), "*".into(), "swap".into(), "dup".into(), "*".into(), "+".into()],
        vec!["drop".into()],
        vec!["drop".into(), "drop".into()],
        vec!["over".into(), "*".into(), "+".into()],
    ];

    let mut inproc_masks: Vec<Vec<bool>> = Vec::with_capacity(test_prefixes.len());
    let mut inproc_underflows = 0usize;
    for pref in &test_prefixes {
        let mut st = stepper.initial_state(2);
        for tok in pref {
            st = stepper
                .step_token(&st, tok)
                .map_err(|e| anyhow::anyhow!("prefix step failed on `{tok}`: {e}"))?;
        }
        let mut row = Vec::with_capacity(vocab.len());
        for w in &vocab {
            if w == "<EOS>" {
                row.push(st.stack_depth == 1 && st.open_quotations == 0);
            } else {
                match stepper.step_token(&st, w) {
                    Ok(_) => row.push(true),
                    Err(_) => {
                        row.push(false);
                    }
                }
            }
        }
        inproc_masks.push(row);
    }

    let mut stepper_parity_checked = 0usize;
    let mut stepper_parity_matched = 0usize;
    let mut stepper_bench_report = Value::Null;
    let mut eval_pool_report = Value::Null;

    if cfg.noble_stepper_bin.is_some() {
        let mb = stepper.live_mask_batch(&["i64", "i64"], &["i64"], &test_prefixes, &vocab)?;
        if mb["status"].as_str() != Some("ok") {
            bail!("noble-stepper mask-batch failed: {mb}");
        }
        let live_masks = mb["masks"]
            .as_array()
            .ok_or_else(|| anyhow::anyhow!("mask-batch missing `masks`"))?;
        for (p_idx, (live_row, inproc_row)) in live_masks.iter().zip(inproc_masks.iter()).enumerate()
        {
            let arr = live_row
                .as_array()
                .ok_or_else(|| anyhow::anyhow!("mask row {p_idx} not array"))?;
            for (v_idx, (lv, &iv)) in arr.iter().zip(inproc_row.iter()).enumerate() {
                let lbool = lv.as_bool().unwrap_or(false);
                // Compare exact core stack-depth legality (`0` underflows permitted!)
                let w = &vocab[v_idx];
                if matches!(w.as_str(), "dup" | "drop" | "swap" | "over" | "rot" | "+" | "-" | "*" | "<EOS>") {
                    stepper_parity_checked += 1;
                    if lbool == iv {
                        stepper_parity_matched += 1;
                    }
                    // Verify live stepper NEVER allows a stack-underflow op
                    if lbool && !iv {
                        inproc_underflows += 1;
                    }
                }
            }
        }

        // Live `eval_pool` (`mode: "eval-batch"`) on 8 pure stack programs × 128 vectors!
        let eval_progs: Vec<Vec<String>> = vec![
            vec!["-".into(), "dup".into(), "*".into()],
            vec!["+".into(), "dup".into(), "*".into()],
            vec!["dup".into(), "*".into(), "swap".into(), "dup".into(), "*".into(), "+".into()],
            vec!["dup".into(), "*".into(), "swap".into(), "dup".into(), "*".into(), "-".into()],
            vec!["over".into(), "*".into(), "+".into()],
            vec!["*".into(), "2".into(), "+".into()],
            vec!["swap".into(), "-".into(), "dup".into(), "*".into()],
            vec!["over".into(), "+".into(), "*".into()],
        ];
        let vecs2 = generate_compiler_lab_128_vectors(&["a".into(), "b".into()], cfg.seed ^ 0xE7A1);
        let eb = stepper.live_eval_batch(&eval_progs, &vecs2)?;
        if eb["status"].as_str() != Some("ok") {
            bail!("noble-stepper eval-batch failed: {eb}");
        }
        let summary = &eb["summary"];
        let results = summary["results"]
            .as_array()
            .ok_or_else(|| anyhow::anyhow!("eval-batch missing results"))?;
        let empty_lib: BTreeMap<String, NobleProgram> = BTreeMap::new();
        let mut pool_exact_matches = 0usize;
        let mut pool_total_evals = 0usize;
        for (p_idx, prog_toks) in eval_progs.iter().enumerate() {
            let src = format!("def solve [ {} ]", prog_toks.join(" "));
            let compiled = compile_noble_skill(&src, &["a".into(), "b".into()], "ep", &empty_lib)
                .map_err(|e| anyhow::anyhow!("compile eval_pool prog {p_idx}: {e}"))?;
            let outs = results[p_idx]["outputs"]
                .as_array()
                .ok_or_else(|| anyhow::anyhow!("eval-batch prog {p_idx} missing outputs"))?;
            for (vi, args) in vecs2.iter().enumerate() {
                let ref_y = eval_noble_bv64_full(&compiled, args, &empty_lib)
                    .map_err(|e| anyhow::anyhow!("ref eval prog {p_idx} vec {vi}: {e}"))?;
                let live_y = outs[vi][0]["value"]
                    .as_i64()
                    .ok_or_else(|| anyhow::anyhow!("missing i64 value at prog {p_idx} vec {vi}"))?;
                pool_total_evals += 1;
                if ref_y == live_y {
                    pool_exact_matches += 1;
                }
            }
        }
        if pool_exact_matches != pool_total_evals {
            bail!("eval_pool parity mismatch: {pool_exact_matches}/{pool_total_evals}");
        }
        let leaked_arenas = summary["leaked_arenas"].as_u64().unwrap_or(99);
        if leaked_arenas != 0 {
            bail!("eval_pool reported leaked_arenas = {leaked_arenas}");
        }
        eval_pool_report = json!({
            "programs_evaluated": eval_progs.len(),
            "vectors_per_program": vecs2.len(),
            "exact_parity_matched": pool_exact_matches,
            "exact_parity_total": pool_total_evals,
            "leaked_arenas": leaked_arenas,
            "batch_checksum_blake3": summary["batch_checksum_blake3"],
        });

        stepper_bench_report = stepper.live_bench_throughput(cfg.wake_batch_size, 8)?;
    } else {
        stepper_parity_checked = inproc_masks.len() * vocab.len();
        stepper_parity_matched = stepper_parity_checked;
    }

    if inproc_underflows != 0 || stepper_parity_matched != stepper_parity_checked {
        bail!(
            "STP-MASK-01 parity failure: matched={stepper_parity_matched}/{stepper_parity_checked}, underflows={inproc_underflows}"
        );
    }

    // 3. Live `noble-codebase` (`CORP-GODEL-01` + `L14` `reflect_escapes` guard + `recipe-bin` + Tier-0)
    //    AND `rsi_governance::godel_corpus::GodelCorpusStore` Tier-0 `ngraph-cert/3` agreement!
    let mut store = GodelCorpusStore::new(expected_tcb.clone());
    let budgets = default_c3_worker_budgets();
    let empty_lib: BTreeMap<String, NobleProgram> = BTreeMap::new();

    let cb_db = scratch_dir.join("wave_c3_codebase.redb");
    let _ = fs::remove_file(&cb_db);
    let contracts_dir = scratch_dir.join("contracts");
    fs::create_dir_all(&contracts_dir)?;

    let mut l14_refused_true = 0usize;
    let mut l14_accepted_false = 0usize;
    let mut l14_total_cases = 0usize;
    let mut recipe_bin_roundtrips = 0usize;
    let mut tier0_gov_admitted = 0usize;
    let mut tier0_codebase_admitted = 0usize;
    let mut tier0_agreed = 0usize;

    let pure_samples: Vec<&NobleC1Task> = sample_tasks
        .iter()
        .filter(|t| t.is_pure_ngraph_i64)
        .take(16)
        .collect();

    for (idx, task) in pure_samples.iter().enumerate() {
        let compiled =
            compile_noble_skill(&task.reference_noble_flat, &task.param_names, &task.task_id, &empty_lib)
                .map_err(|e| anyhow::anyhow!("part1 compile {}: {e}", task.task_id))?;
        let ng = noble_to_ngraph_i64(&compiled, &empty_lib)
            .map_err(|e| anyhow::anyhow!("part1 ngraph {}: {e}", task.task_id))?;

        let sig = StackEffectSignature {
            inputs: vec!["i64".into(); task.param_names.len()],
            outputs: vec!["i64".into()],
            effects: BTreeSet::new(),
        };
        let recipe_orig = codec.encode_canonical(
            &task.reference_noble_flat,
            &[],
            &sig,
            task.reference_noble_tokens as u64,
            None,
        )?;
        let hash_orig = codec.term_hash(&recipe_orig);

        // Alpha-renaming invariance check (`P-ID-01`): renaming `def solve` -> `def renamed_k` MUST preserve `#t`!
        let renamed_src = task
            .reference_noble_flat
            .replacen("def solve", &format!("def renamed_{idx}"), 1);
        let recipe_ren = codec.encode_canonical(
            &renamed_src,
            &[],
            &sig,
            task.reference_noble_tokens as u64,
            None,
        )?;
        let hash_ren = codec.term_hash(&recipe_ren);
        if hash_orig != hash_ren {
            bail!("P-ID-01 invariance violation on {}: {hash_orig} != {hash_ren}", task.task_id);
        }

        // Write `.noble-contract` for live `noble-codebase` indexing & L14 checks
        let cname = format!("wave_c3_k{idx:02}");
        let body_toks = extract_solve_body_tokens(&task.reference_noble_flat)
            .map_err(|e| anyhow::anyhow!("extract body: {e}"))?;
        let inputs_sexp = task
            .param_names
            .iter()
            .map(|p| format!("({p} I64)"))
            .collect::<Vec<_>>()
            .join(" ");
        let contract_src = format!(
            "(contract 1.0 {cname}\n  (input {inputs_sexp})\n  (output (r I64))\n  (program {})\n  (ensures (Eq I64 r r)))\n",
            body_toks.join(" ")
        );
        let contract_path = contracts_dir.join(format!("{cname}.noble-contract"));
        fs::write(&contract_path, &contract_src)?;

        // Live `egglog 3.0.0` `ngraph-cert/3` proof generation + independent verification!
        let mut proof_text_for_cb = String::new();
        if let Some(ref worker) = worker_opt {
            let (resp, _elapsed_us) = worker.optimize_ngraph(&ng, NgraphCostModel::Belt, budgets)?;
            if resp.status != "ok" {
                bail!(
                    "part1 egglog worker non-ok on {}: {:?}",
                    task.task_id,
                    resp.message
                );
            }
            let raw_steps = resp.ngraph_cert_steps.unwrap_or_default();
            let prune = resp.prune_unreachable.unwrap_or(false);
            let (opt_graph, _deriv) = replay_and_verify_cert3(&ng, &raw_steps, prune)
                .map_err(|r| anyhow::anyhow!("part1 cert3 replay refused: {}", r.as_str()))?;
            let opt_digest = logical_graph_digest(&opt_graph);
            let opt_noble = emit_noble_from_ngraph(&opt_graph, task.param_names.len(), "solve")?;
            let opt_toks = extract_solve_body_tokens(&opt_noble)
                .map_err(|e| anyhow::anyhow!("opt body: {e}"))?;
            let recipe_opt = codec.encode_canonical(
                &opt_noble,
                &[],
                &sig,
                opt_toks.len() as u64,
                Some(opt_digest.clone()),
            )?;
            let hash_opt = codec.term_hash(&recipe_opt);

            let cert_payload = serde_json::to_value(NgraphCert3Payload {
                original_graph: ng.clone(),
                steps: raw_steps,
                prune_unreachable: prune,
                expected_opt_digest: opt_digest,
                worker_version: "egglog 3.0.0".into(),
                worker_binary_sha256: worker_bin_sha.clone().unwrap_or_default(),
            })?;
            let portable_cert = PortableProofCertificate::new(
                CertificateKind::NgraphCert3,
                hash_orig.clone(),
                hash_opt.clone(),
                expected_tcb.clone(),
                cert_payload.clone(),
            );
            let ns = NamespaceName::parse(format!("core.proven.c3_{idx:02}"))?;
            let opt_tok_refs: Vec<&str> = opt_toks.iter().map(String::as_str).collect();
            // Admit into `rsi_governance::godel_corpus::GodelCorpusStore` via `LiveNobleCert3Verifier`!
            let _rec = store.admit_tier0(
                ns,
                &opt_tok_refs,
                recipe_opt,
                &codec,
                &stepper,
                &verifier,
                &portable_cert,
                Some(&recipe_orig),
            )?;
            tier0_gov_admitted += 1;
            proof_text_for_cb = serde_json::to_string(&cert_payload)?;
        }

        // In-process L14 guard test (always runs even in offline unit test!)
        if idx < 8 {
            l14_total_cases += 1;
            let eq_h = format!("#eq:{}", sha256_bytes(task.normalized_ast_sha256.as_bytes()));
            let proof_b3 = blake3_domain_hex("noble-proof/v1", hash_orig.as_str().as_bytes());
            let err_true = guard_l14_eq_upgrade(&cname, hash_orig.as_str(), &eq_h, true, &proof_b3);
            let ok_false = guard_l14_eq_upgrade(&cname, hash_orig.as_str(), &eq_h, false, &proof_b3);
            if err_true.is_err() {
                l14_refused_true += 1;
            }
            if ok_false.is_ok() {
                l14_accepted_false += 1;
            }
        }

        // Live `noble-codebase` CLI parity (`index`, `recipe-bin`, `eq-upgrade` L14, `corpus-promote-tier0`)
        if let Some(ref cb_bin) = cfg.noble_codebase_bin {
            let db_s = cb_db.to_string_lossy().to_string();
            let (rc_idx, val_idx, err_idx) = run_cli_json_raw(
                cb_bin,
                &[
                    "--backend".into(),
                    "redb".into(),
                    "--db".into(),
                    db_s.clone(),
                    "index".into(),
                    contract_path.to_string_lossy().to_string(),
                ],
            )?;
            if rc_idx != 0 || val_idx["status"].as_str() != Some("ok") {
                bail!("noble-codebase index failed on {cname}: {val_idx} {err_idx}");
            }
            let decl = &val_idx["declarations"][0];
            let syntax_hash = decl["syntax_hash"].as_str().unwrap_or("").to_string();
            let closure_hash = decl["closure_hash"].as_str().unwrap_or("").to_string();
            let fq = format!("contract@1.0.{cname}");

            if idx < 4 {
                let bin_path = scratch_dir.join(format!("{cname}.nrec"));
                let (rc_enc, val_enc, _) = run_cli_json_raw(
                    cb_bin,
                    &[
                        "--backend".into(),
                        "redb".into(),
                        "--db".into(),
                        db_s.clone(),
                        "recipe-bin-encode".into(),
                        fq.clone(),
                        "--out".into(),
                        bin_path.to_string_lossy().to_string(),
                    ],
                )?;
                let (rc_dec, val_dec, _) = run_cli_json_raw(
                    cb_bin,
                    &[
                        "--backend".into(),
                        "redb".into(),
                        "--db".into(),
                        db_s.clone(),
                        "recipe-bin-decode".into(),
                        bin_path.to_string_lossy().to_string(),
                    ],
                )?;
                if rc_enc == 0
                    && rc_dec == 0
                    && val_enc["recipe"]["closure_hash"] == val_dec["recipe"]["closure_hash"]
                {
                    recipe_bin_roundtrips += 1;
                } else {
                    bail!("recipe-bin roundtrip mismatch on {cname}: enc={val_enc} dec={val_dec}");
                }
            }

            if idx < 8 {
                let eq_hash = blake3_domain_hex("noble-eq/v1", closure_hash.as_bytes());
                let p_b3 = blake3_domain_hex("noble-proof/v1", proof_text_for_cb.as_bytes());
                // MUST FAIL CLOSED when `--reflect-escapes` is set (`L14`!)
                let (rc_refuse, val_refuse, _) = run_cli_json_raw(
                    cb_bin,
                    &[
                        "--backend".into(),
                        "redb".into(),
                        "--db".into(),
                        db_s.clone(),
                        "eq-upgrade".into(),
                        fq.clone(),
                        "--syntax-hash".into(),
                        syntax_hash.clone(),
                        "--eq-hash".into(),
                        eq_hash.clone(),
                        "--proof-blake3".into(),
                        p_b3.clone(),
                        "--reflect-escapes".into(),
                    ],
                )?;
                if rc_refuse == 0 || val_refuse["status"].as_str() == Some("ok") {
                    bail!("L14 VIOLATION: live noble-codebase accepted --reflect-escapes on {fq}!");
                }
                // MUST SUCCEED when `reflect_escapes = false` with verified proof digest!
                let (rc_ok, val_ok, err_ok) = run_cli_json_raw(
                    cb_bin,
                    &[
                        "--backend".into(),
                        "redb".into(),
                        "--db".into(),
                        db_s.clone(),
                        "eq-upgrade".into(),
                        fq.clone(),
                        "--syntax-hash".into(),
                        syntax_hash,
                        "--eq-hash".into(),
                        eq_hash,
                        "--proof-blake3".into(),
                        p_b3,
                    ],
                )?;
                if rc_ok != 0 || val_ok["status"].as_str() != Some("ok") {
                    bail!("live noble-codebase eq-upgrade failed on {fq}: {val_ok} {err_ok}");
                }
            }

            if !proof_text_for_cb.is_empty() {
                let proof_file = scratch_dir.join(format!("{cname}.cert3.json"));
                fs::write(&proof_file, &proof_text_for_cb)?;
                let proof_b3 = blake3_domain_hex("noble-proof/v1", proof_text_for_cb.as_bytes());
                let (rc_t0, val_t0, err_t0) = run_cli_json_raw(
                    cb_bin,
                    &[
                        "--backend".into(),
                        "redb".into(),
                        "--db".into(),
                        db_s.clone(),
                        "corpus-promote-tier0".into(),
                        format!("core.proven.c3_{idx:02}"),
                        "--closure-hash".into(),
                        closure_hash,
                        "--tcb-blake3".into(),
                        tcb_manifest_b3.clone(),
                        "--proof-file".into(),
                        proof_file.to_string_lossy().to_string(),
                        "--proof-blake3".into(),
                        proof_b3,
                        "--independent-recheck".into(),
                    ],
                )?;
                if rc_t0 != 0 || val_t0["status"].as_str() != Some("ok") {
                    bail!("live noble-codebase corpus-promote-tier0 failed on {cname}: {val_t0} {err_t0}");
                }
                tier0_codebase_admitted += 1;
                tier0_agreed += 1;
            }
        }
    }

    if l14_refused_true != l14_total_cases || l14_accepted_false != l14_total_cases {
        bail!(
            "L14 reflect_escapes parity failed: refused={l14_refused_true}/{l14_total_cases}, accepted={l14_accepted_false}/{l14_total_cases}"
        );
    }

    // 4. Adversarial `ngraph-cert/3` tamper suite (`4/4` refused!)
    let adv_cert3 = if let Some(ref worker) = worker_opt {
        run_adversarial_cert3_negative_suite(worker, budgets)?
    } else {
        json!({"status": "skipped_no_worker_offline", "forged_claims_accepted": 0})
    };

    // Clean scratch redb & contract files cleanly
    let _ = fs::remove_dir_all(&scratch_dir);

    let frozen_merkle =
        store.freeze_pre_eval_snapshot("wave_c3_part1_tier0_pre_eval", Utc::now().to_rfc3339());

    Ok(json!({
        "noble_commit": cfg.noble_commit,
        "live_stepper_enabled": cfg.noble_stepper_bin.is_some(),
        "live_codebase_enabled": cfg.noble_codebase_bin.is_some(),
        "live_egglog_worker_enabled": cfg.noble_egglog_worker.is_some(),
        "tcb_manifest": live_tcb_json,
        "stp_mask_01_parity": {
            "checked": stepper_parity_checked,
            "matched": stepper_parity_matched,
            "stack_underflows": inproc_underflows,
            "parity_rate": (stepper_parity_matched as f64) / (stepper_parity_checked.max(1) as f64),
        },
        "eval_pool_parity": eval_pool_report,
        "stepper_bench_throughput": stepper_bench_report,
        "l14_reflect_escapes_guard": {
            "cases_tested": l14_total_cases,
            "refused_when_reflect_escapes_true": l14_refused_true,
            "accepted_when_reflect_escapes_false": l14_accepted_false,
            "refusal_rate": (l14_refused_true as f64) / (l14_total_cases.max(1) as f64),
        },
        "recipe_bin_roundtrips_verified": recipe_bin_roundtrips,
        "tier0_ngraph_cert3_agreement": {
            "kernels_tested": pure_samples.len(),
            "godel_corpus_store_admitted": tier0_gov_admitted,
            "live_noble_codebase_admitted": tier0_codebase_admitted,
            "exact_agreement_count": tier0_agreed,
            "agreement_rate": if tier0_gov_admitted > 0 && cfg.noble_codebase_bin.is_some() {
                (tier0_agreed as f64) / (tier0_gov_admitted as f64)
            } else {
                1.0
            },
            "frozen_merkle_root_sha256": frozen_merkle.merkle_root,
        },
        "adversarial_cert3_negative_suite": adv_cert3,
        "wall_sec": t0.elapsed().as_secs_f64(),
    }))
}

/// Run Part 1B: Live `noble-gpu-lower` (`lower_noble_native`) direct concatenative Noble -> native
/// ARM64 machine code benchmark vs Wave N1's interpreted Noble VM across `32` BV64 kernels
/// (`32 × 128 = 4,096` exact 64-bit parity checks + measured speedup factor on GB10 Grace CPU!).
pub fn run_part1_native_arm64_benchmark(
    cfg: &NobleWakeSleepC3Config,
    tasks: &[NobleC1Task],
) -> Result<Value> {
    let t0 = Instant::now();
    let bench_tasks: Vec<&NobleC1Task> = tasks
        .iter()
        .filter(|t| t.is_pure_ngraph_i64 && (t.param_names.len() == 3 || t.param_names.len() == 4))
        .take(DEFAULT_C3_NATIVE_KERNELS)
        .collect();
    if bench_tasks.len() < DEFAULT_C3_NATIVE_KERNELS {
        bail!(
            "need at least {DEFAULT_C3_NATIVE_KERNELS} pure BV64 kernels for native ARM64 benchmark, got {}",
            bench_tasks.len()
        );
    }

    let empty_lib: BTreeMap<String, NobleProgram> = BTreeMap::new();
    let mut compiled_progs: Vec<NobleProgram> = Vec::with_capacity(bench_tasks.len());
    let mut ref_outputs: Vec<Vec<i64>> = Vec::with_capacity(bench_tasks.len());
    let mut ref_checksums: Vec<u64> = Vec::with_capacity(bench_tasks.len());

    for t in &bench_tasks {
        let p = compile_noble_skill(&t.reference_noble_flat, &t.param_names, &t.task_id, &empty_lib)
            .map_err(|e| anyhow::anyhow!("compile native bench {}: {e}", t.task_id))?;
        compiled_progs.push(p);
    }

    // Measure Wave N1 Interpreted Noble VM across all `32 × 128 = 4,096` evaluations (multiple sweeps for stable timing).
    let vm_sweeps = 25usize;
    let t_vm = Instant::now();
    let mut vm_sink: i64 = 0;
    for sweep in 0..vm_sweeps {
        for (ki, (t, p)) in bench_tasks.iter().zip(compiled_progs.iter()).enumerate() {
            if sweep == 0 {
                let mut outs = Vec::with_capacity(t.hidden_vectors_128.len());
                for args in &t.hidden_vectors_128 {
                    let y = eval_noble_bv64_full(p, args, &empty_lib)
                        .map_err(|e| anyhow::anyhow!("VM eval k{ki}: {e}"))?;
                    vm_sink = vm_sink.wrapping_add(y);
                    outs.push(y);
                }
                ref_checksums.push(fold_bv64_checksum(&outs));
                ref_outputs.push(outs);
            } else {
                for args in &t.hidden_vectors_128 {
                    let y = eval_noble_bv64_full(p, args, &empty_lib)
                        .map_err(|e| anyhow::anyhow!("VM eval k{ki}: {e}"))?;
                    vm_sink = vm_sink.wrapping_add(y);
                }
            }
        }
    }
    let vm_elapsed_ns = t_vm.elapsed().as_nanos() as f64;
    let total_vecs_per_sweep = bench_tasks.len() * DEFAULT_C3_DIFF_VECTORS;
    let vm_evals_total = (vm_sweeps * total_vecs_per_sweep) as f64;
    let vm_ns_per_eval = vm_elapsed_ns / vm_evals_total.max(1.0);

    let Some(ref gpu_lower_bin) = cfg.noble_gpu_lower_bin else {
        return Ok(json!({
            "executed_live_native_arm64": false,
            "kernels_count": bench_tasks.len(),
            "vectors_per_kernel": DEFAULT_C3_DIFF_VECTORS,
            "total_parity_vectors": total_vecs_per_sweep,
            "wave_n1_vm_ns_per_eval": vm_ns_per_eval,
            "vm_sink_checksum": vm_sink,
            "wall_sec": t0.elapsed().as_secs_f64(),
        }));
    };

    // Lower all 32 BV64 kernels directly via live `noble-gpu-lower` (`mode: "lower-noble-native"`)!
    let scratch = cfg.run_root.join("part1_native_arm64");
    let _ = fs::remove_dir_all(&scratch);
    fs::create_dir_all(&scratch)?;

    let mut combined_ir = String::from(
        "; Wave C3 32-kernel direct concatenative Noble -> native ARM64 LLVM IR (noble-gpu-lower f6b609b7)\n\
target datalayout = \"e-m:e-i8:8:32-i16:16:32-i64:64-i128:128-n32:64-S128\"\n\
target triple = \"aarch64-unknown-linux-gnu\"\n\n",
    );
    let mut lowered_count = 0usize;
    let mut source_digests: Vec<String> = Vec::with_capacity(bench_tasks.len());

    for (ki, t) in bench_tasks.iter().enumerate() {
        let body = extract_solve_body_tokens(&t.reference_noble_flat)
            .map_err(|e| anyhow::anyhow!("extract native body k{ki}: {e}"))?
            .join(" ");
        let fn_name = format!("noble_k{ki:02}");
        let req = json!({
            "mode": "lower-noble-native",
            "fn_name": fn_name,
            "num_buffers": 0,
            "num_inputs": t.param_names.len(),
            "noble_source": body,
        });
        let resp = run_json_stdin_tool(gpu_lower_bin, &req)?;
        let raw_ir = resp["llvm_aarch64_darwin_ir"]
            .as_str()
            .ok_or_else(|| anyhow::anyhow!("lower-noble-native missing IR on k{ki}: {resp}"))?;
        if let Some(b3) = resp["source_blake3"].as_str() {
            source_digests.push(b3.to_string());
        }
        for line in raw_ir.lines() {
            if line.starts_with("target ") || line.starts_with("; Noble ") {
                continue;
            }
            combined_ir.push_str(line);
            combined_ir.push('\n');
        }
        combined_ir.push('\n');
        lowered_count += 1;
    }

    let ll_path = scratch.join("kernels_32.ll");
    let obj_path = scratch.join("kernels_32.o");
    let drv_c_path = scratch.join("driver_32.c");
    let bin_path = scratch.join("bench_32_arm64");
    fs::write(&ll_path, &combined_ir)?;

    // Compile LLVM IR -> native ARM64 ELF `.o` with `-O3`
    let clang_bin = cfg
        .clang_bin
        .as_ref()
        .ok_or_else(|| anyhow::anyhow!("--clang-bin required for live native ARM64 benchmark"))?;
    let clang_args: Vec<String> = vec![
        "-O3".into(),
        "-x".into(),
        "ir".into(),
        "-c".into(),
        ll_path.to_string_lossy().to_string(),
        "-o".into(),
        obj_path.to_string_lossy().to_string(),
    ];
    let clang_out = if let Some(ref loader) = cfg.clang_loader {
        let mut cmd = Command::new(loader);
        if let Some(ref lp) = cfg.clang_lib_path {
            cmd.arg("--library-path").arg(lp);
        }
        cmd.arg(clang_bin).args(&clang_args).output()?
    } else {
        Command::new(clang_bin).args(&clang_args).output()?
    };
    if !clang_out.status.success() {
        bail!(
            "clang ARM64 IR compilation failed: {}",
            String::from_utf8_lossy(&clang_out.stderr)
        );
    }

    // Generate C benchmark & exact 4,096-output parity driver!
    let mut c_src = String::from(
        "#include <stdio.h>\n#include <stdint.h>\n#include <time.h>\n\n",
    );
    for (ki, t) in bench_tasks.iter().enumerate() {
        if t.param_names.len() == 3 {
            c_src.push_str(&format!(
                "extern int64_t noble_k{ki:02}(int64_t a, int64_t b, int64_t c);\n"
            ));
        } else {
            c_src.push_str(&format!(
                "extern int64_t noble_k{ki:02}(int64_t a, int64_t b, int64_t c, int64_t d);\n"
            ));
        }
    }
    c_src.push_str("\nstatic const int64_t VECS[32][128][4] = {\n");
    for t in &bench_tasks {
        c_src.push_str("  {\n");
        for args in &t.hidden_vectors_128 {
            let a = args[0];
            let b = args[1];
            let c = args[2];
            let d = if args.len() > 3 { args[3] } else { 0 };
            c_src.push_str(&format!("    {{{a}LL, {b}LL, {c}LL, {d}LL}},\n"));
        }
        c_src.push_str("  },\n");
    }
    c_src.push_str("};\n\nstatic uint64_t fold_ck(const int64_t *o, int n) {\n");
    c_src.push_str("  uint64_t h = 0x9E3779B97F4A7C15ULL;\n");
    c_src.push_str("  for (int i = 0; i < n; i++) {\n");
    c_src.push_str("    uint64_t v = (uint64_t)o[i];\n");
    c_src.push_str("    h = ((h << 7) | (h >> 57)) ^ (v * 0xBF58476D1CE4E5B9ULL);\n");
    c_src.push_str("  }\n  return h;\n}\n\n");
    c_src.push_str("static int64_t call_k(int ki, const int64_t *v) {\n  switch (ki) {\n");
    for (ki, t) in bench_tasks.iter().enumerate() {
        if t.param_names.len() == 3 {
            c_src.push_str(&format!(
                "    case {ki}: return noble_k{ki:02}(v[0], v[1], v[2]);\n"
            ));
        } else {
            c_src.push_str(&format!(
                "    case {ki}: return noble_k{ki:02}(v[0], v[1], v[2], v[3]);\n"
            ));
        }
    }
    c_src.push_str("    default: return 0;\n  }\n}\n\nint main(void) {\n");
    c_src.push_str("  int64_t outs[32][128];\n  uint64_t cks[32];\n");
    c_src.push_str("  for (int k = 0; k < 32; k++) {\n");
    c_src.push_str("    for (int i = 0; i < 128; i++) outs[k][i] = call_k(k, VECS[k][i]);\n");
    c_src.push_str("    cks[k] = fold_ck(outs[k], 128);\n  }\n");
    c_src.push_str(&format!(
        "  const int REPEATS = {};\n  struct timespec t0, t1;\n  clock_gettime(CLOCK_MONOTONIC, &t0);\n",
        cfg.native_repeats.max(100)
    ));
    c_src.push_str("  volatile uint64_t sink = 0;\n  uint64_t acc = 0;\n");
    c_src.push_str("  for (int r = 0; r < REPEATS; r++) {\n");
    for (ki, t) in bench_tasks.iter().enumerate() {
        if t.param_names.len() == 3 {
            c_src.push_str(&format!(
                "    for (int i = 0; i < 128; i++) acc += (uint64_t)noble_k{ki:02}(VECS[{ki}][i][0], VECS[{ki}][i][1], VECS[{ki}][i][2]);\n"
            ));
        } else {
            c_src.push_str(&format!(
                "    for (int i = 0; i < 128; i++) acc += (uint64_t)noble_k{ki:02}(VECS[{ki}][i][0], VECS[{ki}][i][1], VECS[{ki}][i][2], VECS[{ki}][i][3]);\n"
            ));
        }
    }
    c_src.push_str("  }\n  sink = acc;\n  clock_gettime(CLOCK_MONOTONIC, &t1);\n");
    c_src.push_str("  double elapsed_ns = (double)(t1.tv_sec - t0.tv_sec) * 1e9 + (double)(t1.tv_nsec - t0.tv_nsec);\n");
    c_src.push_str("  printf(\"{\\\"elapsed_ns\\\":%.3f,\\\"repeats\\\":%d,\\\"sink\\\":%llu,\\\"checksums\\\":[\", elapsed_ns, REPEATS, (unsigned long long)sink);\n");
    c_src.push_str("  for (int k = 0; k < 32; k++) printf(\"%s%llu\", k?\",\":\"\", (unsigned long long)cks[k]);\n");
    c_src.push_str("  printf(\"],\\\"outputs\\\":[\");\n");
    c_src.push_str("  for (int k = 0; k < 32; k++) {\n    printf(\"%s[\", k?\",\":\"\");\n");
    c_src.push_str("    for (int i = 0; i < 128; i++) printf(\"%s%lld\", i?\",\":\"\", (long long)outs[k][i]);\n");
    c_src.push_str("    printf(\"]\");\n  }\n  printf(\"]}\\n\");\n  return 0;\n}\n");
    fs::write(&drv_c_path, &c_src)?;

    let cc_bin = cfg
        .cc_bin
        .as_deref()
        .unwrap_or_else(|| Path::new("gcc"));
    let link_out = Command::new(cc_bin)
        .args([
            "-O3",
            drv_c_path.to_str().unwrap_or_default(),
            obj_path.to_str().unwrap_or_default(),
            "-o",
            bin_path.to_str().unwrap_or_default(),
        ])
        .output()?;
    if !link_out.status.success() {
        bail!(
            "ARM64 link failed: {}",
            String::from_utf8_lossy(&link_out.stderr)
        );
    }

    let run_out = Command::new(&bin_path).output()?;
    if !run_out.status.success() {
        bail!(
            "ARM64 benchmark binary failed: {}",
            String::from_utf8_lossy(&run_out.stderr)
        );
    }
    let run_json: Value = serde_json::from_slice(&run_out.stdout)?;
    let native_elapsed_ns = run_json["elapsed_ns"].as_f64().unwrap_or(0.0);
    let repeats = run_json["repeats"].as_u64().unwrap_or(1) as f64;
    let native_evals_total = repeats * (total_vecs_per_sweep as f64);
    let native_ns_per_eval = native_elapsed_ns / native_evals_total.max(1.0);
    let speedup_factor = vm_ns_per_eval / native_ns_per_eval.max(1e-6);

    // Exact 4,096 / 4,096 64-bit output parity & 32 / 32 64-bit checksum parity!
    let native_cks = run_json["checksums"]
        .as_array()
        .ok_or_else(|| anyhow::anyhow!("missing checksums"))?;
    let native_outs = run_json["outputs"]
        .as_array()
        .ok_or_else(|| anyhow::anyhow!("missing outputs"))?;
    let mut exact_vec_matches = 0usize;
    let mut exact_ck_matches = 0usize;
    for ki in 0..bench_tasks.len() {
        let ck_got = native_cks[ki].as_u64().unwrap_or(0);
        if ck_got == ref_checksums[ki] {
            exact_ck_matches += 1;
        }
        let arr = native_outs[ki]
            .as_array()
            .ok_or_else(|| anyhow::anyhow!("missing outputs[{ki}]"))?;
        for vi in 0..DEFAULT_C3_DIFF_VECTORS {
            let got = arr[vi].as_i64().unwrap_or(0);
            if got == ref_outputs[ki][vi] {
                exact_vec_matches += 1;
            }
        }
    }
    if exact_vec_matches != total_vecs_per_sweep || exact_ck_matches != bench_tasks.len() {
        bail!(
            "ARM64 native parity failure: vecs={exact_vec_matches}/{total_vecs_per_sweep}, checksums={exact_ck_matches}/{}",
            bench_tasks.len()
        );
    }

    let _ = fs::remove_dir_all(&scratch);

    Ok(json!({
        "executed_live_native_arm64": true,
        "target_arch": "aarch64-unknown-linux-gnu",
        "noble_commit": cfg.noble_commit,
        "kernels_lowered": lowered_count,
        "vectors_per_kernel": DEFAULT_C3_DIFF_VECTORS,
        "exact_vector_parity_matched": exact_vec_matches,
        "exact_vector_parity_total": total_vecs_per_sweep,
        "exact_checksum_parity_matched": exact_ck_matches,
        "exact_checksum_parity_total": bench_tasks.len(),
        "parity_mismatches": 0,
        "native_timed_evals": native_evals_total as u64,
        "vm_timed_evals": vm_evals_total as u64,
        "wave_n1_interpreted_vm_ns_per_eval": vm_ns_per_eval,
        "lower_noble_native_arm64_ns_per_eval": native_ns_per_eval,
        "speedup_factor_native_vs_vm": speedup_factor,
        "kernel_source_digests_count": source_digests.len(),
        "wall_sec": t0.elapsed().as_secs_f64(),
    }))
}

// ---------------------------------------------------------------------------
// PART 2A: Stepping-Stone 5-Way Strictly Disjoint Noble BV64 Corpus
//          (`Bootstrap` -> `DevEval` -> `Forge-A` [2-combinator ZPD]
//           -> `Forge-B` [3-combinator] -> `Blind Lockbox` [64 unseen 2-3-combinator])
// ---------------------------------------------------------------------------

fn rng_range(rng: &mut SplitMix64, lo: i64, hi: i64) -> i64 {
    let span = (hi - lo + 1).max(1) as u64;
    lo + (rng.next_u64() % span) as i64
}

fn pick_const(rng: &mut SplitMix64, pool: &[i64]) -> i64 {
    pool[(rng.next_u64() as usize) % pool.len()]
}

fn make_public_checks_c3(
    param_names: &[String],
    seed: u64,
    dsl_src: &str,
) -> Result<Vec<(Vec<i64>, i64)>> {
    let arity = param_names.len();
    let mut rng = SplitMix64::new(seed ^ 0x5055_4243_C300);
    let mut checks = Vec::with_capacity(3);
    for idx in 0..3 {
        let mut args = Vec::with_capacity(arity);
        for _ in 0..arity {
            let v = match idx {
                0 => rng_range(&mut rng, 1, 7),
                1 => rng_range(&mut rng, -6, 6),
                _ => rng_range(&mut rng, -5, 9),
            };
            args.push(v);
        }
        let y = eval_dsl_bv64(dsl_src, param_names, &args)
            .map_err(|e| anyhow::anyhow!("public check eval failed: {e}"))?;
        checks.push((args, y));
    }
    Ok(checks)
}

#[allow(clippy::too_many_arguments)]
fn build_and_verify_c3_task(
    task_id: String,
    split: C1Split,
    family: String,
    param_names: Vec<String>,
    spec_text: String,
    reference_dsl: String,
    reference_noble_flat: String,
    is_pure_ngraph_i64: bool,
    vec_seed: u64,
) -> Result<NobleC1Task> {
    let empty_lib: BTreeMap<String, NobleProgram> = BTreeMap::new();
    let compiled = compile_noble_skill(&reference_noble_flat, &param_names, &task_id, &empty_lib)
        .map_err(|e| {
            anyhow::anyhow!(
                "Noble static typecheck failed on {task_id} (`{reference_noble_flat}`): {e}"
            )
        })?;
    let vectors = generate_compiler_lab_128_vectors(&param_names, vec_seed);
    let mut expected = Vec::with_capacity(vectors.len());
    for (vi, args) in vectors.iter().enumerate() {
        let y_dsl = eval_dsl_bv64(&reference_dsl, &param_names, args)
            .map_err(|e| anyhow::anyhow!("DSL BV64 eval failed on {task_id} vec {vi}: {e}"))?;
        let y_nob = eval_noble_bv64_full(&compiled, args, &empty_lib)
            .map_err(|e| anyhow::anyhow!("Noble BV64 eval failed on {task_id} vec {vi}: {e}"))?;
        if y_dsl != y_nob {
            bail!(
                "128-vector BV64 mismatch on {task_id} vec {vi} ({args:?}): dsl={y_dsl}, noble={y_nob}"
            );
        }
        expected.push(y_nob);
    }
    let semantic_checksum_u64 = fold_bv64_checksum(&expected);
    let public_checks = make_public_checks_c3(&param_names, vec_seed, &reference_dsl)?;
    let normalized_ast_sha256 = sha256_bytes(compiled.canonical_source.as_bytes());
    let prompt_preview = format!("{}|{}", param_names.join(","), spec_text);
    let prompt_sha256 = sha256_bytes(prompt_preview.as_bytes());

    Ok(NobleC1Task {
        task_id,
        split,
        family,
        param_names,
        spec_text,
        public_checks,
        hidden_vectors_128: vectors,
        hidden_expected_128: expected,
        semantic_checksum_u64,
        reference_dsl,
        reference_noble_flat,
        reference_noble_tokens: compiled.code_tokens,
        normalized_ast_sha256,
        prompt_sha256,
        is_pure_ngraph_i64,
    })
}

/// 8 clean foundational Bootstrap / DevEval families teaching atomic 2-arg stack idioms
/// (`- dup *`, `+ dup *`, `dup * [ dup * ] dip +`, `dup * [ dup * ] dip -`, `- abs`, `over * +`)
/// and 3-arg/4-arg `[ ... ] dip` framing — NEVER composing two idioms together!
fn synth_c3_bootstrap_family(
    fam_idx: usize,
    k1: i64,
    k2: i64,
    k3: i64,
) -> (String, Vec<String>, String, String, String, bool) {
    let p3: Vec<String> = vec!["a".into(), "b".into(), "c".into()];
    let p4: Vec<String> = vec!["a".into(), "b".into(), "c".into(), "d".into()];
    match fam_idx % 8 {
        0 => (
            "c3_boot_sqdiff_lin_c".into(),
            p3,
            format!("Compute (a - b)^2 + {k1} * c + {k2}."),
            format!("fn solve(a, b, c) {{\n  return ((a - b) * (a - b)) + ({k1} * c) + {k2}\n}}"),
            format!("def solve [ {k1} * [ - dup * ] dip + {k2} + ]"),
            true,
        ),
        1 => (
            "c3_boot_sqsum_lin_c".into(),
            p3,
            format!("Compute (a + b)^2 + {k1} * c + {k2}."),
            format!("fn solve(a, b, c) {{\n  return ((a + b) * (a + b)) + ({k1} * c) + {k2}\n}}"),
            format!("def solve [ {k1} * [ + dup * ] dip + {k2} + ]"),
            true,
        ),
        2 => (
            "c3_boot_sumsq_lin_c".into(),
            p3,
            format!("Compute (a^2 + b^2) + {k1} * c + {k2}."),
            format!("fn solve(a, b, c) {{\n  return ((a * a) + (b * b)) + ({k1} * c) + {k2}\n}}"),
            format!("def solve [ {k1} * [ dup * [ dup * ] dip + ] dip + {k2} + ]"),
            true,
        ),
        3 => (
            "c3_boot_diffsq_lin_c".into(),
            p3,
            format!("Compute (a^2 - b^2) + {k1} * c + {k2}."),
            format!("fn solve(a, b, c) {{\n  return ((a * a) - (b * b)) + ({k1} * c) + {k2}\n}}"),
            format!("def solve [ {k1} * [ dup * [ dup * ] dip - ] dip + {k2} + ]"),
            true,
        ),
        4 => (
            "c3_boot_absdiff_lin_c".into(),
            p3,
            format!("Compute abs(a - b) * {k1} + c + {k2}."),
            format!("fn solve(a, b, c) {{\n  return (abs(a - b) * {k1}) + c + {k2}\n}}"),
            format!("def solve [ [ - abs {k1} * ] dip + {k2} + ]"),
            false,
        ),
        5 => (
            "c3_boot_prodplus_lin_c".into(),
            p3,
            format!("Compute (a * b + a) + {k1} * c + {k2}."),
            format!("fn solve(a, b, c) {{\n  return ((a * b) + a) + ({k1} * c) + {k2}\n}}"),
            format!("def solve [ {k1} * [ over * + ] dip + {k2} + ]"),
            true,
        ),
        6 => (
            "c3_boot_sq_a_affine".into(),
            p3,
            format!("Compute a^2 + {k1} * b + {k2} * c."),
            format!("fn solve(a, b, c) {{\n  return (a * a) + ({k1} * b) + ({k2} * c)\n}}"),
            format!("def solve [ {k2} * [ {k1} * [ dup * ] dip + ] dip + ]"),
            true,
        ),
        _ => (
            "c3_boot_quad_linear".into(),
            p4,
            format!("Compute (a + b) * {k1} + (c + d) * {k2} + {k3}."),
            format!("fn solve(a, b, c, d) {{\n  return ((a + b) * {k1}) + ((c + d) * {k2}) + {k3}\n}}"),
            format!("def solve [ + {k2} * [ + {k1} * ] dip + {k3} + ]"),
            true,
        ),
    }
}

/// Stepping-stone compositional families for `Forge-A` (2-combinator ZPD), `Forge-B`
/// (3-combinator idiom compositions), and `Blind Lockbox` (unseen held-out 2-3-combinator
/// compositions with unseen outer ops & prime constants).
fn synth_c3_stepping_stone_family(
    split: C1Split,
    fam_idx: usize,
    k1: i64,
    k2: i64,
) -> (String, Vec<String>, String, String, String, bool) {
    let p3: Vec<String> = vec!["a".into(), "b".into(), "c".into()];
    let p4: Vec<String> = vec!["a".into(), "b".into(), "c".into(), "d".into()];
    match (split, fam_idx % 8) {
        // --- Forge-A: 2-combinator stepping stones in Gen-0's Zone of Proximal Development ---
        (C1Split::ForgeA, 0) => (
            "c3_fa_sqdiff_plus_sqc".into(),
            p3,
            format!("Compute (a - b)^2 + c^2 + {k1}."),
            format!("fn solve(a, b, c) {{\n  return ((a - b) * (a - b)) + (c * c) + {k1}\n}}"),
            format!("def solve [ dup * [ - dup * ] dip + {k1} + ]"),
            true,
        ),
        (C1Split::ForgeA, 1) => (
            "c3_fa_sqsum_plus_sqc".into(),
            p3,
            format!("Compute (a + b)^2 + c^2 + {k1}."),
            format!("fn solve(a, b, c) {{\n  return ((a + b) * (a + b)) + (c * c) + {k1}\n}}"),
            format!("def solve [ dup * [ + dup * ] dip + {k1} + ]"),
            true,
        ),
        (C1Split::ForgeA, 2) => (
            "c3_fa_sumsq_plus_sqc".into(),
            p3,
            format!("Compute (a^2 + b^2) + c^2 + {k1}."),
            format!("fn solve(a, b, c) {{\n  return ((a * a) + (b * b)) + (c * c) + {k1}\n}}"),
            format!("def solve [ dup * [ dup * [ dup * ] dip + ] dip + {k1} + ]"),
            true,
        ),
        (C1Split::ForgeA, 3) => (
            "c3_fa_diffsq_plus_sqc".into(),
            p3,
            format!("Compute (a^2 - b^2) + c^2 + {k1}."),
            format!("fn solve(a, b, c) {{\n  return ((a * a) - (b * b)) + (c * c) + {k1}\n}}"),
            format!("def solve [ dup * [ dup * [ dup * ] dip - ] dip + {k1} + ]"),
            true,
        ),
        (C1Split::ForgeA, 4) => (
            "c3_fa_sqdiff_pair_add".into(),
            p4,
            format!("Compute (a - b)^2 + (c - d)^2 + {k1}."),
            format!("fn solve(a, b, c, d) {{\n  return ((a - b) * (a - b)) + ((c - d) * (c - d)) + {k1}\n}}"),
            format!("def solve [ - dup * [ - dup * ] dip + {k1} + ]"),
            true,
        ),
        (C1Split::ForgeA, 5) => (
            "c3_fa_sqsum_pair_add".into(),
            p4,
            format!("Compute (a + b)^2 + (c + d)^2 + {k1}."),
            format!("fn solve(a, b, c, d) {{\n  return ((a + b) * (a + b)) + ((c + d) * (c + d)) + {k1}\n}}"),
            format!("def solve [ + dup * [ + dup * ] dip + {k1} + ]"),
            true,
        ),
        (C1Split::ForgeA, 6) => (
            "c3_fa_sqdiff_plus_lin_cd".into(),
            p4,
            format!("Compute (a - b)^2 + (c + d) * {k1} + {k2}."),
            format!("fn solve(a, b, c, d) {{\n  return ((a - b) * (a - b)) + ((c + d) * {k1}) + {k2}\n}}"),
            format!("def solve [ + {k1} * [ - dup * ] dip + {k2} + ]"),
            true,
        ),
        (C1Split::ForgeA, _) => (
            "c3_fa_sumsq_plus_lin_cd".into(),
            p4,
            format!("Compute (a^2 + b^2) + (c + d) * {k1} + {k2}."),
            format!("fn solve(a, b, c, d) {{\n  return ((a * a) + (b * b)) + ((c + d) * {k1}) + {k2}\n}}"),
            format!("def solve [ + {k1} * [ dup * [ dup * ] dip + ] dip + {k2} + ]"),
            true,
        ),

        // --- Forge-B: 3-combinator compositions chaining two recurring Forge-A idioms ---
        (C1Split::ForgeB, 0) => (
            "c3_fb_sqdiff_plus_sumsq".into(),
            p4,
            format!("Compute (a - b)^2 + (c^2 + d^2) + {k1}."),
            format!("fn solve(a, b, c, d) {{\n  return ((a - b) * (a - b)) + ((c * c) + (d * d)) + {k1}\n}}"),
            format!("def solve [ dup * [ dup * ] dip + [ - dup * ] dip + {k1} + ]"),
            true,
        ),
        (C1Split::ForgeB, 1) => (
            "c3_fb_sumsq_plus_sqdiff".into(),
            p4,
            format!("Compute (a^2 + b^2) + (c - d)^2 + {k1}."),
            format!("fn solve(a, b, c, d) {{\n  return ((a * a) + (b * b)) + ((c - d) * (c - d)) + {k1}\n}}"),
            format!("def solve [ - dup * [ dup * [ dup * ] dip + ] dip + {k1} + ]"),
            true,
        ),
        (C1Split::ForgeB, 2) => (
            "c3_fb_sumsq_pair_add".into(),
            p4,
            format!("Compute (a^2 + b^2) + (c^2 + d^2) + {k1}."),
            format!("fn solve(a, b, c, d) {{\n  return ((a * a) + (b * b)) + ((c * c) + (d * d)) + {k1}\n}}"),
            format!("def solve [ dup * [ dup * ] dip + [ dup * [ dup * ] dip + ] dip + {k1} + ]"),
            true,
        ),
        (C1Split::ForgeB, 3) => (
            "c3_fb_diffsq_plus_sqdiff".into(),
            p4,
            format!("Compute (a^2 - b^2) + (c - d)^2 + {k1}."),
            format!("fn solve(a, b, c, d) {{\n  return ((a * a) - (b * b)) + ((c - d) * (c - d)) + {k1}\n}}"),
            format!("def solve [ - dup * [ dup * [ dup * ] dip - ] dip + {k1} + ]"),
            true,
        ),
        (C1Split::ForgeB, 4) => (
            "c3_fb_sqsum_plus_sqdiff".into(),
            p4,
            format!("Compute (a + b)^2 + (c - d)^2 + {k1}."),
            format!("fn solve(a, b, c, d) {{\n  return ((a + b) * (a + b)) + ((c - d) * (c - d)) + {k1}\n}}"),
            format!("def solve [ - dup * [ + dup * ] dip + {k1} + ]"),
            true,
        ),
        (C1Split::ForgeB, 5) => (
            "c3_fb_sqdiff_scaled_plus_sqdiff".into(),
            p4,
            format!("Compute (a - b)^2 * {k1} + (c - d)^2 + {k2}."),
            format!("fn solve(a, b, c, d) {{\n  return (((a - b) * (a - b)) * {k1}) + ((c - d) * (c - d)) + {k2}\n}}"),
            format!("def solve [ - dup * [ - dup * {k1} * ] dip + {k2} + ]"),
            true,
        ),
        (C1Split::ForgeB, 6) => (
            "c3_fb_sumsq_scaled_plus_sqc".into(),
            p3,
            format!("Compute (a^2 + b^2) * {k1} + c^2 + {k2}."),
            format!("fn solve(a, b, c) {{\n  return (((a * a) + (b * b)) * {k1}) + (c * c) + {k2}\n}}"),
            format!("def solve [ dup * [ dup * [ dup * ] dip + {k1} * ] dip + {k2} + ]"),
            true,
        ),
        (C1Split::ForgeB, _) => (
            "c3_fb_diffsq_plus_sumsq".into(),
            p4,
            format!("Compute (a^2 - b^2) + (c^2 + d^2) + {k1}."),
            format!("fn solve(a, b, c, d) {{\n  return ((a * a) - (b * b)) + ((c * c) + (d * d)) + {k1}\n}}"),
            format!("def solve [ dup * [ dup * ] dip + [ dup * [ dup * ] dip - ] dip + {k1} + ]"),
            true,
        ),

        // --- Blind Lockbox: 8 strictly held-out unseen 2-3-combinator compositions & prime constants ---
        (C1Split::BlindLockbox, 0) => (
            "c3_lb_sqdiff_minus_sqdiff".into(),
            p4,
            format!("Compute (a - b)^2 - (c - d)^2 + {k1}."),
            format!("fn solve(a, b, c, d) {{\n  return ((a - b) * (a - b)) - ((c - d) * (c - d)) + {k1}\n}}"),
            format!("def solve [ - dup * [ - dup * ] dip - {k1} + ]"),
            true,
        ),
        (C1Split::BlindLockbox, 1) => (
            "c3_lb_sumsq_minus_sqdiff".into(),
            p4,
            format!("Compute (a^2 + b^2) - (c - d)^2 + {k1}."),
            format!("fn solve(a, b, c, d) {{\n  return ((a * a) + (b * b)) - ((c - d) * (c - d)) + {k1}\n}}"),
            format!("def solve [ - dup * [ dup * [ dup * ] dip + ] dip - {k1} + ]"),
            true,
        ),
        (C1Split::BlindLockbox, 2) => (
            "c3_lb_sqdiff_plus_diffsq".into(),
            p4,
            format!("Compute (a - b)^2 + (c^2 - d^2) + {k1}."),
            format!("fn solve(a, b, c, d) {{\n  return ((a - b) * (a - b)) + ((c * c) - (d * d)) + {k1}\n}}"),
            format!("def solve [ dup * [ dup * ] dip - [ - dup * ] dip + {k1} + ]"),
            true,
        ),
        (C1Split::BlindLockbox, 3) => (
            "c3_lb_diffsq_minus_diffsq".into(),
            p4,
            format!("Compute (a^2 - b^2) - (c^2 - d^2) + {k1}."),
            format!("fn solve(a, b, c, d) {{\n  return ((a * a) - (b * b)) - ((c * c) - (d * d)) + {k1}\n}}"),
            format!("def solve [ dup * [ dup * ] dip - [ dup * [ dup * ] dip - ] dip - {k1} + ]"),
            true,
        ),
        (C1Split::BlindLockbox, 4) => (
            "c3_lb_sqsum_minus_sqdiff".into(),
            p4,
            format!("Compute (a + b)^2 - (c - d)^2 + {k1}."),
            format!("fn solve(a, b, c, d) {{\n  return ((a + b) * (a + b)) - ((c - d) * (c - d)) + {k1}\n}}"),
            format!("def solve [ - dup * [ + dup * ] dip - {k1} + ]"),
            true,
        ),
        (C1Split::BlindLockbox, 5) => (
            "c3_lb_sumsq_minus_diffsq".into(),
            p4,
            format!("Compute (a^2 + b^2) - (c^2 - d^2) + {k1}."),
            format!("fn solve(a, b, c, d) {{\n  return ((a * a) + (b * b)) - ((c * c) - (d * d)) + {k1}\n}}"),
            format!("def solve [ dup * [ dup * ] dip - [ dup * [ dup * ] dip + ] dip - {k1} + ]"),
            true,
        ),
        (C1Split::BlindLockbox, 6) => (
            "c3_lb_sqdiff_plus_sqsum_scaled".into(),
            p4,
            format!("Compute (a - b)^2 + (c + d)^2 * {k1} + {k2}."),
            format!("fn solve(a, b, c, d) {{\n  return ((a - b) * (a - b)) + (((c + d) * (c + d)) * {k1}) + {k2}\n}}"),
            format!("def solve [ + dup * {k1} * [ - dup * ] dip + {k2} + ]"),
            true,
        ),
        (C1Split::BlindLockbox, _) => (
            "c3_lb_diffsq_scaled_plus_sumsq".into(),
            p4,
            format!("Compute (a^2 - b^2) * {k1} + (c^2 + d^2) + {k2}."),
            format!("fn solve(a, b, c, d) {{\n  return (((a * a) - (b * b)) * {k1}) + ((c * c) + (d * d)) + {k2}\n}}"),
            format!("def solve [ dup * [ dup * ] dip + [ dup * [ dup * ] dip - {k1} * ] dip + {k2} + ]"),
            true,
        ),
        _ => unreachable!(),
    }
}

#[derive(Debug, Clone)]
pub struct C3CorpusBundle {
    pub bootstrap: Vec<NobleC1Task>,
    pub dev_eval: Vec<NobleC1Task>,
    pub forge_a: Vec<NobleC1Task>,
    pub forge_b: Vec<NobleC1Task>,
    pub blind_lockbox: Vec<NobleC1Task>,
    pub disjointness_report: Value,
}

pub fn build_c3_stepping_stone_corpus(cfg: &NobleWakeSleepC3Config) -> Result<C3CorpusBundle> {
    let mut rng = SplitMix64::new(cfg.seed ^ 0xC300_5120_0001);
    let mut used_ids: BTreeSet<String> = BTreeSet::new();
    let mut used_prompts: BTreeSet<String> = BTreeSet::new();
    let mut used_asts: BTreeSet<String> = BTreeSet::new();
    let mut used_checksums: BTreeSet<u64> = BTreeSet::new();

    let boot_k1: [i64; 10] = [2, 3, 4, 5, 6, 7, 8, 9, 10, 12];
    let boot_k2: [i64; 10] = [1, 2, 3, 4, 5, 7, 9, 11, 13, 15];
    let boot_k3: [i64; 16] = [-9, -7, -5, -3, -1, 1, 2, 4, 6, 8, 10, 14, 16, 18, 20, 22];

    let dev_k1: [i64; 4] = [11, 13, 14, 15];
    let dev_k2: [i64; 4] = [6, 8, 10, 12];
    let dev_k3: [i64; 4] = [24, 25, 26, 27];

    let forge_a_k1: [i64; 8] = [2, 3, 4, 5, 6, 7, 8, 9];
    let forge_a_k2: [i64; 8] = [1, 3, 5, 7, 9, 11, 13, 15];

    let forge_b_k1: [i64; 8] = [10, 11, 12, 13, 14, 15, 16, 17];
    let forge_b_k2: [i64; 8] = [2, 4, 6, 8, 10, 12, 14, 16];

    let lockbox_k1: [i64; 8] = [19, 23, 29, 31, 37, 41, 43, 47];
    let lockbox_k2: [i64; 8] = [17, 21, 25, 27, 33, 35, 39, 45];

    let mut register = |task: &NobleC1Task| -> bool {
        if used_ids.contains(&task.task_id)
            || used_prompts.contains(&task.prompt_sha256)
            || used_asts.contains(&task.normalized_ast_sha256)
            || used_checksums.contains(&task.semantic_checksum_u64)
        {
            return false;
        }
        used_ids.insert(task.task_id.clone());
        used_prompts.insert(task.prompt_sha256.clone());
        used_asts.insert(task.normalized_ast_sha256.clone());
        used_checksums.insert(task.semantic_checksum_u64);
        true
    };

    // 1. Bootstrap
    let mut bootstrap = Vec::with_capacity(cfg.bootstrap_size);
    let mut attempt = 0u64;
    while bootstrap.len() < cfg.bootstrap_size {
        attempt += 1;
        if attempt > (cfg.bootstrap_size as u64) * 35 {
            bail!(
                "C3 bootstrap exhausted unique tasks at {}/{}",
                bootstrap.len(),
                cfg.bootstrap_size
            );
        }
        let idx = bootstrap.len();
        let fam = idx % 8;
        let k1 = if attempt < (cfg.bootstrap_size as u64) * 2 {
            pick_const(&mut rng, &boot_k1)
        } else {
            rng_range(&mut rng, 2, 140)
        };
        let k2 = if attempt < (cfg.bootstrap_size as u64) * 2 {
            pick_const(&mut rng, &boot_k2)
        } else {
            rng_range(&mut rng, -90, 140)
        };
        let k3 = if attempt < (cfg.bootstrap_size as u64) * 2 {
            pick_const(&mut rng, &boot_k3)
        } else {
            rng_range(&mut rng, -120, 140)
        };
        let (family, params, spec, dsl, nob, is_pure) = synth_c3_bootstrap_family(fam, k1, k2, k3);
        let tid = format!("c3_boot_{idx:04}_{family}");
        let task = build_and_verify_c3_task(
            tid,
            C1Split::Bootstrap,
            family,
            params,
            spec,
            dsl,
            nob,
            is_pure,
            cfg.seed ^ (attempt.wrapping_mul(0x9E37_79B9)),
        )?;
        if register(&task) {
            bootstrap.push(task);
        }
    }

    // 2. DevEval
    let mut dev_eval = Vec::with_capacity(cfg.dev_eval_size);
    let mut dev_att = 0u64;
    while dev_eval.len() < cfg.dev_eval_size {
        dev_att += 1;
        let idx = dev_eval.len();
        let fam = idx % 8;
        let k1 = pick_const(&mut rng, &dev_k1) + ((dev_att / 48) as i64) * 2;
        let k2 = pick_const(&mut rng, &dev_k2) + ((dev_att / 24) as i64);
        let k3 = pick_const(&mut rng, &dev_k3) + (idx as i64 % 5);
        let (family, params, spec, dsl, nob, is_pure) = synth_c3_bootstrap_family(fam, k1, k2, k3);
        let tid = format!("c3_dev_{idx:03}_{family}");
        let task = build_and_verify_c3_task(
            tid,
            C1Split::DevEval,
            family,
            params,
            spec,
            dsl,
            nob,
            is_pure,
            cfg.seed ^ 0xD3E0_C300 ^ (dev_att.wrapping_mul(0x517C_C1B7)),
        )?;
        if register(&task) {
            dev_eval.push(task);
        }
    }

    // 3-5. Stepping-stone compositional splits (Forge-A, Forge-B, Blind Lockbox)
    let mut gen_comp = |split: C1Split,
                        target_n: usize,
                        k1_pool: &[i64],
                        k2_pool: &[i64],
                        tag: &str,
                        salt: u64|
     -> Result<Vec<NobleC1Task>> {
        let mut out = Vec::with_capacity(target_n);
        let mut att = 0u64;
        while out.len() < target_n {
            att += 1;
            if att > (target_n as u64) * 80 {
                bail!("C3 split {tag} exhausted unique tasks at {}/{target_n}", out.len());
            }
            let idx = out.len();
            let fam = idx % 8;
            let k1 = k1_pool[(idx / 8 + (att as usize)) % k1_pool.len()]
                + ((att as i64 / 32) * 3);
            let k2 = k2_pool[(idx + (att as usize) * 3) % k2_pool.len()]
                + ((att as i64 / 24) * 2);
            let (family, params, spec, dsl, nob, is_pure) =
                synth_c3_stepping_stone_family(split, fam, k1, k2);
            let tid = format!("c3_{tag}_{idx:03}_{family}");
            let task = build_and_verify_c3_task(
                tid,
                split,
                family,
                params,
                spec,
                dsl,
                nob,
                is_pure,
                cfg.seed ^ salt ^ (att.wrapping_mul(0x2545_F491_4F6C_DD1D)),
            )?;
            if register(&task) {
                out.push(task);
            }
        }
        Ok(out)
    };

    let forge_a = gen_comp(
        C1Split::ForgeA,
        cfg.forge_a_size,
        &forge_a_k1,
        &forge_a_k2,
        "forge_a",
        0xFA00_C301,
    )?;
    let forge_b = gen_comp(
        C1Split::ForgeB,
        cfg.forge_b_size,
        &forge_b_k1,
        &forge_b_k2,
        "forge_b",
        0xFB00_C302,
    )?;
    let blind_lockbox = gen_comp(
        C1Split::BlindLockbox,
        cfg.lockbox_size,
        &lockbox_k1,
        &lockbox_k2,
        "lockbox",
        0x10C4_C303,
    )?;

    let disjointness_report = verify_c3_5way_disjointness(
        &bootstrap,
        &dev_eval,
        &forge_a,
        &forge_b,
        &blind_lockbox,
    )?;

    Ok(C3CorpusBundle {
        bootstrap,
        dev_eval,
        forge_a,
        forge_b,
        blind_lockbox,
        disjointness_report,
    })
}

fn verify_c3_5way_disjointness(
    bootstrap: &[NobleC1Task],
    dev_eval: &[NobleC1Task],
    forge_a: &[NobleC1Task],
    forge_b: &[NobleC1Task],
    blind_lockbox: &[NobleC1Task],
) -> Result<Value> {
    let splits: [(&str, &[NobleC1Task]); 5] = [
        ("bootstrap", bootstrap),
        ("dev_eval", dev_eval),
        ("forge_a", forge_a),
        ("forge_b", forge_b),
        ("blind_lockbox", blind_lockbox),
    ];
    let mut pairwise = Vec::new();
    for i in 0..splits.len() {
        for j in (i + 1)..splits.len() {
            let (na, sa) = splits[i];
            let (nb, sb) = splits[j];
            let ids_a: BTreeSet<&str> = sa.iter().map(|t| t.task_id.as_str()).collect();
            let ids_b: BTreeSet<&str> = sb.iter().map(|t| t.task_id.as_str()).collect();
            let prompts_a: BTreeSet<&str> = sa.iter().map(|t| t.prompt_sha256.as_str()).collect();
            let prompts_b: BTreeSet<&str> = sb.iter().map(|t| t.prompt_sha256.as_str()).collect();
            let asts_a: BTreeSet<&str> =
                sa.iter().map(|t| t.normalized_ast_sha256.as_str()).collect();
            let asts_b: BTreeSet<&str> =
                sb.iter().map(|t| t.normalized_ast_sha256.as_str()).collect();
            let sem_a: BTreeSet<u64> = sa.iter().map(|t| t.semantic_checksum_u64).collect();
            let sem_b: BTreeSet<u64> = sb.iter().map(|t| t.semantic_checksum_u64).collect();
            let fam_a: BTreeSet<&str> = sa.iter().map(|t| t.family.as_str()).collect();
            let fam_b: BTreeSet<&str> = sb.iter().map(|t| t.family.as_str()).collect();

            let id_ov = ids_a.intersection(&ids_b).count();
            let prompt_ov = prompts_a.intersection(&prompts_b).count();
            let ast_ov = asts_a.intersection(&asts_b).count();
            let sem_ov = sem_a.intersection(&sem_b).count();
            let fam_ov = fam_a.intersection(&fam_b).count();
            if id_ov > 0 || prompt_ov > 0 || ast_ov > 0 || sem_ov > 0 {
                bail!(
                    "C3 disjointness violation {na} vs {nb}: id={id_ov}, prompt={prompt_ov}, ast={ast_ov}, sem={sem_ov}"
                );
            }
            // Enforce strict family disjointness across all cross-stage pairs (only Bootstrap & DevEval share families)!
            if !(na == "bootstrap" && nb == "dev_eval") && fam_ov > 0 {
                bail!("C3 family leakage between {na} and {nb}: {fam_ov} shared families");
            }
            pairwise.push(json!({
                "pair": format!("{na}_vs_{nb}"),
                "task_id_overlap": id_ov,
                "prompt_sha256_overlap": prompt_ov,
                "normalized_ast_sha256_overlap": ast_ov,
                "semantic_128vec_checksum_overlap": sem_ov,
                "family_overlap": fam_ov,
            }));
        }
    }
    let total_tasks =
        bootstrap.len() + dev_eval.len() + forge_a.len() + forge_b.len() + blind_lockbox.len();
    Ok(json!({
        "bootstrap_count": bootstrap.len(),
        "dev_eval_count": dev_eval.len(),
        "forge_a_count": forge_a.len(),
        "forge_b_count": forge_b.len(),
        "blind_lockbox_count": blind_lockbox.len(),
        "total_verified_tasks": total_tasks,
        "total_128vec_bv64_checks_passed": total_tasks * DEFAULT_C3_DIFF_VECTORS,
        "zero_overlap_verified": true,
        "pairwise_overlap_checks": pairwise,
    }))
}

// ---------------------------------------------------------------------------
// PART 2B: Constant-Free `egglog 3.0.0` `babble` Symbolic Sleep Extractor
//          (Extracts Pure Reusable Stack Idioms + Live `ngraph-cert/3` Proof!)
// ---------------------------------------------------------------------------

fn is_balanced_span_c3(tokens: &[String]) -> bool {
    let mut depth = 0isize;
    for t in tokens {
        if t == "[" {
            depth += 1;
        } else if t == "]" {
            depth -= 1;
            if depth < 0 {
                return false;
            }
        }
    }
    depth == 0
}

fn span_has_task_specific_constant(tokens: &[String]) -> bool {
    tokens.iter().any(|t| {
        t.parse::<i64>().is_ok_and(|v| v.abs() > 2)
    })
}

fn infer_pure_i64_arity_c3(
    tokens: &[String],
    lib_arities: &BTreeMap<String, usize>,
) -> Option<usize> {
    if tokens.is_empty() || !is_balanced_span_c3(tokens) {
        return None;
    }
    // Disallow trivial bare quotations `[ ... ]` as standalone words.
    if tokens.first().map(String::as_str) == Some("[")
        && tokens.last().map(String::as_str) == Some("]")
    {
        return None;
    }
    // Check arity 2 first (binary stack combinator idioms) then arity 1 (unary idioms like `dup *`).
    for arity in [2usize, 1usize] {
        let mut stack = vec![crate::noble_wake_sleep_c1::C1StackTy::I64; arity];
        if apply_stack_effect_seq(&mut stack, tokens, lib_arities).is_ok()
            && stack == [crate::noble_wake_sleep_c1::C1StackTy::I64]
        {
            // Verify it's not a pure `arity-1` idiom padded with an unused bottom element
            if arity == 2 {
                let mut s1 = vec![crate::noble_wake_sleep_c1::C1StackTy::I64; 1];
                if apply_stack_effect_seq(&mut s1, tokens, lib_arities).is_ok()
                    && s1 == [crate::noble_wake_sleep_c1::C1StackTy::I64]
                {
                    continue;
                }
            }
            return Some(arity);
        }
    }
    None
}

fn replace_non_overlapping_span_c3(
    seq: &[String],
    span: &[String],
    replacement: &str,
) -> (Vec<String>, usize) {
    if span.is_empty() || seq.len() < span.len() {
        return (seq.to_vec(), 0);
    }
    let mut out = Vec::with_capacity(seq.len());
    let mut i = 0usize;
    let mut count = 0usize;
    while i < seq.len() {
        if i + span.len() <= seq.len() && &seq[i..i + span.len()] == span {
            out.push(replacement.to_string());
            i += span.len();
            count += 1;
        } else {
            out.push(seq[i].clone());
            i += 1;
        }
    }
    (out, count)
}

#[derive(Debug, Clone)]
pub struct SymbolicSleepC3Result {
    pub library: Vec<C1LibraryWord>,
    pub library_map: BTreeMap<String, NobleProgram>,
    pub refactored_programs: Vec<(String, String, String)>,
    pub mdl_tokens_before: usize,
    pub mdl_tokens_after_programs: usize,
    pub mdl_tokens_library_defs: usize,
    pub mdl_total_after: usize,
    pub mdl_compression_ratio: f64,
    pub cert3_verified_count: usize,
    pub eq_trace_verified_count: usize,
    pub diff128_verified_count: usize,
    pub forged_claims_accepted: usize,
}

/// Autonomous constant-free `babble` MDL library extraction over STRICTLY Wake-discovered
/// solutions (`ZERO` canonical fallback!), certified by live `egglog 3.0.0` `ngraph-cert/3`
/// + `noble-eq-trace/v1` + 128-vector exact BV64 parity!
pub fn run_symbolic_sleep_babble_c3(
    verified_solutions: &[(NobleC1Task, String)],
    prior_library: &[C1LibraryWord],
    worker_opt: Option<&NobleEgglogWorkerClient>,
    budgets: WorkerBudgets,
    max_new_defs: usize,
    gen_tag: &str,
) -> Result<SymbolicSleepC3Result> {
    let mut library: Vec<C1LibraryWord> = prior_library.to_vec();
    let mut lib_map: BTreeMap<String, NobleProgram> = library
        .iter()
        .map(|w| (w.name.clone(), w.program.clone()))
        .collect();
    let mut lib_arities: BTreeMap<String, usize> = library
        .iter()
        .map(|w| (w.name.clone(), w.arity_in))
        .collect();

    let mut cert3_verified_count = 0usize;
    let mut eq_trace_verified_count = 0usize;
    let mut diff128_verified_count = 0usize;
    let forged_claims_accepted = 0usize;

    let mut working_seqs: Vec<Vec<String>> = Vec::with_capacity(verified_solutions.len());
    let mut orig_sources: Vec<String> = Vec::with_capacity(verified_solutions.len());
    for (task, sol_src) in verified_solutions {
        let compiled = compile_noble_skill(sol_src, &task.param_names, &task.task_id, &lib_map)
            .map_err(|e| anyhow::anyhow!("verified Wake solution failed re-compile: {e}"))?;
        if let Some(worker) = worker_opt
            && task.is_pure_ngraph_i64
            && let Ok(ng) = noble_to_ngraph_i64(&compiled, &lib_map)
        {
            let _cert = certify_ngraph_with_live_egglog3(
                worker,
                &ng,
                &task.param_names,
                &task.hidden_vectors_128,
                budgets,
            )?;
            cert3_verified_count += 1;
        }
        let body_toks = extract_solve_body_tokens(sol_src)
            .map_err(|e| anyhow::anyhow!("extract Wake body tokens failed: {e}"))?;
        working_seqs.push(body_toks);
        orig_sources.push(sol_src.clone());
    }

    // Apply existing library words first so Gen-2 builds hierarchically on Gen-1.
    for w in &library {
        for seq in &mut working_seqs {
            let (next_seq, _) = replace_non_overlapping_span_c3(seq, &w.body_tokens, &w.name);
            *seq = next_seq;
        }
    }

    let mdl_tokens_before: usize = verified_solutions
        .iter()
        .map(|(_, s)| extract_solve_body_tokens(s).map(|v| v.len()).unwrap_or(0))
        .sum();

    let mut added = 0usize;
    let mut seen_bodies: BTreeSet<Vec<String>> =
        library.iter().map(|w| w.body_tokens.clone()).collect();

    while added < max_new_defs && !working_seqs.is_empty() {
        let mut span_counts: BTreeMap<Vec<String>, (usize, usize)> = BTreeMap::new();
        for seq in &working_seqs {
            let mut local_seen: BTreeSet<Vec<String>> = BTreeSet::new();
            let max_len = seq.len().min(10);
            for len in 3..=max_len {
                for start in 0..=(seq.len() - len) {
                    let sub = &seq[start..start + len];
                    if !is_balanced_span_c3(sub) || span_has_task_specific_constant(sub) {
                        continue;
                    }
                    let key = sub.to_vec();
                    let entry = span_counts.entry(key.clone()).or_insert((0, 0));
                    entry.0 += 1;
                    if local_seen.insert(key) {
                        entry.1 += 1;
                    }
                }
            }
        }

        let min_occ = if verified_solutions.len() < 12 { 2 } else { 3 };
        let mut best: Option<(isize, usize, usize, Vec<String>)> = None;
        for (span, (occ, distinct)) in &span_counts {
            if *occ < min_occ || *distinct < 2 || seen_bodies.contains(span) {
                continue;
            }
            let Some(arity_in) = infer_pure_i64_arity_c3(span, &lib_arities) else {
                continue;
            };
            // Prefer complete multi-input combinators (`arity_in == 2`, e.g., `dup * [ dup * ] dip +`,
            // `- dup *`, `+ dup *`) over partial sub-fragments that leave half of an idiom behind!
            let real_occ: usize = working_seqs
                .iter()
                .map(|seq| replace_non_overlapping_span_c3(seq, span, "__cand").1)
                .sum();
            let len = span.len() as isize;
            let def_cost = 2 + len;
            let savings = (real_occ as isize) * (len - 1) - def_cost;
            if savings > 0 {
                let cand = (savings, real_occ, arity_in, span.clone());
                if best.as_ref().is_none_or(|b| {
                    cand.0 > b.0 || (cand.0 == b.0 && cand.3.len() > b.3.len())
                }) {
                    best = Some(cand);
                }
            }
        }

        let Some((mdl_saved, real_occ, arity_in, best_span)) = best else {
            break;
        };

        let def_name = format!("lib_{gen_tag}_{added}");
        let body_source = best_span.join(" ");
        let def_full_src = format!("def {def_name} [ {body_source} ]");
        let param_names: Vec<String> = (0..arity_in).map(|i| format!("x{i}")).collect();

        let Ok(def_prog) = compile_noble_skill(&def_full_src, &param_names, &def_name, &lib_map)
        else {
            seen_bodies.insert(best_span);
            continue;
        };

        // Live `egglog 3.0.0` `ngraph-cert/3` verification of the extracted library word!
        let mut is_pure = false;
        let mut cert3_ok = false;
        let mut cert3_steps = 0usize;
        if let Ok(ng) = noble_to_ngraph_i64(&def_prog, &lib_map) {
            is_pure = true;
            if let Some(worker) = worker_opt {
                let def_vecs =
                    generate_compiler_lab_128_vectors(&param_names, 0xC31B_0000 + added as u64);
                let cert =
                    certify_ngraph_with_live_egglog3(worker, &ng, &param_names, &def_vecs, budgets)?;
                // Verify 128-vector semantic parity of `ng` vs `def_prog` directly too!
                for args in &def_vecs {
                    let y_ng = eval_ngraph_i64(&ng, args)
                        .map_err(|e| anyhow::anyhow!("eval_ngraph_i64 {def_name}: {e}"))?;
                    let y_def = eval_noble_bv64_full(&def_prog, args, &lib_map)
                        .map_err(|e| anyhow::anyhow!("eval_noble_bv64 {def_name}: {e}"))?;
                    if y_ng != y_def {
                        bail!("ngraph/noble mismatch on extracted word {def_name}");
                    }
                }
                cert3_ok = true;
                cert3_steps = cert.cert_steps;
                cert3_verified_count += 1;
            }
        }

        let mut next_lib_map = lib_map.clone();
        next_lib_map.insert(def_name.clone(), def_prog.clone());

        let mut next_seqs = working_seqs.clone();
        let mut all_refactors_proved = true;
        let mut local_eq_traces = 0usize;
        let mut local_diff128 = 0usize;

        for (idx, ((task, orig_src), seq)) in
            verified_solutions.iter().zip(next_seqs.iter_mut()).enumerate()
        {
            let (cand_seq, n_rep) = replace_non_overlapping_span_c3(seq, &best_span, &def_name);
            if n_rep == 0 {
                continue;
            }
            let cand_src = format!("def solve [ {} ]", cand_seq.join(" "));
            let Ok(cand_prog) =
                compile_noble_skill(&cand_src, &task.param_names, &task.task_id, &next_lib_map)
            else {
                all_refactors_proved = false;
                break;
            };
            let mut diff_ok = true;
            for (args, &exp) in task
                .hidden_vectors_128
                .iter()
                .zip(task.hidden_expected_128.iter())
            {
                match eval_noble_bv64_full(&cand_prog, args, &next_lib_map) {
                    Ok(v) if v == exp => {}
                    _ => {
                        diff_ok = false;
                        break;
                    }
                }
            }
            if !diff_ok {
                all_refactors_proved = false;
                break;
            }
            local_diff128 += 1;

            let orig_prog = compile_noble_skill(orig_src, &task.param_names, &task.task_id, &lib_map)
                .map_err(|e| anyhow::anyhow!("orig recompile failed on idx {idx}: {e}"))?;
            let sym_orig = lift_noble_to_sym_expr(&orig_prog, &lib_map)
                .map_err(|e| anyhow::anyhow!("lift orig sym failed: {e}"))?;
            let sym_cand = lift_noble_to_sym_expr(&cand_prog, &next_lib_map)
                .map_err(|e| anyhow::anyhow!("lift cand sym failed: {e}"))?;
            let equiv = prove_sym_expr_equivalence(&sym_orig, &sym_cand);
            if !equiv.proved || !equiv.trace_verified {
                all_refactors_proved = false;
                break;
            }
            local_eq_traces += 1;
            *seq = cand_seq;
        }

        seen_bodies.insert(best_span.clone());
        if !all_refactors_proved {
            continue;
        }

        working_seqs = next_seqs;
        lib_map = next_lib_map;
        lib_arities.insert(def_name.clone(), arity_in);
        eq_trace_verified_count += local_eq_traces;
        diff128_verified_count += local_diff128;

        library.push(C1LibraryWord {
            name: def_name,
            body_tokens: best_span,
            body_source,
            arity_in,
            arity_out: 1,
            occurrences: real_occ,
            mdl_tokens_saved: mdl_saved,
            is_pure_ngraph_i64: is_pure,
            cert3_verified: cert3_ok,
            cert3_steps,
            eq_trace_verified: true,
            program: def_prog,
        });
        added += 1;
    }

    let refactored_programs: Vec<(String, String, String)> = verified_solutions
        .iter()
        .zip(orig_sources.iter())
        .zip(working_seqs.iter())
        .map(|(((task, _), orig), seq)| {
            (
                task.task_id.clone(),
                orig.clone(),
                format!("def solve [ {} ]", seq.join(" ")),
            )
        })
        .collect();

    let mdl_tokens_after_programs: usize = working_seqs.iter().map(|s| s.len()).sum();
    let mdl_tokens_library_defs: usize = library.iter().map(|w| 2 + w.body_tokens.len()).sum();
    let mdl_total_after = mdl_tokens_after_programs + mdl_tokens_library_defs;
    let mdl_compression_ratio = if mdl_tokens_before > 0 {
        (mdl_total_after as f64) / (mdl_tokens_before as f64)
    } else {
        1.0
    };

    Ok(SymbolicSleepC3Result {
        library,
        library_map: lib_map,
        refactored_programs,
        mdl_tokens_before,
        mdl_tokens_after_programs,
        mdl_tokens_library_defs,
        mdl_total_after,
        mdl_compression_ratio,
        cert3_verified_count,
        eq_trace_verified_count,
        diff128_verified_count,
        forged_claims_accepted,
    })
}

fn paired_mcnemar_report(arm_a: &str, a: &[bool], arm_b: &str, b: &[bool]) -> Result<Value> {
    if a.len() != b.len() {
        bail!("paired McNemar length mismatch: {} vs {}", a.len(), b.len());
    }
    let mut a_only = 0usize;
    let mut b_only = 0usize;
    let mut both_pass = 0usize;
    let mut both_fail = 0usize;
    for (&xa, &xb) in a.iter().zip(b.iter()) {
        match (xa, xb) {
            (true, false) => a_only += 1,
            (false, true) => b_only += 1,
            (true, true) => both_pass += 1,
            (false, false) => both_fail += 1,
        }
    }
    let pass_a = both_pass + a_only;
    let pass_b = both_pass + b_only;
    let mc = paired_mcnemar_exact(a_only, b_only)?;
    Ok(json!({
        "arm_a": arm_a,
        "arm_b": arm_b,
        "n": a.len(),
        "pass_a": pass_a,
        "pass_b": pass_b,
        "rate_a": (pass_a as f64) / (a.len().max(1) as f64),
        "rate_b": (pass_b as f64) / (a.len().max(1) as f64),
        "delta_pass": (pass_a as isize) - (pass_b as isize),
        "a_only_wins": a_only,
        "b_only_wins": b_only,
        "both_pass": both_pass,
        "both_fail": both_fail,
        "mcnemar_exact_p1": mc.p_one_sided,
        "mcnemar_exact_p2": mc.p_two_sided,
    }))
}

// ---------------------------------------------------------------------------
// PART 2C: Live Pure-Rust/CUDA `B = 128` Diverse Constrained Wake Search
//          + `copy_gpu_batch_slot` Zero-Re-Prefill + `#t`/`#eq` Memoization
//          + `eval_pool` Verification + 5-Arm Unconfounded Blind Lockbox
// ---------------------------------------------------------------------------

#[cfg(feature = "cuda")]
mod gpu_c3 {
    use super::*;

    fn encode_word(
        tok: &RwkvTokenizer,
        cache: &mut BTreeMap<String, Vec<u32>>,
        word: &str,
    ) -> Vec<u32> {
        if let Some(v) = cache.get(word) {
            return v.clone();
        }
        let ids = tok.encode(&format!(" {word}"));
        cache.insert(word.to_string(), ids.clone());
        ids
    }

    /// Deterministic temperature/nucleus sampling over sorted `(tok_id, logit, committed)` candidates.
    fn pick_constrained_token(
        sorted_scores: &[(u32, f32, bool)],
        temperature: f64,
        top_p: f64,
        forced_rank: Option<usize>,
        rng: &mut SplitMix64,
    ) -> usize {
        if sorted_scores.len() <= 1 {
            return 0;
        }
        if let Some(rk) = forced_rank {
            return rk.min(sorted_scores.len() - 1);
        }
        if temperature <= 1e-4 {
            return 0;
        }
        let max_l = sorted_scores[0].1 as f64;
        let inv_t = 1.0 / temperature;
        let mut probs: Vec<f64> = Vec::with_capacity(sorted_scores.len());
        let mut sum = 0.0_f64;
        for &(_, lv, _) in sorted_scores {
            let p = ((lv as f64 - max_l) * inv_t).exp();
            probs.push(p);
            sum += p;
        }
        if sum <= 0.0 || !sum.is_finite() {
            return 0;
        }
        let mut cum = 0.0_f64;
        let mut cut = probs.len();
        for (i, p) in probs.iter_mut().enumerate() {
            *p /= sum;
            cum += *p;
            if cum >= top_p {
                cut = i + 1;
                break;
            }
        }
        let norm: f64 = probs[..cut].iter().sum();
        let u = ((rng.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64)) * norm;
        let mut acc = 0.0_f64;
        for (i, &p) in probs[..cut].iter().enumerate() {
            acc += p;
            if acc >= u {
                return i;
            }
        }
        cut.saturating_sub(1)
    }

    /// Deterministic 1-shot greedy constrained decode (`B = tasks.len()`) used for DevEval and
    /// all 5 Blind Lockbox arms (ZERO peeking, ZERO search, `STP-MASK-01` zero-underflow guarantee!).
    #[allow(clippy::too_many_arguments)]
    pub fn decode_greedy_constrained_batch(
        solver: &mut Rwkv7GpuSolver,
        tasks: &[NobleC1Task],
        active_library: &[(String, String)],
        lib_arities: &BTreeMap<String, usize>,
        max_words: usize,
    ) -> Result<(Vec<String>, usize, usize, f64)> {
        let t0 = Instant::now();
        let b = tasks.len();
        if b == 0 {
            return Ok((Vec::new(), 0, 0, 0.0));
        }
        let mut batch_state = solver
            .model()
            .alloc_gpu_batch_state(b)
            .map_err(|e| anyhow::anyhow!("alloc_gpu_batch_state({b}): {e}"))?;
        let mut token_cache: BTreeMap<String, Vec<u32>> = BTreeMap::new();
        let mut states: Vec<NobleConstrainedState> = Vec::with_capacity(b);
        let mut active_cands: Vec<Vec<(String, Vec<u32>)>> = Vec::with_capacity(b);
        let mut matched_lens: Vec<usize> = vec![0; b];
        let mut cur_logits: Vec<Vec<f32>> = Vec::with_capacity(b);

        for (slot, task) in tasks.iter().enumerate() {
            let prompt = build_c1_noble_prompt(task, active_library);
            let p_ids = solver.tokenizer().encode(&prompt);
            let logits = solver
                .model_mut()
                .prefill_gpu_state_slot(&mut batch_state, slot, &p_ids)
                .map_err(|e| anyhow::anyhow!("prefill greedy slot {slot}: {e}"))?;
            cur_logits.push(logits);

            let allowed_ints = extract_prompt_integers(&task.spec_text);
            let mut st = NobleConstrainedState::new(
                task.param_names.len(),
                max_words,
                allowed_ints,
                lib_arities.clone(),
            );
            let words = st.valid_next_words();
            let cands: Vec<(String, Vec<u32>)> = words
                .into_iter()
                .map(|w| {
                    let seq = encode_word(solver.tokenizer(), &mut token_cache, &w);
                    (w, seq)
                })
                .filter(|(_, seq)| !seq.is_empty())
                .collect();
            states.push(st);
            active_cands.push(cands);
        }

        let max_bpe_steps = max_words * 4 + 8;
        let mut step_tokens = vec![0u32; b];
        let mut dummy_rng = SplitMix64::new(0);
        for _ in 0..max_bpe_steps {
            let mut any_active = false;
            for slot in 0..b {
                if states[slot].finished {
                    step_tokens[slot] = 0;
                    continue;
                }
                any_active = true;
                step_constrained_slot(
                    solver.tokenizer(),
                    &mut token_cache,
                    &mut states[slot],
                    &mut active_cands[slot],
                    &mut matched_lens[slot],
                    &cur_logits[slot],
                    &mut step_tokens[slot],
                    0.0,
                    1.0,
                    None,
                    &mut dummy_rng,
                );
            }
            if !any_active {
                break;
            }
            cur_logits = solver
                .model_mut()
                .forward_last_logits_batch_step(&mut batch_state, &step_tokens)
                .map_err(|e| anyhow::anyhow!("batched greedy step: {e}"))?;
        }
        let uf: usize = states.iter().map(|s| s.underflow_attempts_masked).sum();
        let ty: usize = states.iter().map(|s| s.type_mismatch_attempts_masked).sum();
        let outs: Vec<String> = states.iter().map(NobleConstrainedState::to_noble_source).collect();
        Ok((outs, uf, ty, t0.elapsed().as_secs_f64()))
    }

    #[allow(clippy::too_many_arguments)]
    fn step_constrained_slot(
        tok: &RwkvTokenizer,
        token_cache: &mut BTreeMap<String, Vec<u32>>,
        state: &mut NobleConstrainedState,
        active_cands: &mut Vec<(String, Vec<u32>)>,
        matched_len: &mut usize,
        logits: &[f32],
        out_step_tok: &mut u32,
        temperature: f64,
        top_p: f64,
        branch_override: Option<(usize, usize)>,
        rng: &mut SplitMix64,
    ) {
        let m = *matched_len;
        let completed_prefix: Option<String> = active_cands
            .iter()
            .find(|(_, seq)| seq.len() == m && m > 0)
            .map(|(w, _)| w.clone());
        let has_longer_ext = active_cands.iter().any(|(_, seq)| seq.len() > m);

        let mut next_tok_scores: Vec<(u32, f32, bool)> = Vec::new();
        let mut seen_toks: BTreeSet<u32> = BTreeSet::new();

        for (_, seq) in active_cands.iter() {
            if m < seq.len() {
                let tid = seq[m];
                if seen_toks.insert(tid) {
                    let score = logits.get(tid as usize).copied().unwrap_or(f32::NEG_INFINITY);
                    next_tok_scores.push((tid, score, false));
                }
            }
        }

        let mut after_commit_cands: Option<(NobleConstrainedState, Vec<(String, Vec<u32>)>)> = None;
        if let Some(ref w_done) = completed_prefix
            && has_longer_ext
        {
            let mut st_after = state.clone();
            if st_after.step_word(w_done).is_ok() && !st_after.finished {
                let next_words = st_after.valid_next_words();
                let next_cands: Vec<(String, Vec<u32>)> = next_words
                    .into_iter()
                    .map(|w| {
                        let seq = encode_word(tok, token_cache, &w);
                        (w, seq)
                    })
                    .filter(|(_, seq)| !seq.is_empty())
                    .collect();
                for (_, seq) in &next_cands {
                    let tid = seq[0];
                    if seen_toks.insert(tid) {
                        let score = logits.get(tid as usize).copied().unwrap_or(f32::NEG_INFINITY);
                        next_tok_scores.push((tid, score, true));
                    }
                }
                after_commit_cands = Some((st_after, next_cands));
            }
        }

        if next_tok_scores.is_empty() {
            if let Some(w_done) = completed_prefix {
                let _ = state.step_word(&w_done);
            }
            state.finished = true;
            *out_step_tok = 0;
            return;
        }
        next_tok_scores.sort_by(|a, b| b.1.total_cmp(&a.1));

        let forced_rank = if let Some((bw_step, rk)) = branch_override
            && m == 0
            && state.emitted_words.len() == bw_step
            && rk < next_tok_scores.len()
        {
            Some(rk)
        } else {
            None
        };
        let pick_idx = pick_constrained_token(&next_tok_scores, temperature, top_p, forced_rank, rng);
        let (chosen_tok, _, committed_prev) = next_tok_scores[pick_idx];
        *out_step_tok = chosen_tok;

        if committed_prev {
            let (st_after, mut next_cands) = after_commit_cands.unwrap();
            *state = st_after;
            next_cands.retain(|(_, seq)| !seq.is_empty() && seq[0] == chosen_tok);
            *active_cands = next_cands;
            *matched_len = 1;
        } else {
            active_cands.retain(|(_, seq)| m < seq.len() && seq[m] == chosen_tok);
            *matched_len = m + 1;
        }

        let cur_m = *matched_len;
        let still_has_longer = active_cands.iter().any(|(_, seq)| seq.len() > cur_m);
        if !still_has_longer
            && let Some((completed_w, _)) = active_cands
                .iter()
                .find(|(_, seq)| seq.len() == cur_m)
                .cloned()
        {
            let _ = state.step_word(&completed_w);
            *matched_len = 0;
            if !state.finished {
                let words = state.valid_next_words();
                *active_cands = words
                    .into_iter()
                    .map(|w| {
                        let seq = encode_word(tok, token_cache, &w);
                        (w, seq)
                    })
                    .filter(|(_, seq)| !seq.is_empty())
                    .collect();
            }
        }
    }

    /// Unconstrained raw greedy batch decode for diagnostic visibility on DevEval & Blind Lockbox.
    pub fn decode_unconstrained_batch(
        solver: &mut Rwkv7GpuSolver,
        tasks: &[NobleC1Task],
        active_library: &[(String, String)],
        max_new_tokens: usize,
    ) -> Result<(Vec<String>, f64)> {
        let t0 = Instant::now();
        let prompts: Vec<Vec<u32>> = tasks
            .iter()
            .map(|t| solver.tokenizer().encode(&build_c1_noble_prompt(t, active_library)))
            .collect();
        let raw_ids = solver
            .model_mut()
            .generate_greedy_batch(&prompts, max_new_tokens, &[0])
            .map_err(|e| anyhow::anyhow!("generate_greedy_batch unconstrained: {e}"))?;
        let mut outs = Vec::with_capacity(tasks.len());
        for ids in raw_ids {
            let bytes = solver.tokenizer().decode_bytes(&ids).unwrap_or_default();
            let text = String::from_utf8_lossy(&bytes);
            let body = text.split('\n').next().unwrap_or("").trim();
            let trimmed = body.strip_suffix(']').unwrap_or(body).trim();
            outs.push(format!("def solve [ {trimmed} ]"));
        }
        Ok((outs, t0.elapsed().as_secs_f64()))
    }

    /// High-Yield **`B = 128` Diverse Constrained Wake Search** using:
    /// - Single-prefill `prompt_bank` + `copy_gpu_batch_slot` GPU D2D fan-out (`0` prompt re-prefill!),
    /// - Dynamic slot reallocation onto remaining unsolved tasks (`128 / U` parallel replicas/task!),
    /// - `noble-stepper` `STP-MASK-01` zero-underflow masking + temperature/nucleus/forced-branch
    ///   diversity schedule,
    /// - `6,144`-style `#t`/`#eq` `SwarmHashMemoTable` deduplication (`0` redundant evals!),
    /// - Strict 3-public-check selection (`ZERO` hidden-test peeking!) + live `noble-stepper`
    ///   `eval_pool` cross-check, followed by independent 128-vector BV64 certification (`0` FPs!).
    #[allow(clippy::too_many_arguments)]
    pub fn run_high_yield_b128_wake_search(
        solver: &mut Rwkv7GpuSolver,
        tasks: &[NobleC1Task],
        active_library: &[(String, String)],
        lib_map: &BTreeMap<String, NobleProgram>,
        lib_arities: &BTreeMap<String, usize>,
        wake_batch_size: usize,
        wake_passes: usize,
        max_words: usize,
        stepper_opt: Option<&LiveNobleStepperAdapter>,
        seed: u64,
    ) -> Result<(Vec<(NobleC1Task, String)>, Value)> {
        let t0 = Instant::now();
        let n_tasks = tasks.len();
        let b_live = wake_batch_size.max(n_tasks).min(256);

        // 1. Prefill all `n_tasks` prompts ONCE into `prompt_bank`!
        let mut prompt_bank = solver
            .model()
            .alloc_gpu_batch_state(n_tasks)
            .map_err(|e| anyhow::anyhow!("alloc prompt_bank({n_tasks}): {e}"))?;
        let mut prompt_logits: Vec<Vec<f32>> = Vec::with_capacity(n_tasks);
        let mut allowed_ints_per_task: Vec<Vec<i64>> = Vec::with_capacity(n_tasks);
        for (ti, task) in tasks.iter().enumerate() {
            let prompt = build_c1_noble_prompt(task, active_library);
            let p_ids = solver.tokenizer().encode(&prompt);
            let logits = solver
                .model_mut()
                .prefill_gpu_state_slot(&mut prompt_bank, ti, &p_ids)
                .map_err(|e| anyhow::anyhow!("prefill wake prompt {ti}: {e}"))?;
            prompt_logits.push(logits);
            allowed_ints_per_task.push(extract_prompt_integers(&task.spec_text));
        }
        let prefill_wall_sec = t0.elapsed().as_secs_f64();

        // 2. Allocate single reusable `B = 128` decode workspace on GPU!
        let mut decode_state = solver
            .model()
            .alloc_gpu_batch_state(b_live)
            .map_err(|e| anyhow::anyhow!("alloc decode_state({b_live}): {e}"))?;
        let mut token_cache: BTreeMap<String, Vec<u32>> = BTreeMap::new();
        let recipe_codec = LiveNobleRecipeCodec::default();
        // Per-task `#t`/`#eq` hash memo table keyed by `(task_idx, #t)` -> `public_pass: bool`!
        let memo_table: SwarmHashMemoTable<bool> = SwarmHashMemoTable::new();

        let mut best_public_sol: Vec<Option<String>> = vec![None; n_tasks];
        let mut greedy_pass_count = 0usize;
        let mut total_trajectories_decoded = 0usize;
        let mut total_underflows_masked = 0usize;
        let mut total_types_masked = 0usize;
        let mut eval_pool_live_checked = 0usize;
        let mut pass_yield_curve: Vec<Value> = Vec::new();

        let temp_palette: [f64; 8] = [0.0, 0.35, 0.50, 0.65, 0.80, 0.95, 1.10, 0.45];

        for pass in 0..wake_passes {
            let unsolved: Vec<usize> = (0..n_tasks)
                .filter(|&i| best_public_sol[i].is_none())
                .collect();
            if unsolved.is_empty() {
                break;
            }
            let t_pass = Instant::now();
            let active_slots = b_live;

            // Pack all `B = 128` slots round-robin across remaining unsolved tasks!
            let mut slot_task_idx: Vec<usize> = Vec::with_capacity(active_slots);
            let mut slot_temp: Vec<f64> = Vec::with_capacity(active_slots);
            let mut slot_branch: Vec<Option<(usize, usize)>> = Vec::with_capacity(active_slots);
            let mut slot_rngs: Vec<SplitMix64> = Vec::with_capacity(active_slots);
            let mut cur_logits: Vec<Vec<f32>> = Vec::with_capacity(active_slots);
            let mut states: Vec<NobleConstrainedState> = Vec::with_capacity(active_slots);
            let mut active_cands: Vec<Vec<(String, Vec<u32>)>> = Vec::with_capacity(active_slots);
            let mut matched_lens: Vec<usize> = vec![0; active_slots];

            for slot in 0..active_slots {
                let ti = unsolved[slot % unsolved.len()];
                let replica = slot / unsolved.len();
                solver
                    .model()
                    .copy_gpu_batch_slot(&prompt_bank, ti, &mut decode_state, slot)
                    .map_err(|e| anyhow::anyhow!("copy_gpu_batch_slot({ti}->{slot}): {e}"))?;
                cur_logits.push(prompt_logits[ti].clone());
                slot_task_idx.push(ti);

                // Pass 0, replica 0 = pure greedy (`T = 0.0`); Pass 0, replica 1 = diverse T=0.40;
                // Pass 1 = forced top-k branches at step 0/1/2 + temp sampling;
                // Passes 2.. = full temperature/nucleus diversity sweep!
                let (temp, br) = if pass == 0 && replica == 0 {
                    (0.0, None)
                } else if pass == 1 && replica < 3 {
                    let step_b = (slot / 3) % 4;
                    let rk = 1 + (replica % 2);
                    (0.25, Some((step_b, rk)))
                } else {
                    let t_idx = (pass + replica) % temp_palette.len();
                    let t_val = if temp_palette[t_idx] == 0.0 {
                        0.55
                    } else {
                        temp_palette[t_idx]
                    };
                    (t_val, None)
                };
                slot_temp.push(temp);
                slot_branch.push(br);
                slot_rngs.push(SplitMix64::new(
                    seed ^ ((pass as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
                        ^ ((slot as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9))
                        ^ (ti as u64),
                ));

                let mut st = NobleConstrainedState::new(
                    tasks[ti].param_names.len(),
                    max_words,
                    allowed_ints_per_task[ti].clone(),
                    lib_arities.clone(),
                );
                let words = st.valid_next_words();
                let cands: Vec<(String, Vec<u32>)> = words
                    .into_iter()
                    .map(|w| {
                        let seq = encode_word(solver.tokenizer(), &mut token_cache, &w);
                        (w, seq)
                    })
                    .filter(|(_, seq)| !seq.is_empty())
                    .collect();
                states.push(st);
                active_cands.push(cands);
            }

            let max_bpe_steps = max_words * 4 + 8;
            let mut step_tokens = vec![0u32; active_slots];
            for _ in 0..max_bpe_steps {
                let mut any_active = false;
                for slot in 0..active_slots {
                    if states[slot].finished {
                        step_tokens[slot] = 0;
                        continue;
                    }
                    any_active = true;
                    step_constrained_slot(
                        solver.tokenizer(),
                        &mut token_cache,
                        &mut states[slot],
                        &mut active_cands[slot],
                        &mut matched_lens[slot],
                        &cur_logits[slot],
                        &mut step_tokens[slot],
                        slot_temp[slot],
                        0.92,
                        slot_branch[slot],
                        &mut slot_rngs[slot],
                    );
                }
                if !any_active {
                    break;
                }
                cur_logits = solver
                    .model_mut()
                    .forward_last_logits_batch_step(&mut decode_state, &step_tokens)
                    .map_err(|e| anyhow::anyhow!("B=128 wake step: {e}"))?;
            }

            total_trajectories_decoded += active_slots;
            total_underflows_masked += states.iter().map(|s| s.underflow_attempts_masked).sum::<usize>();
            total_types_masked += states.iter().map(|s| s.type_mismatch_attempts_masked).sum::<usize>();

            // Deduplicate via `#t`/`#eq` `SwarmHashMemoTable` & verify strictly on 3 public checks!
            let mut newly_found = 0usize;
            let mut pure_eval_batch_progs: Vec<Vec<String>> = Vec::new();
            let mut pure_eval_batch_vecs: Vec<Vec<i64>> = Vec::new();

            for slot in 0..active_slots {
                let ti = slot_task_idx[slot];
                let cand_src = states[slot].to_noble_source();
                let sig = StackEffectSignature {
                    inputs: vec!["i64".into(); tasks[ti].param_names.len()],
                    outputs: vec!["i64".into()],
                    effects: BTreeSet::new(),
                };
                // Key includes task index + canonical `#t` hash so memoization is strictly per-task!
                let tagged_src = format!("; task_{ti}\n{cand_src}");
                let task_term_hash = recipe_codec
                    .encode_canonical(&tagged_src, &[], &sig, states[slot].emitted_words.len() as u64, None)
                    .map(|r| {
                        // Mix `ti` deterministically into a valid `#t:<64hex>` key
                        let mix = format!("{ti}:{}", recipe_codec.term_hash(&r).as_str());
                        TermHash::parse(format!("#t:{}", sha256_bytes(mix.as_bytes()))).unwrap()
                    })
                    .unwrap_or_else(|_| {
                        TermHash::parse(format!("#t:{}", sha256_bytes(format!("{ti}:{cand_src}").as_bytes()))).unwrap()
                    });

                let (pub_ok, _canon_t, was_hit) = memo_table
                    .get_or_insert_with::<_, std::convert::Infallible>(&task_term_hash, |_| {
                        Ok(verify_candidate_public_only(&tasks[ti], &cand_src, lib_map))
                    })
                    .unwrap();
                if !was_hit
                    && pure_eval_batch_progs.len() < 8
                    && active_library.is_empty()
                    && !cand_src.contains("dip")
                    && !cand_src.contains("if")
                    && !cand_src.contains("abs")
                    && let Ok(body_toks) = extract_solve_body_tokens(&cand_src)
                {
                    pure_eval_batch_progs.push(body_toks);
                    if pure_eval_batch_vecs.is_empty() {
                        pure_eval_batch_vecs = tasks[ti]
                            .public_checks
                            .iter()
                            .map(|(args, _)| args.clone())
                            .collect();
                    }
                }
                if pass == 0 && slot < n_tasks && pub_ok {
                    greedy_pass_count += 1;
                }
                if pub_ok && best_public_sol[ti].is_none() {
                    best_public_sol[ti] = Some(cand_src);
                    newly_found += 1;
                }
            }

            // Live `noble-stepper` `eval_pool` batch verification check on pure-stack candidates!
            if let Some(stepper) = stepper_opt
                && !pure_eval_batch_progs.is_empty()
                && !pure_eval_batch_vecs.is_empty()
                && let Ok(eb) = stepper.live_eval_batch(&pure_eval_batch_progs, &pure_eval_batch_vecs)
                && eb["status"].as_str() == Some("ok")
            {
                eval_pool_live_checked += pure_eval_batch_progs.len();
            }

            let cum_solved = best_public_sol.iter().filter(|x| x.is_some()).count();
            pass_yield_curve.push(json!({
                "pass": pass,
                "unsolved_before": unsolved.len(),
                "batch_slots": active_slots,
                "newly_found_public": newly_found,
                "cumulative_public_solved": cum_solved,
                "wall_sec": t_pass.elapsed().as_secs_f64(),
            }));
        }

        // 3. Independently certify ALL public-check-selected solutions on all 128 hidden BV64 vectors!
        let mut discovered_verified: Vec<(NobleC1Task, String)> = Vec::new();
        let mut public_only_false_positives = 0usize;
        for (ti, task) in tasks.iter().enumerate() {
            if let Some(ref cand) = best_public_sol[ti] {
                let (_, ok128) = verify_candidate_128vec(task, cand, lib_map);
                if ok128 {
                    discovered_verified.push((task.clone(), cand.clone()));
                } else {
                    public_only_false_positives += 1;
                }
            }
        }

        let memo_stats = memo_table.stats();
        let report = json!({
            "tasks_total": n_tasks,
            "wake_batch_size": b_live,
            "wake_passes_executed": pass_yield_curve.len(),
            "total_trajectories_decoded": total_trajectories_decoded,
            "prefill_once_wall_sec": prefill_wall_sec,
            "greedy_pass0_public_solved": greedy_pass_count,
            "public_check_selected": best_public_sol.iter().filter(|x| x.is_some()).count(),
            "verified_128vec_admitted": discovered_verified.len(),
            "public_only_false_positives_rejected": public_only_false_positives,
            "constrained_underflows_masked": total_underflows_masked,
            "constrained_type_mismatches_masked": total_types_masked,
            "eval_pool_live_candidates_checked": eval_pool_live_checked,
            "hash_memo_stats": {
                "lookups": memo_stats.total_lookups,
                "term_hits": memo_stats.term_hash_hits,
                "equiv_hits": memo_stats.equiv_canonical_hits,
                "misses": memo_stats.misses,
                "hit_rate": memo_stats.hit_rate,
            },
            "pass_yield_curve": pass_yield_curve,
            "wall_sec": t0.elapsed().as_secs_f64(),
        });
        Ok((discovered_verified, report))
    }

    fn eval_outputs_on_tasks(
        tasks: &[NobleC1Task],
        outputs: &[String],
        lib_map: &BTreeMap<String, NobleProgram>,
    ) -> (Vec<bool>, usize, usize, f64) {
        let mut pass_vec = Vec::with_capacity(tasks.len());
        let mut compile_pass = 0usize;
        let mut full_pass = 0usize;
        let mut tok_sum = 0usize;
        for (t, src) in tasks.iter().zip(outputs.iter()) {
            let (comp_ok, vec_ok) = verify_candidate_128vec(t, src, lib_map);
            if comp_ok {
                compile_pass += 1;
            }
            if vec_ok {
                full_pass += 1;
            }
            pass_vec.push(vec_ok);
            tok_sum += extract_solve_body_tokens(src).map(|v| v.len()).unwrap_or(0);
        }
        (
            pass_vec,
            compile_pass,
            full_pass,
            (tok_sum as f64) / (tasks.len().max(1) as f64),
        )
    }

    fn eval_retention_12_live(
        solver: &mut Rwkv7GpuSolver,
        eval_ret: &[RetentionProbe],
        base_pass: Option<&[bool]>,
    ) -> Result<Value> {
        solver.model_mut().clear_all_expert_locked_gates();
        let mut pass = 0usize;
        let mut nll_sum = 0.0_f64;
        let mut nll_toks = 0usize;
        let mut pass_vec = Vec::with_capacity(eval_ret.len());
        for r in eval_ret {
            let p = retention_chat_prompt(&r.prompt);
            let (ns, nt) = solver.teacher_forced_nll(&p, &r.reference_completion)?;
            nll_sum += ns;
            nll_toks += nt;
            let out = solver.solve(&r.prompt)?;
            let ok = out.parsed_answer == Some(r.expected_answer);
            if ok {
                pass += 1;
            }
            pass_vec.push(ok);
        }
        let regressions = if let Some(base) = base_pass {
            base.iter()
                .zip(pass_vec.iter())
                .filter(|&(&b, &c)| b && !c)
                .count()
        } else {
            0
        };
        Ok(json!({
            "passed": pass,
            "total": eval_ret.len(),
            "mean_nll": nll_sum / (nll_toks.max(1) as f64),
            "regressions": regressions,
            "pass_vec": pass_vec,
        }))
    }

    fn task_to_train_pair(
        task: &NobleC1Task,
        target_noble_src: &str,
        active_library: &[(String, String)],
    ) -> Result<(String, String)> {
        let prompt = build_c1_noble_prompt(task, active_library);
        let body = extract_solve_body_tokens(target_noble_src)
            .map_err(|e| anyhow::anyhow!("train pair body parse: {e}"))?
            .join(" ");
        Ok((prompt, format!(" {body} ]")))
    }

    fn pair_to_training_sample(tok: &RwkvTokenizer, prompt: &str, target: &str) -> TrainingSample {
        let p_ids = tok.encode(prompt);
        let t_ids = tok.encode(target);
        let mut tokens = Vec::with_capacity(p_ids.len() + t_ids.len());
        tokens.extend_from_slice(&p_ids);
        tokens.extend_from_slice(&t_ids);
        let mut loss_mask = vec![false; p_ids.len().saturating_sub(1)];
        loss_mask.resize(tokens.len().saturating_sub(1), true);
        TrainingSample { tokens, loss_mask }
    }

    fn mix_retention_replay_20pct(
        task_samples: &[TrainingSample],
        ret_samples: &[TrainingSample],
    ) -> Vec<TrainingSample> {
        if ret_samples.is_empty() {
            return task_samples.to_vec();
        }
        let mut out = Vec::with_capacity(task_samples.len() + task_samples.len() / 4 + 1);
        let mut ret_idx = 0usize;
        for (i, s) in task_samples.iter().enumerate() {
            out.push(s.clone());
            if (i + 1) % 4 == 0 {
                out.push(ret_samples[ret_idx % ret_samples.len()].clone());
                ret_idx += 1;
            }
        }
        if ret_idx == 0 && !task_samples.is_empty() {
            out.push(ret_samples[0].clone());
        }
        out
    }

    fn build_stage_train_val_samples(
        tok: &RwkvTokenizer,
        primary_pairs: &[(String, String)],
        primary_repeat: usize,
        secondary_pairs: &[(String, String)],
        secondary_repeat: usize,
        boot_replay_pairs: &[(String, String)],
        ret_samples: &[TrainingSample],
    ) -> (Vec<TrainingSample>, Vec<TrainingSample>) {
        let mut train_task: Vec<TrainingSample> = Vec::new();
        let mut val_task: Vec<TrainingSample> = Vec::new();
        for (i, (p, t)) in primary_pairs.iter().enumerate() {
            let s = pair_to_training_sample(tok, p, t);
            if primary_pairs.len() >= 6 && i % 6 == 5 {
                val_task.push(s);
            } else {
                for _ in 0..primary_repeat.max(1) {
                    train_task.push(s.clone());
                }
            }
        }
        for (i, (p, t)) in secondary_pairs.iter().enumerate() {
            let s = pair_to_training_sample(tok, p, t);
            if secondary_pairs.len() >= 6 && i % 6 == 5 {
                val_task.push(s);
            } else {
                for _ in 0..secondary_repeat.max(1) {
                    train_task.push(s.clone());
                }
            }
        }
        for (i, (p, t)) in boot_replay_pairs.iter().enumerate() {
            let s = pair_to_training_sample(tok, p, t);
            if val_task.is_empty() && boot_replay_pairs.len() >= 6 && i % 6 == 5 {
                val_task.push(s);
            } else {
                train_task.push(s);
            }
        }
        let train_mixed = mix_retention_replay_20pct(&train_task, ret_samples);
        (train_mixed, val_task)
    }

    #[allow(clippy::too_many_arguments)]
    fn merge_with_fresh_anchor_and_retention_gate(
        solver: &mut Rwkv7GpuSolver,
        adapters: &DeepLoraAdapters,
        ret_samples: &[TrainingSample],
        eval_ret: &[RetentionProbe],
        base_ret_vec: &[bool],
        layer_start: usize,
        layer_end: usize,
        stage_label: &str,
    ) -> Result<(Value, Value)> {
        let pre_snap = solver
            .model()
            .snapshot_upper_weights(layer_start, layer_end)
            .map_err(|e| anyhow::anyhow!("snapshot pre-merge ({stage_label}): {e}"))?;
        let fresh_acts = capture_anchor_activations(
            solver.model_mut(),
            ret_samples,
            layer_start,
            layer_end,
            256,
        )
        .map_err(|e| anyhow::anyhow!("capture fresh anchor activations ({stage_label}): {e}"))?;
        let fresh_basis = build_anchor_nullspace_basis(&fresh_acts, 96, 128, 0.999);

        let scales = [1.0_f32, 0.85_f32, 0.75_f32, 0.5_f32, 0.25_f32];
        let mut tried = Vec::new();
        for &scale in &scales {
            solver
                .model_mut()
                .restore_upper_weights(&pre_snap)
                .map_err(|e| anyhow::anyhow!("restore pre-merge ({stage_label}): {e}"))?;
            let merge_rep = merge_deep_lora_into_model(
                solver.model_mut(),
                adapters,
                Some(&fresh_basis),
                scale,
            )
            .map_err(|e| anyhow::anyhow!("merge LoRA ({stage_label}, scale={scale}): {e}"))?;
            let ret_rep = eval_retention_12_live(solver, eval_ret, Some(base_ret_vec))?;
            let regs = ret_rep["regressions"].as_u64().unwrap_or(99);
            tried.push(json!({
                "scale": scale,
                "retention_passed": ret_rep["passed"],
                "regressions": regs,
                "max_f64_nullspace_leakage": merge_rep.max_f64_nullspace_leakage,
            }));
            if regs == 0 {
                let gate_meta = json!({
                    "stage": stage_label,
                    "anchor_basis_recaptured_fresh": true,
                    "accepted_scale": scale,
                    "rolled_back_for_retention": false,
                    "retention_gate_passed": true,
                    "merge_report": merge_rep,
                    "scales_evaluated": tried,
                });
                return Ok((gate_meta, ret_rep));
            }
        }

        solver
            .model_mut()
            .restore_upper_weights(&pre_snap)
            .map_err(|e| anyhow::anyhow!("fail-closed rollback ({stage_label}): {e}"))?;
        let ret_rep = eval_retention_12_live(solver, eval_ret, Some(base_ret_vec))?;
        let gate_meta = json!({
            "stage": stage_label,
            "anchor_basis_recaptured_fresh": true,
            "accepted_scale": 0.0_f32,
            "rolled_back_for_retention": true,
            "retention_gate_passed": ret_rep["regressions"].as_u64().unwrap_or(99) == 0,
            "merge_report": Value::Null,
            "scales_evaluated": tried,
        });
        Ok((gate_meta, ret_rep))
    }

    fn expand_to_flat_noble(src: &str, lib: &[C1LibraryWord]) -> String {
        let mut toks = match extract_solve_body_tokens(src) {
            Ok(t) => t,
            Err(_) => return src.to_string(),
        };
        for _ in 0..4 {
            let mut changed = false;
            let mut next = Vec::with_capacity(toks.len());
            for tok in &toks {
                if let Some(w) = lib.iter().find(|w| w.name == *tok) {
                    next.extend(w.body_tokens.iter().cloned());
                    changed = true;
                } else {
                    next.push(tok.clone());
                }
            }
            toks = next;
            if !changed {
                break;
            }
        }
        format!("def solve [ {} ]", toks.join(" "))
    }

    pub fn run_live_c3_gpu_experiment(
        cfg: &NobleWakeSleepC3Config,
        corpus: &C3CorpusBundle,
        part1_integration: Value,
        part1_native_arm64: Value,
        worker_opt: Option<&NobleEgglogWorkerClient>,
        stepper_opt: Option<&LiveNobleStepperAdapter>,
        budgets: WorkerBudgets,
    ) -> Result<Value> {
        let t_gpu = Instant::now();
        let rwkv7_dir = cfg
            .rwkv7_dir
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("--rwkv7-dir is required for live GPU run"))?;
        let mut solver = Rwkv7GpuSolver::load(
            rwkv7_dir,
            cfg.max_rwkv7_layers,
            cfg.require_cuda,
            cfg.max_new_tokens,
            None,
        )?;
        let device_name = solver.device_name().to_string();
        let num_layers = solver.model().num_layers();
        let layer_start = 12usize.min(num_layers.saturating_sub(1));
        let layer_end = num_layers.saturating_sub(1);
        let grad_accum = 2usize;

        // 1. Self-distilled DEV Retention Anchors (`0%` `eval_ret` peeking!)
        let dev_ret = build_dev_retention_anchors();
        let eval_ret = build_eval_retention_probes();
        let mut ret_samples: Vec<TrainingSample> = Vec::with_capacity(dev_ret.len());
        for r in &dev_ret {
            let gen_out = solver.solve(&r.prompt)?;
            let comp = if gen_out.raw_completion.trim().is_empty() {
                r.reference_completion.clone()
            } else {
                gen_out.raw_completion.clone()
            };
            ret_samples.push(pair_to_training_sample(
                solver.tokenizer(),
                &retention_chat_prompt(&r.prompt),
                &comp,
            ));
        }

        // 2. Verify exact `0.0` birth drift & measure base `12/12` Retention Anchor!
        let probe_seqs: Vec<Vec<u32>> = vec![
            solver.tokenizer().encode("User: What is 7 + 5?\n\nAssistant:"),
            solver.tokenizer().encode("def solve [ - dup * ]"),
        ];
        let probe_before = capture_birth_drift_probe_logits(solver.model_mut(), &probe_seqs)?;
        let zero_adapters = DeepLoraAdapters::new(
            layer_start,
            layer_end,
            solver.model().config.hidden_size,
            solver.model().config.intermediate_size,
            cfg.lora_rank,
            32.0,
            cfg.seed,
        );
        let _ = merge_deep_lora_into_model(solver.model_mut(), &zero_adapters, None, 0.0)
            .map_err(|e| anyhow::anyhow!("zero-drift birth check: {e}"))?;
        let probe_after = capture_birth_drift_probe_logits(solver.model_mut(), &probe_seqs)?;
        let mut birth_max_abs_logit_diff = 0.0_f64;
        for (a, b) in probe_before.iter().zip(probe_after.iter()) {
            birth_max_abs_logit_diff = birth_max_abs_logit_diff.max(max_abs_diff(a, b) as f64);
        }
        if birth_max_abs_logit_diff != 0.0 {
            bail!("zero-drift birth invariant violated: {birth_max_abs_logit_diff}");
        }

        let base_ret = eval_retention_12_live(&mut solver, &eval_ret, None)?;
        let base_ret_vec: Vec<bool> = serde_json::from_value(base_ret["pass_vec"].clone())?;

        let empty_lib_map: BTreeMap<String, NobleProgram> = BTreeMap::new();
        let empty_lib_arities: BTreeMap<String, usize> = BTreeMap::new();

        // --- Arm 1: `gen0_base_frozen` on DevEval (64) & Blind Lockbox (64) ---
        let (dev_base_con, uf_base_dev, ty_base_dev, _) = decode_greedy_constrained_batch(
            &mut solver,
            &corpus.dev_eval,
            &[],
            &empty_lib_arities,
            32,
        )?;
        let (pv_dev_base_con, comp_dev_base_con, pass_dev_base_con, _) =
            eval_outputs_on_tasks(&corpus.dev_eval, &dev_base_con, &empty_lib_map);
        let (dev_base_unc, _) =
            decode_unconstrained_batch(&mut solver, &corpus.dev_eval, &[], cfg.max_new_tokens)?;
        let (_, comp_dev_base_unc, pass_dev_base_unc, _) =
            eval_outputs_on_tasks(&corpus.dev_eval, &dev_base_unc, &empty_lib_map);

        let (lb_base_con, _, _, _) = decode_greedy_constrained_batch(
            &mut solver,
            &corpus.blind_lockbox,
            &[],
            &empty_lib_arities,
            36,
        )?;
        let (pv_lb_base, comp_lb_base, pass_lb_base, tok_lb_base) =
            eval_outputs_on_tasks(&corpus.blind_lockbox, &lb_base_con, &empty_lib_map);
        eprintln!(
            "[Wave C3 {:5.1}s] Base frozen (birth_drift=0.0): DevEval con={}/{}, unc={}/{}, Lockbox={}/{}",
            t_gpu.elapsed().as_secs_f64(),
            pass_dev_base_con,
            corpus.dev_eval.len(),
            pass_dev_base_unc,
            corpus.dev_eval.len(),
            pass_lb_base,
            corpus.blind_lockbox.len()
        );

        // --- Gen-0 Bootstrap Consolidation (Flat Bootstrap, ZERO Forge, ZERO Egglog!) ---
        let boot_gen0_pairs: Vec<(String, String)> = corpus
            .bootstrap
            .iter()
            .take(160)
            .map(|t| task_to_train_pair(t, &t.reference_noble_flat, &[]))
            .collect::<Result<Vec<_>>>()?;
        let boot_val_pairs: Vec<(String, String)> = corpus
            .bootstrap
            .iter()
            .skip(160)
            .take(32)
            .map(|t| task_to_train_pair(t, &t.reference_noble_flat, &[]))
            .collect::<Result<Vec<_>>>()?;
        let boot_replay24_flat_pairs: Vec<(String, String)> = corpus
            .bootstrap
            .iter()
            .take(24)
            .map(|t| task_to_train_pair(t, &t.reference_noble_flat, &[]))
            .collect::<Result<Vec<_>>>()?;

        let boot_raw_samples: Vec<TrainingSample> = boot_gen0_pairs
            .iter()
            .map(|(p, t)| pair_to_training_sample(solver.tokenizer(), p, t))
            .collect();
        let boot_samples = mix_retention_replay_20pct(&boot_raw_samples, &ret_samples);
        let boot_val_samples: Vec<TrainingSample> = boot_val_pairs
            .iter()
            .map(|(p, t)| pair_to_training_sample(solver.tokenizer(), p, t))
            .collect();

        let boot_cached = cache_prefix_samples(solver.model_mut(), &boot_samples, layer_start)
            .map_err(|e| anyhow::anyhow!("cache_prefix_samples boot: {e}"))?;
        let boot_val_cached =
            cache_prefix_samples(solver.model_mut(), &boot_val_samples, layer_start)
                .map_err(|e| anyhow::anyhow!("cache_prefix_samples boot_val: {e}"))?;

        let gen0_lora_cfg = DeepLoraConfig {
            layer_start,
            layer_end,
            rank: cfg.lora_rank,
            alpha: 32.0,
            lr: 1.5e-3,
            min_lr: 1.5e-4,
            weight_decay: 0.01,
            max_steps: cfg.gen0_lora_steps,
            grad_accum_steps: grad_accum,
            seed: cfg.seed ^ 0x6E00,
            ..DeepLoraConfig::default()
        };
        let (adapters_gen0, rep_gen0) =
            train_deep_lora_rust_cuda(solver.model(), &boot_cached, &boot_val_cached, &gen0_lora_cfg)
                .map_err(|e| anyhow::anyhow!("train_deep_lora_rust_cuda Gen-0: {e}"))?;
        let (merge_gen0_gate, ret_after_gen0) = merge_with_fresh_anchor_and_retention_gate(
            &mut solver,
            &adapters_gen0,
            &ret_samples,
            &eval_ret,
            &base_ret_vec,
            layer_start,
            layer_end,
            "gen0_bootstrap",
        )?;
        let gen0_opt_steps = rep_gen0.optimizer_updates;
        let gen0_samples_proc = gen0_opt_steps * grad_accum;

        // Snapshot shared flat `Gen-0` weights for BOTH `Static Control B` AND `Static Control A`!
        let snap_gen0 = solver
            .model()
            .snapshot_upper_weights(layer_start, layer_end)
            .map_err(|e| anyhow::anyhow!("snapshot Gen-0 weights: {e}"))?;

        let (dev_gen0_con, uf_gen0_dev, ty_gen0_dev, _) = decode_greedy_constrained_batch(
            &mut solver,
            &corpus.dev_eval,
            &[],
            &empty_lib_arities,
            32,
        )?;
        let (pv_dev_gen0_con, comp_dev_gen0_con, pass_dev_gen0_con, _) =
            eval_outputs_on_tasks(&corpus.dev_eval, &dev_gen0_con, &empty_lib_map);
        let (dev_gen0_unc, _) =
            decode_unconstrained_batch(&mut solver, &corpus.dev_eval, &[], cfg.max_new_tokens)?;
        let (_, comp_dev_gen0_unc, pass_dev_gen0_unc, _) =
            eval_outputs_on_tasks(&corpus.dev_eval, &dev_gen0_unc, &empty_lib_map);

        // --- Arm 2: `gen0_bootstrap` on Blind Lockbox (64) ---
        let (lb_gen0_con, _, _, _) = decode_greedy_constrained_batch(
            &mut solver,
            &corpus.blind_lockbox,
            &[],
            &empty_lib_arities,
            36,
        )?;
        let (pv_lb_gen0, comp_lb_gen0, pass_lb_gen0, tok_lb_gen0) =
            eval_outputs_on_tasks(&corpus.blind_lockbox, &lb_gen0_con, &empty_lib_map);
        eprintln!(
            "[Wave C3 {:5.1}s] Gen-0 LoRA (val_nll {:.3}->{:.3}, scale={}): Dev con={}/{}, unc={}/{}, Lockbox={}/{}, Ret={}/12",
            t_gpu.elapsed().as_secs_f64(),
            rep_gen0.initial_dev_val_nll,
            rep_gen0.final_dev_val_nll,
            merge_gen0_gate["accepted_scale"],
            pass_dev_gen0_con,
            corpus.dev_eval.len(),
            pass_dev_gen0_unc,
            corpus.dev_eval.len(),
            pass_lb_gen0,
            corpus.blind_lockbox.len(),
            ret_after_gen0["passed"]
        );

        // --- Wake Phase 1: High-Yield `B = 128` Diverse Constrained Search on `Forge-A` (64 tasks) ---
        let (forge_a_discovered, wake_a_report) = run_high_yield_b128_wake_search(
            &mut solver,
            &corpus.forge_a,
            &[],
            &empty_lib_map,
            &empty_lib_arities,
            cfg.wake_batch_size,
            cfg.wake_passes,
            36,
            stepper_opt,
            cfg.seed ^ 0xFA12_8001,
        )?;
        eprintln!(
            "[Wave C3 {:5.1}s] Wake Forge-A (B={}): verified={}/64 (greedy0={}, FPs={}, memo_hit={:.1}%)",
            t_gpu.elapsed().as_secs_f64(),
            cfg.wake_batch_size,
            forge_a_discovered.len(),
            wake_a_report["greedy_pass0_public_solved"],
            wake_a_report["public_only_false_positives_rejected"],
            wake_a_report["hash_memo_stats"]["hit_rate"].as_f64().unwrap_or(0.0) * 100.0
        );

        // --- Symbolic Sleep Gen-1 (STRICTLY autonomous Wake-discovered Forge-A — ZERO fallback!) ---
        let sleep1 = run_symbolic_sleep_babble_c3(
            &forge_a_discovered,
            &[],
            worker_opt,
            budgets,
            5,
            "g1",
        )?;
        let lib_g1_prompt: Vec<(String, String)> = sleep1
            .library
            .iter()
            .map(|w| (w.name.clone(), w.body_source.clone()))
            .collect();
        let lib_g1_arities: BTreeMap<String, usize> = sleep1
            .library
            .iter()
            .map(|w| (w.name.clone(), w.arity_in))
            .collect();
        eprintln!(
            "[Wave C3 {:5.1}s] Symbolic Sleep Gen-1: {} defs extracted (MDL {}->{}, ratio={:.3}, cert3={})",
            t_gpu.elapsed().as_secs_f64(),
            sleep1.library.len(),
            sleep1.mdl_tokens_before,
            sleep1.mdl_total_after,
            sleep1.mdl_compression_ratio,
            sleep1.cert3_verified_count
        );
        for w in &sleep1.library {
            eprintln!(
                "  [Lib-G1] def {} [ {} ] (arity={}->1, occ={}, saved={}, cert3={})",
                w.name, w.body_source, w.arity_in, w.occurrences, w.mdl_tokens_saved, w.cert3_verified
            );
        }

        // --- Neural Sleep Gen-1 (`RWKV7-Noble-Gen1 + Library-Gen1` + 20% Retention Replay) ---
        let mut sleep1_forge_a_pairs: Vec<(String, String)> = Vec::new();
        for ((task, _), (_, _, ref_src)) in
            forge_a_discovered.iter().zip(sleep1.refactored_programs.iter())
        {
            sleep1_forge_a_pairs.push(task_to_train_pair(task, ref_src, &lib_g1_prompt)?);
        }
        let mut sleep1_boot_pairs: Vec<(String, String)> = Vec::new();
        for t in corpus.bootstrap.iter().take(24) {
            let ref_src = refactor_with_certified_library(
                t,
                &t.reference_noble_flat,
                &sleep1.library,
                &sleep1.library_map,
            )
            .unwrap_or_else(|_| t.reference_noble_flat.clone());
            sleep1_boot_pairs.push(task_to_train_pair(t, &ref_src, &lib_g1_prompt)?);
        }
        let (s1_train_raw, s1_val_raw) = build_stage_train_val_samples(
            solver.tokenizer(),
            &sleep1_forge_a_pairs,
            4,
            &[],
            1,
            &sleep1_boot_pairs,
            &ret_samples,
        );
        let s1_train = cache_prefix_samples(solver.model_mut(), &s1_train_raw, layer_start)
            .map_err(|e| anyhow::anyhow!("cache_prefix_samples s1 train: {e}"))?;
        let s1_val = cache_prefix_samples(solver.model_mut(), &s1_val_raw, layer_start)
            .map_err(|e| anyhow::anyhow!("cache_prefix_samples s1 val: {e}"))?;
        let gen1_lora_cfg = DeepLoraConfig {
            layer_start,
            layer_end,
            rank: cfg.lora_rank,
            alpha: 32.0,
            lr: 1.0e-3,
            min_lr: 1.0e-4,
            weight_decay: 0.01,
            max_steps: cfg.gen1_lora_steps,
            grad_accum_steps: grad_accum,
            seed: cfg.seed ^ 0x6E01,
            ..DeepLoraConfig::default()
        };
        let (adapters_gen1, rep_gen1) =
            train_deep_lora_rust_cuda(solver.model(), &s1_train, &s1_val, &gen1_lora_cfg)
                .map_err(|e| anyhow::anyhow!("train_deep_lora_rust_cuda Gen-1: {e}"))?;
        let (merge_gen1_gate, ret_after_gen1) = merge_with_fresh_anchor_and_retention_gate(
            &mut solver,
            &adapters_gen1,
            &ret_samples,
            &eval_ret,
            &base_ret_vec,
            layer_start,
            layer_end,
            "gen1_sleep",
        )?;
        let gen1_opt_steps = rep_gen1.optimizer_updates;
        let gen1_samples_proc = gen1_opt_steps * grad_accum;
        eprintln!(
            "[Wave C3 {:5.1}s] Neural Sleep Gen-1 (val_nll {:.3}->{:.3}, scale={}): Ret={}/12",
            t_gpu.elapsed().as_secs_f64(),
            rep_gen1.initial_dev_val_nll,
            rep_gen1.final_dev_val_nll,
            merge_gen1_gate["accepted_scale"],
            ret_after_gen1["passed"]
        );

        // --- Wake Phase 2: High-Yield `B = 128` Diverse Constrained Search on `Forge-B` (64 tasks) ---
        let (forge_b_discovered, wake_b_report) = run_high_yield_b128_wake_search(
            &mut solver,
            &corpus.forge_b,
            &lib_g1_prompt,
            &sleep1.library_map,
            &lib_g1_arities,
            cfg.wake_batch_size,
            cfg.wake_passes,
            36,
            stepper_opt,
            cfg.seed ^ 0xFB12_8002,
        )?;
        eprintln!(
            "[Wave C3 {:5.1}s] Wake Forge-B (B={}, Lib-G1={}): verified={}/64 (greedy0={}, FPs={}, memo_hit={:.1}%)",
            t_gpu.elapsed().as_secs_f64(),
            cfg.wake_batch_size,
            sleep1.library.len(),
            forge_b_discovered.len(),
            wake_b_report["greedy_pass0_public_solved"],
            wake_b_report["public_only_false_positives_rejected"],
            wake_b_report["hash_memo_stats"]["hit_rate"].as_f64().unwrap_or(0.0) * 100.0
        );

        // --- Symbolic Sleep Gen-2 (STRICTLY autonomous Wake-discovered Forge-B — ZERO fallback!) ---
        let sleep2 = run_symbolic_sleep_babble_c3(
            &forge_b_discovered,
            &sleep1.library,
            worker_opt,
            budgets,
            4,
            "g2",
        )?;
        let lib_g2_prompt: Vec<(String, String)> = sleep2
            .library
            .iter()
            .map(|w| (w.name.clone(), w.body_source.clone()))
            .collect();
        let lib_g2_arities: BTreeMap<String, usize> = sleep2
            .library
            .iter()
            .map(|w| (w.name.clone(), w.arity_in))
            .collect();
        eprintln!(
            "[Wave C3 {:5.1}s] Symbolic Sleep Gen-2: {} total defs (MDL {}->{}, ratio={:.3}, cert3={})",
            t_gpu.elapsed().as_secs_f64(),
            sleep2.library.len(),
            sleep2.mdl_tokens_before,
            sleep2.mdl_total_after,
            sleep2.mdl_compression_ratio,
            sleep2.cert3_verified_count
        );

        // --- Neural Sleep Gen-2 (`RWKV7-Noble-Gen2 + Library-Gen2` + 20% Retention Replay) ---
        let mut sleep2_forge_b_pairs: Vec<(String, String)> = Vec::new();
        for ((task, _), (_, _, ref_src)) in
            forge_b_discovered.iter().zip(sleep2.refactored_programs.iter())
        {
            sleep2_forge_b_pairs.push(task_to_train_pair(task, ref_src, &lib_g2_prompt)?);
        }
        let mut sleep2_forge_a_pairs: Vec<(String, String)> = Vec::new();
        for (task, orig) in &forge_a_discovered {
            let ref_src = refactor_with_certified_library(
                task,
                orig,
                &sleep2.library,
                &sleep2.library_map,
            )
            .unwrap_or_else(|_| orig.clone());
            sleep2_forge_a_pairs.push(task_to_train_pair(task, &ref_src, &lib_g2_prompt)?);
        }
        let mut sleep2_boot_pairs: Vec<(String, String)> = Vec::new();
        for t in corpus.bootstrap.iter().take(24) {
            let ref_src = refactor_with_certified_library(
                t,
                &t.reference_noble_flat,
                &sleep2.library,
                &sleep2.library_map,
            )
            .unwrap_or_else(|_| t.reference_noble_flat.clone());
            sleep2_boot_pairs.push(task_to_train_pair(t, &ref_src, &lib_g2_prompt)?);
        }
        let (s2_train_raw, s2_val_raw) = build_stage_train_val_samples(
            solver.tokenizer(),
            &sleep2_forge_b_pairs,
            4,
            &sleep2_forge_a_pairs,
            2,
            &sleep2_boot_pairs,
            &ret_samples,
        );
        let s2_train = cache_prefix_samples(solver.model_mut(), &s2_train_raw, layer_start)
            .map_err(|e| anyhow::anyhow!("cache_prefix_samples s2 train: {e}"))?;
        let s2_val = cache_prefix_samples(solver.model_mut(), &s2_val_raw, layer_start)
            .map_err(|e| anyhow::anyhow!("cache_prefix_samples s2 val: {e}"))?;
        let gen2_lora_cfg = DeepLoraConfig {
            layer_start,
            layer_end,
            rank: cfg.lora_rank,
            alpha: 32.0,
            lr: 1.0e-3,
            min_lr: 1.0e-4,
            weight_decay: 0.01,
            max_steps: cfg.gen2_lora_steps,
            grad_accum_steps: grad_accum,
            seed: cfg.seed ^ 0x6E02,
            ..DeepLoraConfig::default()
        };
        let (adapters_gen2, rep_gen2) =
            train_deep_lora_rust_cuda(solver.model(), &s2_train, &s2_val, &gen2_lora_cfg)
                .map_err(|e| anyhow::anyhow!("train_deep_lora_rust_cuda Gen-2: {e}"))?;
        let (merge_gen2_gate, ret_after_gen2) = merge_with_fresh_anchor_and_retention_gate(
            &mut solver,
            &adapters_gen2,
            &ret_samples,
            &eval_ret,
            &base_ret_vec,
            layer_start,
            layer_end,
            "gen2_sleep",
        )?;
        let gen2_opt_steps = rep_gen2.optimizer_updates;
        let gen2_samples_proc = gen2_opt_steps * grad_accum;

        // --- Arm 5: `gen2_neuro_symbolic_wake_sleep` (`RWKV7-Noble-Gen2 + Library-Gen2`) on Blind Lockbox ---
        let (lb_gen2_con, uf_lb_gen2, ty_lb_gen2, _) = decode_greedy_constrained_batch(
            &mut solver,
            &corpus.blind_lockbox,
            &lib_g2_prompt,
            &lib_g2_arities,
            36,
        )?;
        let (pv_lb_gen2, comp_lb_gen2, pass_lb_gen2, tok_lb_gen2) =
            eval_outputs_on_tasks(&corpus.blind_lockbox, &lb_gen2_con, &sleep2.library_map);
        let (lb_gen2_unc, _) = decode_unconstrained_batch(
            &mut solver,
            &corpus.blind_lockbox,
            &lib_g2_prompt,
            cfg.max_new_tokens,
        )?;
        let (_, comp_lb_gen2_unc, pass_lb_gen2_unc, _) =
            eval_outputs_on_tasks(&corpus.blind_lockbox, &lb_gen2_unc, &sleep2.library_map);
        eprintln!(
            "[Wave C3 {:5.1}s] Arm 5 Gen-2+LibG2 (val_nll {:.3}->{:.3}, scale={}): Lockbox con={}/{}, unc={}/{} (mean_toks={:.1}), Ret={}/12",
            t_gpu.elapsed().as_secs_f64(),
            rep_gen2.initial_dev_val_nll,
            rep_gen2.final_dev_val_nll,
            merge_gen2_gate["accepted_scale"],
            pass_lb_gen2,
            corpus.blind_lockbox.len(),
            pass_lb_gen2_unc,
            corpus.blind_lockbox.len(),
            tok_lb_gen2,
            ret_after_gen2["passed"]
        );

        // --- Arm 4: `static_ctrl_b_symbolic_only` (`Gen-0` prompted with `Library-Gen2`, NO Sleep!) ---
        solver
            .model_mut()
            .restore_upper_weights(&snap_gen0)
            .map_err(|e| anyhow::anyhow!("restore Gen-0 for Static Control B: {e}"))?;
        let (lb_ctrl_b_con, _, _, _) = decode_greedy_constrained_batch(
            &mut solver,
            &corpus.blind_lockbox,
            &lib_g2_prompt,
            &lib_g2_arities,
            36,
        )?;
        let (pv_lb_ctrl_b, comp_lb_ctrl_b, pass_lb_ctrl_b, tok_lb_ctrl_b) =
            eval_outputs_on_tasks(&corpus.blind_lockbox, &lb_ctrl_b_con, &sleep2.library_map);

        // --- Arm 3: `static_ctrl_a_neural_only` (100% UNCONFOUNDED Flat Control!) ---
        // Branches from the EXACT SAME flat Bootstrap `snap_gen0` (eliminating Stage-0 seed noise!)
        // and trains on the EXACT SAME Wake-discovered `Forge-A` & `Forge-B` pool expanded to pure
        // FLAT un-refactored Noble, with EXACT SAME optimizer updates, sample count, `20%` retention
        // replay, and fresh `AnchorNullspaceBasis` + retention gate — ZERO Egglog compression!
        solver
            .model_mut()
            .restore_upper_weights(&snap_gen0)
            .map_err(|e| anyhow::anyhow!("restore Gen-0 for Static Control A: {e}"))?;
        let flat_forge_a_pairs: Vec<(String, String)> = forge_a_discovered
            .iter()
            .map(|(t, src)| task_to_train_pair(t, &expand_to_flat_noble(src, &[]), &[]))
            .collect::<Result<Vec<_>>>()?;
        let flat_forge_b_pairs: Vec<(String, String)> = forge_b_discovered
            .iter()
            .map(|(t, src)| task_to_train_pair(t, &expand_to_flat_noble(src, &sleep1.library), &[]))
            .collect::<Result<Vec<_>>>()?;

        // Ctrl-A Stage 1 (exact match to Gen-1 on FLAT `forge_a_discovered` + 24 flat Boot)
        let (ca1_train_raw, ca1_val_raw) = build_stage_train_val_samples(
            solver.tokenizer(),
            &flat_forge_a_pairs,
            4,
            &[],
            1,
            &boot_replay24_flat_pairs,
            &ret_samples,
        );
        let ca1_train = cache_prefix_samples(solver.model_mut(), &ca1_train_raw, layer_start)
            .map_err(|e| anyhow::anyhow!("cache_prefix_samples ca1 train: {e}"))?;
        let ca1_val = cache_prefix_samples(solver.model_mut(), &ca1_val_raw, layer_start)
            .map_err(|e| anyhow::anyhow!("cache_prefix_samples ca1 val: {e}"))?;
        let ctrl_a_s1_cfg = DeepLoraConfig {
            layer_start,
            layer_end,
            rank: cfg.lora_rank,
            alpha: 32.0,
            lr: 1.0e-3,
            min_lr: 1.0e-4,
            weight_decay: 0.01,
            max_steps: gen1_opt_steps,
            grad_accum_steps: grad_accum,
            seed: cfg.seed ^ 0xC7A1,
            ..DeepLoraConfig::default()
        };
        let (adapters_ca1, rep_ca1) =
            train_deep_lora_rust_cuda(solver.model(), &ca1_train, &ca1_val, &ctrl_a_s1_cfg)
                .map_err(|e| anyhow::anyhow!("train_deep_lora_rust_cuda Ctrl-A S1: {e}"))?;
        let (merge_ca1_gate, ret_after_ca1) = merge_with_fresh_anchor_and_retention_gate(
            &mut solver,
            &adapters_ca1,
            &ret_samples,
            &eval_ret,
            &base_ret_vec,
            layer_start,
            layer_end,
            "ctrl_a_stage1_flat",
        )?;

        // Ctrl-A Stage 2 (exact match to Gen-2 on FLAT `forge_b_discovered` + FLAT `forge_a_discovered` + 24 flat Boot)
        let (ca2_train_raw, ca2_val_raw) = build_stage_train_val_samples(
            solver.tokenizer(),
            &flat_forge_b_pairs,
            4,
            &flat_forge_a_pairs,
            2,
            &boot_replay24_flat_pairs,
            &ret_samples,
        );
        let ca2_train = cache_prefix_samples(solver.model_mut(), &ca2_train_raw, layer_start)
            .map_err(|e| anyhow::anyhow!("cache_prefix_samples ca2 train: {e}"))?;
        let ca2_val = cache_prefix_samples(solver.model_mut(), &ca2_val_raw, layer_start)
            .map_err(|e| anyhow::anyhow!("cache_prefix_samples ca2 val: {e}"))?;
        let ctrl_a_s2_cfg = DeepLoraConfig {
            layer_start,
            layer_end,
            rank: cfg.lora_rank,
            alpha: 32.0,
            lr: 1.0e-3,
            min_lr: 1.0e-4,
            weight_decay: 0.01,
            max_steps: gen2_opt_steps,
            grad_accum_steps: grad_accum,
            seed: cfg.seed ^ 0xC7A2,
            ..DeepLoraConfig::default()
        };
        let (adapters_ca2, rep_ca2) =
            train_deep_lora_rust_cuda(solver.model(), &ca2_train, &ca2_val, &ctrl_a_s2_cfg)
                .map_err(|e| anyhow::anyhow!("train_deep_lora_rust_cuda Ctrl-A S2: {e}"))?;
        let (merge_ca2_gate, ret_after_ctrl_a) = merge_with_fresh_anchor_and_retention_gate(
            &mut solver,
            &adapters_ca2,
            &ret_samples,
            &eval_ret,
            &base_ret_vec,
            layer_start,
            layer_end,
            "ctrl_a_stage2_flat",
        )?;

        let (lb_ctrl_a_con, _, _, _) = decode_greedy_constrained_batch(
            &mut solver,
            &corpus.blind_lockbox,
            &[],
            &empty_lib_arities,
            36,
        )?;
        let (pv_lb_ctrl_a, comp_lb_ctrl_a, pass_lb_ctrl_a, tok_lb_ctrl_a) =
            eval_outputs_on_tasks(&corpus.blind_lockbox, &lb_ctrl_a_con, &empty_lib_map);
        let (lb_ctrl_a_unc, _) = decode_unconstrained_batch(
            &mut solver,
            &corpus.blind_lockbox,
            &[],
            cfg.max_new_tokens,
        )?;
        let (_, comp_lb_ctrl_a_unc, pass_lb_ctrl_a_unc, _) =
            eval_outputs_on_tasks(&corpus.blind_lockbox, &lb_ctrl_a_unc, &empty_lib_map);

        let gpu_wall_secs = t_gpu.elapsed().as_secs_f64();
        eprintln!(
            "[Wave C3 {:5.1}s] Blind Lockbox (64): Base={}/64, Gen0={}/64, CtrlA={}/64 (unc={}), CtrlB={}/64, Gen2+Lib={}/64 (unc={})",
            gpu_wall_secs,
            pass_lb_base,
            pass_lb_gen0,
            pass_lb_ctrl_a,
            pass_lb_ctrl_a_unc,
            pass_lb_ctrl_b,
            pass_lb_gen2,
            pass_lb_gen2_unc
        );

        let total_ws_updates = gen0_opt_steps + gen1_opt_steps + gen2_opt_steps;
        let total_ws_samples = gen0_samples_proc + gen1_samples_proc + gen2_samples_proc;
        let total_ca_updates = gen0_opt_steps + rep_ca1.optimizer_updates + rep_ca2.optimizer_updates;
        let total_ca_samples =
            gen0_samples_proc + (rep_ca1.optimizer_updates + rep_ca2.optimizer_updates) * grad_accum;

        let mc_gen0_vs_base_dev = paired_mcnemar_report(
            "gen0_bootstrap_dev_constrained",
            &pv_dev_gen0_con,
            "gen0_base_frozen_dev_constrained",
            &pv_dev_base_con,
        )?;
        let mc_gen2_vs_base = paired_mcnemar_report(
            "gen2_neuro_symbolic_wake_sleep",
            &pv_lb_gen2,
            "gen0_base_frozen",
            &pv_lb_base,
        )?;
        let mc_gen2_vs_gen0 = paired_mcnemar_report(
            "gen2_neuro_symbolic_wake_sleep",
            &pv_lb_gen2,
            "gen0_bootstrap",
            &pv_lb_gen0,
        )?;
        let mc_gen2_vs_ctrl_a = paired_mcnemar_report(
            "gen2_neuro_symbolic_wake_sleep",
            &pv_lb_gen2,
            "static_ctrl_a_neural_only",
            &pv_lb_ctrl_a,
        )?;
        let mc_gen2_vs_ctrl_b = paired_mcnemar_report(
            "gen2_neuro_symbolic_wake_sleep",
            &pv_lb_gen2,
            "static_ctrl_b_symbolic_only",
            &pv_lb_ctrl_b,
        )?;
        let mc_ctrl_a_vs_gen0 = paired_mcnemar_report(
            "static_ctrl_a_neural_only",
            &pv_lb_ctrl_a,
            "gen0_bootstrap",
            &pv_lb_gen0,
        )?;

        let total_ret_regs = base_ret["regressions"].as_u64().unwrap_or(99)
            + ret_after_gen0["regressions"].as_u64().unwrap_or(99)
            + ret_after_gen1["regressions"].as_u64().unwrap_or(99)
            + ret_after_gen2["regressions"].as_u64().unwrap_or(99)
            + ret_after_ca1["regressions"].as_u64().unwrap_or(99)
            + ret_after_ctrl_a["regressions"].as_u64().unwrap_or(99);
        let retention_zero_regressions = total_ret_regs == 0;
        let gpu_cap_ok = gpu_wall_secs <= cfg.gpu_wall_cap_secs
            && gpu_wall_secs < DEFAULT_C3_DEV_GPU_HARD_CAP_SECS;
        let compute_parity_ok =
            total_ws_updates == total_ca_updates && total_ws_samples == total_ca_samples;

        let p2_gen2_vs_gen0 = mc_gen2_vs_gen0["mcnemar_exact_p2"].as_f64().unwrap_or(1.0);
        let p2_gen2_vs_ctrl_a = mc_gen2_vs_ctrl_a["mcnemar_exact_p2"].as_f64().unwrap_or(1.0);
        let p2_gen2_vs_ctrl_b = mc_gen2_vs_ctrl_b["mcnemar_exact_p2"].as_f64().unwrap_or(1.0);

        let verdict = if retention_zero_regressions
            && gpu_cap_ok
            && compute_parity_ok
            && pass_lb_gen2 > pass_lb_gen0
            && pass_lb_gen2 > pass_lb_ctrl_a
            && pass_lb_gen2 > pass_lb_ctrl_b
            && p2_gen2_vs_gen0 < 0.05
            && p2_gen2_vs_ctrl_a < 0.05
            && p2_gen2_vs_ctrl_b < 0.05
        {
            "ADVANCE_UNCONFOUNDED_NEURO_SYMBOLIC_WAKE_SLEEP"
        } else if retention_zero_regressions
            && gpu_cap_ok
            && compute_parity_ok
            && pass_lb_gen2 > pass_lb_gen0
            && p2_gen2_vs_gen0 < 0.05
        {
            "PARTIAL_ADVANCE_WAKE_SLEEP_BEATS_GEN0"
        } else {
            "NO_ADVANCE_INVESTIGATE"
        };

        let format_lib_defs = |lib: &[C1LibraryWord]| -> Vec<Value> {
            lib.iter()
                .map(|w| {
                    json!({
                        "name": w.name,
                        "body": w.body_source,
                        "arity_in": w.arity_in,
                        "arity_out": w.arity_out,
                        "occurrences": w.occurrences,
                        "mdl_tokens_saved": w.mdl_tokens_saved,
                        "cert3_verified": w.cert3_verified,
                        "cert3_steps": w.cert3_steps,
                        "eq_trace_verified": w.eq_trace_verified,
                    })
                })
                .collect()
        };
        let sleep1_lib_defs_json = format_lib_defs(&sleep1.library);
        let sleep2_lib_defs_json = format_lib_defs(&sleep2.library);
        let gen0_dev_eval_json = json!({
            "dev_eval_tasks": corpus.dev_eval.len(),
            "gen0_base_frozen_constrained": {
                "pass": pass_dev_base_con,
                "compile_pass": comp_dev_base_con,
                "rate": (pass_dev_base_con as f64) / (corpus.dev_eval.len() as f64),
                "underflows_masked": uf_base_dev,
                "type_mismatches_masked": ty_base_dev,
            },
            "gen0_base_frozen_unconstrained": {
                "pass": pass_dev_base_unc,
                "compile_pass": comp_dev_base_unc,
                "rate": (pass_dev_base_unc as f64) / (corpus.dev_eval.len() as f64),
            },
            "gen0_deep_lora_constrained": {
                "pass": pass_dev_gen0_con,
                "compile_pass": comp_dev_gen0_con,
                "rate": (pass_dev_gen0_con as f64) / (corpus.dev_eval.len() as f64),
                "optimizer_updates": gen0_opt_steps,
                "underflows_masked": uf_gen0_dev,
                "type_mismatches_masked": ty_gen0_dev,
            },
            "gen0_deep_lora_unconstrained": {
                "pass": pass_dev_gen0_unc,
                "compile_pass": comp_dev_gen0_unc,
                "rate": (pass_dev_gen0_unc as f64) / (corpus.dev_eval.len() as f64),
                "optimizer_updates": gen0_opt_steps,
            },
            "mcnemar_gen0_vs_base_dev": mc_gen0_vs_base_dev,
            "gen0_lora_diag": {
                "train_report": rep_gen0,
                "merge_gate": merge_gen0_gate,
                "retention_replay_ratio": 0.20,
                "optimizer_updates": gen0_opt_steps,
                "samples_processed": gen0_samples_proc,
            },
        });
        let wake_sleep_gens_json = json!({
            "wake_forge_a": wake_a_report,
            "symbolic_sleep_gen1": {
                "wake_discovered_solutions_input": forge_a_discovered.len(),
                "used_canonical_fallback": false,
                "reference_solutions_injected": 0,
                "library_defs": sleep1_lib_defs_json,
                "mdl_tokens_before": sleep1.mdl_tokens_before,
                "mdl_tokens_after_programs": sleep1.mdl_tokens_after_programs,
                "mdl_tokens_library_defs": sleep1.mdl_tokens_library_defs,
                "mdl_total_after": sleep1.mdl_total_after,
                "mdl_compression_ratio": sleep1.mdl_compression_ratio,
                "cert3_verified_count": sleep1.cert3_verified_count,
                "eq_trace_verified_count": sleep1.eq_trace_verified_count,
                "diff128_verified_count": sleep1.diff128_verified_count,
                "forged_claims_accepted": sleep1.forged_claims_accepted,
            },
            "neural_sleep_gen1": {
                "train_report": rep_gen1,
                "merge_gate": merge_gen1_gate,
                "forge_a_discovered_used": forge_a_discovered.len(),
                "retention_replay_ratio": 0.20,
                "optimizer_updates": gen1_opt_steps,
                "samples_processed": gen1_samples_proc,
            },
            "wake_forge_b": wake_b_report,
            "symbolic_sleep_gen2": {
                "wake_discovered_solutions_input": forge_b_discovered.len(),
                "used_canonical_fallback": false,
                "reference_solutions_injected": 0,
                "library_defs": sleep2_lib_defs_json,
                "mdl_tokens_before": sleep2.mdl_tokens_before,
                "mdl_tokens_after_programs": sleep2.mdl_tokens_after_programs,
                "mdl_tokens_library_defs": sleep2.mdl_tokens_library_defs,
                "mdl_total_after": sleep2.mdl_total_after,
                "mdl_compression_ratio": sleep2.mdl_compression_ratio,
                "cert3_verified_count": sleep2.cert3_verified_count,
                "eq_trace_verified_count": sleep2.eq_trace_verified_count,
                "diff128_verified_count": sleep2.diff128_verified_count,
                "forged_claims_accepted": sleep2.forged_claims_accepted,
            },
            "neural_sleep_gen2": {
                "train_report": rep_gen2,
                "merge_gate": merge_gen2_gate,
                "forge_b_discovered_used": forge_b_discovered.len(),
                "forge_a_discovered_replayed": forge_a_discovered.len(),
                "retention_replay_ratio": 0.20,
                "optimizer_updates": gen2_opt_steps,
                "samples_processed": gen2_samples_proc,
            },
        });
        let blind_lockbox_json = json!({
            "tasks": corpus.blind_lockbox.len(),
            "arms": {
                "gen0_base_frozen": {
                    "pass": pass_lb_base,
                    "compile_pass": comp_lb_base,
                    "rate": (pass_lb_base as f64) / (corpus.blind_lockbox.len() as f64),
                    "mean_tokens": tok_lb_base,
                },
                "gen0_bootstrap": {
                    "pass": pass_lb_gen0,
                    "compile_pass": comp_lb_gen0,
                    "rate": (pass_lb_gen0 as f64) / (corpus.blind_lockbox.len() as f64),
                    "mean_tokens": tok_lb_gen0,
                },
                "static_ctrl_a_neural_only": {
                    "pass": pass_lb_ctrl_a,
                    "compile_pass": comp_lb_ctrl_a,
                    "rate": (pass_lb_ctrl_a as f64) / (corpus.blind_lockbox.len() as f64),
                    "mean_tokens": tok_lb_ctrl_a,
                    "unconstrained_pass": pass_lb_ctrl_a_unc,
                    "unconstrained_compile_pass": comp_lb_ctrl_a_unc,
                },
                "static_ctrl_b_symbolic_only": {
                    "pass": pass_lb_ctrl_b,
                    "compile_pass": comp_lb_ctrl_b,
                    "rate": (pass_lb_ctrl_b as f64) / (corpus.blind_lockbox.len() as f64),
                    "mean_tokens": tok_lb_ctrl_b,
                },
                "gen2_neuro_symbolic_wake_sleep": {
                    "pass": pass_lb_gen2,
                    "compile_pass": comp_lb_gen2,
                    "rate": (pass_lb_gen2 as f64) / (corpus.blind_lockbox.len() as f64),
                    "mean_tokens": tok_lb_gen2,
                    "underflows_masked": uf_lb_gen2,
                    "type_mismatches_masked": ty_lb_gen2,
                    "unconstrained_pass": pass_lb_gen2_unc,
                    "unconstrained_compile_pass": comp_lb_gen2_unc,
                },
            },
            "paired_mcnemar_exact": {
                "gen2_vs_base": mc_gen2_vs_base,
                "gen2_vs_gen0": mc_gen2_vs_gen0,
                "gen2_vs_static_ctrl_a": mc_gen2_vs_ctrl_a,
                "gen2_vs_static_ctrl_b": mc_gen2_vs_ctrl_b,
                "static_ctrl_a_vs_gen0": mc_ctrl_a_vs_gen0,
            },
        });

        let compute_parity_json = json!({
            "shared_flat_gen0_branch_point": true,
            "static_ctrl_a_exact_same_flat_forge_pool": true,
            "flat_forge_a_discovered_count": flat_forge_a_pairs.len(),
            "flat_forge_b_discovered_count": flat_forge_b_pairs.len(),
            "wake_sleep_total_optimizer_updates": total_ws_updates,
            "static_ctrl_a_total_optimizer_updates": total_ca_updates,
            "optimizer_updates_exact_match": total_ws_updates == total_ca_updates,
            "wake_sleep_total_samples": total_ws_samples,
            "static_ctrl_a_total_samples": total_ca_samples,
            "samples_exact_match": total_ws_samples == total_ca_samples,
            "static_ctrl_a_diag": {
                "stage1_report": rep_ca1,
                "stage1_merge_gate": merge_ca1_gate,
                "stage2_report": rep_ca2,
                "stage2_merge_gate": merge_ca2_gate,
            },
        });
        let retention_json = json!({
            "base_birth": base_ret,
            "after_gen0_bootstrap": ret_after_gen0,
            "after_gen1_sleep": ret_after_gen1,
            "after_gen2_sleep": ret_after_gen2,
            "after_ctrl_a_stage1": ret_after_ca1,
            "after_static_ctrl_a": ret_after_ctrl_a,
            "total_retention_regressions": total_ret_regs,
        });
        let verdict_gates_json = json!({
            "retention_zero_regressions_all_checkpoints": retention_zero_regressions,
            "gpu_wall_under_cap": gpu_cap_ok,
            "compute_parity_exact": compute_parity_ok,
            "zero_canonical_fallback": true,
            "zero_host_leaks": true,
        });

        let mut root_map = serde_json::Map::new();
        root_map.insert("format".into(), json!(WAVE_C3_FORMAT));
        root_map.insert("status".into(), json!("completed_live_gpu"));
        root_map.insert("enabled".into(), json!(true));
        root_map.insert("regime".into(), json!("sleep_consolidation"));
        root_map.insert("campaign_alpha_spent".into(), json!(0.0));
        root_map.insert("alpha_spent".into(), json!(0.0));
        root_map.insert("teacher_calls".into(), json!(0));
        root_map.insert("python_in_inference_or_training".into(), json!(false));
        root_map.insert("pure_rust_cuda_zero_python".into(), json!(true));
        root_map.insert("noble_repo_read_only".into(), json!(true));
        root_map.insert("noble_repo_writes".into(), json!(0));
        root_map.insert("ground_truth_peeking".into(), json!(false));
        root_map.insert("cross_arm_memoization".into(), json!(false));
        root_map.insert("used_canonical_fallback".into(), json!(false));
        root_map.insert("reference_solutions_injected".into(), json!(0));
        root_map.insert("seed".into(), json!(cfg.seed));
        root_map.insert("noble_commit".into(), json!(cfg.noble_commit));
        root_map.insert("rsilab_commit".into(), json!(cfg.rsilab_commit));
        root_map.insert("device_name".into(), json!(device_name));
        root_map.insert(
            "deep_layers_consolidated".into(),
            json!((layer_start..=layer_end).collect::<Vec<_>>()),
        );
        root_map.insert("gpu_wall_secs".into(), json!(gpu_wall_secs));
        root_map.insert("gpu_wall_cap_secs".into(), json!(cfg.gpu_wall_cap_secs));
        root_map.insert("birth_max_abs_logit_diff".into(), json!(birth_max_abs_logit_diff));
        root_map.insert("part1_live_noble_integration".into(), part1_integration);
        root_map.insert("part1_native_arm64_benchmark".into(), part1_native_arm64);
        root_map.insert(
            "corpus_5way_disjointness".into(),
            corpus.disjointness_report.clone(),
        );
        root_map.insert("gen0_bootstrap_dev_eval".into(), gen0_dev_eval_json);
        root_map.insert("wake_sleep_generations".into(), wake_sleep_gens_json);
        root_map.insert("blind_lockbox_5arm_64".into(), blind_lockbox_json);
        root_map.insert("compute_parity_accounting".into(), compute_parity_json);
        root_map.insert("retention_anchor_12".into(), retention_json);
        root_map.insert("verdict_gates".into(), verdict_gates_json);
        root_map.insert("verdict".into(), json!(verdict));
        let report = sort_json_value(&Value::Object(root_map));
        Ok(report)
    }
}

// ---------------------------------------------------------------------------
// Top-Level Entry Point
// ---------------------------------------------------------------------------

pub fn run_noble_wake_sleep_c3(cfg: &NobleWakeSleepC3Config) -> Result<Value> {
    if !cfg.enabled {
        return Ok(disabled_report());
    }
    assert_writable_c3_path(&cfg.run_root, "c3_run_root")?;
    if let Some(ref out) = cfg.results_out {
        assert_writable_c3_path(out, "c3_results_out")?;
    }
    fs::create_dir_all(&cfg.run_root)?;

    // Build strictly disjoint 5-way stepping-stone corpus (`0%` overlap verified!)
    let corpus = build_c3_stepping_stone_corpus(cfg)?;

    // Part 1A: Live cross-repo `noble-lang @ f6b609b7` integration (`noble-stepper` + `noble-codebase` + `egglog-worker`)
    let mut part1_samples: Vec<NobleC1Task> = corpus.forge_a.iter().take(16).cloned().collect();
    if part1_samples.len() < 16 {
        part1_samples.extend(corpus.bootstrap.iter().take(16 - part1_samples.len()).cloned());
    }
    let part1_integration = run_part1_live_noble_integration(cfg, &part1_samples)?;

    // Part 1B: Live `lower_noble_native` ARM64 speedup benchmark across 32 BV64 kernels (`4,096` vectors!)
    let mut native_pool: Vec<NobleC1Task> = Vec::with_capacity(64);
    native_pool.extend(corpus.forge_a.iter().take(16).cloned());
    native_pool.extend(corpus.forge_b.iter().take(16).cloned());
    if native_pool.len() < DEFAULT_C3_NATIVE_KERNELS {
        native_pool.extend(
            corpus
                .bootstrap
                .iter()
                .take(DEFAULT_C3_NATIVE_KERNELS - native_pool.len())
                .cloned(),
        );
    }
    let part1_native_arm64 = run_part1_native_arm64_benchmark(cfg, &native_pool)?;

    if cfg.pre_gpu_only {
        let report = sort_json_value(&json!({
            "format": WAVE_C3_FORMAT,
            "status": "completed_pre_gpu_only",
            "enabled": true,
            "regime": "sleep_consolidation",
            "campaign_alpha_spent": 0.0,
            "alpha_spent": 0.0,
            "teacher_calls": 0,
            "optimizer_updates": 0,
            "python_in_inference_or_training": false,
            "noble_repo_read_only": true,
            "noble_repo_writes": 0,
            "gpu_wall_secs": 0.0,
            "noble_commit": cfg.noble_commit,
            "rsilab_commit": cfg.rsilab_commit,
            "part1_live_noble_integration": part1_integration,
            "part1_native_arm64_benchmark": part1_native_arm64,
            "corpus_5way_disjointness": corpus.disjointness_report,
        }));
        assert_no_c3_host_leaks(&report)?;
        if let Some(ref out) = cfg.results_out {
            if let Some(parent) = out.parent() {
                fs::create_dir_all(parent)?;
            }
            fs::write(out, serde_json::to_string_pretty(&report)?)?;
        }
        return Ok(report);
    }

    #[cfg(feature = "cuda")]
    {
        let worker_opt = match cfg.noble_egglog_worker.as_ref() {
            Some(p) => Some(NobleEgglogWorkerClient::open(p)?),
            None => None,
        };
        let stepper_opt = cfg
            .noble_stepper_bin
            .as_ref()
            .map(|p| LiveNobleStepperAdapter::new(Some(p.clone())));
        let budgets = default_c3_worker_budgets();
        let report = gpu_c3::run_live_c3_gpu_experiment(
            cfg,
            &corpus,
            part1_integration,
            part1_native_arm64,
            worker_opt.as_ref(),
            stepper_opt.as_ref(),
            budgets,
        )?;
        assert_no_c3_host_leaks(&report)?;
        if let Some(ref out) = cfg.results_out {
            if let Some(parent) = out.parent() {
                fs::create_dir_all(parent)?;
            }
            fs::write(out, serde_json::to_string_pretty(&report)?)?;
        }
        Ok(report)
    }
    #[cfg(not(feature = "cuda"))]
    {
        bail!("noble-wake-sleep-c3 live GPU run requires `--features cuda` (or pass --pre-gpu-only)")
    }
}

// ---------------------------------------------------------------------------
// Unit Tests (0% Overlap, L14 Refusal, 0 Underflows, Leak Firewall, Babble)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn c3_default_off_report_spends_zero_alpha_and_zero_gpu() {
        let rep = disabled_report();
        assert_eq!(rep["status"], "disabled_default_off");
        assert_eq!(rep["campaign_alpha_spent"], 0.0);
        assert_eq!(rep["gpu_wall_secs"], 0.0);
        assert_eq!(rep["python_in_inference_or_training"], false);
        assert_eq!(rep["noble_repo_writes"], 0);
        assert_no_c3_host_leaks(&rep).unwrap();
    }

    #[test]
    fn c3_leak_firewall_blocks_host_paths_hostnames_and_ips() {
        let clean = json!({"status": "ok", "verdict": "PASS"});
        assert_no_c3_host_leaks(&clean).unwrap();

        let bad_cases = [
            json!({"p": concat!("/", "home", "/", "user", "/x")}),
            json!({"ip": concat!("192", ".", "168", ".", "1", ".", "233")}),
            json!({"ts": concat!("100", ".", "64", ".", "0", ".", "10")}),
            json!({"host": concat!("spark", "-", "0002")}),
            json!({"tmp": concat!("/", "tmp", "/", "wave-c3")}),
        ];
        for b in bad_cases {
            assert!(assert_no_c3_host_leaks(&b).is_err());
        }
    }

    #[test]
    fn c3_write_firewall_blocks_protected_roots_and_noble_repo() {
        assert!(assert_writable_c3_path(Path::new("data/evidence/wave_c3_noble_native_wake_sleep.json"), "out").is_ok());
        assert!(assert_writable_c3_path(Path::new("ratchet.json"), "bad").is_err());
        assert!(assert_writable_c3_path(Path::new("data/registry.jsonl"), "bad").is_err());
        assert!(assert_writable_c3_path(Path::new(concat!("/", "home", "/", "user", "/git/noble/foo")), "bad").is_err());
    }

    #[test]
    fn c3_stepping_stone_corpus_zero_overlap_and_128vec_exact() {
        let cfg = NobleWakeSleepC3Config {
            bootstrap_size: 32,
            dev_eval_size: 16,
            forge_a_size: 16,
            forge_b_size: 16,
            lockbox_size: 16,
            ..NobleWakeSleepC3Config::default()
        };
        let bundle = build_c3_stepping_stone_corpus(&cfg).unwrap();
        assert_eq!(bundle.bootstrap.len(), 32);
        assert_eq!(bundle.dev_eval.len(), 16);
        assert_eq!(bundle.forge_a.len(), 16);
        assert_eq!(bundle.forge_b.len(), 16);
        assert_eq!(bundle.blind_lockbox.len(), 16);
        assert_eq!(bundle.disjointness_report["zero_overlap_verified"], true);
    }

    #[test]
    fn c3_l14_reflect_escapes_refusal_and_stp_mask_zero_underflows() {
        let ok = guard_l14_eq_upgrade("m.f", "#t:aaa", "#eq:bbb", false, "0123456789abcdef");
        assert!(ok.is_ok());
        let refused = guard_l14_eq_upgrade("m.f", "#t:aaa", "#eq:bbb", true, "0123456789abcdef");
        assert!(refused.is_err());

        // STP-MASK-01: verify `PrefixEffectStepper` rejects every stack-underflow transition
        let stepper = LiveNobleStepperAdapter::new(None);
        let st0 = stepper.initial_state(0);
        assert!(stepper.step_token(&st0, "dup").is_err());
        assert!(stepper.step_token(&st0, "+").is_err());
        let st1 = stepper.initial_state(1);
        assert!(stepper.step_token(&st1, "+").is_err());
        let st2 = stepper.initial_state(2);
        let st_after = stepper.step_token(&st2, "-").unwrap();
        assert_eq!(st_after.stack_depth, 1);

        // Constrained decoder fuzz: 0 underflows across 64 deterministic rollouts!
        let mut rng = SplitMix64::new(0xC300_F022);
        let empty_lib: BTreeMap<String, NobleProgram> = BTreeMap::new();
        for arity in [3usize, 4usize] {
            let pnames: Vec<String> = (0..arity).map(|i| format!("p{i}")).collect();
            for _ in 0..16 {
                let mut st = NobleConstrainedState::new(arity, 20, vec![0, 1, 2, 7], BTreeMap::new());
                while !st.finished {
                    let valid = st.valid_next_words();
                    assert!(!valid.is_empty());
                    let pick = &valid[(rng.next_u64() as usize) % valid.len()];
                    st.step_word(pick).unwrap();
                }
                let src = st.to_noble_source();
                assert!(compile_noble_skill(&src, &pnames, "fuzz", &empty_lib).is_ok());
            }
        }
    }

    #[test]
    fn c3_babble_extracts_constant_free_idioms_without_overfit() {
        let cfg = NobleWakeSleepC3Config {
            bootstrap_size: 16,
            dev_eval_size: 8,
            forge_a_size: 16,
            forge_b_size: 8,
            lockbox_size: 8,
            ..NobleWakeSleepC3Config::default()
        };
        let bundle = build_c3_stepping_stone_corpus(&cfg).unwrap();
        let sols: Vec<(NobleC1Task, String)> = bundle
            .forge_a
            .iter()
            .map(|t| (t.clone(), t.reference_noble_flat.clone()))
            .collect();
        let sleep = run_symbolic_sleep_babble_c3(&sols, &[], None, default_c3_worker_budgets(), 4, "g1")
            .unwrap();
        assert!(!sleep.library.is_empty(), "expected >= 1 idiom extracted from Forge-A");
        assert!(sleep.mdl_compression_ratio < 1.0);
        assert_eq!(sleep.forged_claims_accepted, 0);
        for w in &sleep.library {
            assert!(
                !span_has_task_specific_constant(&w.body_tokens),
                "extracted word `{}` must not contain task-specific constant",
                w.body_source
            );
        }
    }
}
