#![forbid(unsafe_code)]

//! Sprint 12 Wave C2 (`godel-corpus-c2`): Pure-Rust 3-Tier `#t` / `#eq` Gödel Corpus Store +
//! Frozen Pre-Eval Merkle Snapshot Verifier + TCB Revision Manifest + `6,144`-Agent Swarm
//! Hash-Memoization Benchmark (100% Pure Rust, CPU-only, `gpu_wall_secs = 0.0`, `alpha_spent = 0.0`).
//!
//! Wires the clean pluggable `noble-lang` Spec §12 traits from `rsi_governance::godel_corpus`
//! ([`CanonicalRecipeCodec`], [`PrefixEffectStepper`], [`PortableProofVerifier`]) directly to
//! read-only `OnixResearch/noble-lang @ 8ade7e1f` (`tools/egglog-worker` `egglog 3.0.0`
//! `ngraph-cert/3`) and verifies:
//! 1. **Live `egglog 3.0.0` `ngraph-cert/3` Tier-0 Admission (`64/64` certified):**
//!    `16` Wave N1 Track-1/Track-2 extracted pure BV64 kernels + `12` Wave N2 representative BV64
//!    algebraic kernels + `24` H1-B constant-parameterized BV64 kernels + `12` synthetic BV64
//!    rule-coverage benchmarks (`64` total, `8,192` 64-bit boundary parity vectors, `0` mismatches).
//! 2. **`8/8` Adversarial Fail-Closed Tamper & Governance Rejections (`0` forged admitted):**
//!    Forged `ngraph-cert/3` claimed bits, unknown rule token, TCB manifest drift, cross-`#eq`
//!    semantic invariance violation, non-monotonic cost regression, Tier-1 single-use lockbox
//!    replay, Tier-1 weak exact stratified `p`-value + solo regression, and Tier-2 quarantine
//!    global-pull block + post-cutoff / lockbox Merkle anti-contamination catch.
//! 3. **Frozen Pre-Eval Merkle Snapshot + `6,144`-Agent Concurrent Swarm Hash-Memoization:**
//!    `6,144` concurrent `rayon` agents emitting `49,152` Noble sub-expressions (`8`/agent) drawn
//!    from the `64` certified BV64 kernels with agent-local `def` renaming and mixed unoptimized/
//!    optimized syntactic forms — proving exact bit-for-bit 64-bit checksum parity, live `#t`/`#eq`
//!    hit rate, measured CPU speedup vs unmemoized re-execution, and `49,152/49,152` clean Merkle
//!    snapshot anti-contamination audit.

use crate::backend::sort_json_value;
use crate::grow_consolidate::assert_no_host_local_paths;
use crate::hard_frontier_bench::build_h1b_tasks;
use crate::lisp_composition::LispTaskFamily;
use crate::looped_wsp::SplitMix64;
use crate::noble_egglog_cert::{
    AlgebraCertStep, Cert3Derivation, DEFAULT_N3_MAX_ENODES, DEFAULT_N3_MAX_ITERATIONS,
    DEFAULT_N3_MAX_STEPS, DEFAULT_N3_NOBLE_COMMIT, NGRAPH_CERT3_REVISION, NGRAPH_I64_PROFILE,
    NgraphCostModel, NgraphGraph, NgraphNode, NobleEgglogWorkerClient, WorkerBudgets,
    compute_dag_metrics, emit_noble_from_ngraph, eval_ngraph_i64, eval_noble_bv64_wrapping,
    logical_graph_digest, replay_and_verify_cert3,
};
use crate::noble_lang_bench::{
    NobleProgram, Track2Family, compile_noble_skill, generate_compiler_lab_128_vectors,
    reference_triplet_for_track1, reference_triplet_for_track2,
};
use crate::tts_synthesis::{BinOp as DslBinOp, Expr as DslExpr, Stmt as DslStmt, parse_dsl_ast};
use anyhow::{Context, Result, bail};
use chrono::Utc;
use rayon::prelude::*;
use rsi_governance::godel_corpus::{
    AntiContaminationAuditor, CanonicalRecipe, CanonicalRecipeCodec, CertificateKind,
    DEFAULT_CANONICAL_CODEC_VERSION, DefaultNoblePrefixStepper, DefaultNobleRecipeCodec,
    GodelAdmissionError, GodelCorpusStore, NamespaceName, PortableProofCertificate,
    PortableProofVerifier, PrefixEffectState, PrefixEffectStepper, ResolutionEvent,
    StackEffectSignature, SwarmHashMemoTable, TcbRevisionManifest, TermHash,
    Tier1StatisticalReceipt, Tier2QuarantineReceipt, VerifiedProofReceipt, sha256_hex,
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

// ---------------------------------------------------------------------------
// Wave C2 Constants, Config & Leak/Write-Path Firewalls
// ---------------------------------------------------------------------------

pub const GODEL_CORPUS_C2_FORMAT: &str = "rwkv-clm-godel-corpus-c2/1";
pub const DEFAULT_C2_EVIDENCE_OUT: &str = "data/evidence/wave_c2_godel_corpus_store.json";
pub const DEFAULT_C2_SEED: u64 = 20_261_129_912;
pub const DEFAULT_C2_SWARM_AGENTS: usize = 6_144;
pub const DEFAULT_C2_EMISSIONS_PER_AGENT: usize = 8;
pub const DEFAULT_C2_DIFF_VECTORS: usize = 128;
pub const DEFAULT_C2_NOBLE_COMMIT: &str = DEFAULT_N3_NOBLE_COMMIT;
pub const DEFAULT_C2_CUDA_KERNEL_REV: &str = "cpu-only-none";

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GodelCorpusC2Config {
    pub enabled: bool,
    pub evidence_out: PathBuf,
    /// Path to read-only pre-built `noble-egglog-worker` binary (`egglog 3.0.0`); CLI-only, never hardcoded.
    pub noble_egglog_worker: Option<PathBuf>,
    pub seed: u64,
    pub swarm_agents: usize,
    pub emissions_per_agent: usize,
    pub diff_vectors: usize,
    pub max_iterations: usize,
    pub max_enodes: usize,
    pub max_steps: usize,
    pub noble_commit: String,
    pub rsilab_commit: String,
    pub cuda_kernel_rev: String,
}

impl Default for GodelCorpusC2Config {
    fn default() -> Self {
        Self {
            enabled: false,
            evidence_out: PathBuf::from(DEFAULT_C2_EVIDENCE_OUT),
            noble_egglog_worker: None,
            seed: DEFAULT_C2_SEED,
            swarm_agents: DEFAULT_C2_SWARM_AGENTS,
            emissions_per_agent: DEFAULT_C2_EMISSIONS_PER_AGENT,
            diff_vectors: DEFAULT_C2_DIFF_VECTORS,
            max_iterations: DEFAULT_N3_MAX_ITERATIONS,
            max_enodes: DEFAULT_N3_MAX_ENODES,
            max_steps: DEFAULT_N3_MAX_STEPS,
            noble_commit: DEFAULT_C2_NOBLE_COMMIT.into(),
            rsilab_commit: "unpinned".into(),
            cuda_kernel_rev: DEFAULT_C2_CUDA_KERNEL_REV.into(),
        }
    }
}

pub fn disabled_report() -> Value {
    sort_json_value(&json!({
        "format": GODEL_CORPUS_C2_FORMAT,
        "status": "disabled_default_off",
        "enabled": false,
        "regime": "symbolic_godel_corpus_verification",
        "alpha_spent": 0.0,
        "gpu_wall_secs": 0.0,
        "teacher_calls": 0,
        "optimizer_updates": 0,
        "ground_truth_peeking": false,
        "noble_commit": DEFAULT_C2_NOBLE_COMMIT,
        "ngraph_cert_revision": NGRAPH_CERT3_REVISION,
    }))
}

pub fn assert_writable_c2_evidence_path(path: &Path, label: &str) -> Result<()> {
    let lower = path
        .to_string_lossy()
        .replace('\\', "/")
        .to_ascii_lowercase();
    for forbidden in [
        "runs/coord",
        "best/bundle",
        "configs/",
        "data/campaigns",
        "data/registry.jsonl",
        "ratchet.json",
        "val_pool",
        "campaign_ledger",
        "crates/",
        "docs/",
        "/git/noble",
    ] {
        if lower == forbidden
            || lower.starts_with(&format!("{forbidden}/"))
            || lower.contains(&format!("/{forbidden}"))
            || lower.contains(forbidden)
        {
            bail!("refusing to write {label} into protected path `{lower}`");
        }
    }
    Ok(())
}

pub fn assert_no_c2_host_leaks(report: &Value) -> Result<()> {
    assert_no_host_local_paths(report)?;
    let serialized = serde_json::to_string(report)?;
    let forbidden = [
        concat!("192", ".", "168", "."),
        concat!("127", ".", "0", ".", "0", ".", "1"),
        concat!("100", ".", "64", "."),
        concat!("100", ".", "64", "."),
        concat!("http://", "10", "."),
        concat!("spark", "-", "0001"),
        concat!("spark", "-", "0002"),
        concat!("spark", "-", "0003"),
        concat!("cluster-host", "-a"),
        concat!("cluster-host", "-b"),
        concat!("workstation", "-", "local"),
        concat!("/", "home", "/"),
        concat!("/", "Users", "/"),
        concat!("/", "nix", "/", "store", "/"),
    ];
    for pat in forbidden {
        if serialized.contains(pat) {
            bail!("Wave C2 leak firewall blocked forbidden token `{pat}` in report");
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Live `noble-lang @ 8ade7e1f` Default Adapters for Spec §12 Pluggable Traits
// ---------------------------------------------------------------------------

/// Default `noble-lang @ 8ade7e1f` implementation of [`CanonicalRecipeCodec`].
#[derive(Debug, Default, Clone, Copy)]
pub struct NobleLang8ade7e1fRecipeCodec;

impl CanonicalRecipeCodec for NobleLang8ade7e1fRecipeCodec {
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
        DefaultNobleRecipeCodec.encode_canonical(
            source_or_ir,
            pinned_dependencies,
            stack_signature,
            cost,
            dag_digest,
        )
    }
}

/// Default `noble-lang @ 8ade7e1f` implementation of [`PrefixEffectStepper`]:
/// steps tokens incrementally via Core-Bootstrap rules AND cross-verifies complete programs
/// through `noble_lang_bench::compile_noble_skill` (`noble-kernel` static stack/effect checker).
#[derive(Debug, Default, Clone, Copy)]
pub struct NobleLang8ade7e1fPrefixStepper;

impl PrefixEffectStepper for NobleLang8ade7e1fPrefixStepper {
    fn stepper_id(&self) -> &'static str {
        "noble-lang-8ade7e1f-kernel-prefix-stepper/v1"
    }

    fn initial_state(&self, arity: usize) -> PrefixEffectState {
        DefaultNoblePrefixStepper.initial_state(arity)
    }

    fn step_token(
        &self,
        state: &PrefixEffectState,
        token: &str,
    ) -> Result<PrefixEffectState, GodelAdmissionError> {
        DefaultNoblePrefixStepper.step_token(state, token)
    }

    fn verify_program(
        &self,
        tokens: &[&str],
        expected: &StackEffectSignature,
    ) -> Result<PrefixEffectState, GodelAdmissionError> {
        let state = DefaultNoblePrefixStepper.verify_program(tokens, expected)?;
        // Cross-verify against `noble-kernel` static stack-effect compiler (`compile_noble_skill`)!
        let noble_src = format!("def solve [ {} ]", tokens.join(" "));
        let param_names: Vec<String> = (0..expected.inputs.len()).map(|i| format!("p{i}")).collect();
        let empty_lib: BTreeMap<String, NobleProgram> = BTreeMap::new();
        compile_noble_skill(&noble_src, &param_names, "tier_check", &empty_lib).map_err(|e| {
            GodelAdmissionError::StackEffectRejected {
                reason: format!("noble-kernel static check rejected: {e}"),
            }
        })?;
        Ok(state)
    }
}

/// Wire payload carried inside [`PortableProofCertificate::payload_json`] for `ngraph-cert/3`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NgraphCert3Payload {
    pub original_graph: NgraphGraph,
    pub steps: Vec<AlgebraCertStep>,
    pub prune_unreachable: bool,
    pub expected_opt_digest: String,
    pub worker_version: String,
    pub worker_binary_sha256: String,
}

/// Live `ngraph-cert/3` [`PortableProofVerifier`] backed by `noble_egglog_cert::replay_and_verify_cert3`
/// + `check_cert3_derivation` (clean-room independent checker, never trusts untrusted worker).
#[derive(Debug, Default, Clone, Copy)]
pub struct LiveNgraphCert3ProofVerifier;

impl PortableProofVerifier for LiveNgraphCert3ProofVerifier {
    fn verifier_id(&self) -> &'static str {
        "rsi-lab-live-ngraph-cert3-verifier/v1"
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
                code: "unsupported-certificate-kind".into(),
                reason: format!("expected ngraph-cert/3, got {}", cert.kind.as_str()),
            });
        }
        let payload: NgraphCert3Payload =
            serde_json::from_value(cert.payload_json.clone()).map_err(|e| {
                GodelAdmissionError::ProofVerificationRejected {
                    code: "malformed-payload".into(),
                    reason: format!("invalid ngraph-cert/3 payload JSON: {e}"),
                }
            })?;
        if let Some(ref exp_w) = expected_tcb.worker_binary_sha256
            && &payload.worker_binary_sha256 != exp_w
        {
            return Err(GodelAdmissionError::TcbDrift {
                field: "payload.worker_binary_sha256".into(),
                expected: exp_w.clone(),
                actual: payload.worker_binary_sha256,
            });
        }
        let (opt_graph, deriv): (NgraphGraph, Cert3Derivation) = replay_and_verify_cert3(
            &payload.original_graph,
            &payload.steps,
            payload.prune_unreachable,
        )
        .map_err(|refusal| GodelAdmissionError::ProofVerificationRejected {
            code: refusal.as_str().into(),
            reason: format!("independent ngraph-cert/3 checker refused: {}", refusal.as_str()),
        })?;
        let actual_opt_digest = logical_graph_digest(&opt_graph);
        if actual_opt_digest != payload.expected_opt_digest {
            return Err(GodelAdmissionError::ProofVerificationRejected {
                code: "opt-digest-mismatch".into(),
                reason: format!(
                    "expected opt graph digest `{}`, replayed `{actual_opt_digest}`",
                    payload.expected_opt_digest
                ),
            });
        }
        let rules_verified: Vec<String> = payload
            .steps
            .iter()
            .map(|s| s.rule_name.clone())
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
        Ok(VerifiedProofReceipt {
            verifier_id: self.verifier_id().into(),
            kind: CertificateKind::NgraphCert3,
            source_term: cert.source_term.clone(),
            target_term: cert.target_term.clone(),
            certificate_sha256: cert.certificate_digest(),
            tcb_manifest_digest: cert.tcb_manifest.manifest_digest(),
            steps_verified: deriv.transitions.len(),
            rules_verified,
        })
    }
}

// ---------------------------------------------------------------------------
// 64-Kernel BV64 Corpus Drawn from Wave N1 / N2 / H1-B / N3 Distributions
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct C2Bv64KernelSpec {
    kernel_id: String,
    namespace: String,
    group: &'static str,
    arity: usize,
    cost_model: NgraphCostModel,
    graph: NgraphGraph,
}

struct PureDagExtractor {
    nodes: Vec<NgraphNode>,
    var_to_node: BTreeMap<String, u32>,
    var_count: usize,
}

impl PureDagExtractor {
    fn new() -> Self {
        Self {
            nodes: Vec::new(),
            var_to_node: BTreeMap::new(),
            var_count: 0,
        }
    }

    fn intern_var(&mut self, name: &str) -> u32 {
        if let Some(&id) = self.var_to_node.get(name) {
            return id;
        }
        let slot = self.var_count as u32;
        self.var_count += 1;
        let id = self.nodes.len() as u32;
        self.nodes.push(NgraphNode::Input { slot });
        self.var_to_node.insert(name.to_string(), id);
        id
    }

    fn push_node(&mut self, node: NgraphNode) -> u32 {
        let id = self.nodes.len() as u32;
        self.nodes.push(node);
        id
    }

    fn lower_expr(&mut self, expr: &DslExpr) -> Option<u32> {
        match expr {
            DslExpr::Int(v) => Some(self.push_node(NgraphNode::Const { value: *v })),
            DslExpr::Var(name) => Some(self.intern_var(name)),
            DslExpr::Neg(inner) => {
                let z = self.push_node(NgraphNode::Const { value: 0 });
                let x = self.lower_expr(inner)?;
                Some(self.push_node(NgraphNode::I64Sub { a: z, b: x }))
            }
            DslExpr::Bin(op, lhs, rhs) => {
                let a = self.lower_expr(lhs)?;
                let b = self.lower_expr(rhs)?;
                let node = match op {
                    DslBinOp::Add => NgraphNode::I64Add { a, b },
                    DslBinOp::Sub => NgraphNode::I64Sub { a, b },
                    DslBinOp::Mul => NgraphNode::I64Mul { a, b },
                    DslBinOp::Eq => NgraphNode::I64Eq { a, b },
                    _ => return None,
                };
                Some(self.push_node(node))
            }
            _ => None,
        }
    }
}

fn collect_pure_exprs_from_stmts(stmts: &[DslStmt], out: &mut Vec<DslExpr>) {
    for s in stmts {
        match s {
            DslStmt::Assign { expr, .. } | DslStmt::Return(expr) => {
                collect_pure_subexprs(expr, out);
            }
            DslStmt::If {
                cond,
                then_body,
                else_body,
            } => {
                collect_pure_subexprs(cond, out);
                collect_pure_exprs_from_stmts(then_body, out);
                collect_pure_exprs_from_stmts(else_body, out);
            }
            DslStmt::ForRange {
                start, end, body, ..
            } => {
                collect_pure_subexprs(start, out);
                collect_pure_subexprs(end, out);
                collect_pure_exprs_from_stmts(body, out);
            }
        }
    }
}

fn collect_pure_subexprs(expr: &DslExpr, out: &mut Vec<DslExpr>) {
    let mut probe = PureDagExtractor::new();
    if probe.lower_expr(expr).is_some() && probe.nodes.len() >= 3 && probe.var_count >= 1 {
        out.push(expr.clone());
        return;
    }
    match expr {
        DslExpr::Neg(inner) | DslExpr::Not(inner) => collect_pure_subexprs(inner, out),
        DslExpr::Bin(_, l, r) | DslExpr::LogicalAnd(l, r) | DslExpr::LogicalOr(l, r) => {
            collect_pure_subexprs(l, out);
            collect_pure_subexprs(r, out);
        }
        DslExpr::Call(_, args) => {
            for a in args {
                collect_pure_subexprs(a, out);
            }
        }
        DslExpr::Cond {
            cond,
            then_br,
            else_br,
        } => {
            collect_pure_subexprs(cond, out);
            collect_pure_subexprs(then_br, out);
            collect_pure_subexprs(else_br, out);
        }
        _ => {}
    }
}

fn extract_richest_bv64_dag_from_dsl(
    dsl: &str,
    fallback_k: i64,
    add_algebraic_redundancy: bool,
) -> Result<(NgraphGraph, usize)> {
    let stmts = parse_dsl_ast(dsl).map_err(|e| anyhow::anyhow!("parse DSL: {e}"))?;
    let mut exprs = Vec::new();
    collect_pure_exprs_from_stmts(&stmts, &mut exprs);

    // Pick the deepest/largest pure BV64 subexpression (`<= 4` inputs so Noble stack emission stays compact).
    let mut best: Option<(NgraphGraph, usize)> = None;
    for expr in &exprs {
        let mut ex = PureDagExtractor::new();
        if let Some(root) = ex.lower_expr(expr)
            && ex.var_count >= 1
            && ex.var_count <= 4
        {
            let mut root_id = root;
            if add_algebraic_redundancy {
                // Attach algebraic identity wrapper `(expr + 0) * 1 + (in0 - in0)` so live
                // `egglog 3.0.0` `ngraph-cert/3` genuinely proves & collapses it to lower cost!
                let c0 = ex.push_node(NgraphNode::Const { value: 0 });
                let c1 = ex.push_node(NgraphNode::Const { value: 1 });
                let add0 = ex.push_node(NgraphNode::I64Add { a: root_id, b: c0 });
                let mul1 = ex.push_node(NgraphNode::I64Mul { a: add0, b: c1 });
                let self_sub = ex.push_node(NgraphNode::I64Sub { a: 0, b: 0 });
                root_id = ex.push_node(NgraphNode::I64Add {
                    a: mul1,
                    b: self_sub,
                });
            }
            let g = NgraphGraph {
                profile: NGRAPH_I64_PROFILE.into(),
                nodes: ex.nodes,
                outputs: vec![root_id],
                input_facts: Vec::new(),
            };
            let arity = ex.var_count;
            if best.as_ref().is_none_or(|(bg, _)| g.nodes.len() > bg.nodes.len()) {
                best = Some((g, arity));
            }
        }
    }
    if let Some(found) = best {
        return Ok(found);
    }
    // Clean fallback pure BV64 kernel if a DSL had only loop-carried scalar ops.
    let nodes = vec![
        NgraphNode::Input { slot: 0 },
        NgraphNode::Input { slot: 1 },
        NgraphNode::Const { value: fallback_k },
        NgraphNode::Const { value: 0 },
        NgraphNode::Const { value: 1 },
        NgraphNode::I64Mul { a: 0, b: 2 },
        NgraphNode::I64Add { a: 5, b: 1 },
        NgraphNode::I64Add { a: 6, b: 3 },
        NgraphNode::I64Mul { a: 7, b: 4 },
    ];
    Ok((
        NgraphGraph {
            profile: NGRAPH_I64_PROFILE.into(),
            nodes,
            outputs: vec![8],
            input_facts: Vec::new(),
        },
        2,
    ))
}

fn sanitize_ns_segment(raw: &str) -> String {
    raw.chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
                c.to_ascii_lowercase()
            } else {
                '_'
            }
        })
        .collect()
}

/// Build the full `64`-kernel BV64 corpus drawn directly from Wave N1 (16), Wave N2 (12),
/// H1-B constant surrogates (24), and Wave N3 synthetic rule-coverage benchmarks (12).
fn build_64_wave_c2_bv64_kernels() -> Result<Vec<C2Bv64KernelSpec>> {
    let mut out = Vec::with_capacity(64);

    // Group A (16): Wave N1 Track-1 (8) + Track-2 (8) extracted pure BV64 arithmetic cores.
    let track1_fams = [
        LispTaskFamily::Stage1TieredTariff,
        LispTaskFamily::Stage1CappedGrowthLoop,
        LispTaskFamily::Stage2TieredInvoice,
        LispTaskFamily::Stage2GrowthThenTariff,
        LispTaskFamily::AdvCliffTariff,
        LispTaskFamily::AdvDrainFloorLoop,
        LispTaskFamily::AdvCliffInvoiceFloor,
        LispTaskFamily::AdvDrainThenCliffTariff,
    ];
    for (idx, fam) in track1_fams.iter().enumerate() {
        let trip = reference_triplet_for_track1(*fam);
        let (graph, arity) =
            extract_richest_bv64_dag_from_dsl(&trip.rust_dsl, (idx as i64) + 3, true)?;
        let seg = sanitize_ns_segment(&trip.family_id);
        out.push(C2Bv64KernelSpec {
            kernel_id: format!("n1_t1_{:02}_{seg}", idx + 1),
            namespace: format!("core.proven.wave_n1.t1_{:02}_{seg}", idx + 1),
            group: "wave_n1_track1_bv64_8",
            arity,
            cost_model: NgraphCostModel::Belt,
            graph,
        });
    }
    for (idx, fam) in Track2Family::ALL.iter().enumerate() {
        let trip = reference_triplet_for_track2(*fam);
        let (graph, arity) =
            extract_richest_bv64_dag_from_dsl(&trip.rust_dsl, (idx as i64) + 11, true)?;
        let seg = sanitize_ns_segment(&trip.family_id);
        out.push(C2Bv64KernelSpec {
            kernel_id: format!("n1_t2_{:02}_{seg}", idx + 1),
            namespace: format!("core.proven.wave_n1.t2_{:02}_{seg}", idx + 1),
            group: "wave_n1_track2_bv64_8",
            arity,
            cost_model: NgraphCostModel::Belt,
            graph,
        });
    }

    // Group B (12): Wave N2 representative redundant algebraic templates.
    let n2_templates: [(&str, &str); 12] = [
        (
            "n2_01_tiered_tariff",
            "fn solve(u: i64, r: i64) -> i64 {\n    return u * r + 0;\n}",
        ),
        (
            "n2_02_growth_step",
            "fn solve(c: i64, d: i64) -> i64 {\n    return c + d * 1 + 0;\n}",
        ),
        (
            "n2_03_invoice_cancel",
            "fn solve(s: i64, f: i64, d: i64) -> i64 {\n    return (s + f - d) + (f - f);\n}",
        ),
        (
            "n2_04_overage_linear",
            "fn solve(u: i64, l: i64, b: i64, o: i64) -> i64 {\n    return l * b + (u - l) * o + 0;\n}",
        ),
        (
            "n2_05_cliff_mul1",
            "fn solve(u: i64, b: i64, c: i64) -> i64 {\n    return u * b + c * 1;\n}",
        ),
        (
            "n2_06_drain_sub0",
            "fn solve(a: i64, d: i64) -> i64 {\n    return (a - 0) - d;\n}",
        ),
        (
            "n2_07_fee_balance",
            "fn solve(s: i64, f: i64, d: i64) -> i64 {\n    return (s + f) - d + (d * 0);\n}",
        ),
        (
            "n2_08_comm_sum_pair",
            "fn solve(a: i64, b: i64) -> i64 {\n    return (a + b) + (b + a);\n}",
        ),
        (
            "n2_09_affine_cse",
            "fn solve(x: i64, a: i64, b: i64) -> i64 {\n    return (x * a + b) + (a * x + b) + 0;\n}",
        ),
        (
            "n2_10_strength_mul2",
            "fn solve(x: i64, y: i64) -> i64 {\n    return (x * 2) + (y * 1) + (0 * x) + (7 * 6 - 42);\n}",
        ),
        (
            "n2_11_bilinear_fold",
            "fn solve(x: i64, y: i64) -> i64 {\n    return (x + y) * (3 + 4) + (y + x) * (10 - 3) + (x * 0);\n}",
        ),
        (
            "n2_12_comm_poly",
            "fn solve(a: i64, b: i64, c: i64) -> i64 {\n    return ((a + b) * c + (b + a) * c) + (c * 0) - (0 + 0);\n}",
        ),
    ];
    for (idx, (id, dsl)) in n2_templates.iter().enumerate() {
        let (graph, arity) = extract_richest_bv64_dag_from_dsl(dsl, (idx as i64) + 21, false)?;
        out.push(C2Bv64KernelSpec {
            kernel_id: (*id).to_string(),
            namespace: format!("core.proven.wave_n2.{id}"),
            group: "wave_n2_templates_12",
            arity,
            cost_model: NgraphCostModel::Belt,
            graph,
        });
    }

    // Group C (24): H1-B constant-parameterized BV64 wrapping-arithmetic kernel DAGs (Wave N3 Corpus C).
    let h1b_tasks = build_h1b_tasks();
    let constants: [(i64, i64); 24] = [
        (0x9E37_79B9_7F4A_7C15_u64.cast_signed(), 17),
        (0x5555_5555_5555_5555_u64.cast_signed(), 2),
        (0x9E37_79B9_7F4A_7C15_u64.cast_signed(), 63),
        (0x3333_3333_3333_3333_u64.cast_signed(), 13),
        (0x0F0F_0F0F_0F0F_0F0F_u64.cast_signed(), 2),
        (0x00FF_00FF_00FF_00FF_u64.cast_signed(), 7),
        (0x0000_FFFF_0000_FFFF_u64.cast_signed(), 32),
        (0x0000_0000_FFFF_FFFF_u64.cast_signed(), 64),
        (0xBF58_476D_1CE4_E5B9_u64.cast_signed(), 1),
        (0xBF58_476D_1CE4_E5B9_u64.cast_signed(), 3),
        (0x94D0_49BB_1331_11EB_u64.cast_signed(), 2),
        (0x0000_0100_0000_01B3_u64.cast_signed(), 8),
        (0xCBF2_9CE4_8422_2325_u64.cast_signed(), 19),
        (0x736F_6D65_7073_6575_u64.cast_signed(), 7),
        (0x0000_0100_0000_01B3_u64.cast_signed(), 16),
        (0x646F_7261_6E64_6F6D_u64.cast_signed(), 32),
        (0xC96C_5795_D787_0F42_u64.cast_signed(), 8),
        (0x9E37_79B9_7F4A_7C15_u64.cast_signed(), 30),
        (0x6C79_6765_6E65_7261_u64.cast_signed(), 2),
        (0x7465_6462_7974_6573_u64.cast_signed(), 13),
        (0x0101_0101_0101_0101_u64.cast_signed(), 2),
        (0x8080_8080_8080_8080_u64.cast_signed(), 1),
        (0x517C_C1B7_2722_0A95_u64.cast_signed(), 64),
        (0x2545_F491_4F6C_DD1D_u64.cast_signed(), 12),
    ];
    for (i, task) in h1b_tasks.into_iter().take(24).enumerate() {
        let (k1, k2) = constants[i % constants.len()];
        let nodes = vec![
            NgraphNode::Input { slot: 0 },
            NgraphNode::Input { slot: 1 },
            NgraphNode::Const { value: k1 },
            NgraphNode::Const { value: k2 },
            NgraphNode::Const { value: 0 },
            NgraphNode::Const { value: 1 },
            NgraphNode::Const { value: 2 },
            NgraphNode::I64Add { a: 0, b: 1 },
            NgraphNode::I64Add { a: 1, b: 0 },
            NgraphNode::I64Mul { a: 7, b: 2 },
            NgraphNode::I64Mul { a: 8, b: 2 },
            NgraphNode::I64Add { a: 9, b: 10 },
            NgraphNode::I64Mul { a: 3, b: 6 },
            NgraphNode::I64Add { a: 11, b: 12 },
            NgraphNode::I64Add { a: 13, b: 4 },
            NgraphNode::I64Mul { a: 14, b: 5 },
            NgraphNode::I64Mul { a: 0, b: 6 },
            NgraphNode::I64Sub { a: 1, b: 1 },
            NgraphNode::I64Add { a: 16, b: 17 },
            NgraphNode::I64Sub { a: 15, b: 18 },
        ];
        let seg = sanitize_ns_segment(&task.task_id);
        out.push(C2Bv64KernelSpec {
            kernel_id: format!("h1b_{:02}_{seg}", i + 1),
            namespace: format!("core.proven.h1b_bv64.k{:02}_{seg}", i + 1),
            group: "wave_n3_h1b_surrogates_24",
            arity: 2,
            cost_model: NgraphCostModel::Belt,
            graph: NgraphGraph {
                profile: NGRAPH_I64_PROFILE.into(),
                nodes,
                outputs: vec![19],
                input_facts: Vec::new(),
            },
        });
    }

    // Group D (12): Wave N3 synthetic BV64 benchmarks exercising all active `ngraph-cert/3` rules.
    let mk = |nodes: Vec<NgraphNode>, out_id: u32| NgraphGraph {
        profile: NGRAPH_I64_PROFILE.into(),
        nodes,
        outputs: vec![out_id],
        input_facts: Vec::new(),
    };
    let syn12: [(&str, usize, NgraphCostModel, NgraphGraph); 12] = [
        (
            "syn_01_fold_add_sub_mul",
            1,
            NgraphCostModel::Nodes,
            mk(
                vec![
                    NgraphNode::Input { slot: 0 },
                    NgraphNode::Const { value: i64::MAX },
                    NgraphNode::Const { value: 5 },
                    NgraphNode::I64Add { a: 1, b: 2 },
                    NgraphNode::Const { value: 11 },
                    NgraphNode::I64Sub { a: 3, b: 4 },
                    NgraphNode::Const { value: 3 },
                    NgraphNode::I64Mul { a: 5, b: 6 },
                    NgraphNode::I64Add { a: 0, b: 7 },
                ],
                8,
            ),
        ),
        (
            "syn_02_neutral_add_lr",
            1,
            NgraphCostModel::Nodes,
            mk(
                vec![
                    NgraphNode::Input { slot: 0 },
                    NgraphNode::Const { value: 0 },
                    NgraphNode::I64Add { a: 1, b: 0 },
                    NgraphNode::I64Add { a: 2, b: 1 },
                ],
                3,
            ),
        ),
        (
            "syn_03_neutral_sub_mul_lr",
            1,
            NgraphCostModel::Nodes,
            mk(
                vec![
                    NgraphNode::Input { slot: 0 },
                    NgraphNode::Const { value: 0 },
                    NgraphNode::Const { value: 1 },
                    NgraphNode::I64Sub { a: 0, b: 1 },
                    NgraphNode::I64Mul { a: 2, b: 3 },
                    NgraphNode::I64Mul { a: 4, b: 2 },
                ],
                5,
            ),
        ),
        (
            "syn_04_absorb_mul_zero_lr",
            2,
            NgraphCostModel::Nodes,
            mk(
                vec![
                    NgraphNode::Input { slot: 0 },
                    NgraphNode::Input { slot: 1 },
                    NgraphNode::Const { value: 0 },
                    NgraphNode::I64Mul { a: 2, b: 0 },
                    NgraphNode::I64Mul { a: 1, b: 2 },
                    NgraphNode::I64Add { a: 3, b: 4 },
                ],
                5,
            ),
        ),
        (
            "syn_05_cancel_sub_self",
            2,
            NgraphCostModel::Nodes,
            mk(
                vec![
                    NgraphNode::Input { slot: 0 },
                    NgraphNode::Input { slot: 1 },
                    NgraphNode::I64Add { a: 0, b: 1 },
                    NgraphNode::I64Sub { a: 2, b: 2 },
                    NgraphNode::I64Add { a: 0, b: 3 },
                ],
                4,
            ),
        ),
        (
            "syn_06_add_comm_cse",
            2,
            NgraphCostModel::Nodes,
            mk(
                vec![
                    NgraphNode::Input { slot: 0 },
                    NgraphNode::Input { slot: 1 },
                    NgraphNode::I64Add { a: 0, b: 1 },
                    NgraphNode::I64Add { a: 1, b: 0 },
                    NgraphNode::I64Mul { a: 2, b: 3 },
                ],
                4,
            ),
        ),
        (
            "syn_07_mul_comm_cse",
            2,
            NgraphCostModel::Nodes,
            mk(
                vec![
                    NgraphNode::Input { slot: 0 },
                    NgraphNode::Input { slot: 1 },
                    NgraphNode::I64Mul { a: 0, b: 1 },
                    NgraphNode::I64Mul { a: 1, b: 0 },
                    NgraphNode::I64Add { a: 2, b: 3 },
                ],
                4,
            ),
        ),
        (
            "syn_08_mul_two_u32_pair",
            1,
            NgraphCostModel::U32Pair,
            mk(
                vec![
                    NgraphNode::Input { slot: 0 },
                    NgraphNode::Const { value: 2 },
                    NgraphNode::I64Mul { a: 0, b: 1 },
                    NgraphNode::I64Mul { a: 0, b: 1 },
                    NgraphNode::I64Add { a: 2, b: 3 },
                    NgraphNode::Const { value: 0 },
                    NgraphNode::I64Add { a: 4, b: 5 },
                ],
                6,
            ),
        ),
        (
            "syn_09_belt_pyramid",
            3,
            NgraphCostModel::Belt,
            mk(
                vec![
                    NgraphNode::Input { slot: 0 },
                    NgraphNode::Input { slot: 1 },
                    NgraphNode::Input { slot: 2 },
                    NgraphNode::Const { value: 2 },
                    NgraphNode::I64Add { a: 0, b: 1 },
                    NgraphNode::I64Add { a: 1, b: 0 },
                    NgraphNode::I64Mul { a: 4, b: 2 },
                    NgraphNode::I64Mul { a: 2, b: 5 },
                    NgraphNode::I64Add { a: 6, b: 7 },
                    NgraphNode::I64Mul { a: 8, b: 3 },
                ],
                9,
            ),
        ),
        (
            "syn_10_const_cancel",
            2,
            NgraphCostModel::Belt,
            mk(
                vec![
                    NgraphNode::Input { slot: 0 },
                    NgraphNode::Input { slot: 1 },
                    NgraphNode::Const { value: 19 },
                    NgraphNode::Const { value: 23 },
                    NgraphNode::I64Add { a: 2, b: 3 },
                    NgraphNode::Const { value: 6 },
                    NgraphNode::Const { value: 7 },
                    NgraphNode::I64Mul { a: 5, b: 6 },
                    NgraphNode::I64Sub { a: 4, b: 7 },
                    NgraphNode::I64Mul { a: 8, b: 1 },
                    NgraphNode::I64Add { a: 0, b: 9 },
                ],
                10,
            ),
        ),
        (
            "syn_11_i64_min_wrap",
            1,
            NgraphCostModel::Nodes,
            mk(
                vec![
                    NgraphNode::Input { slot: 0 },
                    NgraphNode::Const { value: i64::MIN },
                    NgraphNode::Const { value: i64::MIN },
                    NgraphNode::I64Add { a: 1, b: 2 },
                    NgraphNode::Const { value: -1 },
                    NgraphNode::I64Mul { a: 1, b: 4 },
                    NgraphNode::I64Add { a: 0, b: 3 },
                    NgraphNode::I64Add { a: 6, b: 5 },
                ],
                7,
            ),
        ),
        (
            "syn_12_eq_cse",
            2,
            NgraphCostModel::Belt,
            mk(
                vec![
                    NgraphNode::Input { slot: 0 },
                    NgraphNode::Input { slot: 1 },
                    NgraphNode::Const { value: 0 },
                    NgraphNode::Const { value: 1 },
                    NgraphNode::I64Eq { a: 0, b: 1 },
                    NgraphNode::I64Eq { a: 0, b: 1 },
                    NgraphNode::I64Add { a: 4, b: 5 },
                    NgraphNode::I64Sub { a: 6, b: 2 },
                    NgraphNode::I64Mul { a: 3, b: 7 },
                ],
                8,
            ),
        ),
    ];
    for (id, arity, cost_model, graph) in syn12 {
        out.push(C2Bv64KernelSpec {
            kernel_id: id.to_string(),
            namespace: format!("core.proven.wave_n3.{id}"),
            group: "wave_n3_synthetic_12",
            arity,
            cost_model,
            graph,
        });
    }

    if out.len() != 64 {
        bail!("expected exactly 64 BV64 kernels, built {}", out.len());
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Certified Kernel Entry & 6,144-Agent Swarm Hash-Memoization Workload
// ---------------------------------------------------------------------------

#[derive(Clone)]
struct CertifiedKernelArtifact {
    namespace: String,
    arity: usize,
    unopt_noble_src: String,
    opt_noble_src: String,
    orig_term: TermHash,
    opt_term: TermHash,
    orig_cost: u64,
    opt_cost: u64,
    param_names: Vec<String>,
}

#[derive(Clone)]
struct CompiledSwarmKernel {
    noble_prog: Arc<NobleProgram>,
}

struct SwarmEmission {
    agent_id: u32,
    step_index: u64,
    emitted_source: String,
    arity: usize,
    param_names: Vec<String>,
    inputs: Vec<i64>,
    namespace: String,
}

fn build_6144_agent_swarm_emissions(
    artifacts: &[CertifiedKernelArtifact],
    swarm_agents: usize,
    emissions_per_agent: usize,
    seed: u64,
) -> Vec<SwarmEmission> {
    let total = swarm_agents * emissions_per_agent;
    let mut rng = SplitMix64::new(seed);
    let mut emissions = Vec::with_capacity(total);

    // Precompute Zipf-like cumulative weights across the 64 certified kernels (s = 1.05).
    let mut cdf = Vec::with_capacity(artifacts.len());
    let mut acc = 0.0f64;
    for rank in 1..=artifacts.len() {
        acc += 1.0 / (rank as f64).powf(1.05);
        cdf.push(acc);
    }
    for v in &mut cdf {
        *v /= acc;
    }

    for agent_id in 0..swarm_agents {
        for local_step in 0..emissions_per_agent {
            let u = ((rng.next_u64() >> 11) as f64) / ((1u64 << 53) as f64);
            let k_idx = cdf
                .iter()
                .position(|&c| u <= c)
                .unwrap_or(artifacts.len() - 1);
            let art = &artifacts[k_idx];
            // 55% unoptimized variant (exercises `#eq` canonical forwarding!), 45% optimized variant
            // (exercises direct `#t` hit!), ALWAYS with unique agent-local `def` name & formatting
            // (exercises Spec §12 `P-ID-01` alpha/whitespace invariance!).
            let use_unopt = (rng.next_u64() % 100) < 55;
            let raw = if use_unopt {
                &art.unopt_noble_src
            } else {
                &art.opt_noble_src
            };
            let body = raw
                .strip_prefix("def solve [ ")
                .and_then(|s| s.strip_suffix(" ]"))
                .unwrap_or(raw);
            let emitted_source = if local_step % 2 == 0 {
                format!("def agent_{agent_id}_s{local_step} [ {body} ]")
            } else {
                format!("def  swarm_fn_{agent_id}_{local_step}\n  [  {body}  ]")
            };
            let mut inputs = Vec::with_capacity(art.arity);
            for _ in 0..art.arity {
                let r = rng.next_u64();
                // Mix small integers, negative numbers, and extreme 64-bit boundary values
                let val = match r & 7 {
                    0 => 0,
                    1 => 1,
                    2 => -1,
                    3 => i64::MAX,
                    4 => i64::MIN,
                    _ => ((r >> 3) as i64) % 10_007 - 5_003,
                };
                inputs.push(val);
            }
            emissions.push(SwarmEmission {
                agent_id: agent_id as u32,
                step_index: (agent_id * emissions_per_agent + local_step) as u64,
                emitted_source,
                arity: art.arity,
                param_names: art.param_names.clone(),
                inputs,
                namespace: art.namespace.clone(),
            });
        }
    }
    emissions
}

// ---------------------------------------------------------------------------
// 8/8 Adversarial Fail-Closed Tamper & Governance Rejection Suite
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn run_8_adversarial_controls(
    store: &mut GodelCorpusStore,
    worker: &NobleEgglogWorkerClient,
    budgets: WorkerBudgets,
    tcb: &TcbRevisionManifest,
    codec: &NobleLang8ade7e1fRecipeCodec,
    stepper: &NobleLang8ade7e1fPrefixStepper,
    verifier: &LiveNgraphCert3ProofVerifier,
    first_kernel: &C2Bv64KernelSpec,
    first_art: &CertifiedKernelArtifact,
    first_steps: &[AlgebraCertStep],
    first_prune: bool,
    first_opt_digest: &str,
    quarantine_ns: &NamespaceName,
    quarantine_term: &TermHash,
    frozen_snapshot: &rsi_governance::godel_corpus::FrozenMerkleSnapshot,
) -> Result<Value> {
    let mut forged_admitted = 0usize;
    let terms_before = store.term_count();

    let sig = StackEffectSignature::pure_i64(first_kernel.arity);
    let opt_tokens_owned =
        DefaultNobleRecipeCodec::canonicalize_noble_tokens(&first_art.opt_noble_src)
            .map_err(|e| anyhow::anyhow!("{e}"))?;
    let opt_tokens: Vec<&str> = opt_tokens_owned.iter().map(String::as_str).collect();
    let opt_rec = codec
        .encode_canonical(
            &first_art.opt_noble_src,
            &[],
            &sig,
            first_art.opt_cost,
            Some(first_opt_digest.to_string()),
        )
        .map_err(|e| anyhow::anyhow!("{e}"))?;

    // Adv 1: Tampered `claimed` bits in `ngraph-cert/3` certificate -> FAIL CLOSED!
    let mut tampered_steps = first_steps.to_vec();
    if let Some(s) = tampered_steps.first_mut() {
        s.claimed = s.claimed.wrapping_add(1337);
    } else {
        tampered_steps.push(AlgebraCertStep {
            rule_token: 0,
            rule_name: "fold-add-constants".into(),
            node: 0,
            operands: [0, 0],
            aux: 0,
            first_bits: 1,
            second_bits: 2,
            claimed: 999,
        });
    }
    let adv1_cert = PortableProofCertificate::new(
        CertificateKind::NgraphCert3,
        first_art.orig_term.clone(),
        first_art.opt_term.clone(),
        tcb.clone(),
        serde_json::to_value(NgraphCert3Payload {
            original_graph: first_kernel.graph.clone(),
            steps: tampered_steps,
            prune_unreachable: first_prune,
            expected_opt_digest: first_opt_digest.to_string(),
            worker_version: worker.version_banner().to_string(),
            worker_binary_sha256: worker.binary_sha256().to_string(),
        })?,
    );
    let adv1_ns = NamespaceName::parse("core.proven.adv.tampered_claimed").unwrap();
    let adv1_rejected = match store.admit_tier0(
        adv1_ns,
        &opt_tokens,
        opt_rec.clone(),
        codec,
        stepper,
        verifier,
        &adv1_cert,
        None,
    ) {
        Err(GodelAdmissionError::ProofVerificationRejected { .. }) => true,
        Ok(_) => {
            forged_admitted += 1;
            false
        }
        Err(_) => true,
    };

    // Adv 2: Forged unknown `rule_token = 99` in `ngraph-cert/3` -> FAIL CLOSED!
    let adv2_steps = vec![AlgebraCertStep {
        rule_token: 99,
        rule_name: "forged-unsound-rule".into(),
        node: 0,
        operands: [0, 0],
        aux: 0,
        first_bits: 0,
        second_bits: 0,
        claimed: 0,
    }];
    let adv2_cert = PortableProofCertificate::new(
        CertificateKind::NgraphCert3,
        first_art.orig_term.clone(),
        first_art.opt_term.clone(),
        tcb.clone(),
        serde_json::to_value(NgraphCert3Payload {
            original_graph: first_kernel.graph.clone(),
            steps: adv2_steps,
            prune_unreachable: false,
            expected_opt_digest: first_opt_digest.to_string(),
            worker_version: worker.version_banner().to_string(),
            worker_binary_sha256: worker.binary_sha256().to_string(),
        })?,
    );
    let adv2_ns = NamespaceName::parse("core.proven.adv.unknown_rule").unwrap();
    let adv2_rejected = match store.admit_tier0(
        adv2_ns,
        &opt_tokens,
        opt_rec.clone(),
        codec,
        stepper,
        verifier,
        &adv2_cert,
        None,
    ) {
        Err(GodelAdmissionError::ProofVerificationRejected { code, .. })
            if code == "unknown-rule-token" =>
        {
            true
        }
        Ok(_) => {
            forged_admitted += 1;
            false
        }
        Err(_) => false,
    };

    // Adv 3: TCB Revision Manifest drift (`noble_commit` drifted) -> FAIL CLOSED!
    let mut drifted_tcb = tcb.clone();
    drifted_tcb.noble_commit = "00000000".into();
    let adv3_cert = PortableProofCertificate::new(
        CertificateKind::NgraphCert3,
        first_art.orig_term.clone(),
        first_art.opt_term.clone(),
        drifted_tcb,
        serde_json::to_value(NgraphCert3Payload {
            original_graph: first_kernel.graph.clone(),
            steps: first_steps.to_vec(),
            prune_unreachable: first_prune,
            expected_opt_digest: first_opt_digest.to_string(),
            worker_version: worker.version_banner().to_string(),
            worker_binary_sha256: worker.binary_sha256().to_string(),
        })?,
    );
    let adv3_ns = NamespaceName::parse("core.proven.adv.tcb_drift").unwrap();
    let adv3_rejected = match store.admit_tier0(
        adv3_ns,
        &opt_tokens,
        opt_rec.clone(),
        codec,
        stepper,
        verifier,
        &adv3_cert,
        None,
    ) {
        Err(GodelAdmissionError::TcbDrift { .. }) => true,
        Ok(_) => {
            forged_admitted += 1;
            false
        }
        Err(_) => false,
    };

    // Adv 4: Monotonic semantic invariance violation — rebinding an existing `core.proven.*`
    // namespace to a LOWER-cost term from a DIFFERENT `#eq` class -> FAIL CLOSED!
    let diff_graph = NgraphGraph {
        profile: NGRAPH_I64_PROFILE.into(),
        nodes: vec![
            NgraphNode::Input { slot: 0 },
            NgraphNode::Const { value: 42 },
        ],
        outputs: vec![1],
        input_facts: Vec::new(),
    };
    let diff_src = emit_noble_from_ngraph(&diff_graph, 1, "solve")?;
    let diff_sig = StackEffectSignature::pure_i64(1);
    let diff_tokens_owned = DefaultNobleRecipeCodec::canonicalize_noble_tokens(&diff_src)
        .map_err(|e| anyhow::anyhow!("{e}"))?;
    let diff_tokens: Vec<&str> = diff_tokens_owned.iter().map(String::as_str).collect();
    let diff_digest = logical_graph_digest(&diff_graph);
    let diff_rec = codec
        .encode_canonical(&diff_src, &[], &diff_sig, 0, Some(diff_digest.clone()))
        .map_err(|e| anyhow::anyhow!("{e}"))?;
    let diff_hash = codec.term_hash(&diff_rec);
    let diff_cert = PortableProofCertificate::new(
        CertificateKind::NgraphCert3,
        diff_hash.clone(),
        diff_hash.clone(),
        tcb.clone(),
        serde_json::to_value(NgraphCert3Payload {
            original_graph: diff_graph,
            steps: Vec::new(),
            prune_unreachable: false,
            expected_opt_digest: diff_digest,
            worker_version: worker.version_banner().to_string(),
            worker_binary_sha256: worker.binary_sha256().to_string(),
        })?,
    );
    let existing_ns = NamespaceName::parse(&first_art.namespace).unwrap();
    let adv4_rejected = match store.admit_tier0(
        existing_ns.clone(),
        &diff_tokens,
        diff_rec,
        codec,
        stepper,
        verifier,
        &diff_cert,
        None,
    ) {
        Err(GodelAdmissionError::SemanticInvarianceViolation { .. }) => true,
        Ok(_) => {
            forged_admitted += 1;
            false
        }
        Err(_) => false,
    };

    // Adv 5: Non-monotonic cost regression inside same `#eq` -> FAIL CLOSED!
    let orig_tokens_owned =
        DefaultNobleRecipeCodec::canonicalize_noble_tokens(&first_art.unopt_noble_src)
            .map_err(|e| anyhow::anyhow!("{e}"))?;
    let orig_tokens: Vec<&str> = orig_tokens_owned.iter().map(String::as_str).collect();
    let orig_digest = logical_graph_digest(&first_kernel.graph);
    let high_cost_rec = codec
        .encode_canonical(
            &first_art.unopt_noble_src,
            &[],
            &sig,
            first_art.orig_cost + 100,
            Some(orig_digest.clone()),
        )
        .map_err(|e| anyhow::anyhow!("{e}"))?;
    let high_cost_cert = PortableProofCertificate::new(
        CertificateKind::NgraphCert3,
        first_art.orig_term.clone(),
        first_art.orig_term.clone(),
        tcb.clone(),
        serde_json::to_value(NgraphCert3Payload {
            original_graph: first_kernel.graph.clone(),
            steps: Vec::new(),
            prune_unreachable: false,
            expected_opt_digest: orig_digest,
            worker_version: worker.version_banner().to_string(),
            worker_binary_sha256: worker.binary_sha256().to_string(),
        })?,
    );
    let adv5_rejected = match store.admit_tier0(
        existing_ns,
        &orig_tokens,
        high_cost_rec,
        codec,
        stepper,
        verifier,
        &high_cost_cert,
        None,
    ) {
        Err(GodelAdmissionError::NonMonotonicCostRegression { .. }) => true,
        Ok(_) => {
            forged_admitted += 1;
            false
        }
        Err(_) => false,
    };

    // Adv 6: Tier-1 single-use blind lockbox replay -> FAIL CLOSED!
    let replay_receipt = Tier1StatisticalReceipt {
        safety_bounds_verified: true,
        safety_receipt_sha256: sha256_hex(b"wave-c2-safety-receipt-v1"),
        lockbox_id: "envlab-blind-lockbox-c2-gen1".into(), // already consumed during Tier-1 setup!
        lockbox_receipt_sha256: sha256_hex(b"wave-c2-lockbox-receipt-gen1"),
        lockbox_expected_stripped: true,
        cohort_discordant_pairs: vec![(6, 0), (5, 0), (6, 0), (5, 0)],
        alpha_allocated: 0.01,
        solo_net_gains: 1,
        solo_paired_losses: 0,
        require_zero_solo_regression: true,
        retention_regressions: 0,
        tcb_manifest: tcb.clone(),
    };
    let adv6_ns = NamespaceName::parse("rsi.gen2.promoted.replayed_cand").unwrap();
    let adv6_rejected = match store.admit_tier1(
        adv6_ns,
        &opt_tokens,
        opt_rec.clone(),
        codec,
        stepper,
        &replay_receipt,
        None,
    ) {
        Err(GodelAdmissionError::ReplayedLockbox { .. }) => true,
        Ok(_) => {
            forged_admitted += 1;
            false
        }
        Err(_) => false,
    };

    // Adv 7: Tier-1 insufficient exact stratified p-value AND solo regression -> FAIL CLOSED!
    let weak_p_receipt = Tier1StatisticalReceipt {
        lockbox_id: "envlab-blind-lockbox-c2-weak".into(),
        cohort_discordant_pairs: vec![(2, 1), (1, 1), (2, 2), (1, 0)],
        ..replay_receipt.clone()
    };
    let adv7_ns = NamespaceName::parse("empirical.certified.adv.weak_p").unwrap();
    let weak_p_rejected = match store.admit_tier1(
        adv7_ns.clone(),
        &opt_tokens,
        opt_rec.clone(),
        codec,
        stepper,
        &weak_p_receipt,
        None,
    ) {
        Err(GodelAdmissionError::InsufficientStatisticalEvidence { .. }) => true,
        Ok(_) => {
            forged_admitted += 1;
            false
        }
        Err(_) => false,
    };
    let solo_reg_receipt = Tier1StatisticalReceipt {
        lockbox_id: "envlab-blind-lockbox-c2-soloreg".into(),
        solo_net_gains: -1,
        ..replay_receipt
    };
    let solo_reg_rejected = match store.admit_tier1(
        adv7_ns,
        &opt_tokens,
        opt_rec,
        codec,
        stepper,
        &solo_reg_receipt,
        None,
    ) {
        Err(GodelAdmissionError::RetentionRegression { .. }) => true,
        Ok(_) => {
            forged_admitted += 1;
            false
        }
        Err(_) => false,
    };
    let adv7_rejected = weak_p_rejected && solo_reg_rejected;

    // Adv 8: Tier-2 quarantine global-pull block + uncertified promotion block +
    // post-cutoff & lockbox-derived Merkle anti-contamination catch -> ALL FAIL CLOSED!
    let q_pull_blocked = matches!(
        store.global_pull(quarantine_ns),
        Err(GodelAdmissionError::QuarantineBlockedFromGlobalPull { .. })
    );
    let q_promote_blocked = matches!(
        store.attempt_uncertified_quarantine_promotion(quarantine_ns),
        Err(GodelAdmissionError::QuarantinePromotionBlocked { .. })
    );
    let post_cutoff_rec = codec
        .encode_canonical(
            "def post_cutoff_leak [ dup 999 + nip ]",
            &[],
            &StackEffectSignature::pure_i64(1),
            3,
            None,
        )
        .map_err(|e| anyhow::anyhow!("{e}"))?;
    let post_cutoff_hash = codec.term_hash(&post_cutoff_rec);
    let post_cutoff_caught = matches!(
        AntiContaminationAuditor::audit_resolutions(
            frozen_snapshot,
            &[ResolutionEvent {
                step_index: 99_999,
                agent_id: 404,
                namespace: None,
                resolved_term: post_cutoff_hash.clone(),
            }],
            &BTreeSet::new(),
        ),
        Err(GodelAdmissionError::PreEvalContaminationDetected { count: 1, .. })
    );
    let quarantine_leak_caught = matches!(
        AntiContaminationAuditor::audit_resolutions(
            frozen_snapshot,
            &[ResolutionEvent {
                step_index: 100_000,
                agent_id: 405,
                namespace: None,
                resolved_term: quarantine_term.clone(),
            }],
            &BTreeSet::new(),
        ),
        Err(GodelAdmissionError::PreEvalContaminationDetected { count: 1, .. })
    );
    let mut lockbox_terms = BTreeSet::new();
    lockbox_terms.insert(first_art.opt_term.clone());
    let lockbox_leak_caught = matches!(
        AntiContaminationAuditor::audit_resolutions(
            frozen_snapshot,
            &[ResolutionEvent {
                step_index: 100_001,
                agent_id: 406,
                namespace: None,
                resolved_term: first_art.opt_term.clone(),
            }],
            &lockbox_terms,
        ),
        Err(GodelAdmissionError::PreEvalContaminationDetected { count: 1, .. })
    );
    let mut tampered_snap = frozen_snapshot.clone();
    tampered_snap.merkle_root = sha256_hex(b"forged-merkle-root");
    let merkle_tamper_caught = matches!(
        tampered_snap.verify_root_integrity(),
        Err(GodelAdmissionError::MerkleSnapshotTampered { .. })
    );
    let adv8_rejected = q_pull_blocked
        && q_promote_blocked
        && post_cutoff_caught
        && quarantine_leak_caught
        && lockbox_leak_caught
        && merkle_tamper_caught;

    // Bonus live worker refusals (outside-profile `ngraph-f32/0` & trapping division `(a/b)*0`).
    let f32_graph = NgraphGraph {
        profile: "ngraph-f32/0".into(),
        nodes: vec![NgraphNode::F32Op {
            name: "f32.add".into(),
        }],
        outputs: vec![0],
        input_facts: Vec::new(),
    };
    let (resp_f32, _) = worker.optimize_ngraph(&f32_graph, NgraphCostModel::Nodes, budgets)?;
    let worker_f32_refused = resp_f32.status == "unsupported" && resp_f32.category == "outside-profile";

    let div_graph = NgraphGraph {
        profile: NGRAPH_I64_PROFILE.into(),
        nodes: vec![
            NgraphNode::Input { slot: 0 },
            NgraphNode::Input { slot: 1 },
            NgraphNode::I64Div { a: 0, b: 1 },
            NgraphNode::Const { value: 0 },
            NgraphNode::I64Mul { a: 2, b: 3 },
        ],
        outputs: vec![4],
        input_facts: Vec::new(),
    };
    let (resp_div, _) = worker.optimize_ngraph(&div_graph, NgraphCostModel::Nodes, budgets)?;
    let worker_div_refused = resp_div.status == "unsupported" && resp_div.category == "outside-profile";

    let passed_count = [
        adv1_rejected,
        adv2_rejected,
        adv3_rejected,
        adv4_rejected,
        adv5_rejected,
        adv6_rejected,
        adv7_rejected,
        adv8_rejected,
    ]
    .into_iter()
    .filter(|&x| x)
    .count();

    if passed_count != 8 || forged_admitted != 0 || store.term_count() != terms_before {
        bail!(
            "adversarial fail-closed suite failed: passed={passed_count}/8, forged_admitted={forged_admitted}, terms_before={terms_before}, terms_after={}",
            store.term_count()
        );
    }

    Ok(json!({
        "adversarial_controls_passed": passed_count,
        "adversarial_controls_total": 8,
        "forged_terms_admitted": forged_admitted,
        "store_terms_unchanged_after_attacks": store.term_count() == terms_before,
        "adv_01_tampered_cert3_claimed_bits_rejected": adv1_rejected,
        "adv_02_forged_unknown_rule_token_rejected": adv2_rejected,
        "adv_03_tcb_manifest_drift_rejected": adv3_rejected,
        "adv_04_semantic_invariance_cross_eq_rejected": adv4_rejected,
        "adv_05_non_monotonic_cost_regression_rejected": adv5_rejected,
        "adv_06_tier1_replayed_lockbox_rejected": adv6_rejected,
        "adv_07_tier1_weak_pvalue_and_solo_regression_rejected": adv7_rejected,
        "adv_08_quarantine_and_post_cutoff_merkle_contamination_rejected": adv8_rejected,
        "bonus_live_worker_f32_outside_profile_refused": worker_f32_refused,
        "bonus_live_worker_trapping_div_refused": worker_div_refused,
    }))
}

// ---------------------------------------------------------------------------
// Top-Level Wave C2 Entrypoint
// ---------------------------------------------------------------------------

pub fn run_godel_corpus_c2(cfg: &GodelCorpusC2Config) -> Result<Value> {
    if !cfg.enabled {
        return Ok(disabled_report());
    }
    let t0 = Instant::now();
    let worker_path = cfg.noble_egglog_worker.as_ref().ok_or_else(|| {
        anyhow::anyhow!("--noble-egglog-worker <PATH> is required when --enable-experiment is set")
    })?;
    assert_writable_c2_evidence_path(&cfg.evidence_out, "c2_evidence_out")?;
    let worker = NobleEgglogWorkerClient::open(worker_path)?;
    let budgets = WorkerBudgets {
        max_iterations: cfg.max_iterations,
        max_enodes: cfg.max_enodes,
        max_steps: cfg.max_steps,
    };

    let tcb = TcbRevisionManifest {
        noble_commit: cfg.noble_commit.clone(),
        egglog_version: "egglog 3.0.0".into(),
        rsilab_commit: cfg.rsilab_commit.clone(),
        cuda_kernel_rev: cfg.cuda_kernel_rev.clone(),
        ngraph_cert_revision: NGRAPH_CERT3_REVISION.into(),
        worker_binary_sha256: Some(worker.binary_sha256().to_string()),
    };

    let codec = NobleLang8ade7e1fRecipeCodec;
    let stepper = NobleLang8ade7e1fPrefixStepper;
    let verifier = LiveNgraphCert3ProofVerifier;
    let mut store = GodelCorpusStore::new(tcb.clone());

    // -----------------------------------------------------------------------
    // 1. Live `egglog 3.0.0` `ngraph-cert/3` Tier-0 Admission of 64 BV64 Kernels
    // -----------------------------------------------------------------------
    let kernels = build_64_wave_c2_bv64_kernels()?;
    let empty_lib: BTreeMap<String, NobleProgram> = BTreeMap::new();
    let mut artifacts = Vec::with_capacity(kernels.len());
    let mut total_diff_vectors = 0usize;
    let mut total_mismatches = 0usize;
    let mut total_cert_steps = 0usize;
    let mut total_worker_us = 0u64;
    let mut orig_cost_sum = 0u64;
    let mut opt_cost_sum = 0u64;
    let mut orig_nodes_sum = 0usize;
    let mut opt_nodes_sum = 0usize;
    let mut monotonic_upgrades_count = 0usize;
    let mut rules_fired_global: BTreeSet<String> = BTreeSet::new();
    let mut per_group_counts: BTreeMap<String, usize> = BTreeMap::new();

    let mut first_steps_saved: Vec<AlgebraCertStep> = Vec::new();
    let mut first_prune_saved = false;
    let mut first_opt_digest_saved = String::new();

    for (k_idx, kern) in kernels.iter().enumerate() {
        let (orig_nodes, _, orig_cost, _) = compute_dag_metrics(&kern.graph, kern.cost_model);
        let (resp, us) = worker.optimize_ngraph(&kern.graph, kern.cost_model, budgets)?;
        total_worker_us += us;
        if resp.status != "ok" {
            bail!(
                "noble-egglog-worker failed on {}: status={} category={} msg={:?}",
                kern.kernel_id,
                resp.status,
                resp.category,
                resp.message
            );
        }
        let steps = resp.ngraph_cert_steps.unwrap_or_default();
        let prune = resp.prune_unreachable.unwrap_or(false);
        let (opt_graph, deriv) = replay_and_verify_cert3(&kern.graph, &steps, prune).map_err(|r| {
            anyhow::anyhow!("independent ngraph-cert/3 failed on {}: {}", kern.kernel_id, r.as_str())
        })?;
        let (opt_nodes, _, opt_cost, _) = compute_dag_metrics(&opt_graph, kern.cost_model);
        let orig_digest = logical_graph_digest(&kern.graph);
        let opt_digest = logical_graph_digest(&opt_graph);

        let param_names: Vec<String> = (0..kern.arity).map(|i| format!("p{i}")).collect();
        let unopt_noble_src = emit_noble_from_ngraph(&kern.graph, kern.arity, "solve")?;
        let opt_noble_src = emit_noble_from_ngraph(&opt_graph, kern.arity, "solve")?;

        // 128-vector 64-bit boundary differential verification (orig DAG == opt DAG == unopt Noble == opt Noble).
        let unopt_prog =
            compile_noble_skill(&unopt_noble_src, &param_names, &kern.kernel_id, &empty_lib)
                .map_err(|e| anyhow::anyhow!("compile unopt {}: {e}", kern.kernel_id))?;
        let opt_prog =
            compile_noble_skill(&opt_noble_src, &param_names, &kern.kernel_id, &empty_lib)
                .map_err(|e| anyhow::anyhow!("compile opt {}: {e}", kern.kernel_id))?;
        let vecs = generate_compiler_lab_128_vectors(
            &param_names,
            cfg.seed
                .wrapping_add(((k_idx as u64) + 1).wrapping_mul(0x9E37_79B9)),
        );
        let vecs = &vecs[..cfg.diff_vectors.min(vecs.len())];
        for v in vecs {
            let a = eval_ngraph_i64(&kern.graph, v)?;
            let b = eval_ngraph_i64(&opt_graph, v)?;
            let c = eval_noble_bv64_wrapping(&unopt_prog, v)?;
            let d = eval_noble_bv64_wrapping(&opt_prog, v)?;
            if !(a == b && a == c && a == d) {
                total_mismatches += 1;
            }
        }
        total_diff_vectors += vecs.len();
        if total_mismatches != 0 {
            bail!(
                "64-bit boundary parity mismatch on kernel {}",
                kern.kernel_id
            );
        }

        // Encode canonical recipes (`#t_orig`, `#t_opt`) via pluggable `CanonicalRecipeCodec`.
        let sig = StackEffectSignature::pure_i64(kern.arity);
        let orig_rec = codec
            .encode_canonical(
                &unopt_noble_src,
                &[],
                &sig,
                orig_cost,
                Some(orig_digest.clone()),
            )
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        let opt_rec = codec
            .encode_canonical(
                &opt_noble_src,
                &[],
                &sig,
                opt_cost,
                Some(opt_digest.clone()),
            )
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        let orig_term = codec.term_hash(&orig_rec);
        let opt_term = codec.term_hash(&opt_rec);

        let orig_tokens_owned = DefaultNobleRecipeCodec::canonicalize_noble_tokens(&unopt_noble_src)
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        let orig_tokens: Vec<&str> = orig_tokens_owned.iter().map(String::as_str).collect();
        let opt_tokens_owned = DefaultNobleRecipeCodec::canonicalize_noble_tokens(&opt_noble_src)
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        let opt_tokens: Vec<&str> = opt_tokens_owned.iter().map(String::as_str).collect();

        let ns = NamespaceName::parse(&kern.namespace).map_err(|e| anyhow::anyhow!("{e}"))?;

        let opt_cert = PortableProofCertificate::new(
            CertificateKind::NgraphCert3,
            orig_term.clone(),
            opt_term.clone(),
            tcb.clone(),
            serde_json::to_value(NgraphCert3Payload {
                original_graph: kern.graph.clone(),
                steps: steps.clone(),
                prune_unreachable: prune,
                expected_opt_digest: opt_digest.clone(),
                worker_version: worker.version_banner().to_string(),
                worker_binary_sha256: worker.binary_sha256().to_string(),
            })?,
        );

        if opt_term != orig_term && opt_cost < orig_cost {
            // Two-step monotonic upgrade: admit `#t_orig` (rev 1), then upgrade SAME namespace
            // to strictly lower-cost `#t_opt` inside the EXACT same `#eq` (rev 2)!
            let orig_id_cert = PortableProofCertificate::new(
                CertificateKind::NgraphCert3,
                orig_term.clone(),
                orig_term.clone(),
                tcb.clone(),
                serde_json::to_value(NgraphCert3Payload {
                    original_graph: kern.graph.clone(),
                    steps: Vec::new(),
                    prune_unreachable: false,
                    expected_opt_digest: orig_digest,
                    worker_version: worker.version_banner().to_string(),
                    worker_binary_sha256: worker.binary_sha256().to_string(),
                })?,
            );
            let (s1, _) = store
                .admit_tier0(
                    ns.clone(),
                    &orig_tokens,
                    orig_rec.clone(),
                    &codec,
                    &stepper,
                    &verifier,
                    &orig_id_cert,
                    Some(&orig_rec),
                )
                .map_err(|e| anyhow::anyhow!("admit orig {}: {e}", kern.kernel_id))?;
            let (s2, receipt) = store
                .admit_tier0(
                    ns.clone(),
                    &opt_tokens,
                    opt_rec,
                    &codec,
                    &stepper,
                    &verifier,
                    &opt_cert,
                    None,
                )
                .map_err(|e| anyhow::anyhow!("upgrade opt {}: {e}", kern.kernel_id))?;
            if s1.equiv_root != s2.equiv_root {
                bail!("equiv_root mismatch after upgrade on {}", kern.kernel_id);
            }
            for r in &receipt.rules_verified {
                rules_fired_global.insert(r.clone());
            }
            monotonic_upgrades_count += 1;
        } else {
            let (_, receipt) = store
                .admit_tier0(
                    ns.clone(),
                    &opt_tokens,
                    opt_rec,
                    &codec,
                    &stepper,
                    &verifier,
                    &opt_cert,
                    Some(&orig_rec),
                )
                .map_err(|e| anyhow::anyhow!("admit direct {}: {e}", kern.kernel_id))?;
            for r in &receipt.rules_verified {
                rules_fired_global.insert(r.clone());
            }
        }

        // Verify global pull returns the lowest-cost canonical `#t_opt`!
        let pulled = store
            .global_pull(&ns)
            .map_err(|e| anyhow::anyhow!("global_pull {}: {e}", kern.kernel_id))?;
        if pulled.term_hash != opt_term {
            bail!("global_pull returned wrong term on {}", kern.kernel_id);
        }

        if k_idx == 0 {
            first_steps_saved = steps;
            first_prune_saved = prune;
            first_opt_digest_saved = opt_digest;
        }

        orig_nodes_sum += orig_nodes;
        opt_nodes_sum += opt_nodes;
        orig_cost_sum += orig_cost;
        opt_cost_sum += opt_cost;
        total_cert_steps += deriv.transitions.len();
        *per_group_counts.entry(kern.group.to_string()).or_insert(0) += 1;

        artifacts.push(CertifiedKernelArtifact {
            namespace: kern.namespace.clone(),
            arity: kern.arity,
            unopt_noble_src,
            opt_noble_src,
            orig_term,
            opt_term,
            orig_cost,
            opt_cost,
            param_names,
        });
    }

    // -----------------------------------------------------------------------
    // 2. Exercise Tier-1 (`empirical.certified.*`, `rsi.gen1.promoted.*`) &
    //    Tier-2 (`rsi.quarantine.*`) Admission Gates
    // -----------------------------------------------------------------------
    let t1_sig = StackEffectSignature::pure_i64(2);
    let t1_rec_a = codec
        .encode_canonical("def router_v1 [ over over + nip nip ]", &[], &t1_sig, 6, None)
        .map_err(|e| anyhow::anyhow!("{e}"))?;
    let t1_ns_a = NamespaceName::parse("empirical.certified.swarm.bv64_router_v1")
        .map_err(|e| anyhow::anyhow!("{e}"))?;
    let t1_out_a = store
        .admit_tier1(
            t1_ns_a,
            &["over", "over", "+", "nip", "nip"],
            t1_rec_a,
            &codec,
            &stepper,
            &Tier1StatisticalReceipt {
                safety_bounds_verified: true,
                safety_receipt_sha256: sha256_hex(b"wave-c2-safety-receipt-v1"),
                lockbox_id: "envlab-blind-lockbox-c2-gen1".into(),
                lockbox_receipt_sha256: sha256_hex(b"wave-c2-lockbox-receipt-gen1"),
                lockbox_expected_stripped: true,
                cohort_discordant_pairs: vec![(5, 0), (6, 0), (5, 0), (4, 0), (5, 0), (4, 0), (5, 0), (6, 0)],
                alpha_allocated: 0.01,
                solo_net_gains: 2,
                solo_paired_losses: 0,
                require_zero_solo_regression: true,
                retention_regressions: 0,
                tcb_manifest: tcb.clone(),
            },
            None,
        )
        .map_err(|e| anyhow::anyhow!("Tier-1 admission failed: {e}"))?;

    let t1_rec_b = codec
        .encode_canonical("def selector_g1 [ over over * nip nip ]", &[], &t1_sig, 7, None)
        .map_err(|e| anyhow::anyhow!("{e}"))?;
    let t1_ns_b = NamespaceName::parse("rsi.gen1.promoted.bv64_selector_v1")
        .map_err(|e| anyhow::anyhow!("{e}"))?;
    let t1_out_b = store
        .admit_tier1(
            t1_ns_b,
            &["over", "over", "*", "nip", "nip"],
            t1_rec_b,
            &codec,
            &stepper,
            &Tier1StatisticalReceipt {
                safety_bounds_verified: true,
                safety_receipt_sha256: sha256_hex(b"wave-c2-safety-receipt-v2"),
                lockbox_id: "envlab-blind-lockbox-c2-gen2".into(),
                lockbox_receipt_sha256: sha256_hex(b"wave-c2-lockbox-receipt-gen2"),
                lockbox_expected_stripped: true,
                cohort_discordant_pairs: vec![(4, 0), (5, 0), (4, 0), (5, 0), (4, 0), (3, 0), (5, 0), (4, 0)],
                alpha_allocated: 0.01,
                solo_net_gains: 0,
                solo_paired_losses: 0,
                require_zero_solo_regression: true,
                retention_regressions: 0,
                tcb_manifest: tcb.clone(),
            },
            None,
        )
        .map_err(|e| anyhow::anyhow!("Tier-1 gen1 admission failed: {e}"))?;

    let q_rec = codec
        .encode_canonical("def draft_cand [ dup 3 * nip ]", &[], &StackEffectSignature::pure_i64(1), 5, None)
        .map_err(|e| anyhow::anyhow!("{e}"))?;
    let q_ns = NamespaceName::parse("rsi.quarantine.draft.unproven_cand_01")
        .map_err(|e| anyhow::anyhow!("{e}"))?;
    let q_stored = store
        .admit_tier2_quarantine(
            q_ns.clone(),
            &["dup", "3", "*", "nip"],
            q_rec,
            &codec,
            &stepper,
            &Tier2QuarantineReceipt {
                public_test_vectors_passed: 16,
                public_test_vectors_total: 16,
                tcb_manifest: tcb.clone(),
            },
        )
        .map_err(|e| anyhow::anyhow!("Tier-2 quarantine admission failed: {e}"))?;

    // -----------------------------------------------------------------------
    // 3. Freeze Pre-Eval Merkle Snapshot & Verify 100% Inclusion Proofs
    // -----------------------------------------------------------------------
    let cutoff_utc = Utc::now().format("%Y-%m-%dT%H:%M:%SZ").to_string();
    let snapshot = store.freeze_pre_eval_snapshot("wave-c2-pre-eval-merkle-v1", &cutoff_utc);
    snapshot
        .verify_root_integrity()
        .map_err(|e| anyhow::anyhow!("snapshot integrity failed: {e}"))?;
    let mut merkle_inclusion_verified = 0usize;
    for ns_name in snapshot.namespace_bindings.keys() {
        let proof = snapshot
            .inclusion_proof(ns_name)
            .map_err(|e| anyhow::anyhow!("inclusion proof {ns_name}: {e}"))?;
        if !proof.verify() {
            bail!("Merkle inclusion proof failed for {ns_name}");
        }
        merkle_inclusion_verified += 1;
    }

    // -----------------------------------------------------------------------
    // 4. 8/8 Adversarial Fail-Closed Tamper & Governance Rejection Suite
    // -----------------------------------------------------------------------
    let adversarial = run_8_adversarial_controls(
        &mut store,
        &worker,
        budgets,
        &tcb,
        &codec,
        &stepper,
        &verifier,
        &kernels[0],
        &artifacts[0],
        &first_steps_saved,
        first_prune_saved,
        &first_opt_digest_saved,
        &q_ns,
        &q_stored.term_hash,
        &snapshot,
    )?;

    // -----------------------------------------------------------------------
    // 5. `6,144`-Agent Concurrent Swarm Hash-Memoization CPU Benchmark (`rayon`)
    // -----------------------------------------------------------------------
    let emissions = build_6144_agent_swarm_emissions(
        &artifacts,
        cfg.swarm_agents,
        cfg.emissions_per_agent,
        cfg.seed,
    );
    let total_emissions = emissions.len();

    // Build canonical source lookup for cold-miss compilation of `#eq` canonical representatives.
    let mut canonical_source_by_term: BTreeMap<TermHash, (String, Vec<String>)> = BTreeMap::new();
    for art in &artifacts {
        canonical_source_by_term.insert(
            art.opt_term.clone(),
            (art.opt_noble_src.clone(), art.param_names.clone()),
        );
        canonical_source_by_term
            .entry(art.orig_term.clone())
            .or_insert_with(|| (art.unopt_noble_src.clone(), art.param_names.clone()));
    }

    // Arm A: Unmemoized `6,144`-agent concurrent re-execution (parse + static stack-check + VM eval every time).
    let t_base = Instant::now();
    let baseline_outputs: Result<Vec<i64>> = emissions
        .par_iter()
        .map(|em| {
            let empty_local: BTreeMap<String, NobleProgram> = BTreeMap::new();
            let prog = compile_noble_skill(
                &em.emitted_source,
                &em.param_names,
                "swarm_unmemoized",
                &empty_local,
            )
            .map_err(|e| anyhow::anyhow!("baseline compile failed: {e}"))?;
            eval_noble_bv64_wrapping(&prog, &em.inputs)
        })
        .collect();
    let baseline_outputs = baseline_outputs?;
    let baseline_wall_ms = t_base.elapsed().as_secs_f64() * 1_000.0;

    // Arm B: `#t` / `#eq` Content-Addressed Hash-Memoized `6,144`-agent execution (cold cache at start,
    // seeded ONLY with `#eq` canonical forwarding pointers from the frozen store!).
    let memo: SwarmHashMemoTable<CompiledSwarmKernel> = SwarmHashMemoTable::new();
    memo.seed_equiv_forwarding(&store);
    let t_memo = Instant::now();
    let memo_results: Result<Vec<(i64, ResolutionEvent)>> = emissions
        .par_iter()
        .map(|em| {
            let sig = StackEffectSignature::pure_i64(em.arity);
            let rec = codec
                .encode_canonical(&em.emitted_source, &[], &sig, 0, None)
                .map_err(|e| anyhow::anyhow!("canonical encode failed: {e}"))?;
            let term_hash = codec.term_hash(&rec);
            let (compiled, resolved_term, _hit) = memo.get_or_insert_with(&term_hash, |canon_t| {
                let (src, pnames) = canonical_source_by_term
                    .get(canon_t)
                    .map(|(s, p)| (s.as_str(), p.as_slice()))
                    .unwrap_or((em.emitted_source.as_str(), em.param_names.as_slice()));
                let empty_local: BTreeMap<String, NobleProgram> = BTreeMap::new();
                let prog = compile_noble_skill(src, pnames, "swarm_memoized", &empty_local)
                    .map_err(|e| anyhow::anyhow!("memo cold compile failed: {e}"))?;
                Ok::<CompiledSwarmKernel, anyhow::Error>(CompiledSwarmKernel {
                    noble_prog: Arc::new(prog),
                })
            })?;
            let val = eval_noble_bv64_wrapping(&compiled.noble_prog, &em.inputs)?;
            let ev = ResolutionEvent {
                step_index: em.step_index,
                agent_id: em.agent_id,
                namespace: Some(em.namespace.clone()),
                resolved_term,
            };
            Ok((val, ev))
        })
        .collect();
    let memo_results = memo_results?;
    let memoized_wall_ms = t_memo.elapsed().as_secs_f64() * 1_000.0;

    // Verify 100% exact 64-bit output parity between Arm A and Arm B across all 49,152 evaluations!
    let mut swarm_parity_mismatches = 0usize;
    let mut checksum_base = 0x9E37_79B9_7F4A_7C15_u64;
    let mut checksum_memo = 0x9E37_79B9_7F4A_7C15_u64;
    let mut resolution_events = Vec::with_capacity(total_emissions);
    for (b_val, (m_val, ev)) in baseline_outputs.iter().zip(memo_results.into_iter()) {
        if *b_val != m_val {
            swarm_parity_mismatches += 1;
        }
        checksum_base = checksum_base.rotate_left(7) ^ b_val.cast_unsigned();
        checksum_memo = checksum_memo.rotate_left(7) ^ m_val.cast_unsigned();
        resolution_events.push(ev);
    }
    if swarm_parity_mismatches != 0 || checksum_base != checksum_memo {
        bail!(
            "6,144-agent swarm checksum mismatch: mismatches={swarm_parity_mismatches}, base={checksum_base:016x}, memo={checksum_memo:016x}"
        );
    }

    // Run fail-closed Anti-Contamination Auditor over ALL 49,152 logged `#t` resolutions!
    let audit_report =
        AntiContaminationAuditor::audit_resolutions(&snapshot, &resolution_events, &BTreeSet::new())
            .map_err(|e| anyhow::anyhow!("anti-contamination audit failed: {e}"))?;

    let memo_stats = memo.stats();
    let speedup = baseline_wall_ms / memoized_wall_ms.max(1e-6);
    let baseline_ops_per_sec = (total_emissions as f64) / (baseline_wall_ms / 1_000.0).max(1e-9);
    let memoized_ops_per_sec = (total_emissions as f64) / (memoized_wall_ms / 1_000.0).max(1e-9);

    let report = sort_json_value(&json!({
        "format": GODEL_CORPUS_C2_FORMAT,
        "status": "COMPLETE",
        "enabled": true,
        "regime": "symbolic_godel_corpus_verification",
        "alpha_spent": 0.0,
        "gpu_wall_secs": 0.0,
        "teacher_calls": 0,
        "optimizer_updates": 0,
        "ground_truth_peeking": false,
        "total_cpu_wall_secs": t0.elapsed().as_secs_f64(),
        "tcb_revision_manifest": tcb,
        "tcb_manifest_digest": store.pinned_tcb().manifest_digest(),
        "pluggable_traits": {
            "canonical_recipe_codec": codec.codec_version(),
            "experimental_spec_p_id_04": true,
            "prefix_effect_stepper": stepper.stepper_id(),
            "portable_proof_verifier": verifier.verifier_id(),
        },
        "tier0_live_egglog_admission": {
            "kernels_certified": artifacts.len(),
            "kernels_total": 64,
            "all_64_certified": artifacts.len() == 64,
            "per_group_counts": per_group_counts,
            "monotonic_same_eq_upgrades": monotonic_upgrades_count,
            "total_64bit_boundary_vectors_verified": total_diff_vectors,
            "total_64bit_mismatches": total_mismatches,
            "total_cert3_steps_verified": total_cert_steps,
            "distinct_rules_verified_live": rules_fired_global.into_iter().collect::<Vec<_>>(),
            "dag_nodes_before": orig_nodes_sum,
            "dag_nodes_after": opt_nodes_sum,
            "dag_node_reduction_pct": 100.0 * ((orig_nodes_sum.saturating_sub(opt_nodes_sum)) as f64) / (orig_nodes_sum.max(1) as f64),
            "cost_before": orig_cost_sum,
            "cost_after": opt_cost_sum,
            "cost_reduction_pct": 100.0 * ((orig_cost_sum.saturating_sub(opt_cost_sum)) as f64) / (orig_cost_sum.max(1) as f64),
            "total_worker_elapsed_us": total_worker_us,
            "mean_worker_us_per_kernel": (total_worker_us as f64) / (artifacts.len().max(1) as f64),
        },
        "tier1_and_tier2_governance": {
            "tier1_admitted_count": 2,
            "tier1_empirical_certified_p_one_sided": t1_out_a.stratified_stats.p_one_sided,
            "tier1_gen1_promoted_p_one_sided": t1_out_b.stratified_stats.p_one_sided,
            "tier1_alpha_allocated": 0.01,
            "tier2_quarantine_admitted_count": 1,
            "store_total_terms": store.term_count(),
            "store_total_equiv_classes": store.equiv_class_count(),
            "store_total_namespaces": store.namespace_count(),
        },
        "frozen_pre_eval_merkle_snapshot": {
            "snapshot_id": snapshot.snapshot_id,
            "cutoff_utc": snapshot.cutoff_utc,
            "merkle_root": snapshot.merkle_root,
            "merkle_root_verified": true,
            "leaf_count": snapshot.leaves.len(),
            "globally_pullable_namespaces": snapshot.namespace_bindings.len(),
            "merkle_inclusion_proofs_verified": merkle_inclusion_verified,
            "allowed_terms_count": snapshot.allowed_terms.len(),
            "quarantined_terms_segregated": snapshot.quarantined_terms.len(),
            "anti_contamination_audit": {
                "clean": audit_report.clean,
                "total_resolutions_audited": audit_report.total_resolutions_audited,
                "distinct_terms_resolved": audit_report.distinct_terms_resolved,
                "post_cutoff_violations": audit_report.post_cutoff_violations,
                "lockbox_leak_violations": audit_report.lockbox_leak_violations,
                "quarantine_leak_violations": audit_report.quarantine_leak_violations,
                "namespace_drift_violations": audit_report.namespace_drift_violations,
            },
        },
        "adversarial_tamper_and_governance_controls": adversarial,
        "swarm_6144_hash_memoization_benchmark": {
            "swarm_agents": cfg.swarm_agents,
            "emissions_per_agent": cfg.emissions_per_agent,
            "total_emissions_evaluated": total_emissions,
            "distinct_source_kernels": artifacts.len(),
            "distinct_deduplicated_canonical_terms": memo_stats.cached_entries,
            "cpu_threads_rayon": rayon::current_num_threads(),
            "parity_mismatches": swarm_parity_mismatches,
            "checksum_baseline_hex": format!("{checksum_base:016x}"),
            "checksum_memoized_hex": format!("{checksum_memo:016x}"),
            "baseline_unmemoized_wall_ms": baseline_wall_ms,
            "godel_memoized_wall_ms": memoized_wall_ms,
            "speedup_vs_reexecution": speedup,
            "baseline_evals_per_sec": baseline_ops_per_sec,
            "memoized_evals_per_sec": memoized_ops_per_sec,
            "memo_stats": memo_stats,
        },
    }));

    assert_no_c2_host_leaks(&report)?;
    if let Some(parent) = cfg.evidence_out.parent() {
        fs::create_dir_all(parent).context("create wave-c2 evidence parent dir")?;
    }
    fs::write(&cfg.evidence_out, serde_json::to_string_pretty(&report)? + "\n")
        .context("write wave-c2 evidence JSON")?;
    Ok(report)
}

// ---------------------------------------------------------------------------
// Unit Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::noble_egglog_cert::Cert3Rule;

    #[test]
    fn c2_disabled_report_is_default_off_and_leak_free() {
        let rep = disabled_report();
        assert_eq!(rep["format"], GODEL_CORPUS_C2_FORMAT);
        assert_eq!(rep["status"], "disabled_default_off");
        assert_eq!(rep["enabled"], false);
        assert_eq!(rep["alpha_spent"], 0.0);
        assert_eq!(rep["gpu_wall_secs"], 0.0);
        assert_eq!(rep["teacher_calls"], 0);
        assert_eq!(rep["optimizer_updates"], 0);
        assert_no_c2_host_leaks(&rep).expect("clean disabled report");

        let cfg = GodelCorpusC2Config::default();
        assert!(!cfg.enabled);
        assert_eq!(run_godel_corpus_c2(&cfg).unwrap(), rep);
    }

    #[test]
    fn c2_firewalls_block_protected_paths_and_host_leaks() {
        assert!(assert_writable_c2_evidence_path(Path::new(DEFAULT_C2_EVIDENCE_OUT), "out").is_ok());
        assert!(assert_writable_c2_evidence_path(Path::new("runs/coord/r2/best/bundle/x.json"), "out").is_err());
        assert!(assert_writable_c2_evidence_path(Path::new("/home/u/git/noble/foo.json"), "out").is_err());
        assert!(assert_no_c2_host_leaks(&json!({"ok": "data/evidence/wave_c2.json"})).is_ok());
        assert!(assert_no_c2_host_leaks(&json!({"bad": format!("{}1.2", concat!("100", ".", "64", "."))})).is_err());
        assert!(assert_no_c2_host_leaks(&json!({"bad": format!("{}-{}", "spark", "0003")})).is_err());
    }

    #[test]
    fn c2_64_bv64_kernels_build_and_pass_noble_kernel_prefix_stepper() {
        let kernels = build_64_wave_c2_bv64_kernels().expect("build 64 kernels");
        assert_eq!(kernels.len(), 64);
        let stepper = NobleLang8ade7e1fPrefixStepper;
        let codec = NobleLang8ade7e1fRecipeCodec;
        let mut unique_ns = BTreeSet::new();
        for k in &kernels {
            assert!(unique_ns.insert(k.namespace.clone()), "dup ns {}", k.namespace);
            let ns = NamespaceName::parse(&k.namespace).expect("valid core.proven ns");
            assert_eq!(ns.as_str(), k.namespace);
            let src = emit_noble_from_ngraph(&k.graph, k.arity, "solve").expect("emit noble");
            let sig = StackEffectSignature::pure_i64(k.arity);
            let rec = codec
                .encode_canonical(&src, &[], &sig, 10, Some(logical_graph_digest(&k.graph)))
                .expect("encode canonical");
            let toks_owned = DefaultNobleRecipeCodec::canonicalize_noble_tokens(&src).unwrap();
            let toks: Vec<&str> = toks_owned.iter().map(String::as_str).collect();
            let st = stepper.verify_program(&toks, &sig).expect("prefix + kernel check");
            assert!(st.complete);
            assert_eq!(st.stack_depth, 1);
            assert!(codec.term_hash(&rec).as_str().starts_with("#t:"));
        }
    }

    #[test]
    fn c2_live_cert3_verifier_accepts_valid_and_rejects_tampered_offline() {
        let tcb = TcbRevisionManifest {
            noble_commit: "8ade7e1f".into(),
            egglog_version: "egglog 3.0.0".into(),
            rsilab_commit: "8dfbf62f".into(),
            cuda_kernel_rev: "cpu-only-none".into(),
            ngraph_cert_revision: NGRAPH_CERT3_REVISION.into(),
            worker_binary_sha256: Some(sha256_hex(b"offline-worker")),
        };
        let g = NgraphGraph {
            profile: NGRAPH_I64_PROFILE.into(),
            nodes: vec![
                NgraphNode::Input { slot: 0 },
                NgraphNode::Const { value: 0 },
                NgraphNode::I64Add { a: 0, b: 1 },
            ],
            outputs: vec![2],
            input_facts: Vec::new(),
        };
        let step = AlgebraCertStep {
            rule_token: Cert3Rule::NeutralAddRight as u64,
            rule_name: Cert3Rule::NeutralAddRight.name().into(),
            node: 2,
            operands: [0, 1],
            aux: 0,
            first_bits: 0,
            second_bits: 0,
            claimed: 0,
        };
        let (opt_g, _) = replay_and_verify_cert3(&g, &[step.clone()], true).unwrap();
        let codec = NobleLang8ade7e1fRecipeCodec;
        let stepper = NobleLang8ade7e1fPrefixStepper;
        let verifier = LiveNgraphCert3ProofVerifier;
        let sig = StackEffectSignature::pure_i64(1);
        let orig_src = emit_noble_from_ngraph(&g, 1, "solve").unwrap();
        let opt_src = emit_noble_from_ngraph(&opt_g, 1, "solve").unwrap();
        let orig_rec = codec.encode_canonical(&orig_src, &[], &sig, 5, None).unwrap();
        let opt_rec = codec.encode_canonical(&opt_src, &[], &sig, 1, None).unwrap();
        let orig_h = codec.term_hash(&orig_rec);
        let opt_h = codec.term_hash(&opt_rec);

        let cert = PortableProofCertificate::new(
            CertificateKind::NgraphCert3,
            orig_h.clone(),
            opt_h.clone(),
            tcb.clone(),
            serde_json::to_value(NgraphCert3Payload {
                original_graph: g.clone(),
                steps: vec![step],
                prune_unreachable: true,
                expected_opt_digest: logical_graph_digest(&opt_g),
                worker_version: "noble-egglog-worker 0.1.0 (egglog 3.0.0)".into(),
                worker_binary_sha256: sha256_hex(b"offline-worker"),
            })
            .unwrap(),
        );
        let mut store = GodelCorpusStore::new(tcb.clone());
        let ns = NamespaceName::parse("core.proven.unit.neutral_add").unwrap();
        let opt_toks_owned = DefaultNobleRecipeCodec::canonicalize_noble_tokens(&opt_src).unwrap();
        let opt_toks: Vec<&str> = opt_toks_owned.iter().map(String::as_str).collect();
        let (stored, receipt) = store
            .admit_tier0(
                ns,
                &opt_toks,
                opt_rec.clone(),
                &codec,
                &stepper,
                &verifier,
                &cert,
                Some(&orig_rec),
            )
            .expect("admit valid cert/3");
        assert_eq!(stored.term_hash, opt_h);
        assert_eq!(receipt.steps_verified, 2);

        // Tamper expected_opt_digest -> MUST fail closed!
        let bad_cert = PortableProofCertificate::new(
            CertificateKind::NgraphCert3,
            orig_h,
            opt_h,
            tcb,
            serde_json::to_value(NgraphCert3Payload {
                original_graph: g,
                steps: Vec::new(),
                prune_unreachable: false,
                expected_opt_digest: sha256_hex(b"wrong-digest"),
                worker_version: "noble-egglog-worker 0.1.0 (egglog 3.0.0)".into(),
                worker_binary_sha256: sha256_hex(b"offline-worker"),
            })
            .unwrap(),
        );
        assert!(matches!(
            verifier.verify_certificate(&bad_cert, store.pinned_tcb()),
            Err(GodelAdmissionError::ProofVerificationRejected { code, .. }) if code == "opt-digest-mismatch"
        ));
    }
}
