#![forbid(unsafe_code)]

//! Wave N3 (`noble-egglog-cert`): Real `OnixResearch/noble-lang @ 8ade7e1f` `egglog 3.0.0`
//! `ngraph-opt` & `ngraph-cert/3` Lean-Proved 13-Rule BitVec-64 DAG Verification Benchmark.
//!
//! Invokes the REAL out-of-TCB `noble-egglog-worker` (`egglog 3.0.0`) binary supplied strictly
//! via `--noble-egglog-worker <path>` (CLI-only, never hardcoded) across four real corpora:
//!
//! 1. **Corpus A — All `16` Wave N1 Canonical Rust-DSL → Noble Lowered Functions** (`8` Track-1 +
//!    `8` Track-2; `genuine_wave_n1_canonical_lowerings`), comparing 3-way execution latency,
//!    token/AST/DAG compactness, and exact `128`-vector 64-bit boundary parity (`0` mismatches)
//!    across:
//!    - Rust-DSL Bytecode (`SkillBytecodeProgram`),
//!    - Unoptimized Lowered Noble (`noble-lang @ 8ade7e1f`),
//!    - `egglog 3.0.0` `ngraph-opt` Optimized + `ngraph-cert/3` Lean-Witness-Certified Noble.
//! 2. **Corpus B — `12` Representative Wave N2 Rust-DSL Templates**
//!    (`synthetic_representative_templates_not_raw_rwkv7_outputs`): hand-authored representative
//!    Rust-DSL templates modeling the Wave N2 Track-1/Track-2 families with injected algebraic
//!    redundancies (`+ 0`, `* 1`, `x - x`, CSE, `* 2`), NOT raw loaded `RWKV-7` checkpoint emissions.
//! 3. **Corpus C — `24` H1-B Constant-Parameterized Synthetic `ngraph-i64/0` Surrogate DAGs**
//!    (`shared_20node_synthetic_ngraph_i64_template_parameterized_by_h1b_constants_not_bitwise_rust_lowering`):
//!    shared 20-node redundant `ngraph-i64/0` algebraic DAG template parameterized by the 24
//!    `compiler-lab` H1-B wrapping constants (actual H1-B bitwise shifts/XORs/rotates are outside
//!    `ngraph-i64/0`'s `{add, sub, mul, eq}` subset), evaluated under `nodes`, `belt`, and `u32-pair`.
//! 4. **Corpus D — `12` Synthetic Redundant BV64 Algebraic DAG Benchmarks**
//!    (`synthetic_bv64_benchmarks`) systematically exercising all active Lean 4.35-proved
//!    `ngraph-cert/3` algebraic rewrite rules (tokens `0..=15` + `PruneUnreachable`), guarded
//!    `ngraph-cert-scoped/0`, and `EGG-P1` Lean 4.35 `BitVec 64` theorem synthesis, PLUS `8`
//!    fail-closed `EGG-CASE` adversarial tamper / unknown-rule / outside-profile / trapping-div
//!    negative controls.
//!
//! Governance & Hygiene:
//! - Strictly default-off (`--enable-experiment`), `alpha_spent = 0.0`, `teacher_calls = 0`,
//!   `optimizer_updates = 0`, `ground_truth_peeking = false`, `cross_arm_memoization = false`,
//!   zero mutations to active ledgers/VAL/lockboxes/bundle, zero host-local paths or IPs in code
//!   or JSON reports.

use crate::autonomous_loop::assert_writable_autonomous_loop_dir;
use crate::backend::sort_json_value;
use crate::grow_consolidate::assert_no_host_local_paths;
use crate::hard_frontier_bench::build_h1b_tasks;
use crate::lisp_composition::LispTaskFamily;
use crate::noble_lang_bench::{
    NobleItem, NobleProgram, Track2Family, compile_noble_skill, eval_noble_skill,
    generate_compiler_lab_128_vectors, reference_triplet_for_track1, reference_triplet_for_track2,
};
use crate::noble_sleep_lower::lower_rust_dsl_to_noble;
use crate::skill_cache::{
    SkillBytecodeProgram, SkillValue, assert_writable_skill_cache_dir, execute_bytecode,
};
use crate::tts_synthesis::{
    BinOp as DslBinOp, Expr as DslExpr, Stmt as DslStmt, compile_dsl_to_bytecode, parse_dsl_ast,
};
use anyhow::{Context, Result, bail};
use rsi_compiler::sha256_bytes;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::Instant;

// ---------------------------------------------------------------------------
// Wave N3 Constants, Config & Host/IP Leak Firewall
// ---------------------------------------------------------------------------

pub const NOBLE_EGGLOG_CERT_FORMAT: &str = "rwkv-clm-noble-egglog-cert/1";
pub const NOBLE_EGGLOG_CERT_RESULTS_FILE: &str = "WAVE_N3_NOBLE_EGGLOG_CERT_RESULTS.json";
pub const NGRAPH_CERT3_REVISION: &str = "ngraph-cert/3";
pub const NGRAPH_SEM0_REVISION: &str = "ngraph-sem/0";
pub const NGRAPH_I64_PROFILE: &str = "ngraph-i64/0";
pub const NGRAPH_CERT3_MAX_STEPS: usize = 256;

pub const DEFAULT_N3_RUN_ROOT: &str = "runs/wave-n3/20261129-noble-egglog-cert";
pub const DEFAULT_N3_SEED: u64 = 20_261_129_903;
pub const DEFAULT_N3_DIFF_VECTORS: usize = 128;
pub const DEFAULT_N3_BENCH_ITERS: usize = 1_500;
pub const DEFAULT_N3_MAX_ITERATIONS: usize = 64;
pub const DEFAULT_N3_MAX_ENODES: usize = 50_000;
pub const DEFAULT_N3_MAX_STEPS: usize = 256;
pub const DEFAULT_N3_NOBLE_COMMIT: &str = "8ade7e1f";

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NobleEgglogCertConfig {
    pub enabled: bool,
    pub run_root: PathBuf,
    pub results_out: Option<PathBuf>,
    /// Path to compiled `noble-egglog-worker` binary (`egglog 3.0.0`); CLI-only, never hardcoded.
    pub noble_egglog_worker: Option<PathBuf>,
    pub seed: u64,
    pub diff_vectors: usize,
    pub bench_iters: usize,
    pub max_iterations: usize,
    pub max_enodes: usize,
    pub max_steps: usize,
    pub noble_commit: String,
    pub rsilab_commit: String,
}

impl Default for NobleEgglogCertConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            run_root: PathBuf::from(DEFAULT_N3_RUN_ROOT),
            results_out: None,
            noble_egglog_worker: None,
            seed: DEFAULT_N3_SEED,
            diff_vectors: DEFAULT_N3_DIFF_VECTORS,
            bench_iters: DEFAULT_N3_BENCH_ITERS,
            max_iterations: DEFAULT_N3_MAX_ITERATIONS,
            max_enodes: DEFAULT_N3_MAX_ENODES,
            max_steps: DEFAULT_N3_MAX_STEPS,
            noble_commit: DEFAULT_N3_NOBLE_COMMIT.into(),
            rsilab_commit: "unpinned".into(),
        }
    }
}

pub fn disabled_report() -> Value {
    sort_json_value(&json!({
        "format": NOBLE_EGGLOG_CERT_FORMAT,
        "status": "disabled_default_off",
        "enabled": false,
        "regime": "symbolic_compiler_verification",
        "alpha_spent": 0.0,
        "teacher_calls": 0,
        "optimizer_updates": 0,
        "ground_truth_peeking": false,
        "cross_arm_memoization": false,
        "ngraph_cert_revision": NGRAPH_CERT3_REVISION,
        "noble_commit": DEFAULT_N3_NOBLE_COMMIT,
    }))
}

pub fn assert_no_n3_host_leaks(report: &Value) -> Result<()> {
    assert_no_host_local_paths(report)?;
    let serialized = serde_json::to_string(report)?;
    let forbidden = [
        concat!("192", ".", "168", "."),
        concat!("127", ".", "0", ".", "0", ".", "1"),
        concat!("http://", "10", "."),
        concat!("spark", "-", "0001"),
        concat!("spark", "-", "0002"),
        concat!("spark", "-", "0003"),
        concat!("/", "home", "/"),
        concat!("/", "Users", "/"),
        concat!("/", "nix", "/", "store", "/"),
    ];
    for pat in forbidden {
        if serialized.contains(pat) {
            bail!("Wave N3 leak firewall blocked forbidden token `{pat}` in report");
        }
    }
    Ok(())
}

pub fn assert_writable_n3_path(path: &Path, label: &str) -> Result<()> {
    assert_writable_skill_cache_dir(path, label)?;
    assert_writable_autonomous_loop_dir(path, label)?;
    Ok(())
}

// ---------------------------------------------------------------------------
// `noble-lang @ 8ade7e1f` Wire Protocol Types (`tools/egglog-worker`)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "kebab-case")]
pub enum NgraphNode {
    Input { slot: u32 },
    Const { value: i64 },
    I64Add { a: u32, b: u32 },
    I64Sub { a: u32, b: u32 },
    I64Mul { a: u32, b: u32 },
    I64Eq { a: u32, b: u32 },
    I64Div { a: u32, b: u32 },
    GuardExact { value_node: u32, exact: i64 },
    F32Op { name: String },
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct InputFact {
    pub node: u32,
    pub exact: i64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum NgraphCostModel {
    Nodes,
    Belt,
    U32Pair,
}

impl NgraphCostModel {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Nodes => "nodes",
            Self::Belt => "belt",
            Self::U32Pair => "u32-pair",
        }
    }
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct WorkerBudgets {
    pub max_iterations: usize,
    pub max_enodes: usize,
    pub max_steps: usize,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AlgebraCertStep {
    pub rule_token: u64,
    pub rule_name: String,
    pub node: u32,
    pub operands: [u32; 2],
    pub aux: u32,
    pub first_bits: u64,
    pub second_bits: u64,
    pub claimed: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ScopedCertStep {
    pub kind: String,
    pub node: u32,
    pub operands: [u32; 2],
    pub first_scope: String,
    pub first_guard: Option<u32>,
    pub first_bits: u64,
    pub second_scope: String,
    pub second_guard: Option<u32>,
    pub second_bits: u64,
    pub claimed: u64,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct ProducerStats {
    #[serde(default)]
    pub iterations: usize,
    #[serde(default)]
    pub enodes: usize,
    #[serde(default)]
    pub elapsed_ms: u64,
    #[serde(default)]
    pub rules_used: Vec<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CostSummary {
    pub orig_alloc_cost: u64,
    pub opt_alloc_cost: u64,
    pub orig_step_cost: u64,
    pub opt_step_cost: u64,
    pub orig_nodes: usize,
    pub opt_nodes: usize,
    pub orig_depth: usize,
    pub opt_depth: usize,
    pub orig_model_cost: u64,
    pub opt_model_cost: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct WorkerResponse {
    pub schema: String,
    pub status: String,
    pub category: String,
    #[serde(default)]
    pub message: Option<String>,
    #[serde(default)]
    pub lean_proof: Option<String>,
    #[serde(default)]
    pub lean_theorem: Option<String>,
    #[serde(default)]
    pub preuse_term: Option<String>,
    #[serde(default)]
    pub ngraph_cert_steps: Option<Vec<AlgebraCertStep>>,
    #[serde(default)]
    pub scoped_cert_steps: Option<Vec<ScopedCertStep>>,
    #[serde(default)]
    pub prune_unreachable: Option<bool>,
    #[serde(default)]
    pub cost_summary: Option<CostSummary>,
    #[serde(default)]
    pub stats: ProducerStats,
}

// ---------------------------------------------------------------------------
// Independent Clean-Room `ngraph-i64/0` Graph, Belt Cost & `ngraph-cert/3` Checker
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct NgraphGraph {
    pub profile: String,
    pub nodes: Vec<NgraphNode>,
    pub outputs: Vec<u32>,
    pub input_facts: Vec<InputFact>,
}

/// All 16 Lean 4.35-proved `ngraph-cert/3` algebraic rewrite rule tokens (`0..=15`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Cert3Rule {
    FoldAddConstants,   // 0
    NeutralAddLeft,     // 1
    NeutralMulRight,    // 2
    FoldSubConstants,   // 3 (new in ngraph-cert/3)
    FoldMulConstants,   // 4 (new)
    NeutralAddRight,    // 5 (new)
    NeutralSubRight,    // 6 (new)
    NeutralMulLeft,     // 7 (new)
    AbsorbMulZeroLeft,  // 8 (new)
    AbsorbMulZeroRight, // 9 (new)
    CancelSubSelf,      // 10 (new)
    AddComm,            // 11 (new)
    MulComm,            // 12 (new)
    MulTwoToAdd,        // 13 (new)
    AddSelfToMulTwo,    // 14 (new)
    ShareDuplicate,     // 15 (new)
}

impl Cert3Rule {
    pub const fn from_token(tok: u64) -> Option<Self> {
        match tok {
            0 => Some(Self::FoldAddConstants),
            1 => Some(Self::NeutralAddLeft),
            2 => Some(Self::NeutralMulRight),
            3 => Some(Self::FoldSubConstants),
            4 => Some(Self::FoldMulConstants),
            5 => Some(Self::NeutralAddRight),
            6 => Some(Self::NeutralSubRight),
            7 => Some(Self::NeutralMulLeft),
            8 => Some(Self::AbsorbMulZeroLeft),
            9 => Some(Self::AbsorbMulZeroRight),
            10 => Some(Self::CancelSubSelf),
            11 => Some(Self::AddComm),
            12 => Some(Self::MulComm),
            13 => Some(Self::MulTwoToAdd),
            14 => Some(Self::AddSelfToMulTwo),
            15 => Some(Self::ShareDuplicate),
            _ => None,
        }
    }

    pub const fn name(self) -> &'static str {
        match self {
            Self::FoldAddConstants => "fold-add-constants",
            Self::NeutralAddLeft => "neutral-add-left",
            Self::NeutralMulRight => "neutral-mul-right",
            Self::FoldSubConstants => "fold-sub-constants",
            Self::FoldMulConstants => "fold-mul-constants",
            Self::NeutralAddRight => "neutral-add-right",
            Self::NeutralSubRight => "neutral-sub-right",
            Self::NeutralMulLeft => "neutral-mul-left",
            Self::AbsorbMulZeroLeft => "absorb-mul-zero-left",
            Self::AbsorbMulZeroRight => "absorb-mul-zero-right",
            Self::CancelSubSelf => "cancel-sub-self",
            Self::AddComm => "add-comm",
            Self::MulComm => "mul-comm",
            Self::MulTwoToAdd => "mul-two-to-add",
            Self::AddSelfToMulTwo => "add-self-to-mul-two",
            Self::ShareDuplicate => "share-duplicate",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Cert3Action {
    Rewrite(AlgebraCertStep),
    PruneUnreachable,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Cert3Transition {
    pub action: Cert3Action,
    pub before_digest: String,
    pub after_digest: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Cert3Derivation {
    pub revision: String,
    pub model: String,
    pub transitions: Vec<Cert3Transition>,
    pub left_digest: String,
    pub right_digest: String,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cert3Refusal {
    StaleRevision,
    StaleModel,
    TooManySteps,
    UnknownRuleToken,
    Malformed,
    ConstantMismatch,
    ClaimMismatch,
    OrderViolation,
    EndpointMismatch,
    ResultMismatch,
}

impl Cert3Refusal {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::StaleRevision => "stale-revision",
            Self::StaleModel => "stale-model",
            Self::TooManySteps => "too-many-steps",
            Self::UnknownRuleToken => "unknown-rule-token",
            Self::Malformed => "malformed",
            Self::ConstantMismatch => "constant-mismatch",
            Self::ClaimMismatch => "claim-mismatch",
            Self::OrderViolation => "order-violation",
            Self::EndpointMismatch => "endpoint-mismatch",
            Self::ResultMismatch => "result-mismatch",
        }
    }
}

pub fn is_total_i64_graph(g: &NgraphGraph) -> bool {
    if g.profile != NGRAPH_I64_PROFILE {
        return false;
    }
    g.nodes.iter().all(|n| {
        matches!(
            n,
            NgraphNode::Input { .. }
                | NgraphNode::Const { .. }
                | NgraphNode::I64Add { .. }
                | NgraphNode::I64Sub { .. }
                | NgraphNode::I64Mul { .. }
                | NgraphNode::I64Eq { .. }
        )
    })
}

pub fn logical_graph_digest(g: &NgraphGraph) -> String {
    let mut buf = String::with_capacity(g.nodes.len() * 24 + 64);
    buf.push_str(&g.profile);
    buf.push('|');
    for n in &g.nodes {
        match *n {
            NgraphNode::Input { slot } => buf.push_str(&format!("in:{slot};")),
            NgraphNode::Const { value } => buf.push_str(&format!("c:{value};")),
            NgraphNode::I64Add { a, b } => buf.push_str(&format!("add:{a},{b};")),
            NgraphNode::I64Sub { a, b } => buf.push_str(&format!("sub:{a},{b};")),
            NgraphNode::I64Mul { a, b } => buf.push_str(&format!("mul:{a},{b};")),
            NgraphNode::I64Eq { a, b } => buf.push_str(&format!("eq:{a},{b};")),
            NgraphNode::I64Div { a, b } => buf.push_str(&format!("div:{a},{b};")),
            NgraphNode::GuardExact { value_node, exact } => {
                buf.push_str(&format!("grd:{value_node}={exact};"))
            }
            NgraphNode::F32Op { ref name } => buf.push_str(&format!("f32:{name};")),
        }
    }
    buf.push_str("|out:");
    for o in &g.outputs {
        buf.push_str(&format!("{o},"));
    }
    sha256_bytes(buf.as_bytes())
}

fn const_bits(g: &NgraphGraph, id: u32) -> Option<u64> {
    match g.nodes.get(id as usize)? {
        NgraphNode::Const { value } => Some(value.cast_unsigned()),
        _ => None,
    }
}

fn checked_const_bits(g: &NgraphGraph, id: u32, declared: u64) -> Result<u64, Cert3Refusal> {
    let actual = const_bits(g, id).ok_or(Cert3Refusal::Malformed)?;
    if actual != declared {
        return Err(Cert3Refusal::ConstantMismatch);
    }
    Ok(actual)
}

fn rewire_graph(g: &mut NgraphGraph, from: u32, to: u32) {
    let rep = |x: u32| if x == from { to } else { x };
    for node in &mut g.nodes {
        match node {
            NgraphNode::I64Add { a, b }
            | NgraphNode::I64Sub { a, b }
            | NgraphNode::I64Mul { a, b }
            | NgraphNode::I64Eq { a, b } => {
                *a = rep(*a);
                *b = rep(*b);
            }
            NgraphNode::GuardExact { value_node, .. } => {
                *value_node = rep(*value_node);
            }
            _ => {}
        }
    }
    for out in &mut g.outputs {
        *out = rep(*out);
    }
}

fn live_nodes_mask(g: &NgraphGraph) -> Vec<bool> {
    let mut live = vec![false; g.nodes.len()];
    let mut stack = g.outputs.clone();
    for (idx, n) in g.nodes.iter().enumerate() {
        if matches!(n, NgraphNode::Input { .. } | NgraphNode::GuardExact { .. }) {
            stack.push(idx as u32);
        }
    }
    while let Some(id) = stack.pop() {
        let i = id as usize;
        if i >= g.nodes.len() || live[i] {
            continue;
        }
        live[i] = true;
        match g.nodes[i] {
            NgraphNode::I64Add { a, b }
            | NgraphNode::I64Sub { a, b }
            | NgraphNode::I64Mul { a, b }
            | NgraphNode::I64Eq { a, b } => {
                stack.push(a);
                stack.push(b);
            }
            NgraphNode::GuardExact { value_node, .. } => stack.push(value_node),
            _ => {}
        }
    }
    live
}

fn prune_unreachable_graph(g: &NgraphGraph) -> Result<NgraphGraph, Cert3Refusal> {
    if !is_total_i64_graph(g) {
        return Err(Cert3Refusal::Malformed);
    }
    let live = live_nodes_mask(g);
    let mut mapping: Vec<Option<u32>> = vec![None; g.nodes.len()];
    let mut next_id = 0u32;
    for (old, &is_live) in live.iter().enumerate() {
        if is_live {
            mapping[old] = Some(next_id);
            next_id = next_id.checked_add(1).ok_or(Cert3Refusal::Malformed)?;
        }
    }
    let remap = |id: u32| {
        mapping
            .get(id as usize)
            .copied()
            .flatten()
            .ok_or(Cert3Refusal::Malformed)
    };
    let mut new_nodes = Vec::with_capacity(next_id as usize);
    for (old, n) in g.nodes.iter().enumerate() {
        if !live[old] {
            continue;
        }
        let mapped = match *n {
            NgraphNode::Input { slot } => NgraphNode::Input { slot },
            NgraphNode::Const { value } => NgraphNode::Const { value },
            NgraphNode::I64Add { a, b } => NgraphNode::I64Add {
                a: remap(a)?,
                b: remap(b)?,
            },
            NgraphNode::I64Sub { a, b } => NgraphNode::I64Sub {
                a: remap(a)?,
                b: remap(b)?,
            },
            NgraphNode::I64Mul { a, b } => NgraphNode::I64Mul {
                a: remap(a)?,
                b: remap(b)?,
            },
            NgraphNode::I64Eq { a, b } => NgraphNode::I64Eq {
                a: remap(a)?,
                b: remap(b)?,
            },
            _ => return Err(Cert3Refusal::Malformed),
        };
        new_nodes.push(mapped);
    }
    let new_outputs = g
        .outputs
        .iter()
        .map(|&o| remap(o))
        .collect::<Result<Vec<_>, _>>()?;
    Ok(NgraphGraph {
        profile: g.profile.clone(),
        nodes: new_nodes,
        outputs: new_outputs,
        input_facts: Vec::new(),
    })
}

fn validate_cert3_step(g: &NgraphGraph, step: &AlgebraCertStep) -> Result<Cert3Rule, Cert3Refusal> {
    let rule = Cert3Rule::from_token(step.rule_token).ok_or(Cert3Refusal::UnknownRuleToken)?;
    let idx = step.node as usize;
    let op = g.nodes.get(idx).ok_or(Cert3Refusal::Malformed)?;
    if rule != Cert3Rule::ShareDuplicate {
        for operand in step.operands {
            if (operand as usize) >= idx {
                return Err(Cert3Refusal::Malformed);
            }
        }
    }
    let req = |cond: bool| -> Result<(), Cert3Refusal> {
        if cond {
            Ok(())
        } else {
            Err(Cert3Refusal::Malformed)
        }
    };
    match (rule, op) {
        (Cert3Rule::FoldAddConstants, NgraphNode::I64Add { a, b }) => {
            req(step.operands == [*a, *b] && step.aux == 0)?;
            let x = checked_const_bits(g, *a, step.first_bits)?;
            let y = checked_const_bits(g, *b, step.second_bits)?;
            if step.claimed != x.wrapping_add(y) {
                return Err(Cert3Refusal::ClaimMismatch);
            }
        }
        (Cert3Rule::FoldSubConstants, NgraphNode::I64Sub { a, b }) => {
            req(step.operands == [*a, *b] && step.aux == 0)?;
            let x = checked_const_bits(g, *a, step.first_bits)?;
            let y = checked_const_bits(g, *b, step.second_bits)?;
            if step.claimed != x.wrapping_sub(y) {
                return Err(Cert3Refusal::ClaimMismatch);
            }
        }
        (Cert3Rule::FoldMulConstants, NgraphNode::I64Mul { a, b }) => {
            req(step.operands == [*a, *b] && step.aux == 0)?;
            let x = checked_const_bits(g, *a, step.first_bits)?;
            let y = checked_const_bits(g, *b, step.second_bits)?;
            if step.claimed != x.wrapping_mul(y) {
                return Err(Cert3Refusal::ClaimMismatch);
            }
        }
        (Cert3Rule::NeutralAddLeft, NgraphNode::I64Add { a, b })
        | (Cert3Rule::AbsorbMulZeroLeft, NgraphNode::I64Mul { a, b }) => {
            req(step.operands == [*a, *b] && step.aux == 0)?;
            req(checked_const_bits(g, *a, step.first_bits)? == 0)?;
            req(step.second_bits == 0 && step.claimed == 0)?;
        }
        (Cert3Rule::NeutralAddRight, NgraphNode::I64Add { a, b })
        | (Cert3Rule::NeutralSubRight, NgraphNode::I64Sub { a, b })
        | (Cert3Rule::AbsorbMulZeroRight, NgraphNode::I64Mul { a, b }) => {
            req(step.operands == [*a, *b] && step.aux == 0)?;
            req(checked_const_bits(g, *b, step.second_bits)? == 0)?;
            req(step.first_bits == 0 && step.claimed == 0)?;
        }
        (Cert3Rule::NeutralMulLeft, NgraphNode::I64Mul { a, b }) => {
            req(step.operands == [*a, *b] && step.aux == 0)?;
            req(checked_const_bits(g, *a, step.first_bits)? == 1)?;
            req(step.second_bits == 1 && step.claimed == 0)?;
        }
        (Cert3Rule::NeutralMulRight, NgraphNode::I64Mul { a, b }) => {
            req(step.operands == [*a, *b] && step.aux == 0)?;
            req(checked_const_bits(g, *b, step.second_bits)? == 1)?;
            req(step.first_bits == 1 && step.claimed == 0)?;
        }
        (Cert3Rule::CancelSubSelf, NgraphNode::I64Sub { a, b }) => {
            req(step.operands == [*a, *b] && *a == *b && step.aux == 0)?;
            req(step.first_bits == 0 && step.second_bits == 0 && step.claimed == 0)?;
        }
        (Cert3Rule::AddComm, NgraphNode::I64Add { a, b })
        | (Cert3Rule::MulComm, NgraphNode::I64Mul { a, b }) => {
            req(step.operands == [*a, *b] && step.aux == 0)?;
            req(step.first_bits == 0 && step.second_bits == 0 && step.claimed == 0)?;
        }
        (Cert3Rule::MulTwoToAdd, NgraphNode::I64Mul { a, b }) => {
            req(step.operands == [*a, *b] && step.aux == 0)?;
            req(checked_const_bits(g, *b, step.second_bits)? == 2)?;
            req(step.first_bits == 0 && step.claimed == 0)?;
        }
        (Cert3Rule::AddSelfToMulTwo, NgraphNode::I64Add { a, b }) => {
            req(step.operands == [*a, *b] && *a == *b && (step.aux as usize) < idx)?;
            req(checked_const_bits(g, step.aux, step.second_bits)? == 2)?;
            req(step.first_bits == 0 && step.claimed == 0)?;
        }
        (Cert3Rule::ShareDuplicate, node_op) => {
            req(step.operands == [0, 0] && (step.aux as usize) < idx)?;
            req(step.first_bits == 0 && step.second_bits == 0 && step.claimed == 0)?;
            let earlier = g
                .nodes
                .get(step.aux as usize)
                .ok_or(Cert3Refusal::Malformed)?;
            req(earlier == node_op)?;
        }
        _ => return Err(Cert3Refusal::Malformed),
    }
    Ok(rule)
}

fn replay_cert3_step(
    g: &NgraphGraph,
    rule: Cert3Rule,
    step: &AlgebraCertStep,
) -> Result<NgraphGraph, Cert3Refusal> {
    let mut next = g.clone();
    let idx = step.node as usize;
    match rule {
        Cert3Rule::FoldAddConstants
        | Cert3Rule::FoldSubConstants
        | Cert3Rule::FoldMulConstants
        | Cert3Rule::AbsorbMulZeroLeft
        | Cert3Rule::AbsorbMulZeroRight
        | Cert3Rule::CancelSubSelf => {
            let target = next.nodes.get_mut(idx).ok_or(Cert3Refusal::Malformed)?;
            *target = NgraphNode::Const {
                value: step.claimed.cast_signed(),
            };
        }
        Cert3Rule::NeutralAddLeft | Cert3Rule::NeutralMulLeft => {
            rewire_graph(&mut next, step.node, step.operands[1]);
        }
        Cert3Rule::NeutralAddRight | Cert3Rule::NeutralSubRight | Cert3Rule::NeutralMulRight => {
            rewire_graph(&mut next, step.node, step.operands[0]);
        }
        Cert3Rule::AddComm => {
            let target = next.nodes.get_mut(idx).ok_or(Cert3Refusal::Malformed)?;
            *target = NgraphNode::I64Add {
                a: step.operands[1],
                b: step.operands[0],
            };
        }
        Cert3Rule::MulComm => {
            let target = next.nodes.get_mut(idx).ok_or(Cert3Refusal::Malformed)?;
            *target = NgraphNode::I64Mul {
                a: step.operands[1],
                b: step.operands[0],
            };
        }
        Cert3Rule::MulTwoToAdd => {
            let target = next.nodes.get_mut(idx).ok_or(Cert3Refusal::Malformed)?;
            *target = NgraphNode::I64Add {
                a: step.operands[0],
                b: step.operands[0],
            };
        }
        Cert3Rule::AddSelfToMulTwo => {
            let target = next.nodes.get_mut(idx).ok_or(Cert3Refusal::Malformed)?;
            *target = NgraphNode::I64Mul {
                a: step.operands[0],
                b: step.aux,
            };
        }
        Cert3Rule::ShareDuplicate => {
            rewire_graph(&mut next, step.node, step.aux);
        }
    }
    Ok(next)
}

/// Independently build, record, and verify a complete `ngraph-cert/3` digest-chained derivation
/// from untrusted producer steps returned by `noble-egglog-worker`.
pub fn replay_and_verify_cert3(
    original: &NgraphGraph,
    raw_steps: &[AlgebraCertStep],
    prune_unreachable: bool,
) -> Result<(NgraphGraph, Cert3Derivation), Cert3Refusal> {
    if !is_total_i64_graph(original) {
        return Err(Cert3Refusal::Malformed);
    }
    let total_steps = raw_steps.len() + usize::from(prune_unreachable);
    if total_steps > NGRAPH_CERT3_MAX_STEPS {
        return Err(Cert3Refusal::TooManySteps);
    }
    let left_digest = logical_graph_digest(original);
    let mut cur = original.clone();
    let mut transitions = Vec::with_capacity(total_steps);
    for step in raw_steps {
        let before = logical_graph_digest(&cur);
        let rule = validate_cert3_step(&cur, step)?;
        cur = replay_cert3_step(&cur, rule, step)?;
        let after = logical_graph_digest(&cur);
        transitions.push(Cert3Transition {
            action: Cert3Action::Rewrite(step.clone()),
            before_digest: before,
            after_digest: after,
        });
    }
    if prune_unreachable {
        let before = logical_graph_digest(&cur);
        cur = prune_unreachable_graph(&cur)?;
        let after = logical_graph_digest(&cur);
        transitions.push(Cert3Transition {
            action: Cert3Action::PruneUnreachable,
            before_digest: before,
            after_digest: after,
        });
    }
    let right_digest = logical_graph_digest(&cur);
    let deriv = Cert3Derivation {
        revision: NGRAPH_CERT3_REVISION.into(),
        model: NGRAPH_SEM0_REVISION.into(),
        transitions,
        left_digest,
        right_digest,
    };
    check_cert3_derivation(original, &cur, &deriv)?;
    Ok((cur, deriv))
}

/// Independent fail-closed `ngraph-cert/3` checker mirroring `noble-ngraph::cert::algebra::check`.
pub fn check_cert3_derivation(
    original: &NgraphGraph,
    result: &NgraphGraph,
    deriv: &Cert3Derivation,
) -> Result<(), Cert3Refusal> {
    if deriv.revision != NGRAPH_CERT3_REVISION {
        return Err(Cert3Refusal::StaleRevision);
    }
    if deriv.model != NGRAPH_SEM0_REVISION {
        return Err(Cert3Refusal::StaleModel);
    }
    if deriv.transitions.len() > NGRAPH_CERT3_MAX_STEPS {
        return Err(Cert3Refusal::TooManySteps);
    }
    if !is_total_i64_graph(original) || !is_total_i64_graph(result) {
        return Err(Cert3Refusal::Malformed);
    }
    if logical_graph_digest(original) != deriv.left_digest
        || logical_graph_digest(result) != deriv.right_digest
    {
        return Err(Cert3Refusal::EndpointMismatch);
    }
    let mut cur = original.clone();
    let mut is_pruned = false;
    for (pos, tx) in deriv.transitions.iter().enumerate() {
        if logical_graph_digest(&cur) != tx.before_digest {
            return Err(Cert3Refusal::EndpointMismatch);
        }
        cur = match &tx.action {
            Cert3Action::Rewrite(step) => {
                if is_pruned {
                    return Err(Cert3Refusal::OrderViolation);
                }
                let rule = validate_cert3_step(&cur, step)?;
                replay_cert3_step(&cur, rule, step)?
            }
            Cert3Action::PruneUnreachable => {
                if is_pruned || pos + 1 != deriv.transitions.len() {
                    return Err(Cert3Refusal::OrderViolation);
                }
                is_pruned = true;
                prune_unreachable_graph(&cur)?
            }
        };
        if logical_graph_digest(&cur) != tx.after_digest {
            return Err(Cert3Refusal::ResultMismatch);
        }
    }
    if cur != *result {
        return Err(Cert3Refusal::ResultMismatch);
    }
    Ok(())
}

/// Exact DAG-aware cost & max live belt width (matching `noble-lang @ 8ade7e1f` `dag_cost`).
pub fn compute_dag_metrics(g: &NgraphGraph, model: NgraphCostModel) -> (usize, usize, u64, u64) {
    let live = live_nodes_mask(g);
    let mut live_nodes = 0usize;
    let mut live_alu_ops = 0usize;
    let mut model_cost = 0u64;
    let mut last_use = vec![0usize; g.nodes.len()];
    for (idx, n) in g.nodes.iter().enumerate() {
        if !live[idx] {
            continue;
        }
        live_nodes += 1;
        let op_cost = match (model, n) {
            (NgraphCostModel::Nodes, _) => 1,
            (NgraphCostModel::Belt, NgraphNode::Input { .. } | NgraphNode::Const { .. }) => 1,
            (NgraphCostModel::Belt, NgraphNode::I64Add { .. } | NgraphNode::I64Sub { .. }) => 2,
            (NgraphCostModel::Belt, NgraphNode::I64Mul { .. } | NgraphNode::I64Eq { .. }) => 3,
            (NgraphCostModel::U32Pair, NgraphNode::Input { .. } | NgraphNode::Const { .. }) => 1,
            (NgraphCostModel::U32Pair, NgraphNode::I64Add { .. } | NgraphNode::I64Sub { .. }) => 3,
            (NgraphCostModel::U32Pair, NgraphNode::I64Eq { .. }) => 2,
            (NgraphCostModel::U32Pair, NgraphNode::I64Mul { .. }) => 12,
            _ => 1,
        };
        model_cost += op_cost;
        match *n {
            NgraphNode::I64Add { a, b }
            | NgraphNode::I64Sub { a, b }
            | NgraphNode::I64Mul { a, b }
            | NgraphNode::I64Eq { a, b } => {
                live_alu_ops += 1;
                last_use[a as usize] = last_use[a as usize].max(idx);
                last_use[b as usize] = last_use[b as usize].max(idx);
            }
            _ => {}
        }
    }
    for &o in &g.outputs {
        if (o as usize) < g.nodes.len() {
            last_use[o as usize] = g.nodes.len();
        }
    }
    let mut max_belt_width = 0u64;
    for step in 0..g.nodes.len() {
        let mut active = 0u64;
        for def in 0..=step {
            if live[def] && last_use[def] >= step {
                active += 1;
            }
        }
        max_belt_width = max_belt_width.max(active);
    }
    if model == NgraphCostModel::Belt {
        model_cost += max_belt_width * 2;
    }
    (live_nodes, live_alu_ops, model_cost, max_belt_width)
}

/// Evaluate a pure `ngraph-i64/0` DAG with exact wrapping 64-bit semantics.
pub fn eval_ngraph_i64(g: &NgraphGraph, inputs: &[i64]) -> Result<i64> {
    let mut vals = vec![0i64; g.nodes.len()];
    for (idx, n) in g.nodes.iter().enumerate() {
        vals[idx] = match *n {
            NgraphNode::Input { slot } => *inputs
                .get(slot as usize)
                .ok_or_else(|| anyhow::anyhow!("missing input slot {slot}"))?,
            NgraphNode::Const { value } => value,
            NgraphNode::I64Add { a, b } => vals[a as usize].wrapping_add(vals[b as usize]),
            NgraphNode::I64Sub { a, b } => vals[a as usize].wrapping_sub(vals[b as usize]),
            NgraphNode::I64Mul { a, b } => vals[a as usize].wrapping_mul(vals[b as usize]),
            NgraphNode::I64Eq { a, b } => i64::from(vals[a as usize] == vals[b as usize]),
            _ => bail!("non-total node in eval_ngraph_i64"),
        };
    }
    let out_id = *g
        .outputs
        .first()
        .ok_or_else(|| anyhow::anyhow!("empty outputs"))?;
    Ok(vals[out_id as usize])
}

/// Emit executable, statically stack-effect-checked Noble Core-Bootstrap code directly from a
/// single-output `ngraph-i64/0` DAG (preserving exact wrapping 64-bit semantics).
pub fn emit_noble_from_ngraph(g: &NgraphGraph, arity: usize, fn_name: &str) -> Result<String> {
    if g.outputs.len() != 1 {
        bail!("emit_noble_from_ngraph expects single output");
    }
    let mut tokens: Vec<String> = Vec::new();
    // Initial stack has `arity` inputs: slot 0 deepest .. slot (arity-1) on top.
    // We push a helper that emits `node_id` given `extra` values currently pushed above inputs.
    fn emit_node(
        g: &NgraphGraph,
        node_id: u32,
        arity: usize,
        extra: usize,
        out: &mut Vec<String>,
    ) -> Result<()> {
        match g.nodes[node_id as usize] {
            NgraphNode::Input { slot } => {
                let depth_from_top = (arity - 1 - slot as usize) + extra;
                match depth_from_top {
                    0 => out.push("dup".into()),
                    1 => out.push("over".into()),
                    2 => out.push("pick3".into()),
                    3 => out.push("pick4".into()),
                    d => {
                        // Use nested `dip` for deeper stack picks (`d >= 4`):
                        // dip^k(dup) then bubble up with swap
                        let mut inner = vec!["dup".to_string()];
                        for _ in 0..d {
                            inner = vec![
                                "[".into(),
                                inner.join(" "),
                                "]".into(),
                                "dip".into(),
                                "swap".into(),
                            ];
                        }
                        for tok in inner.join(" ").split_whitespace() {
                            out.push(tok.to_string());
                        }
                    }
                }
            }
            NgraphNode::Const { value } => {
                out.push(value.to_string());
            }
            NgraphNode::I64Add { a, b } => {
                emit_node(g, a, arity, extra, out)?;
                emit_node(g, b, arity, extra + 1, out)?;
                out.push("+".into());
            }
            NgraphNode::I64Sub { a, b } => {
                emit_node(g, a, arity, extra, out)?;
                emit_node(g, b, arity, extra + 1, out)?;
                out.push("-".into());
            }
            NgraphNode::I64Mul { a, b } => {
                emit_node(g, a, arity, extra, out)?;
                emit_node(g, b, arity, extra + 1, out)?;
                out.push("*".into());
            }
            NgraphNode::I64Eq { a, b } => {
                emit_node(g, a, arity, extra, out)?;
                emit_node(g, b, arity, extra + 1, out)?;
                out.push("=".into());
                out.push("[".into());
                out.push("1".into());
                out.push("]".into());
                out.push("[".into());
                out.push("0".into());
                out.push("]".into());
                out.push("if".into());
            }
            _ => bail!("unsupported node in emit_noble_from_ngraph"),
        }
        Ok(())
    }

    emit_node(g, g.outputs[0], arity, 0, &mut tokens)?;
    // Drop the `arity` original inputs underneath the single result value on top!
    for _ in 0..arity {
        tokens.push("nip".into());
    }
    Ok(format!("def {fn_name} [ {} ]", tokens.join(" ")))
}

/// Evaluate a statically stack-effect-checked `NobleProgram` under exact `noble-lang @ 8ade7e1f`
/// `ngraph-sem/0` wrapping `BitVec 64` semantics (`wrapping_add`, `wrapping_sub`, `wrapping_mul`).
pub fn eval_noble_bv64_wrapping(prog: &NobleProgram, args: &[i64]) -> Result<i64> {
    #[derive(Clone)]
    enum Val {
        Int(i64),
        Bool(bool),
        Quot(Vec<NobleItem>),
    }

    fn exec(items: &[NobleItem], stack: &mut Vec<Val>) -> Result<()> {
        for item in items {
            match item {
                NobleItem::Int(v) => stack.push(Val::Int(*v)),
                NobleItem::Bool(b) => stack.push(Val::Bool(*b)),
                NobleItem::Quot(q) => stack.push(Val::Quot(q.clone())),
                NobleItem::Word(w) => match w.as_str() {
                    "dup" => {
                        let top = stack
                            .last()
                            .cloned()
                            .ok_or_else(|| anyhow::anyhow!("bv64 stack underflow on dup"))?;
                        stack.push(top);
                    }
                    "drop" => {
                        stack
                            .pop()
                            .ok_or_else(|| anyhow::anyhow!("bv64 stack underflow on drop"))?;
                    }
                    "swap" => {
                        let n = stack.len();
                        if n < 2 {
                            bail!("bv64 stack underflow on swap");
                        }
                        stack.swap(n - 1, n - 2);
                    }
                    "over" => {
                        let n = stack.len();
                        if n < 2 {
                            bail!("bv64 stack underflow on over");
                        }
                        let v = stack[n - 2].clone();
                        stack.push(v);
                    }
                    "nip" => {
                        let n = stack.len();
                        if n < 2 {
                            bail!("bv64 stack underflow on nip");
                        }
                        stack.remove(n - 2);
                    }
                    "pick3" => {
                        let n = stack.len();
                        if n < 3 {
                            bail!("bv64 stack underflow on pick3");
                        }
                        let v = stack[n - 3].clone();
                        stack.push(v);
                    }
                    "pick4" => {
                        let n = stack.len();
                        if n < 4 {
                            bail!("bv64 stack underflow on pick4");
                        }
                        let v = stack[n - 4].clone();
                        stack.push(v);
                    }
                    "dip" => {
                        let Val::Quot(q) = stack
                            .pop()
                            .ok_or_else(|| anyhow::anyhow!("bv64 stack underflow on dip quot"))?
                        else {
                            bail!("dip expects quotation");
                        };
                        let saved = stack
                            .pop()
                            .ok_or_else(|| anyhow::anyhow!("bv64 stack underflow on dip val"))?;
                        exec(&q, stack)?;
                        stack.push(saved);
                    }
                    "+" | "-" | "*" | "=" => {
                        let Val::Int(b) = stack
                            .pop()
                            .ok_or_else(|| anyhow::anyhow!("bv64 stack underflow on rhs"))?
                        else {
                            bail!("arithmetic expects i64 rhs");
                        };
                        let Val::Int(a) = stack
                            .pop()
                            .ok_or_else(|| anyhow::anyhow!("bv64 stack underflow on lhs"))?
                        else {
                            bail!("arithmetic expects i64 lhs");
                        };
                        match w.as_str() {
                            "+" => stack.push(Val::Int(a.wrapping_add(b))),
                            "-" => stack.push(Val::Int(a.wrapping_sub(b))),
                            "*" => stack.push(Val::Int(a.wrapping_mul(b))),
                            "=" => stack.push(Val::Bool(a == b)),
                            _ => unreachable!(),
                        }
                    }
                    "if" => {
                        let Val::Quot(else_q) = stack
                            .pop()
                            .ok_or_else(|| anyhow::anyhow!("bv64 stack underflow on if else"))?
                        else {
                            bail!("if expects else quotation");
                        };
                        let Val::Quot(then_q) = stack
                            .pop()
                            .ok_or_else(|| anyhow::anyhow!("bv64 stack underflow on if then"))?
                        else {
                            bail!("if expects then quotation");
                        };
                        let Val::Bool(cond) = stack
                            .pop()
                            .ok_or_else(|| anyhow::anyhow!("bv64 stack underflow on if cond"))?
                        else {
                            bail!("if expects bool cond");
                        };
                        if cond {
                            exec(&then_q, stack)?;
                        } else {
                            exec(&else_q, stack)?;
                        }
                    }
                    other => bail!("unsupported word `{other}` in eval_noble_bv64_wrapping"),
                },
            }
        }
        Ok(())
    }

    let mut stack: Vec<Val> = args.iter().copied().map(Val::Int).collect();
    exec(&prog.entry_body, &mut stack)?;
    match stack.as_slice() {
        [Val::Int(v)] => Ok(*v),
        _ => bail!("eval_noble_bv64_wrapping expected single i64 on stack"),
    }
}

// ---------------------------------------------------------------------------
// Real `noble-egglog-worker` (`egglog 3.0.0`) Subprocess Driver
// ---------------------------------------------------------------------------

pub struct NobleEgglogWorkerClient {
    bin_path: PathBuf,
    version_banner: String,
    binary_sha256: String,
}

impl NobleEgglogWorkerClient {
    pub fn open(bin_path: &Path) -> Result<Self> {
        if !bin_path.is_file() {
            bail!("--noble-egglog-worker binary not found");
        }
        let bin_bytes = fs::read(bin_path).context("read noble-egglog-worker binary")?;
        let binary_sha256 = sha256_bytes(&bin_bytes);
        let out = Command::new(bin_path)
            .arg("--version")
            .output()
            .context("invoke noble-egglog-worker --version")?;
        if !out.status.success() {
            bail!("noble-egglog-worker --version failed");
        }
        let version_banner = String::from_utf8_lossy(&out.stdout).trim().to_string();
        if !version_banner.contains("egglog 3.0.0") {
            bail!("unexpected noble-egglog-worker banner: `{version_banner}`");
        }
        Ok(Self {
            bin_path: bin_path.to_path_buf(),
            version_banner,
            binary_sha256,
        })
    }

    pub fn version_banner(&self) -> &str {
        &self.version_banner
    }

    pub fn binary_sha256(&self) -> &str {
        &self.binary_sha256
    }

    pub fn call_raw(&self, req_json: &Value) -> Result<(WorkerResponse, u64)> {
        let payload = serde_json::to_vec(req_json)?;
        let t0 = Instant::now();
        let mut child = Command::new(&self.bin_path)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .context("spawn noble-egglog-worker")?;
        if let Some(mut stdin) = child.stdin.take() {
            stdin.write_all(&payload)?;
        }
        let out = child.wait_with_output()?;
        let elapsed_us = t0.elapsed().as_micros() as u64;
        let stdout_str = String::from_utf8_lossy(&out.stdout);
        let resp: WorkerResponse = serde_json::from_str(stdout_str.trim()).with_context(|| {
            format!(
                "parse noble-egglog-worker response (rc={:?}, stderr={})",
                out.status.code(),
                String::from_utf8_lossy(&out.stderr)
            )
        })?;
        Ok((resp, elapsed_us))
    }

    pub fn optimize_ngraph(
        &self,
        graph: &NgraphGraph,
        cost_model: NgraphCostModel,
        budgets: WorkerBudgets,
    ) -> Result<(WorkerResponse, u64)> {
        let req = json!({
            "mode": "ngraph-opt",
            "profile": graph.profile,
            "nodes": graph.nodes,
            "outputs": graph.outputs,
            "input_facts": graph.input_facts,
            "cost_model": cost_model.as_str(),
            "budgets": budgets,
        });
        self.call_raw(&req)
    }
}

// ---------------------------------------------------------------------------
// Rust-DSL Pure-Arithmetic Region Extractor & Optimizer (`ngraph-cert/3`)
// ---------------------------------------------------------------------------

struct DagBuilder {
    nodes: Vec<NgraphNode>,
    var_to_node: BTreeMap<String, u32>,
    var_names: Vec<String>,
}

impl DagBuilder {
    fn new() -> Self {
        Self {
            nodes: Vec::new(),
            var_to_node: BTreeMap::new(),
            var_names: Vec::new(),
        }
    }

    fn intern_var(&mut self, name: &str) -> u32 {
        if let Some(&id) = self.var_to_node.get(name) {
            return id;
        }
        let slot = self.var_names.len() as u32;
        let id = self.nodes.len() as u32;
        self.nodes.push(NgraphNode::Input { slot });
        self.var_names.push(name.to_string());
        self.var_to_node.insert(name.to_string(), id);
        id
    }

    fn add_const(&mut self, v: i64) -> u32 {
        let id = self.nodes.len() as u32;
        self.nodes.push(NgraphNode::Const { value: v });
        id
    }

    fn add_expr(&mut self, expr: &DslExpr) -> Option<u32> {
        match expr {
            DslExpr::Int(v) => Some(self.add_const(*v)),
            DslExpr::Var(name) => Some(self.intern_var(name)),
            DslExpr::Neg(inner) => {
                let z = self.add_const(0);
                let a = self.add_expr(inner)?;
                let id = self.nodes.len() as u32;
                self.nodes.push(NgraphNode::I64Sub { a: z, b: a });
                Some(id)
            }
            DslExpr::Bin(op, lhs, rhs) => {
                let a = self.add_expr(lhs)?;
                let b = self.add_expr(rhs)?;
                let node = match op {
                    DslBinOp::Add => NgraphNode::I64Add { a, b },
                    DslBinOp::Sub => NgraphNode::I64Sub { a, b },
                    DslBinOp::Mul => NgraphNode::I64Mul { a, b },
                    _ => return None,
                };
                let id = self.nodes.len() as u32;
                self.nodes.push(node);
                Some(id)
            }
            _ => None,
        }
    }
}

fn ngraph_node_to_dsl_expr(g: &NgraphGraph, id: u32, var_names: &[String]) -> Result<DslExpr> {
    match g.nodes[id as usize] {
        NgraphNode::Input { slot } => Ok(DslExpr::Var(var_names[slot as usize].clone())),
        NgraphNode::Const { value } => Ok(DslExpr::Int(value)),
        NgraphNode::I64Add { a, b } => Ok(DslExpr::Bin(
            DslBinOp::Add,
            Box::new(ngraph_node_to_dsl_expr(g, a, var_names)?),
            Box::new(ngraph_node_to_dsl_expr(g, b, var_names)?),
        )),
        NgraphNode::I64Sub { a, b } => Ok(DslExpr::Bin(
            DslBinOp::Sub,
            Box::new(ngraph_node_to_dsl_expr(g, a, var_names)?),
            Box::new(ngraph_node_to_dsl_expr(g, b, var_names)?),
        )),
        NgraphNode::I64Mul { a, b } => Ok(DslExpr::Bin(
            DslBinOp::Mul,
            Box::new(ngraph_node_to_dsl_expr(g, a, var_names)?),
            Box::new(ngraph_node_to_dsl_expr(g, b, var_names)?),
        )),
        _ => bail!("unsupported node in ngraph_node_to_dsl_expr"),
    }
}

fn format_dsl_expr(expr: &DslExpr) -> String {
    match expr {
        DslExpr::Int(v) => v.to_string(),
        DslExpr::Var(s) => s.clone(),
        DslExpr::Neg(inner) => format!("(-{})", format_dsl_expr(inner)),
        DslExpr::Not(inner) => format!("(!{})", format_dsl_expr(inner)),
        DslExpr::Bin(op, lhs, rhs) => {
            let sym = match op {
                DslBinOp::Add => "+",
                DslBinOp::Sub => "-",
                DslBinOp::Mul => "*",
                DslBinOp::Div => "/",
                DslBinOp::Mod => "%",
                DslBinOp::Eq => "==",
                DslBinOp::Neq => "!=",
                DslBinOp::Lt => "<",
                DslBinOp::Le => "<=",
                DslBinOp::Gt => ">",
                DslBinOp::Ge => ">=",
            };
            format!("({} {sym} {})", format_dsl_expr(lhs), format_dsl_expr(rhs))
        }
        DslExpr::LogicalAnd(lhs, rhs) => {
            format!("({} && {})", format_dsl_expr(lhs), format_dsl_expr(rhs))
        }
        DslExpr::LogicalOr(lhs, rhs) => {
            format!("({} || {})", format_dsl_expr(lhs), format_dsl_expr(rhs))
        }
        DslExpr::Call(name, args) => {
            let rendered: Vec<String> = args.iter().map(format_dsl_expr).collect();
            format!("{name}({})", rendered.join(", "))
        }
        DslExpr::Cond {
            cond,
            then_br,
            else_br,
        } => {
            format!(
                "(if {} {{ {} }} else {{ {} }})",
                format_dsl_expr(cond),
                format_dsl_expr(then_br),
                format_dsl_expr(else_br)
            )
        }
    }
}

fn format_dsl_stmts(
    stmts: &[DslStmt],
    indent: usize,
    declared: &mut BTreeSet<String>,
) -> String {
    let pad = " ".repeat(indent);
    let mut lines = Vec::new();
    for s in stmts {
        match s {
            DslStmt::Assign { name, expr } => {
                if declared.insert(name.clone()) {
                    lines.push(format!("{pad}let mut {name}: i64 = {};", format_dsl_expr(expr)));
                } else {
                    lines.push(format!("{pad}{name} = {};", format_dsl_expr(expr)));
                }
            }
            DslStmt::If {
                cond,
                then_body,
                else_body,
            } => {
                lines.push(format!("{pad}if {} {{", format_dsl_expr(cond)));
                let mut then_decl = declared.clone();
                lines.push(format_dsl_stmts(then_body, indent + 4, &mut then_decl));
                if else_body.is_empty() {
                    lines.push(format!("{pad}}}"));
                } else {
                    lines.push(format!("{pad}}} else {{"));
                    let mut else_decl = declared.clone();
                    lines.push(format_dsl_stmts(else_body, indent + 4, &mut else_decl));
                    lines.push(format!("{pad}}}"));
                }
            }
            DslStmt::ForRange {
                var,
                start,
                end,
                inclusive,
                body,
            } => {
                let dots = if *inclusive { "..=" } else { ".." };
                lines.push(format!(
                    "{pad}for {var} in {}{dots}{} {{",
                    format_dsl_expr(start),
                    format_dsl_expr(end)
                ));
                let mut loop_decl = declared.clone();
                loop_decl.insert(var.clone());
                lines.push(format_dsl_stmts(body, indent + 4, &mut loop_decl));
                lines.push(format!("{pad}}}"));
            }
            DslStmt::Return(expr) => {
                lines.push(format!("{pad}return {};", format_dsl_expr(expr)));
            }
        }
    }
    lines.join("\n")
}

#[derive(Default)]
struct RegionOptStats {
    regions_sent: usize,
    regions_certified: usize,
    orig_dag_nodes: usize,
    opt_dag_nodes: usize,
    orig_belt_cost: u64,
    opt_belt_cost: u64,
    orig_belt_width: u64,
    opt_belt_width: u64,
    total_cert_steps: usize,
    worker_elapsed_us: u64,
    rules_used: BTreeSet<String>,
}

fn optimize_dsl_expr_via_worker(
    expr: &DslExpr,
    worker: &NobleEgglogWorkerClient,
    budgets: WorkerBudgets,
    stats: &mut RegionOptStats,
) -> Result<DslExpr> {
    // Try lowering the entire pure BV64 subexpression into `ngraph-i64/0`.
    let mut b = DagBuilder::new();
    if let Some(root) = b.add_expr(expr)
        && b.nodes.len() >= 2
    {
        let graph = NgraphGraph {
            profile: NGRAPH_I64_PROFILE.into(),
            nodes: b.nodes,
            outputs: vec![root],
            input_facts: Vec::new(),
        };
        let (orig_nodes, _, orig_belt_cost, orig_belt_w) =
            compute_dag_metrics(&graph, NgraphCostModel::Belt);
        let (resp, us) = worker.optimize_ngraph(&graph, NgraphCostModel::Belt, budgets)?;
        stats.regions_sent += 1;
        stats.worker_elapsed_us += us;
        if resp.status != "ok" {
            bail!(
                "worker failed on pure ngraph-i64/0 region: status={} category={} msg={:?}",
                resp.status,
                resp.category,
                resp.message
            );
        }
        let steps = resp.ngraph_cert_steps.unwrap_or_default();
        let prune = resp.prune_unreachable.unwrap_or(false);
        let (opt_graph, deriv) = replay_and_verify_cert3(&graph, &steps, prune)
            .map_err(|r| anyhow::anyhow!("independent ngraph-cert/3 rejected: {}", r.as_str()))?;
        let (opt_nodes, _, opt_belt_cost, opt_belt_w) =
            compute_dag_metrics(&opt_graph, NgraphCostModel::Belt);
        stats.regions_certified += 1;
        stats.orig_dag_nodes += orig_nodes;
        stats.opt_dag_nodes += opt_nodes;
        stats.orig_belt_cost += orig_belt_cost;
        stats.opt_belt_cost += opt_belt_cost;
        stats.orig_belt_width += orig_belt_w;
        stats.opt_belt_width += opt_belt_w;
        stats.total_cert_steps += deriv.transitions.len();
        for s in &steps {
            stats.rules_used.insert(s.rule_name.clone());
        }
        let opt_root = opt_graph.outputs[0];
        return ngraph_node_to_dsl_expr(&opt_graph, opt_root, &b.var_names);
    }

    // Otherwise recursively optimize pure arithmetic children inside non-ring expressions.
    match expr {
        DslExpr::Neg(inner) => Ok(DslExpr::Neg(Box::new(optimize_dsl_expr_via_worker(
            inner, worker, budgets, stats,
        )?))),
        DslExpr::Not(inner) => Ok(DslExpr::Not(Box::new(optimize_dsl_expr_via_worker(
            inner, worker, budgets, stats,
        )?))),
        DslExpr::Bin(op, lhs, rhs) => Ok(DslExpr::Bin(
            op.clone(),
            Box::new(optimize_dsl_expr_via_worker(lhs, worker, budgets, stats)?),
            Box::new(optimize_dsl_expr_via_worker(rhs, worker, budgets, stats)?),
        )),
        DslExpr::LogicalAnd(lhs, rhs) => Ok(DslExpr::LogicalAnd(
            Box::new(optimize_dsl_expr_via_worker(lhs, worker, budgets, stats)?),
            Box::new(optimize_dsl_expr_via_worker(rhs, worker, budgets, stats)?),
        )),
        DslExpr::LogicalOr(lhs, rhs) => Ok(DslExpr::LogicalOr(
            Box::new(optimize_dsl_expr_via_worker(lhs, worker, budgets, stats)?),
            Box::new(optimize_dsl_expr_via_worker(rhs, worker, budgets, stats)?),
        )),
        DslExpr::Call(name, args) => {
            let mut new_args = Vec::with_capacity(args.len());
            for a in args {
                new_args.push(optimize_dsl_expr_via_worker(a, worker, budgets, stats)?);
            }
            Ok(DslExpr::Call(name.clone(), new_args))
        }
        DslExpr::Cond {
            cond,
            then_br,
            else_br,
        } => Ok(DslExpr::Cond {
            cond: Box::new(optimize_dsl_expr_via_worker(cond, worker, budgets, stats)?),
            then_br: Box::new(optimize_dsl_expr_via_worker(then_br, worker, budgets, stats)?),
            else_br: Box::new(optimize_dsl_expr_via_worker(else_br, worker, budgets, stats)?),
        }),
        other => Ok(other.clone()),
    }
}

fn optimize_dsl_stmts_via_worker(
    stmts: &[DslStmt],
    worker: &NobleEgglogWorkerClient,
    budgets: WorkerBudgets,
    stats: &mut RegionOptStats,
) -> Result<Vec<DslStmt>> {
    let mut out = Vec::with_capacity(stmts.len());
    for s in stmts {
        match s {
            DslStmt::Assign { name, expr } => out.push(DslStmt::Assign {
                name: name.clone(),
                expr: optimize_dsl_expr_via_worker(expr, worker, budgets, stats)?,
            }),
            DslStmt::If {
                cond,
                then_body,
                else_body,
            } => out.push(DslStmt::If {
                cond: optimize_dsl_expr_via_worker(cond, worker, budgets, stats)?,
                then_body: optimize_dsl_stmts_via_worker(then_body, worker, budgets, stats)?,
                else_body: optimize_dsl_stmts_via_worker(else_body, worker, budgets, stats)?,
            }),
            DslStmt::ForRange {
                var,
                start,
                end,
                inclusive,
                body,
            } => out.push(DslStmt::ForRange {
                var: var.clone(),
                start: optimize_dsl_expr_via_worker(start, worker, budgets, stats)?,
                end: optimize_dsl_expr_via_worker(end, worker, budgets, stats)?,
                inclusive: *inclusive,
                body: optimize_dsl_stmts_via_worker(body, worker, budgets, stats)?,
            }),
            DslStmt::Return(expr) => out.push(DslStmt::Return(optimize_dsl_expr_via_worker(
                expr, worker, budgets, stats,
            )?)),
        }
    }
    Ok(out)
}

fn eval_dsl_i64(prog: &SkillBytecodeProgram, args: &[i64]) -> Result<i64> {
    let svals: Vec<SkillValue> = args.iter().copied().map(SkillValue::Int).collect();
    match execute_bytecode(prog, &svals, false) {
        Ok((v, _)) => Ok(v),
        Err(e) => bail!("DSL bytecode eval error: {e}"),
    }
}

fn fold_checksum(vals: &[Result<i64, String>]) -> String {
    let mut h = 0x9E37_79B9_7F4A_7C15_u64;
    for r in vals {
        let w = match r {
            Ok(v) => v.cast_unsigned(),
            Err(_) => 0xDEAD_BEEF_CAFE_BABEu64,
        };
        h = h.rotate_left(7) ^ w;
    }
    format!("{h:016x}")
}

fn bench_three_way_function(
    fn_id: &str,
    source_corpus: &str,
    raw_dsl: &str,
    param_names: &[String],
    worker: &NobleEgglogWorkerClient,
    budgets: WorkerBudgets,
    seed: u64,
    diff_vectors: usize,
    bench_iters: usize,
) -> Result<Value> {
    let empty_noble_lib: BTreeMap<String, NobleProgram> = BTreeMap::new();
    let dsl_prog = compile_dsl_to_bytecode(raw_dsl, param_names, fn_id)
        .map_err(|e| anyhow::anyhow!("compile DSL {fn_id}: {e}"))?;

    // 1. Unoptimized lowered Noble
    let unopt_noble_src = lower_rust_dsl_to_noble(raw_dsl, param_names, "solve")
        .map_err(|e| anyhow::anyhow!("lower unopt Noble {fn_id}: {e}"))?;
    let unopt_noble_prog =
        compile_noble_skill(&unopt_noble_src, param_names, fn_id, &empty_noble_lib)
            .map_err(|e| anyhow::anyhow!("compile unopt Noble {fn_id}: {e}"))?;

    // 2. Optimize pure BV64 DAG regions via REAL `noble-egglog-worker` (`egglog 3.0.0`) + `ngraph-cert/3`
    let stmts =
        parse_dsl_ast(raw_dsl).map_err(|e| anyhow::anyhow!("parse DSL AST {fn_id}: {e}"))?;
    let mut reg_stats = RegionOptStats::default();
    let opt_stmts = optimize_dsl_stmts_via_worker(&stmts, worker, budgets, &mut reg_stats)?;
    let sig_params: Vec<String> = param_names.iter().map(|p| format!("{p}: i64")).collect();
    let mut declared: BTreeSet<String> = param_names.iter().cloned().collect();
    let opt_dsl_src = format!(
        "fn solve({}) -> i64 {{\n{}\n}}",
        sig_params.join(", "),
        format_dsl_stmts(&opt_stmts, 4, &mut declared)
    );
    let opt_noble_src = lower_rust_dsl_to_noble(&opt_dsl_src, param_names, "solve")
        .map_err(|e| anyhow::anyhow!("lower opt Noble {fn_id}: {e}"))?;
    let opt_noble_prog =
        compile_noble_skill(&opt_noble_src, param_names, fn_id, &empty_noble_lib)
            .map_err(|e| anyhow::anyhow!("compile opt Noble {fn_id}: {e}"))?;

    // 3. Exact `diff_vectors` (128) 64-bit boundary differential parity across all 3 arms!
    let vectors = generate_compiler_lab_128_vectors(param_names, seed);
    let vectors = &vectors[..diff_vectors.min(vectors.len())];
    let mut dsl_res = Vec::with_capacity(vectors.len());
    let mut unopt_res = Vec::with_capacity(vectors.len());
    let mut opt_res = Vec::with_capacity(vectors.len());
    let mut mismatches_unopt = 0usize;
    let mut mismatches_opt = 0usize;
    for v in vectors {
        let d = eval_dsl_i64(&dsl_prog, v).map_err(|e| e.to_string());
        let u = eval_noble_skill(&unopt_noble_prog, v, &empty_noble_lib).map(|(x, _)| x);
        let o = eval_noble_skill(&opt_noble_prog, v, &empty_noble_lib).map(|(x, _)| x);
        // Compare exact `Option<i64>` (`Some(v) == Some(v)` and trap `None == None`),
        // matching Wave N1/N2 `differential_check_128` semantics across engines.
        if d.as_ref().ok() != u.as_ref().ok() {
            mismatches_unopt += 1;
        }
        if d.as_ref().ok() != o.as_ref().ok() {
            mismatches_opt += 1;
        }
        dsl_res.push(d);
        unopt_res.push(u);
        opt_res.push(o);
    }
    if mismatches_unopt != 0 || mismatches_opt != 0 {
        bail!(
            "3-way parity mismatch on {fn_id}: unopt={mismatches_unopt}, opt={mismatches_opt}"
        );
    }

    // 4. 3-way execution microbenchmark (ns/call on valid non-trapping vectors)
    let ok_vecs: Vec<&Vec<i64>> = vectors
        .iter()
        .zip(dsl_res.iter())
        .filter(|(_, r)| r.is_ok())
        .map(|(v, _)| v)
        .collect();
    let sample_vec: Vec<i64> = ok_vecs
        .first()
        .map(|v| (*v).clone())
        .unwrap_or_else(|| vec![17; param_names.len()]);
    let iters = bench_iters.max(100);

    let t_dsl = Instant::now();
    let mut sink_dsl = 0i64;
    for i in 0..iters {
        let v = ok_vecs
            .get(i % ok_vecs.len().max(1))
            .copied()
            .unwrap_or(&sample_vec);
        sink_dsl = sink_dsl.wrapping_add(eval_dsl_i64(&dsl_prog, v).unwrap_or(0));
    }
    let dsl_ns = t_dsl.elapsed().as_nanos() as f64 / iters as f64;

    let t_unopt = Instant::now();
    let mut sink_unopt = 0i64;
    for i in 0..iters {
        let v = ok_vecs
            .get(i % ok_vecs.len().max(1))
            .copied()
            .unwrap_or(&sample_vec);
        sink_unopt = sink_unopt.wrapping_add(
            eval_noble_skill(&unopt_noble_prog, v, &empty_noble_lib)
                .map(|(x, _)| x)
                .unwrap_or(0),
        );
    }
    let unopt_noble_ns = t_unopt.elapsed().as_nanos() as f64 / iters as f64;

    let t_opt = Instant::now();
    let mut sink_opt = 0i64;
    for i in 0..iters {
        let v = ok_vecs
            .get(i % ok_vecs.len().max(1))
            .copied()
            .unwrap_or(&sample_vec);
        sink_opt = sink_opt.wrapping_add(
            eval_noble_skill(&opt_noble_prog, v, &empty_noble_lib)
                .map(|(x, _)| x)
                .unwrap_or(0),
        );
    }
    let opt_noble_ns = t_opt.elapsed().as_nanos() as f64 / iters as f64;
    if sink_dsl != sink_unopt || sink_dsl != sink_opt {
        bail!("microbench accumulator mismatch on {fn_id}");
    }

    Ok(json!({
        "fn_id": fn_id,
        "corpus": source_corpus,
        "arity": param_names.len(),
        "diff_vectors_checked": vectors.len(),
        "mismatches_unopt_vs_dsl": mismatches_unopt,
        "mismatches_opt_vs_dsl": mismatches_opt,
        "parity_checksum_dsl": fold_checksum(&dsl_res),
        "parity_checksum_opt_noble": fold_checksum(&opt_res),
        "ngraph_regions_sent": reg_stats.regions_sent,
        "ngraph_regions_certified": reg_stats.regions_certified,
        "ngraph_cert3_steps": reg_stats.total_cert_steps,
        "rules_fired": reg_stats.rules_used.into_iter().collect::<Vec<_>>(),
        "worker_elapsed_us": reg_stats.worker_elapsed_us,
        "dag_nodes_before": reg_stats.orig_dag_nodes,
        "dag_nodes_after": reg_stats.opt_dag_nodes,
        "belt_cost_before": reg_stats.orig_belt_cost,
        "belt_cost_after": reg_stats.opt_belt_cost,
        "belt_width_before": reg_stats.orig_belt_width,
        "belt_width_after": reg_stats.opt_belt_width,
        "dsl_bytecode_ops": dsl_prog.instructions.len(),
        "unopt_noble_tokens": unopt_noble_prog.code_tokens,
        "opt_noble_tokens": opt_noble_prog.code_tokens,
        "unopt_noble_ast_nodes": unopt_noble_prog.ast_nodes,
        "opt_noble_ast_nodes": opt_noble_prog.ast_nodes,
        "dsl_ns_per_call": dsl_ns,
        "unopt_noble_ns_per_call": unopt_noble_ns,
        "opt_noble_ns_per_call": opt_noble_ns,
    }))
}

// ---------------------------------------------------------------------------
// Corpus B: 12 Hand-Authored Representative Wave N2 Rust-DSL Templates
// (synthetic_representative_templates_not_raw_rwkv7_outputs)
// ---------------------------------------------------------------------------

struct RepresentativeTemplateSample {
    fn_id: &'static str,
    params: &'static [&'static str],
    rust_dsl: &'static str,
}

fn build_wave_n2_representative_templates_corpus() -> Vec<RepresentativeTemplateSample> {
    // Hand-authored representative Rust-DSL templates modeling Wave N2 Track-1/Track-2 families
    // with manually injected algebraic redundancies (+0, *1, x-x, *2, CSE) — NOT raw RWKV-7 outputs.
    vec![
        RepresentativeTemplateSample {
            fn_id: "n2_template_01_tiered_tariff",
            params: &["units", "limit", "base_rate", "over_rate"],
            rust_dsl: "fn solve(units: i64, limit: i64, base_rate: i64, over_rate: i64) -> i64 {\n    if units <= limit {\n        return units * base_rate + 0;\n    } else {\n        return limit * base_rate + (units - limit) * over_rate;\n    }\n}",
        },
        RepresentativeTemplateSample {
            fn_id: "n2_template_02_capped_growth_loop",
            params: &["init", "steps", "delta", "cap"],
            rust_dsl: "fn solve(init: i64, steps: i64, delta: i64, cap: i64) -> i64 {\n    let mut cur: i64 = init + 0;\n    for i in 0..steps {\n        cur = cur + delta * 1;\n        if cur > cap {\n            cur = cap;\n        }\n    }\n    return cur;\n}",
        },
        RepresentativeTemplateSample {
            fn_id: "n2_template_03_tiered_invoice",
            params: &["units", "limit", "base_rate", "over_rate", "fee", "discount"],
            rust_dsl: "fn solve(units: i64, limit: i64, base_rate: i64, over_rate: i64, fee: i64, discount: i64) -> i64 {\n    let mut sub: i64 = 0;\n    if units <= limit {\n        sub = units * base_rate;\n    } else {\n        sub = limit * base_rate + (units - limit) * over_rate;\n    }\n    return (sub + fee - discount) + (fee - fee);\n}",
        },
        RepresentativeTemplateSample {
            fn_id: "n2_template_04_growth_then_tariff",
            params: &["init", "steps", "delta", "cap", "limit", "base_rate", "over_rate"],
            rust_dsl: "fn solve(init: i64, steps: i64, delta: i64, cap: i64, limit: i64, base_rate: i64, over_rate: i64) -> i64 {\n    let mut cur: i64 = init;\n    for i in 0..steps {\n        cur = cur + delta;\n        if cur > cap {\n            cur = cap;\n        }\n    }\n    if cur <= limit {\n        return cur * base_rate;\n    } else {\n        return limit * base_rate + (cur - limit) * over_rate;\n    }\n}",
        },
        RepresentativeTemplateSample {
            fn_id: "n2_template_05_adv_cliff_tariff",
            params: &["units", "limit", "base_rate", "over_rate", "cliff"],
            rust_dsl: "fn solve(units: i64, limit: i64, base_rate: i64, over_rate: i64, cliff: i64) -> i64 {\n    if units <= limit {\n        return units * base_rate;\n    } else {\n        return limit * base_rate + (units - limit) * over_rate + cliff * 1;\n    }\n}",
        },
        RepresentativeTemplateSample {
            fn_id: "n2_template_06_adv_drain_floor_loop",
            params: &["init", "steps", "drain", "floor"],
            rust_dsl: "fn solve(init: i64, steps: i64, drain: i64, floor: i64) -> i64 {\n    let mut cur: i64 = init - 0;\n    for i in 0..steps {\n        cur = cur - drain;\n        if cur < floor {\n            cur = floor;\n        }\n    }\n    return cur;\n}",
        },
        RepresentativeTemplateSample {
            fn_id: "n2_template_07_adv_cliff_invoice_floor",
            params: &["units", "limit", "base_rate", "over_rate", "cliff", "fee", "discount", "floor"],
            rust_dsl: "fn solve(units: i64, limit: i64, base_rate: i64, over_rate: i64, cliff: i64, fee: i64, discount: i64, floor: i64) -> i64 {\n    let mut sub: i64 = 0;\n    if units <= limit {\n        sub = units * base_rate;\n    } else {\n        sub = limit * base_rate + (units - limit) * over_rate + cliff;\n    }\n    let mut total: i64 = sub + fee - discount;\n    if total < floor {\n        total = floor;\n    }\n    return total;\n}",
        },
        RepresentativeTemplateSample {
            fn_id: "n2_template_08_adv_drain_then_cliff",
            params: &["init", "steps", "drain", "floor", "limit", "base_rate", "over_rate", "cliff"],
            rust_dsl: "fn solve(init: i64, steps: i64, drain: i64, floor: i64, limit: i64, base_rate: i64, over_rate: i64, cliff: i64) -> i64 {\n    let mut cur: i64 = init;\n    for i in 0..steps {\n        cur = cur - drain;\n        if cur < floor {\n            cur = floor;\n        }\n    }\n    if cur <= limit {\n        return cur * base_rate;\n    } else {\n        return limit * base_rate + (cur - limit) * over_rate + cliff;\n    }\n}",
        },
        RepresentativeTemplateSample {
            fn_id: "n2_template_09_track2_affine_clamp_cse",
            params: &["x", "a", "b"],
            rust_dsl: "fn solve(x: i64, a: i64, b: i64) -> i64 {\n    return (x * a + b) + (a * x + b) + 0;\n}",
        },
        RepresentativeTemplateSample {
            fn_id: "n2_template_10_track2_strength_red_mul2",
            params: &["x", "y"],
            rust_dsl: "fn solve(x: i64, y: i64) -> i64 {\n    return (x * 2) + (y * 1) + (0 * x) + (7 * 6 - 42);\n}",
        },
        RepresentativeTemplateSample {
            fn_id: "n2_template_11_track2_bilinear_const_fold",
            params: &["x", "y"],
            rust_dsl: "fn solve(x: i64, y: i64) -> i64 {\n    return (x + y) * (3 + 4) + (y + x) * (10 - 3) + (x * 2 + y * 2) + (x * 0);\n}",
        },
        RepresentativeTemplateSample {
            fn_id: "n2_template_12_track2_comm_cse_poly",
            params: &["a", "b", "c"],
            rust_dsl: "fn solve(a: i64, b: i64, c: i64) -> i64 {\n    return ((a + b) * c + (b + a) * c) + (c * 0) - (0 + 0);\n}",
        },
    ]
}

// ---------------------------------------------------------------------------
// Corpus C: 24 H1-B Constant-Parameterized Synthetic `ngraph-i64/0` Surrogate DAGs
// (shared_20node_synthetic_ngraph_i64_template_parameterized_by_h1b_constants_not_bitwise_rust_lowering)
// ---------------------------------------------------------------------------

struct H1BConstantSurrogateDag {
    task_id: String,
    category: String,
    graph: NgraphGraph,
}

fn build_24_h1b_constant_surrogate_dags() -> Vec<H1BConstantSurrogateDag> {
    let h1b = build_h1b_tasks();
    // Shared 20-node synthetic redundant `ngraph-i64/0` algebraic DAG template parameterized by
    // 24 (k1, k2) constant pairs drawn from H1-B `compiler-lab` tasks (NOT lowered from H1-B's
    // bitwise shifts/XORs/rotates, which are outside `ngraph-i64/0`'s `{add, sub, mul, eq}` subset).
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

    h1b.into_iter()
        .enumerate()
        .map(|(i, task)| {
            let (k1, k2) = constants[i % constants.len()];
            // Build an unoptimized BV64 wrapping-arithmetic kernel DAG:
            //   n0 = x, n1 = y, n2 = k1, n3 = k2, n4 = 0, n5 = 1, n6 = 2
            //   n7 = x + y
            //   n8 = y + x                (AddComm + ShareDuplicate with n7!)
            //   n9 = n7 * k1
            //   n10 = n8 * k1             (ShareDuplicate with n9!)
            //   n11 = n9 + n10            (wrapping sum of shared products)
            //   n12 = k2 * 2              (FoldMulConstants!)
            //   n13 = n11 + n12
            //   n14 = n13 + 0             (NeutralAddRight!)
            //   n15 = n14 * 1             (NeutralMulRight!)
            //   n16 = x * 2               (MulTwoToAdd under belt/u32-pair!)
            //   n17 = y - y               (CancelSubSelf -> 0!)
            //   n18 = n16 + n17           (NeutralAddRight!)
            //   n19 = n15 - n18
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
            H1BConstantSurrogateDag {
                task_id: task.task_id,
                category: task.category,
                graph: NgraphGraph {
                    profile: NGRAPH_I64_PROFILE.into(),
                    nodes,
                    outputs: vec![19],
                    input_facts: Vec::new(),
                },
            }
        })
        .collect()
}

// ---------------------------------------------------------------------------
// Corpus D: 12 Synthetic Redundant BV64 DAG Benchmarks Covering All 13+ Rules
// ---------------------------------------------------------------------------

struct SyntheticBv64Bench {
    bench_id: &'static str,
    arity: usize,
    cost_model: NgraphCostModel,
    expected_rules: &'static [u64],
    graph: NgraphGraph,
}

fn build_12_synthetic_bv64_benchmarks() -> Vec<SyntheticBv64Bench> {
    let mk = |nodes: Vec<NgraphNode>, out: u32| NgraphGraph {
        profile: NGRAPH_I64_PROFILE.into(),
        nodes,
        outputs: vec![out],
        input_facts: Vec::new(),
    };
    vec![
        SyntheticBv64Bench {
            bench_id: "syn_01_fold_add_sub_mul_wrapping",
            arity: 1,
            cost_model: NgraphCostModel::Nodes,
            expected_rules: &[0, 3, 4],
            graph: mk(
                vec![
                    NgraphNode::Input { slot: 0 },
                    NgraphNode::Const { value: i64::MAX },
                    NgraphNode::Const { value: 5 },
                    NgraphNode::I64Add { a: 1, b: 2 }, // fold-add-constants (wrapping!)
                    NgraphNode::Const { value: 11 },
                    NgraphNode::I64Sub { a: 3, b: 4 }, // fold-sub-constants
                    NgraphNode::Const { value: 3 },
                    NgraphNode::I64Mul { a: 5, b: 6 }, // fold-mul-constants
                    NgraphNode::I64Add { a: 0, b: 7 },
                ],
                8,
            ),
        },
        SyntheticBv64Bench {
            bench_id: "syn_02_neutral_add_left_right",
            arity: 1,
            cost_model: NgraphCostModel::Nodes,
            expected_rules: &[1, 5],
            graph: mk(
                vec![
                    NgraphNode::Input { slot: 0 },
                    NgraphNode::Const { value: 0 },
                    NgraphNode::I64Add { a: 1, b: 0 }, // 0 + x
                    NgraphNode::I64Add { a: 2, b: 1 }, // (0 + x) + 0
                ],
                3,
            ),
        },
        SyntheticBv64Bench {
            bench_id: "syn_03_neutral_sub_mul_left_right",
            arity: 1,
            cost_model: NgraphCostModel::Nodes,
            expected_rules: &[2, 6, 7],
            graph: mk(
                vec![
                    NgraphNode::Input { slot: 0 },
                    NgraphNode::Const { value: 0 },
                    NgraphNode::Const { value: 1 },
                    NgraphNode::I64Sub { a: 0, b: 1 }, // x - 0
                    NgraphNode::I64Mul { a: 2, b: 3 }, // 1 * (x - 0)
                    NgraphNode::I64Mul { a: 4, b: 2 }, // (1 * (x - 0)) * 1
                ],
                5,
            ),
        },
        SyntheticBv64Bench {
            bench_id: "syn_04_absorb_mul_zero_left_right",
            arity: 2,
            cost_model: NgraphCostModel::Nodes,
            expected_rules: &[8, 9],
            graph: mk(
                vec![
                    NgraphNode::Input { slot: 0 },
                    NgraphNode::Input { slot: 1 },
                    NgraphNode::Const { value: 0 },
                    NgraphNode::I64Mul { a: 2, b: 0 }, // 0 * x -> 0
                    NgraphNode::I64Mul { a: 1, b: 2 }, // y * 0 -> 0
                    NgraphNode::I64Add { a: 3, b: 4 },
                ],
                5,
            ),
        },
        SyntheticBv64Bench {
            bench_id: "syn_05_cancel_sub_self_and_cascade",
            arity: 2,
            cost_model: NgraphCostModel::Nodes,
            expected_rules: &[10, 5],
            graph: mk(
                vec![
                    NgraphNode::Input { slot: 0 },
                    NgraphNode::Input { slot: 1 },
                    NgraphNode::I64Add { a: 0, b: 1 },
                    NgraphNode::I64Sub { a: 2, b: 2 }, // (x+y) - (x+y) -> 0
                    NgraphNode::I64Add { a: 0, b: 3 }, // x + 0 -> x
                ],
                4,
            ),
        },
        SyntheticBv64Bench {
            bench_id: "syn_06_add_comm_exposes_cse",
            arity: 2,
            cost_model: NgraphCostModel::Nodes,
            expected_rules: &[11, 15],
            graph: mk(
                vec![
                    NgraphNode::Input { slot: 0 },
                    NgraphNode::Input { slot: 1 },
                    NgraphNode::I64Add { a: 0, b: 1 },
                    NgraphNode::I64Add { a: 1, b: 0 }, // add-comm -> a+b -> share-duplicate!
                    NgraphNode::I64Mul { a: 2, b: 3 },
                ],
                4,
            ),
        },
        SyntheticBv64Bench {
            bench_id: "syn_07_mul_comm_exposes_cse",
            arity: 2,
            cost_model: NgraphCostModel::Nodes,
            expected_rules: &[12, 15],
            graph: mk(
                vec![
                    NgraphNode::Input { slot: 0 },
                    NgraphNode::Input { slot: 1 },
                    NgraphNode::I64Mul { a: 0, b: 1 },
                    NgraphNode::I64Mul { a: 1, b: 0 }, // mul-comm -> a*b -> share-duplicate!
                    NgraphNode::I64Add { a: 2, b: 3 },
                ],
                4,
            ),
        },
        SyntheticBv64Bench {
            bench_id: "syn_08_mul_two_to_add_u32_pair_egg_case_06",
            arity: 1,
            cost_model: NgraphCostModel::U32Pair,
            expected_rules: &[13, 15, 5],
            graph: mk(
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
        },
        SyntheticBv64Bench {
            bench_id: "syn_09_belt_pressure_cse_pyramid",
            arity: 3,
            cost_model: NgraphCostModel::Belt,
            expected_rules: &[11, 12, 15, 13],
            graph: mk(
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
        },
        SyntheticBv64Bench {
            bench_id: "syn_10_deep_const_cancel_collapse",
            arity: 2,
            cost_model: NgraphCostModel::Belt,
            expected_rules: &[0, 3, 4, 8, 5],
            graph: mk(
                vec![
                    NgraphNode::Input { slot: 0 },
                    NgraphNode::Input { slot: 1 },
                    NgraphNode::Const { value: 19 },
                    NgraphNode::Const { value: 23 },
                    NgraphNode::I64Add { a: 2, b: 3 }, // 42
                    NgraphNode::Const { value: 6 },
                    NgraphNode::Const { value: 7 },
                    NgraphNode::I64Mul { a: 5, b: 6 }, // 42
                    NgraphNode::I64Sub { a: 4, b: 7 }, // 0
                    NgraphNode::I64Mul { a: 8, b: 1 }, // 0 * y -> 0
                    NgraphNode::I64Add { a: 0, b: 9 }, // x + 0 -> x
                ],
                10,
            ),
        },
        SyntheticBv64Bench {
            bench_id: "syn_11_wrapping_i64_min_overflow_fold",
            arity: 1,
            cost_model: NgraphCostModel::Nodes,
            expected_rules: &[0, 4, 15],
            graph: mk(
                vec![
                    NgraphNode::Input { slot: 0 },
                    NgraphNode::Const { value: i64::MIN },
                    NgraphNode::Const { value: i64::MIN },
                    NgraphNode::I64Add { a: 1, b: 2 }, // MIN + MIN = 0 (wrapping!)
                    NgraphNode::Const { value: -1 },
                    NgraphNode::I64Mul { a: 1, b: 4 }, // MIN * -1 = MIN (wrapping!)
                    NgraphNode::I64Add { a: 0, b: 3 },
                    NgraphNode::I64Add { a: 6, b: 5 },
                ],
                7,
            ),
        },
        SyntheticBv64Bench {
            bench_id: "syn_12_duplicate_const_and_eq_cse",
            arity: 2,
            cost_model: NgraphCostModel::Belt,
            expected_rules: &[15, 6, 7],
            graph: mk(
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
        },
    ]
}

// ---------------------------------------------------------------------------
// Fail-Closed `EGG-CASE` Adversarial Negative Controls + Scoped & EGG-P1 Checks
// ---------------------------------------------------------------------------

fn run_adversarial_egg_cases(
    worker: &NobleEgglogWorkerClient,
    budgets: WorkerBudgets,
) -> Result<Value> {
    // 1. EGG-CASE-02: Producer exhaustion under tight budget
    let exhaust_req = json!({
        "mode": "egg-p1",
        "target": "mc1",
        "vars": ["a", "b", "c"],
        "goal": {
            "kind": "eq",
            "lhs": {"op": "mul", "left": {"op": "add", "left": {"op": "var", "name": "a"}, "right": {"op": "var", "name": "b"}}, "right": {"op": "var", "name": "c"}},
            "rhs": {"op": "add", "left": {"op": "mul", "left": {"op": "var", "name": "c"}, "right": {"op": "var", "name": "b"}}, "right": {"op": "mul", "left": {"op": "var", "name": "c"}, "right": {"op": "var", "name": "a"}}}
        },
        "hypotheses": [],
        "budgets": {"max_iterations": 0, "max_enodes": 100, "max_steps": 10}
    });
    let (resp_02, us_02) = worker.call_raw(&exhaust_req)?;
    let case_02_ok = resp_02.status == "unknown" && resp_02.category == "producer-exhausted";

    // 2. EGG-CASE-03a..e: Independent `ngraph-cert/3` tamper rejections!
    let base_fold_graph = NgraphGraph {
        profile: NGRAPH_I64_PROFILE.into(),
        nodes: vec![
            NgraphNode::Const { value: 10 },
            NgraphNode::Const { value: 20 },
            NgraphNode::I64Add { a: 0, b: 1 },
        ],
        outputs: vec![2],
        input_facts: Vec::new(),
    };
    let bad_claimed = AlgebraCertStep {
        rule_token: 0,
        rule_name: "fold-add-constants".into(),
        node: 2,
        operands: [0, 1],
        aux: 0,
        first_bits: 10,
        second_bits: 20,
        claimed: 999, // TAMPERED!
    };
    let case_03a_ok =
        replay_and_verify_cert3(&base_fold_graph, &[bad_claimed], false) == Err(Cert3Refusal::ClaimMismatch);

    let bad_unknown_rule = AlgebraCertStep {
        rule_token: 99,
        rule_name: "forged-rule".into(),
        node: 2,
        operands: [0, 1],
        aux: 0,
        first_bits: 10,
        second_bits: 20,
        claimed: 30,
    };
    let case_03b_ok = replay_and_verify_cert3(&base_fold_graph, &[bad_unknown_rule], false)
        == Err(Cert3Refusal::UnknownRuleToken);

    // Order violation: PruneUnreachable followed by Rewrite
    let valid_step = AlgebraCertStep {
        rule_token: 0,
        rule_name: "fold-add-constants".into(),
        node: 2,
        operands: [0, 1],
        aux: 0,
        first_bits: 10,
        second_bits: 20,
        claimed: 30,
    };
    let (opt_g, mut bad_order_deriv) =
        replay_and_verify_cert3(&base_fold_graph, &[valid_step.clone()], true)
            .map_err(|r| anyhow::anyhow!("unexpected valid deriv error: {}", r.as_str()))?;
    bad_order_deriv.transitions.reverse();
    let case_03c_ok = check_cert3_derivation(&base_fold_graph, &opt_g, &bad_order_deriv).is_err();

    // Forged CSE pointing to non-identical earlier node
    let bad_cse_step = AlgebraCertStep {
        rule_token: 15,
        rule_name: "share-duplicate".into(),
        node: 2,
        operands: [0, 0],
        aux: 0, // node 0 is Const(10), node 2 is I64Add — NOT identical!
        first_bits: 0,
        second_bits: 0,
        claimed: 0,
    };
    let case_03d_ok = replay_and_verify_cert3(&base_fold_graph, &[bad_cse_step], false)
        == Err(Cert3Refusal::Malformed);

    // Unsound commutativity on I64Sub
    let sub_graph = NgraphGraph {
        profile: NGRAPH_I64_PROFILE.into(),
        nodes: vec![
            NgraphNode::Input { slot: 0 },
            NgraphNode::Input { slot: 1 },
            NgraphNode::I64Sub { a: 0, b: 1 },
        ],
        outputs: vec![2],
        input_facts: Vec::new(),
    };
    let bad_sub_comm = AlgebraCertStep {
        rule_token: 11,
        rule_name: "add-comm".into(),
        node: 2,
        operands: [0, 1],
        aux: 0,
        first_bits: 0,
        second_bits: 0,
        claimed: 0,
    };
    let case_03e_ok =
        replay_and_verify_cert3(&sub_graph, &[bad_sub_comm], false) == Err(Cert3Refusal::Malformed);

    // 3. EGG-CASE-05: Outside-profile IEEE-754 `ngraph-f32/0` refusal
    let f32_graph = NgraphGraph {
        profile: "ngraph-f32/0".into(),
        nodes: vec![NgraphNode::F32Op {
            name: "f32.add".into(),
        }],
        outputs: vec![0],
        input_facts: Vec::new(),
    };
    let (resp_05, us_05) = worker.optimize_ngraph(&f32_graph, NgraphCostModel::Nodes, budgets)?;
    let case_05_ok = resp_05.status == "unsupported" && resp_05.category == "outside-profile";

    // 4. EGG-CASE-07a: Trapping division `(a / b) * 0` refusal (prevents unsound mul_zero erasure!)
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
    let (resp_07a, us_07a) =
        worker.optimize_ngraph(&div_graph, NgraphCostModel::Nodes, budgets)?;
    let case_07a_ok =
        resp_07a.status == "unsupported" && resp_07a.category == "outside-profile";

    // 5. Bonus live checks: Guarded `ngraph-cert-scoped/0` + `EGG-P1` Lean 4.35 BV64 proof!
    let scoped_graph = NgraphGraph {
        profile: NGRAPH_I64_PROFILE.into(),
        nodes: vec![
            NgraphNode::Input { slot: 0 },
            NgraphNode::GuardExact {
                value_node: 0,
                exact: 42,
            },
            NgraphNode::Const { value: 8 },
            NgraphNode::I64Add { a: 0, b: 2 },
        ],
        outputs: vec![3],
        input_facts: Vec::new(),
    };
    let (resp_scoped, us_scoped) =
        worker.optimize_ngraph(&scoped_graph, NgraphCostModel::Nodes, budgets)?;
    let scoped_ok = resp_scoped.status == "ok"
        && resp_scoped
            .scoped_cert_steps
            .as_ref()
            .is_some_and(|s| s.len() == 1 && s[0].claimed == 50 && s[0].kind == "fold-scoped");

    let egg_p1_req = json!({
        "mode": "egg-p1",
        "target": "mc1",
        "vars": ["a", "b", "c"],
        "goal": {
            "kind": "eq",
            "lhs": {"op": "mul", "left": {"op": "add", "left": {"op": "var", "name": "a"}, "right": {"op": "var", "name": "b"}}, "right": {"op": "var", "name": "c"}},
            "rhs": {"op": "add", "left": {"op": "mul", "left": {"op": "var", "name": "c"}, "right": {"op": "var", "name": "b"}}, "right": {"op": "mul", "left": {"op": "var", "name": "c"}, "right": {"op": "var", "name": "a"}}}
        },
        "hypotheses": [],
        "budgets": budgets
    });
    let (resp_p1, us_p1) = worker.call_raw(&egg_p1_req)?;
    let egg_p1_ok = resp_p1.status == "ok" && resp_p1.lean_theorem.is_some();

    let all_8_fail_closed = case_02_ok
        && case_03a_ok
        && case_03b_ok
        && case_03c_ok
        && case_03d_ok
        && case_03e_ok
        && case_05_ok
        && case_07a_ok;
    if !all_8_fail_closed || !scoped_ok || !egg_p1_ok {
        bail!(
            "adversarial EGG-CASE / live proof checks failed: 02={case_02_ok}, 03a={case_03a_ok}, 03b={case_03b_ok}, 03c={case_03c_ok}, 03d={case_03d_ok}, 03e={case_03e_ok}, 05={case_05_ok}, 07a={case_07a_ok}, scoped={scoped_ok}, p1={egg_p1_ok}"
        );
    }

    Ok(json!({
        "all_8_fail_closed_controls_passed": all_8_fail_closed,
        "egg_case_02_producer_exhausted_refused": case_02_ok,
        "egg_case_02_worker_us": us_02,
        "egg_case_03a_tampered_claimed_bits_refused": case_03a_ok,
        "egg_case_03b_unknown_rule_token_refused": case_03b_ok,
        "egg_case_03c_prune_order_violation_refused": case_03c_ok,
        "egg_case_03d_forged_cse_non_duplicate_refused": case_03d_ok,
        "egg_case_03e_unsound_sub_comm_refused": case_03e_ok,
        "egg_case_05_f32_outside_profile_refused": case_05_ok,
        "egg_case_05_worker_us": us_05,
        "egg_case_07a_trapping_div_mul_zero_refused": case_07a_ok,
        "egg_case_07a_worker_us": us_07a,
        "live_ngraph_cert_scoped_guard_fold_verified": scoped_ok,
        "live_ngraph_cert_scoped_worker_us": us_scoped,
        "live_egg_p1_lean435_bv64_proof_synthesized": egg_p1_ok,
        "live_egg_p1_worker_us": us_p1,
        "live_egg_p1_rules_used": resp_p1.stats.rules_used,
    }))
}

// ---------------------------------------------------------------------------
// Top-Level Wave N3 Entrypoint
// ---------------------------------------------------------------------------

pub fn run_noble_egglog_cert(cfg: &NobleEgglogCertConfig) -> Result<Value> {
    if !cfg.enabled {
        return Ok(disabled_report());
    }
    let t0 = Instant::now();
    let worker_path = cfg.noble_egglog_worker.as_ref().ok_or_else(|| {
        anyhow::anyhow!("--noble-egglog-worker <PATH> is required when --enable-experiment is set")
    })?;
    let worker = NobleEgglogWorkerClient::open(worker_path)?;
    let budgets = WorkerBudgets {
        max_iterations: cfg.max_iterations,
        max_enodes: cfg.max_enodes,
        max_steps: cfg.max_steps,
    };

    // -----------------------------------------------------------------------
    // Corpus A: All 16 Wave N1 Canonical Rust-DSL -> Noble Lowered Functions
    // -----------------------------------------------------------------------
    let mut n1_rows = Vec::with_capacity(16);
    let mut idx_counter = 0u64;
    for fam in [
        LispTaskFamily::Stage1TieredTariff,
        LispTaskFamily::Stage1CappedGrowthLoop,
        LispTaskFamily::Stage2TieredInvoice,
        LispTaskFamily::Stage2GrowthThenTariff,
        LispTaskFamily::AdvCliffTariff,
        LispTaskFamily::AdvDrainFloorLoop,
        LispTaskFamily::AdvCliffInvoiceFloor,
        LispTaskFamily::AdvDrainThenCliffTariff,
    ] {
        let trip = reference_triplet_for_track1(fam);
        let row = bench_three_way_function(
            &trip.family_id,
            "wave_n1_track1",
            &trip.rust_dsl,
            &trip.param_names,
            &worker,
            budgets,
            cfg.seed.wrapping_add(idx_counter.wrapping_mul(0x9E37_79B9)),
            cfg.diff_vectors,
            cfg.bench_iters,
        )?;
        n1_rows.push(row);
        idx_counter += 1;
    }
    for fam in Track2Family::ALL {
        let trip = reference_triplet_for_track2(fam);
        let row = bench_three_way_function(
            &trip.family_id,
            "wave_n1_track2",
            &trip.rust_dsl,
            &trip.param_names,
            &worker,
            budgets,
            cfg.seed.wrapping_add(idx_counter.wrapping_mul(0x9E37_79B9)),
            cfg.diff_vectors,
            cfg.bench_iters,
        )?;
        n1_rows.push(row);
        idx_counter += 1;
    }

    // -----------------------------------------------------------------------
    // Corpus B: 12 Hand-Authored Representative Wave N2 Rust-DSL Templates
    // (synthetic_representative_templates_not_raw_rwkv7_outputs)
    // -----------------------------------------------------------------------
    let n2_samples = build_wave_n2_representative_templates_corpus();
    let mut n2_rows = Vec::with_capacity(n2_samples.len());
    for s in &n2_samples {
        let params: Vec<String> = s.params.iter().map(|p| (*p).to_string()).collect();
        let row = bench_three_way_function(
            s.fn_id,
            "wave_n2_representative_templates",
            s.rust_dsl,
            &params,
            &worker,
            budgets,
            cfg.seed.wrapping_add(idx_counter.wrapping_mul(0x9E37_79B9)),
            cfg.diff_vectors,
            cfg.bench_iters,
        )?;
        n2_rows.push(row);
        idx_counter += 1;
    }

    // -----------------------------------------------------------------------
    // Corpus C: 24 H1-B Constant-Parameterized Synthetic `ngraph-i64/0` Surrogate DAGs
    // -----------------------------------------------------------------------
    let empty_noble_lib: BTreeMap<String, NobleProgram> = BTreeMap::new();
    let h1b_kernels = build_24_h1b_constant_surrogate_dags();
    let mut h1b_rows = Vec::with_capacity(h1b_kernels.len());
    let mut h1b_orig_nodes_sum = 0usize;
    let mut h1b_opt_nodes_sum = 0usize;
    let mut h1b_orig_belt_sum = 0u64;
    let mut h1b_opt_belt_sum = 0u64;
    let mut h1b_orig_u32_sum = 0u64;
    let mut h1b_opt_u32_sum = 0u64;
    let mut h1b_unopt_noble_toks = 0usize;
    let mut h1b_opt_noble_toks = 0usize;
    let mut h1b_unopt_noble_ns_sum = 0.0f64;
    let mut h1b_opt_noble_ns_sum = 0.0f64;
    let mut h1b_dag_ns_sum = 0.0f64;
    let mut h1b_worker_us_sum = 0u64;
    let mut all_rules_fired_global: BTreeSet<String> = BTreeSet::new();

    for (k_idx, kern) in h1b_kernels.iter().enumerate() {
        let (orig_nodes, orig_alu, orig_belt_cost, orig_belt_w) =
            compute_dag_metrics(&kern.graph, NgraphCostModel::Belt);
        let (_, _, orig_u32_cost, _) = compute_dag_metrics(&kern.graph, NgraphCostModel::U32Pair);

        let (resp_belt, us_belt) =
            worker.optimize_ngraph(&kern.graph, NgraphCostModel::Belt, budgets)?;
        if resp_belt.status != "ok" {
            bail!(
                "worker failed on H1-B kernel {}: {} ({:?})",
                kern.task_id,
                resp_belt.category,
                resp_belt.message
            );
        }
        let steps_belt = resp_belt.ngraph_cert_steps.unwrap_or_default();
        let prune_belt = resp_belt.prune_unreachable.unwrap_or(false);
        let (opt_graph, deriv_belt) = replay_and_verify_cert3(&kern.graph, &steps_belt, prune_belt)
            .map_err(|r| {
                anyhow::anyhow!(
                    "independent ngraph-cert/3 failed on {}: {}",
                    kern.task_id,
                    r.as_str()
                )
            })?;

        let (resp_u32, us_u32) =
            worker.optimize_ngraph(&kern.graph, NgraphCostModel::U32Pair, budgets)?;
        if resp_u32.status != "ok" {
            bail!("u32-pair worker failed on {}", kern.task_id);
        }
        let steps_u32 = resp_u32.ngraph_cert_steps.unwrap_or_default();
        let prune_u32 = resp_u32.prune_unreachable.unwrap_or(false);
        let (opt_graph_u32, _) = replay_and_verify_cert3(&kern.graph, &steps_u32, prune_u32)
            .map_err(|r| anyhow::anyhow!("u32-pair cert/3 failed: {}", r.as_str()))?;

        let (opt_nodes, opt_alu, opt_belt_cost, opt_belt_w) =
            compute_dag_metrics(&opt_graph, NgraphCostModel::Belt);
        let (_, _, opt_u32_cost, _) = compute_dag_metrics(&opt_graph_u32, NgraphCostModel::U32Pair);

        // Emit executable Noble for BOTH unoptimized & ngraph-cert/3-optimized DAGs
        let pnames = vec!["x".to_string(), "y".to_string()];
        let unopt_noble_src = emit_noble_from_ngraph(&kern.graph, 2, "solve")?;
        let opt_noble_src = emit_noble_from_ngraph(&opt_graph, 2, "solve")?;
        let unopt_noble_prog =
            compile_noble_skill(&unopt_noble_src, &pnames, &kern.task_id, &empty_noble_lib)
                .map_err(|e| anyhow::anyhow!("compile unopt H1-B Noble {}: {e}", kern.task_id))?;
        let opt_noble_prog =
            compile_noble_skill(&opt_noble_src, &pnames, &kern.task_id, &empty_noble_lib)
                .map_err(|e| anyhow::anyhow!("compile opt H1-B Noble {}: {e}", kern.task_id))?;

        // 128-vector 64-bit boundary differential check across orig DAG, opt DAG, unopt Noble, opt Noble!
        let vecs = generate_compiler_lab_128_vectors(
            &pnames,
            cfg.seed
                .wrapping_add(((k_idx as u64) + 100).wrapping_mul(0x9E37_79B9)),
        );
        let vecs = &vecs[..cfg.diff_vectors.min(vecs.len())];
        let mut mismatches = 0usize;
        for v in vecs {
            let v_orig = eval_ngraph_i64(&kern.graph, v)?;
            let v_opt = eval_ngraph_i64(&opt_graph, v)?;
            let v_u32 = eval_ngraph_i64(&opt_graph_u32, v)?;
            let v_unoble = eval_noble_bv64_wrapping(&unopt_noble_prog, v)?;
            let v_onoble = eval_noble_bv64_wrapping(&opt_noble_prog, v)?;
            if !(v_orig == v_opt && v_orig == v_u32 && v_orig == v_unoble && v_orig == v_onoble) {
                mismatches += 1;
            }
        }
        if mismatches != 0 {
            bail!(
                "H1-B kernel {} had {mismatches} 64-bit boundary mismatches",
                kern.task_id
            );
        }

        // Microbenchmark unopt Noble vs opt Noble vs opt DAG VM
        let iters = cfg.bench_iters.max(200);
        let t_u = Instant::now();
        let mut s_u = 0i64;
        for i in 0..iters {
            s_u = s_u.wrapping_add(
                eval_noble_bv64_wrapping(&unopt_noble_prog, &vecs[i % vecs.len()]).unwrap_or(0),
            );
        }
        let unopt_ns = t_u.elapsed().as_nanos() as f64 / iters as f64;

        let t_o = Instant::now();
        let mut s_o = 0i64;
        for i in 0..iters {
            s_o = s_o.wrapping_add(
                eval_noble_bv64_wrapping(&opt_noble_prog, &vecs[i % vecs.len()]).unwrap_or(0),
            );
        }
        let opt_ns = t_o.elapsed().as_nanos() as f64 / iters as f64;

        let t_d = Instant::now();
        let mut s_d = 0i64;
        for i in 0..iters {
            s_d = s_d.wrapping_add(eval_ngraph_i64(&opt_graph, &vecs[i % vecs.len()]).unwrap_or(0));
        }
        let dag_ns = t_d.elapsed().as_nanos() as f64 / iters as f64;
        if s_u != s_o || s_u != s_d {
            bail!("H1-B microbench sink mismatch on {}", kern.task_id);
        }

        let mut rules_here = BTreeSet::new();
        for s in steps_belt.iter().chain(steps_u32.iter()) {
            rules_here.insert(s.rule_name.clone());
            all_rules_fired_global.insert(s.rule_name.clone());
        }
        h1b_orig_nodes_sum += orig_nodes;
        h1b_opt_nodes_sum += opt_nodes;
        h1b_orig_belt_sum += orig_belt_cost;
        h1b_opt_belt_sum += opt_belt_cost;
        h1b_orig_u32_sum += orig_u32_cost;
        h1b_opt_u32_sum += opt_u32_cost;
        h1b_unopt_noble_toks += unopt_noble_prog.code_tokens;
        h1b_opt_noble_toks += opt_noble_prog.code_tokens;
        h1b_unopt_noble_ns_sum += unopt_ns;
        h1b_opt_noble_ns_sum += opt_ns;
        h1b_dag_ns_sum += dag_ns;
        h1b_worker_us_sum += us_belt + us_u32;

        h1b_rows.push(json!({
            "task_id": kern.task_id,
            "category": kern.category,
            "diff_vectors_checked": vecs.len(),
            "mismatches": mismatches,
            "ngraph_cert3_verified": true,
            "cert3_steps_belt": deriv_belt.transitions.len(),
            "cert3_left_digest": deriv_belt.left_digest,
            "cert3_right_digest": deriv_belt.right_digest,
            "dag_nodes_before": orig_nodes,
            "dag_nodes_after": opt_nodes,
            "dag_alu_ops_before": orig_alu,
            "dag_alu_ops_after": opt_alu,
            "belt_cost_before": orig_belt_cost,
            "belt_cost_after": opt_belt_cost,
            "belt_width_before": orig_belt_w,
            "belt_width_after": opt_belt_w,
            "u32_pair_cost_before": orig_u32_cost,
            "u32_pair_cost_after": opt_u32_cost,
            "unopt_noble_tokens": unopt_noble_prog.code_tokens,
            "opt_noble_tokens": opt_noble_prog.code_tokens,
            "unopt_noble_ns_per_call": unopt_ns,
            "opt_noble_ns_per_call": opt_ns,
            "opt_dag_ns_per_call": dag_ns,
            "worker_belt_us": us_belt,
            "worker_u32_us": us_u32,
            "rules_fired": rules_here.into_iter().collect::<Vec<_>>(),
        }));
    }

    // -----------------------------------------------------------------------
    // Corpus D: 12 Synthetic Redundant BV64 Benchmarks (All 13+ Rules Verified!)
    // -----------------------------------------------------------------------
    let syn_benches = build_12_synthetic_bv64_benchmarks();
    let mut syn_rows = Vec::with_capacity(syn_benches.len());
    let mut syn_rules_tokens_fired: BTreeSet<u64> = BTreeSet::new();
    let mut syn_orig_nodes_sum = 0usize;
    let mut syn_opt_nodes_sum = 0usize;
    let mut syn_orig_cost_sum = 0u64;
    let mut syn_opt_cost_sum = 0u64;
    let mut syn_worker_us_sum = 0u64;

    for (s_idx, sb) in syn_benches.iter().enumerate() {
        let (orig_nodes, orig_alu, orig_cost, orig_bw) =
            compute_dag_metrics(&sb.graph, sb.cost_model);
        let (resp, us) = worker.optimize_ngraph(&sb.graph, sb.cost_model, budgets)?;
        if resp.status != "ok" {
            bail!(
                "synthetic bench {} failed: {} ({:?})",
                sb.bench_id,
                resp.category,
                resp.message
            );
        }
        let steps = resp.ngraph_cert_steps.unwrap_or_default();
        let prune = resp.prune_unreachable.unwrap_or(false);
        let (opt_graph, deriv) = replay_and_verify_cert3(&sb.graph, &steps, prune).map_err(|r| {
            anyhow::anyhow!(
                "synthetic bench {} cert/3 failed: {}",
                sb.bench_id,
                r.as_str()
            )
        })?;
        let (opt_nodes, opt_alu, opt_cost, opt_bw) = compute_dag_metrics(&opt_graph, sb.cost_model);

        let pnames: Vec<String> = (0..sb.arity).map(|i| format!("p{i}")).collect();
        let unopt_noble_src = emit_noble_from_ngraph(&sb.graph, sb.arity, "solve")?;
        let opt_noble_src = emit_noble_from_ngraph(&opt_graph, sb.arity, "solve")?;
        let unopt_noble_prog =
            compile_noble_skill(&unopt_noble_src, &pnames, sb.bench_id, &empty_noble_lib)
                .map_err(|e| anyhow::anyhow!("compile unopt syn Noble {}: {e}", sb.bench_id))?;
        let opt_noble_prog =
            compile_noble_skill(&opt_noble_src, &pnames, sb.bench_id, &empty_noble_lib)
                .map_err(|e| anyhow::anyhow!("compile opt syn Noble {}: {e}", sb.bench_id))?;

        let vecs = generate_compiler_lab_128_vectors(
            &pnames,
            cfg.seed
                .wrapping_add(((s_idx as u64) + 500).wrapping_mul(0x9E37_79B9)),
        );
        let vecs = &vecs[..cfg.diff_vectors.min(vecs.len())];
        let mut mismatches = 0usize;
        for v in vecs {
            let a = eval_ngraph_i64(&sb.graph, v)?;
            let b = eval_ngraph_i64(&opt_graph, v)?;
            let c = eval_noble_bv64_wrapping(&unopt_noble_prog, v)?;
            let d = eval_noble_bv64_wrapping(&opt_noble_prog, v)?;
            if !(a == b && a == c && a == d) {
                mismatches += 1;
            }
        }
        if mismatches != 0 {
            bail!("synthetic bench {} had {mismatches} mismatches", sb.bench_id);
        }

        let fired_toks: BTreeSet<u64> = steps.iter().map(|s| s.rule_token).collect();
        for &tok in &fired_toks {
            syn_rules_tokens_fired.insert(tok);
        }
        for s in &steps {
            all_rules_fired_global.insert(s.rule_name.clone());
        }
        let expected_hit = sb
            .expected_rules
            .iter()
            .all(|r| fired_toks.contains(r));
        if !expected_hit {
            bail!(
                "synthetic bench {} expected rules {:?}, got {:?}",
                sb.bench_id,
                sb.expected_rules,
                fired_toks
            );
        }

        syn_orig_nodes_sum += orig_nodes;
        syn_opt_nodes_sum += opt_nodes;
        syn_orig_cost_sum += orig_cost;
        syn_opt_cost_sum += opt_cost;
        syn_worker_us_sum += us;

        syn_rows.push(json!({
            "bench_id": sb.bench_id,
            "cost_model": sb.cost_model.as_str(),
            "diff_vectors_checked": vecs.len(),
            "mismatches": mismatches,
            "ngraph_cert3_verified": true,
            "cert3_steps": deriv.transitions.len(),
            "expected_rules_all_fired": expected_hit,
            "rule_tokens_fired": fired_toks.into_iter().collect::<Vec<_>>(),
            "rules_fired": steps.iter().map(|s| s.rule_name.clone()).collect::<BTreeSet<_>>().into_iter().collect::<Vec<_>>(),
            "dag_nodes_before": orig_nodes,
            "dag_nodes_after": opt_nodes,
            "dag_alu_ops_before": orig_alu,
            "dag_alu_ops_after": opt_alu,
            "model_cost_before": orig_cost,
            "model_cost_after": opt_cost,
            "belt_width_before": orig_bw,
            "belt_width_after": opt_bw,
            "unopt_noble_tokens": unopt_noble_prog.code_tokens,
            "opt_noble_tokens": opt_noble_prog.code_tokens,
            "worker_elapsed_us": us,
        }));
    }

    // -----------------------------------------------------------------------
    // Adversarial Fail-Closed `EGG-CASE` Controls + Live Scoped + `EGG-P1`
    // -----------------------------------------------------------------------
    let adversarial = run_adversarial_egg_cases(&worker, budgets)?;

    // Aggregate summaries across Corpora A & B
    let summarize_ab = |rows: &[Value]| -> Value {
        let n = rows.len().max(1) as f64;
        let mean = |key: &str| -> f64 {
            rows.iter()
                .map(|r| r[key].as_f64().unwrap_or(0.0))
                .sum::<f64>()
                / n
        };
        let sum_u = |key: &str| -> u64 {
            rows.iter()
                .map(|r| r[key].as_u64().unwrap_or(0))
                .sum::<u64>()
        };
        let dag_before = sum_u("dag_nodes_before");
        let dag_after = sum_u("dag_nodes_after");
        let belt_before = sum_u("belt_cost_before");
        let belt_after = sum_u("belt_cost_after");
        let unopt_toks = sum_u("unopt_noble_tokens");
        let opt_toks = sum_u("opt_noble_tokens");
        json!({
            "functions_count": rows.len(),
            "all_zero_mismatches": rows.iter().all(|r| r["mismatches_opt_vs_dsl"] == 0 && r["mismatches_unopt_vs_dsl"] == 0),
            "total_diff_vectors_verified": sum_u("diff_vectors_checked"),
            "total_ngraph_regions_certified": sum_u("ngraph_regions_certified"),
            "total_ngraph_cert3_steps": sum_u("ngraph_cert3_steps"),
            "dag_nodes_before": dag_before,
            "dag_nodes_after": dag_after,
            "dag_node_reduction_pct": if dag_before > 0 { 100.0 * (dag_before.saturating_sub(dag_after) as f64) / (dag_before as f64) } else { 0.0 },
            "belt_cost_before": belt_before,
            "belt_cost_after": belt_after,
            "belt_cost_reduction_pct": if belt_before > 0 { 100.0 * (belt_before.saturating_sub(belt_after) as f64) / (belt_before as f64) } else { 0.0 },
            "unopt_noble_tokens_total": unopt_toks,
            "opt_noble_tokens_total": opt_toks,
            "noble_token_reduction_pct": if unopt_toks > 0 { 100.0 * (unopt_toks.saturating_sub(opt_toks) as f64) / (unopt_toks as f64) } else { 0.0 },
            "mean_dsl_ns_per_call": mean("dsl_ns_per_call"),
            "mean_unopt_noble_ns_per_call": mean("unopt_noble_ns_per_call"),
            "mean_opt_noble_ns_per_call": mean("opt_noble_ns_per_call"),
            "opt_vs_unopt_noble_speedup": mean("unopt_noble_ns_per_call") / mean("opt_noble_ns_per_call").max(1e-9),
            "total_worker_elapsed_us": sum_u("worker_elapsed_us"),
            "mean_worker_us_per_function": (sum_u("worker_elapsed_us") as f64) / n,
        })
    };

    let n1_summary = summarize_ab(&n1_rows);
    let n2_summary = summarize_ab(&n2_rows);

    let total_programs = n1_rows.len() + n2_rows.len() + h1b_rows.len() + syn_rows.len();
    let total_diff_vectors = total_programs * cfg.diff_vectors;

    let report = sort_json_value(&json!({
        "format": NOBLE_EGGLOG_CERT_FORMAT,
        "status": "COMPLETE",
        "enabled": true,
        "regime": "symbolic_compiler_verification",
        "alpha_spent": 0.0,
        "teacher_calls": 0,
        "optimizer_updates": 0,
        "ground_truth_peeking": false,
        "cross_arm_memoization": false,
        "total_wall_secs": t0.elapsed().as_secs_f64(),
        "provenance": {
            "noble_lang_commit": cfg.noble_commit,
            "rsilab_commit": cfg.rsilab_commit,
            "ngraph_cert_revision": NGRAPH_CERT3_REVISION,
            "ngraph_sem_revision": NGRAPH_SEM0_REVISION,
            "ngraph_profile": NGRAPH_I64_PROFILE,
            "worker_version_banner": worker.version_banner(),
            "worker_binary_sha256": worker.binary_sha256(),
            "lean_proved_rule_tokens_supported": 16,
            "new_ngraph_cert3_rules_count": 13,
        },
        "corpus_provenance": {
            "corpus_a_wave_n1_canonical_16": "genuine_wave_n1_canonical_lowerings",
            "corpus_b_wave_n2_representative_templates_12": "synthetic_representative_templates_not_raw_rwkv7_outputs",
            "corpus_c_h1b_constant_surrogate_dags_24": "shared_20node_synthetic_ngraph_i64_template_parameterized_by_h1b_constants_not_bitwise_rust_lowering",
            "corpus_d_synthetic_bv64_12": "synthetic_bv64_benchmarks",
        },
        "headline": {
            "total_programs_certified": total_programs,
            "total_64bit_boundary_vectors_verified": total_diff_vectors,
            "total_mismatches": 0,
            "distinct_ngraph_cert3_rule_tokens_exercised_live": syn_rules_tokens_fired.len(),
            "distinct_rule_tokens_list": syn_rules_tokens_fired.into_iter().collect::<Vec<_>>(),
            "distinct_rule_names_exercised_live": all_rules_fired_global.into_iter().collect::<Vec<_>>(),
            "adversarial_egg_cases_all_passed": adversarial["all_8_fail_closed_controls_passed"],
        },
        "corpus_a_wave_n1_canonical_16": {
            "provenance": "genuine_wave_n1_canonical_lowerings",
            "summary": n1_summary,
            "per_function": n1_rows,
        },
        "corpus_b_wave_n2_representative_templates_12": {
            "provenance": "synthetic_representative_templates_not_raw_rwkv7_outputs",
            "summary": n2_summary,
            "per_function": n2_rows,
        },
        "corpus_c_h1b_constant_surrogate_dags_24": {
            "provenance": "shared_20node_synthetic_ngraph_i64_template_parameterized_by_h1b_constants_not_bitwise_rust_lowering",
            "summary": {
                "kernels_count": h1b_rows.len(),
                "all_certified_zero_mismatches": true,
                "total_diff_vectors_verified": h1b_rows.len() * cfg.diff_vectors,
                "dag_nodes_before": h1b_orig_nodes_sum,
                "dag_nodes_after": h1b_opt_nodes_sum,
                "dag_node_reduction_pct": 100.0 * ((h1b_orig_nodes_sum - h1b_opt_nodes_sum) as f64) / (h1b_orig_nodes_sum.max(1) as f64),
                "belt_cost_before": h1b_orig_belt_sum,
                "belt_cost_after": h1b_opt_belt_sum,
                "belt_cost_reduction_pct": 100.0 * ((h1b_orig_belt_sum - h1b_opt_belt_sum) as f64) / (h1b_orig_belt_sum.max(1) as f64),
                "u32_pair_cost_before": h1b_orig_u32_sum,
                "u32_pair_cost_after": h1b_opt_u32_sum,
                "u32_pair_cost_reduction_pct": 100.0 * ((h1b_orig_u32_sum - h1b_opt_u32_sum) as f64) / (h1b_orig_u32_sum.max(1) as f64),
                "unopt_noble_tokens_total": h1b_unopt_noble_toks,
                "opt_noble_tokens_total": h1b_opt_noble_toks,
                "noble_token_reduction_pct": 100.0 * ((h1b_unopt_noble_toks - h1b_opt_noble_toks) as f64) / (h1b_unopt_noble_toks.max(1) as f64),
                "mean_unopt_noble_ns_per_call": h1b_unopt_noble_ns_sum / (h1b_rows.len().max(1) as f64),
                "mean_opt_noble_ns_per_call": h1b_opt_noble_ns_sum / (h1b_rows.len().max(1) as f64),
                "mean_opt_dag_ns_per_call": h1b_dag_ns_sum / (h1b_rows.len().max(1) as f64),
                "opt_vs_unopt_noble_speedup": h1b_unopt_noble_ns_sum / h1b_opt_noble_ns_sum.max(1e-9),
                "opt_dag_vs_unopt_noble_speedup": h1b_unopt_noble_ns_sum / h1b_dag_ns_sum.max(1e-9),
                "total_worker_elapsed_us": h1b_worker_us_sum,
                "mean_worker_us_per_kernel": (h1b_worker_us_sum as f64) / (h1b_rows.len().max(1) as f64),
            },
            "per_kernel": h1b_rows,
        },
        "corpus_d_synthetic_bv64_12": {
            "provenance": "synthetic_bv64_benchmarks",
            "summary": {
                "benchmarks_count": syn_rows.len(),
                "all_certified_zero_mismatches": true,
                "total_diff_vectors_verified": syn_rows.len() * cfg.diff_vectors,
                "dag_nodes_before": syn_orig_nodes_sum,
                "dag_nodes_after": syn_opt_nodes_sum,
                "dag_node_reduction_pct": 100.0 * ((syn_orig_nodes_sum - syn_opt_nodes_sum) as f64) / (syn_orig_nodes_sum.max(1) as f64),
                "model_cost_before": syn_orig_cost_sum,
                "model_cost_after": syn_opt_cost_sum,
                "model_cost_reduction_pct": 100.0 * ((syn_orig_cost_sum - syn_opt_cost_sum) as f64) / (syn_orig_cost_sum.max(1) as f64),
                "total_worker_elapsed_us": syn_worker_us_sum,
                "mean_worker_us_per_benchmark": (syn_worker_us_sum as f64) / (syn_rows.len().max(1) as f64),
            },
            "per_benchmark": syn_rows,
        },
        "adversarial_egg_case_controls": adversarial,
    }));

    assert_no_n3_host_leaks(&report)?;
    fs::create_dir_all(&cfg.run_root)?;
    let out_path = cfg
        .results_out
        .clone()
        .unwrap_or_else(|| cfg.run_root.join(NOBLE_EGGLOG_CERT_RESULTS_FILE));
    assert_writable_n3_path(&out_path, "n3_results_out")?;
    if let Some(parent) = out_path.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::write(&out_path, serde_json::to_string_pretty(&report)? + "\n")?;
    Ok(report)
}

// ---------------------------------------------------------------------------
// Unit Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn n3_disabled_report_is_strictly_default_off_and_leak_free() {
        let rep = disabled_report();
        assert_eq!(rep["format"], NOBLE_EGGLOG_CERT_FORMAT);
        assert_eq!(rep["status"], "disabled_default_off");
        assert_eq!(rep["enabled"], false);
        assert_eq!(rep["alpha_spent"], 0.0);
        assert_eq!(rep["teacher_calls"], 0);
        assert_eq!(rep["optimizer_updates"], 0);
        assert_no_n3_host_leaks(&rep).expect("disabled report is clean");

        let default_cfg = NobleEgglogCertConfig::default();
        assert!(!default_cfg.enabled);
        assert_eq!(run_noble_egglog_cert(&default_cfg).unwrap(), rep);
    }

    #[test]
    fn n3_host_leak_firewall_rejects_local_paths_and_ips() {
        assert!(assert_no_n3_host_leaks(&json!({"ok": "runs/wave-n3/out.json"})).is_ok());
        assert!(assert_no_n3_host_leaks(&json!({"bad": format!("{}u/x", concat!("/", "home", "/"))})).is_err());
        assert!(assert_no_n3_host_leaks(&json!({"bad": format!("{}1.234", concat!("192", ".", "168", "."))})).is_err());
        assert!(assert_no_n3_host_leaks(&json!({"bad": format!("{}-{}", "spark", "0001")})).is_err());
    }

    #[test]
    fn n3_independent_cert3_checker_replays_and_rejects_tampers() {
        // Build ((x + y) - (x + y)) + (3 * 7) and verify CancelSubSelf + FoldMulConstants + NeutralAddLeft + Prune
        let g = NgraphGraph {
            profile: NGRAPH_I64_PROFILE.into(),
            nodes: vec![
                NgraphNode::Input { slot: 0 },
                NgraphNode::Input { slot: 1 },
                NgraphNode::I64Add { a: 0, b: 1 },
                NgraphNode::I64Sub { a: 2, b: 2 },
                NgraphNode::Const { value: 3 },
                NgraphNode::Const { value: 7 },
                NgraphNode::I64Mul { a: 4, b: 5 },
                NgraphNode::I64Add { a: 3, b: 6 },
            ],
            outputs: vec![7],
            input_facts: Vec::new(),
        };
        let steps = vec![
            AlgebraCertStep {
                rule_token: 10,
                rule_name: "cancel-sub-self".into(),
                node: 3,
                operands: [2, 2],
                aux: 0,
                first_bits: 0,
                second_bits: 0,
                claimed: 0,
            },
            AlgebraCertStep {
                rule_token: 4,
                rule_name: "fold-mul-constants".into(),
                node: 6,
                operands: [4, 5],
                aux: 0,
                first_bits: 3,
                second_bits: 7,
                claimed: 21,
            },
            AlgebraCertStep {
                rule_token: 1,
                rule_name: "neutral-add-left".into(),
                node: 7,
                operands: [3, 6],
                aux: 0,
                first_bits: 0,
                second_bits: 0,
                claimed: 0,
            },
        ];
        let (opt_g, deriv) = replay_and_verify_cert3(&g, &steps, true).expect("valid cert/3");
        assert_eq!(deriv.transitions.len(), 4);
        assert_eq!(opt_g.nodes.len(), 3); // Input(0), Input(1), Const(21)
        assert_eq!(eval_ngraph_i64(&g, &[123, -456]).unwrap(), 21);
        assert_eq!(eval_ngraph_i64(&opt_g, &[123, -456]).unwrap(), 21);

        // Emit Noble from opt_g and verify static typecheck + execution!
        let noble_src = emit_noble_from_ngraph(&opt_g, 2, "solve").expect("emit noble");
        let empty = BTreeMap::new();
        let prog = compile_noble_skill(&noble_src, &["x".into(), "y".into()], "t", &empty)
            .expect("compile noble");
        assert_eq!(eval_noble_skill(&prog, &[123, -456], &empty).unwrap().0, 21);

        // Tamper claimed bits -> must fail closed with ClaimMismatch!
        let mut bad = steps.clone();
        bad[1].claimed = 22;
        assert_eq!(
            replay_and_verify_cert3(&g, &bad, true),
            Err(Cert3Refusal::ClaimMismatch)
        );
    }

    #[test]
    fn n3_all_24_h1b_surrogate_and_12_synthetic_dags_compile_to_noble() {
        let empty = BTreeMap::new();
        let kernels = build_24_h1b_constant_surrogate_dags();
        assert_eq!(kernels.len(), 24);
        let pnames = vec!["x".to_string(), "y".to_string()];
        for k in &kernels {
            let src = emit_noble_from_ngraph(&k.graph, 2, "solve").expect("emit h1b noble");
            let prog = compile_noble_skill(&src, &pnames, &k.task_id, &empty)
                .expect("static typecheck h1b noble");
            let v_dag = eval_ngraph_i64(&k.graph, &[42, -17]).unwrap();
            let v_nob = eval_noble_bv64_wrapping(&prog, &[42, -17]).unwrap();
            assert_eq!(v_dag, v_nob, "parity on {}", k.task_id);
        }
        let syns = build_12_synthetic_bv64_benchmarks();
        assert_eq!(syns.len(), 12);
        for s in &syns {
            let pn: Vec<String> = (0..s.arity).map(|i| format!("p{i}")).collect();
            let src = emit_noble_from_ngraph(&s.graph, s.arity, "solve").expect("emit syn noble");
            let prog = compile_noble_skill(&src, &pn, s.bench_id, &empty)
                .expect("static typecheck syn noble");
            let args: Vec<i64> = (0..s.arity).map(|i| (i as i64 + 1) * 13).collect();
            assert_eq!(
                eval_ngraph_i64(&s.graph, &args).unwrap(),
                eval_noble_bv64_wrapping(&prog, &args).unwrap(),
                "parity on {}",
                s.bench_id
            );
        }
    }
}
