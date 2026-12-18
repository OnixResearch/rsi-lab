#![forbid(unsafe_code)]

//! Wave E4: Strong-Pair Pure-Rust Egglog Formal Equivalence (`Inkling-2-Mini` Thinking-Enabled
//! Idiomatic Rust-DSL <-> `Qwen3-8B` Idiomatic Python-AST) Proving Non-Trivial Syntactic Rewrites
//! on Blind Single-Use External Lockbox (`envlab-zero-chk-sym-lockbox-v5`).
//!
//! Scientific Objectives (Closing Both Wave E1 Caveats):
//! 1. Recall Gap Closure: Enable native thinking on `Inkling-2-Mini` (`effort = "low"` = `0.2`,
//!    `inkling_max_new_tokens = 896`) via `llama-server /v1/chat/completions` and compare directly
//!    against thinking-disabled `arm_e4_egglog_nothink_pair` (`480` tok) on the exact same blind
//!    single-use `v5` tasks (`0` memoization, `0` GT peeking, `0` false consensus).
//! 2. Non-Trivial Egglog Rewrite Proofs (`formal_proofs_with_syntactic_diff > 0`): Prompt
//!    `Inkling-2-Mini` (Rust-DSL) with domain-neutral idiomatic explicit `if/else` guards & step
//!    variables and `Qwen3-8B` (Python-AST) with domain-neutral idiomatic `min`/`max`, reversed
//!    operand/comparison style, and tuple unpacking — so BOTH models synthesize genuinely
//!    syntactically distinct ASTs where Egglog's equality-saturation rewrite laws (`if <-> min/max`,
//!    commutativity, associativity, subtraction/addition commutation, comparison flips, clamp laws,
//!    constant folding) MUST fire (`pre_sat_root_equal == false && post_sat_root_equal == true`).
//!
//! Strictly default-off (`--enable-experiment`, `alpha_spent = 0.0`, `teacher_calls = 0`,
//! `optimizer_updates = 0`, `public_checks_per_prompt = 0`, `ground_truth_peeking = false`,
//! `cross_arm_memoization = false`, CLI-only model/server/lockbox paths, zero host-local paths
//! or IPs in code or JSON output, strict GPU wall-clock budget `<= 1,450s` < `1,800s` dev cap).

use crate::autonomous_loop::assert_writable_autonomous_loop_dir;
use crate::backend::sort_json_value;
#[cfg(feature = "cuda")]
use crate::cross_model_lockbox::Qwen3LiveBatchClient;
use crate::cross_model_lockbox::{
    BlindZeroChkTask, ENVLAB_ZERO_CHK_SUBMISSION_SCHEMA, ModelTelemetry, PyBinOp, PyCmpOp, PyExpr,
    PyStmt, Qwen3BatchCompleter, assert_writable_cross_model_out_path,
    build_python_synthesis_prompt, compile_sandboxed_python_ast, eval_sandboxed_python_ast,
    format_qwen3_python_chat_prompt, load_and_verify_stripped_zero_chk_tasks,
    run_python_sandbox_security_tests, split_rust_chat_prompt,
    verify_rust_python_boolean_cross_vm_parity,
};
use crate::egglog_equiv::generate_12_fuzz_probes;
use crate::grow_consolidate::assert_no_host_local_paths;
use crate::skill_cache::{
    LlmSolveOutput, SkillValue, assert_writable_skill_cache_dir, execute_bytecode,
    parse_llm_integer_answer, validate_preconditions,
};
use crate::tts_synthesis::{
    BinOp as DslBinOp, Expr as DslExpr, Stmt as DslStmt, build_synthesis_chat_prompt,
    compile_dsl_to_bytecode, parse_dsl_ast,
};
use anyhow::{Context, Result, bail};
use rsi_compiler::{sha256_bytes, sha256_file};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpStream;
use std::path::PathBuf;
use std::process::Command;
use std::sync::Mutex;
use std::time::{Duration, Instant};

pub const EGGLOG_EQUIV_V2_FORMAT: &str = "rwkv-clm-egglog-strong-pair-zero-chk-lockbox/1";
pub const EGGLOG_EQUIV_V2_RESULTS_FILE: &str = "WAVE_E4_EGGLOG_STRONG_PAIR_RESULTS.json";
pub const DEFAULT_E4_RUN_ROOT: &str = "runs/wave-e4/20261128-egglog-strong-pair-lockbox";
pub const DEFAULT_E4_LOCKBOX_ID: &str = "envlab-zero-chk-sym-lockbox-v5";
pub const DEFAULT_E4_NOTHINK_MAX_NEW_TOKENS: usize = 480;
pub const DEFAULT_E4_THINKING_MAX_NEW_TOKENS: usize = 896;
pub const DEFAULT_E4_THINKING_EFFORT: &str = "low";
pub const DEFAULT_E4_MAX_ROUNDS: usize = 2;
pub const DEFAULT_E4_WALL_CAP_SECS: f64 = 1450.0;
pub const DEFAULT_E4_DEV_GPU_HARD_CAP_SECS: f64 = 1800.0;
pub const DEFAULT_E4_INKLING_PARALLEL_SLOTS: usize = 4;
pub const DEFAULT_E4_QWEN3_BATCH_SIZE: usize = 8;

const V2_SAT_MAX_ITERS: usize = 8;
const V2_SAT_MAX_NODES: usize = 4_000;
const MAX_SUBSTS_PER_CLASS: usize = 32;
const MAX_MATCHES_PER_RULE_PER_ITER: usize = 320;

const SYNTH_STOPS: [&str; 7] = [
    "```",
    "<|im_end|>",
    "\n\nUser:",
    "User:",
    "\nExplanation:",
    "\nPublic check",
    "\nTarget query",
];

const RAW_STOPS: [&str; 2] = ["\n\n", "User:"];

// ---------------------------------------------------------------------------
// Configuration, Default-Off Contract & Path/IP Leak Guard
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EgglogEquivV2Config {
    pub enabled: bool,
    pub pre_gpu_only: bool,
    pub run_root: PathBuf,
    pub results_out: Option<PathBuf>,
    pub llama_url: Option<String>,
    pub qwen3_dir: Option<PathBuf>,
    pub max_qwen3_layers: Option<usize>,
    pub require_cuda: bool,
    pub envlab_bin: Option<PathBuf>,
    pub population_dir: Option<PathBuf>,
    pub sealed_dir: Option<PathBuf>,
    pub lockbox_ledger: Option<PathBuf>,
    pub attempt_id: String,
    pub nothink_max_new_tokens: usize,
    pub inkling_thinking_max_new_tokens: usize,
    pub inkling_thinking_effort: String,
    pub max_rounds: usize,
    pub gpu_wall_cap_secs: f64,
    pub inkling_parallel_slots: usize,
    pub qwen3_batch_size: usize,
    pub envlab_commit: String,
    pub rsilab_commit: String,
    pub inkling_model_name: String,
    pub inkling_model_sha256: String,
    pub qwen3_model_name: String,
    pub qwen3_model_sha256: String,
}

impl Default for EgglogEquivV2Config {
    fn default() -> Self {
        Self {
            enabled: false,
            pre_gpu_only: false,
            run_root: PathBuf::from(DEFAULT_E4_RUN_ROOT),
            results_out: None,
            llama_url: None,
            qwen3_dir: None,
            max_qwen3_layers: None,
            require_cuda: true,
            envlab_bin: None,
            population_dir: None,
            sealed_dir: None,
            lockbox_ledger: None,
            attempt_id: "wave-e4-egglog-strong-pair-lockbox-v5".into(),
            nothink_max_new_tokens: DEFAULT_E4_NOTHINK_MAX_NEW_TOKENS,
            inkling_thinking_max_new_tokens: DEFAULT_E4_THINKING_MAX_NEW_TOKENS,
            inkling_thinking_effort: DEFAULT_E4_THINKING_EFFORT.into(),
            max_rounds: DEFAULT_E4_MAX_ROUNDS,
            gpu_wall_cap_secs: DEFAULT_E4_WALL_CAP_SECS,
            inkling_parallel_slots: DEFAULT_E4_INKLING_PARALLEL_SLOTS,
            qwen3_batch_size: DEFAULT_E4_QWEN3_BATCH_SIZE,
            envlab_commit: "unpinned".into(),
            rsilab_commit: "unpinned".into(),
            inkling_model_name: "Inkling-2-Mini-UD-Q4_K_M.gguf".into(),
            inkling_model_sha256:
                "78fcedcf93c5d1bfe83e225513b71392bb52259be0eaa5f8899c856a2e5834ae".into(),
            qwen3_model_name: "Qwen/Qwen3-8B (BF16 safetensors)".into(),
            qwen3_model_sha256:
                "f9fdbcb91c23971c13ec5d5f2573d2349e8f61f2f049371ec699281748fdb1bc".into(),
        }
    }
}

pub fn disabled_report() -> Value {
    sort_json_value(&json!({
        "format": EGGLOG_EQUIV_V2_FORMAT,
        "status": "disabled_default_off",
        "enabled": false,
        "alpha_spent": 0.0,
        "teacher_calls": 0,
        "optimizer_updates": 0,
        "inkling_calls": 0,
        "qwen3_calls": 0,
        "tasks_evaluated": 0,
        "formal_egraph_proofs": 0,
        "formal_proofs_with_syntactic_diff": 0,
        "message": "egglog-equiv-v2 is strictly default-off; pass --enable-experiment to execute"
    }))
}

fn assert_no_host_or_ip_leaks(report: &Value, serialized: &str) -> Result<()> {
    assert_no_host_local_paths(report)?;
    for forbidden in [
        "/home/",
        "/Users/",
        "/root/",
        "/nix/store/",
        "/tmp/",
        "192.168.",
        "127.0.0.1",
        "localhost:",
    ] {
        if serialized.contains(forbidden) {
            bail!("output JSON leaked forbidden host/IP fragment `{forbidden}`");
        }
    }
    Ok(())
}

// ===========================================================================
// PART 1: Expanded Pure-Rust Egglog E-Graph Engine V2 (No Unsafe, Zero Crates)
// ===========================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Id(pub usize);

impl fmt::Display for Id {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "e{}", self.0)
    }
}

#[derive(Debug, Clone, Default)]
struct UnionFind {
    parents: Vec<usize>,
}

impl UnionFind {
    fn make_set(&mut self) -> Id {
        let id = self.parents.len();
        self.parents.push(id);
        Id(id)
    }

    fn find(&self, mut id: Id) -> Id {
        while self.parents[id.0] != id.0 {
            id = Id(self.parents[id.0]);
        }
        id
    }

    fn find_mut(&mut self, id: Id) -> Id {
        let root = self.find(id);
        let mut cur = id;
        while self.parents[cur.0] != root.0 {
            let next = Id(self.parents[cur.0]);
            self.parents[cur.0] = root.0;
            cur = next;
        }
        root
    }

    fn union(&mut self, a: Id, b: Id) -> Id {
        let ra = self.find_mut(a);
        let rb = self.find_mut(b);
        if ra == rb {
            return ra;
        }
        let (winner, loser) = if ra.0 < rb.0 { (ra, rb) } else { (rb, ra) };
        self.parents[loser.0] = winner.0;
        winner
    }
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
struct ENode {
    op: String,
    args: Vec<Id>,
}

impl ENode {
    fn leaf(op: impl Into<String>) -> Self {
        Self {
            op: op.into(),
            args: Vec::new(),
        }
    }

    fn app(op: impl Into<String>, args: Vec<Id>) -> Self {
        Self {
            op: op.into(),
            args,
        }
    }

    fn canonicalize(&self, uf: &UnionFind) -> Self {
        Self {
            op: self.op.clone(),
            args: self.args.iter().map(|&c| uf.find(c)).collect(),
        }
    }
}

#[derive(Debug, Clone)]
struct EClass {
    nodes: BTreeSet<ENode>,
    parents: Vec<(ENode, Id)>,
    tags: BTreeSet<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
enum RecExpr {
    Atom(String),
    App(String, Vec<RecExpr>),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Pat {
    Var(String),
    App(String, Vec<Pat>),
}

impl Pat {
    fn var(name: &str) -> Self {
        Pat::Var(name.to_string())
    }

    fn leaf(op: &str) -> Self {
        Pat::App(op.to_string(), Vec::new())
    }

    fn app(op: &str, args: Vec<Pat>) -> Self {
        Pat::App(op.to_string(), args)
    }
}

#[derive(Debug, Clone)]
pub struct RewriteRule {
    pub name: String,
    pub lhs: Pat,
    pub rhs: Pat,
    pub required_facts: Vec<String>,
}

impl RewriteRule {
    fn new(name: &str, lhs: Pat, rhs: Pat) -> Self {
        Self {
            name: name.to_string(),
            lhs,
            rhs,
            required_facts: Vec::new(),
        }
    }

    fn guarded(name: &str, lhs: Pat, rhs: Pat, facts: &[&str]) -> Self {
        Self {
            name: name.to_string(),
            lhs,
            rhs,
            required_facts: facts.iter().map(|s| (*s).to_string()).collect(),
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize)]
pub struct SaturationStatsV2 {
    pub iterations: usize,
    pub saturated_cleanly: bool,
    pub early_stopped_proved: bool,
    pub rules_fired: usize,
    pub fired_rule_names: Vec<String>,
    pub constant_folds: usize,
    pub unions_performed: usize,
    pub eclasses: usize,
    pub enodes: usize,
}

#[derive(Debug, Clone)]
struct CostModel {
    op_costs: BTreeMap<String, u64>,
    default_cost: u64,
}

impl Default for CostModel {
    fn default() -> Self {
        let mut m = BTreeMap::new();
        for (op, c) in [
            ("Min", 3),
            ("Max", 3),
            ("Add", 4),
            ("Sub", 4),
            ("Mul", 4),
            ("Div", 5),
            ("Mod", 5),
            ("Neg", 5),
            ("Eq", 4),
            ("Neq", 5),
            ("Lt", 4),
            ("Le", 4),
            ("Gt", 5),
            ("Ge", 5),
            ("And", 4),
            ("Or", 4),
            ("Not", 6),
            ("Clamp", 7),
            ("If", 9),
            ("Loop", 10),
            ("LoopOut", 2),
        ] {
            m.insert(op.to_string(), c);
        }
        Self {
            op_costs: m,
            default_cost: 1,
        }
    }
}

impl CostModel {
    fn op_cost(&self, op: &str) -> u64 {
        if op.starts_with("const:")
            || op.starts_with("param:")
            || op.starts_with("state:")
            || op.starts_with("loop_idx:")
        {
            return 1;
        }
        *self.op_costs.get(op).unwrap_or(&self.default_cost)
    }
}

fn const_op(v: i64) -> String {
    format!("const:{v}")
}

fn parse_const_op(op: &str) -> Option<i64> {
    op.strip_prefix("const:")?.parse::<i64>().ok()
}

#[derive(Debug, Clone, Default)]
struct EGraphV2 {
    uf: UnionFind,
    hashcons: BTreeMap<ENode, Id>,
    classes: BTreeMap<Id, EClass>,
    worklist: Vec<Id>,
}

impl EGraphV2 {
    fn new() -> Self {
        Self::default()
    }

    fn find(&self, id: Id) -> Id {
        self.uf.find(id)
    }

    fn class_count(&self) -> usize {
        self.classes.len()
    }

    fn node_count(&self) -> usize {
        self.classes.values().map(|c| c.nodes.len()).sum()
    }

    fn add_const(&mut self, v: i64) -> Id {
        let id = self.add(ENode::leaf(const_op(v)));
        if v >= 0 {
            self.tag_class(id, "nonneg");
        }
        id
    }

    fn add(&mut self, node: ENode) -> Id {
        let canon = node.canonicalize(&self.uf);
        if let Some(&existing) = self.hashcons.get(&canon) {
            return self.uf.find(existing);
        }
        let id = self.uf.make_set();
        for &child in &canon.args {
            if let Some(child_class) = self.classes.get_mut(&child) {
                child_class.parents.push((canon.clone(), id));
            }
        }
        let mut nodes = BTreeSet::new();
        nodes.insert(canon.clone());
        self.classes.insert(
            id,
            EClass {
                nodes,
                parents: Vec::new(),
                tags: BTreeSet::new(),
            },
        );
        self.hashcons.insert(canon, id);
        id
    }

    fn tag_class(&mut self, id: Id, tag: &str) {
        let root = self.uf.find_mut(id);
        if let Some(cls) = self.classes.get_mut(&root) {
            cls.tags.insert(tag.to_string());
        }
    }

    fn class_has_tag(&self, id: Id, tag: &str) -> bool {
        let root = self.uf.find(id);
        self.classes
            .get(&root)
            .is_some_and(|c| c.tags.contains(tag))
    }

    fn class_const(&self, id: Id) -> Option<i64> {
        let root = self.uf.find(id);
        let cls = self.classes.get(&root)?;
        for n in &cls.nodes {
            if n.args.is_empty()
                && let Some(v) = parse_const_op(&n.op)
            {
                return Some(v);
            }
        }
        None
    }

    fn provably_le(&self, lo: Id, hi: Id) -> bool {
        if self.uf.find(lo) == self.uf.find(hi) {
            return true;
        }
        match (self.class_const(lo), self.class_const(hi)) {
            (Some(clo), Some(chi)) => clo <= chi,
            (Some(0), None) => self.class_has_tag(hi, "nonneg"),
            _ => false,
        }
    }

    fn union(&mut self, a: Id, b: Id) -> bool {
        let ra = self.uf.find_mut(a);
        let rb = self.uf.find_mut(b);
        if ra == rb {
            return false;
        }
        let winner = self.uf.union(ra, rb);
        let loser = if winner == ra { rb } else { ra };
        if let Some(loser_class) = self.classes.remove(&loser)
            && let Some(win_class) = self.classes.get_mut(&winner)
        {
            win_class.nodes.extend(loser_class.nodes);
            win_class.parents.extend(loser_class.parents);
            win_class.tags.extend(loser_class.tags);
        }
        self.worklist.push(winner);
        true
    }

    fn rebuild(&mut self) {
        while !self.worklist.is_empty() {
            let mut todo: BTreeSet<Id> = BTreeSet::new();
            while let Some(id) = self.worklist.pop() {
                todo.insert(self.uf.find_mut(id));
            }
            for id in todo {
                self.repair(id);
            }
        }
    }

    fn repair(&mut self, id: Id) {
        let root = self.uf.find_mut(id);
        let parents = match self.classes.get_mut(&root) {
            Some(cls) => std::mem::take(&mut cls.parents),
            None => return,
        };

        let mut new_parents: BTreeMap<ENode, Id> = BTreeMap::new();
        for (p_node, p_class) in parents {
            self.hashcons.remove(&p_node);
            let canon_p = p_node.canonicalize(&self.uf);
            let canon_cls = self.uf.find_mut(p_class);

            if let Some(&other_cls) = self.hashcons.get(&canon_p) {
                let other_root = self.uf.find_mut(other_cls);
                if other_root != canon_cls {
                    self.union(other_root, canon_cls);
                }
            }
            let merged_cls = self.uf.find_mut(canon_cls);
            self.hashcons.insert(canon_p.clone(), merged_cls);

            if let Some(&prev_cls) = new_parents.get(&canon_p)
                && self.uf.find(prev_cls) != merged_cls
            {
                self.union(prev_cls, merged_cls);
            }
            let final_cls = self.uf.find_mut(merged_cls);
            new_parents.insert(canon_p, final_cls);
        }

        let final_root = self.uf.find_mut(root);
        if let Some(cls) = self.classes.get_mut(&final_root) {
            let old_nodes = std::mem::take(&mut cls.nodes);
            for n in old_nodes {
                let cn = n.canonicalize(&self.uf);
                self.hashcons.insert(cn.clone(), final_root);
                cls.nodes.insert(cn);
            }
            cls.parents = new_parents.into_iter().collect();
        }
    }

    fn ematch(&self, pat: &Pat, max_matches: usize) -> Vec<(Id, BTreeMap<String, Id>)> {
        let mut results = Vec::new();
        for &cid in self.classes.keys() {
            if results.len() >= max_matches {
                break;
            }
            let mut substs = vec![BTreeMap::new()];
            self.match_in_class(pat, cid, &mut substs);
            for s in substs {
                results.push((cid, s));
                if results.len() >= max_matches {
                    break;
                }
            }
        }
        results
    }

    fn match_in_class(&self, pat: &Pat, cid: Id, substs: &mut Vec<BTreeMap<String, Id>>) {
        let root = self.uf.find(cid);
        match pat {
            Pat::Var(v) => {
                let mut next = Vec::new();
                for mut s in substs.drain(..) {
                    if let Some(&existing) = s.get(v) {
                        if self.uf.find(existing) == root {
                            next.push(s);
                        }
                    } else {
                        s.insert(v.clone(), root);
                        next.push(s);
                    }
                    if next.len() >= MAX_SUBSTS_PER_CLASS {
                        break;
                    }
                }
                *substs = next;
            }
            Pat::App(op, arg_pats) => {
                let Some(cls) = self.classes.get(&root) else {
                    substs.clear();
                    return;
                };
                let mut out = Vec::new();
                for node in &cls.nodes {
                    if node.op != *op || node.args.len() != arg_pats.len() {
                        continue;
                    }
                    let mut branch = substs.clone();
                    for (sub_pat, &arg_id) in arg_pats.iter().zip(node.args.iter()) {
                        self.match_in_class(sub_pat, arg_id, &mut branch);
                        if branch.is_empty() {
                            break;
                        }
                    }
                    for s in branch {
                        out.push(s);
                        if out.len() >= MAX_SUBSTS_PER_CLASS {
                            break;
                        }
                    }
                    if out.len() >= MAX_SUBSTS_PER_CLASS {
                        break;
                    }
                }
                *substs = out;
            }
        }
    }

    fn instantiate(&mut self, pat: &Pat, subst: &BTreeMap<String, Id>) -> Option<Id> {
        match pat {
            Pat::Var(v) => subst.get(v).map(|&id| self.uf.find(id)),
            Pat::App(op, args) => {
                let mut child_ids = Vec::with_capacity(args.len());
                for a in args {
                    child_ids.push(self.instantiate(a, subst)?);
                }
                let id = self.add(ENode::app(op.clone(), child_ids));
                if let Some(v) = parse_const_op(op)
                    && v >= 0
                {
                    self.tag_class(id, "nonneg");
                }
                Some(id)
            }
        }
    }

    /// Exact integer constant folding + Datalog-guarded clamp ordering & if-else-if clamp laws.
    fn apply_constant_folding_and_guards(
        &mut self,
        max_nodes: usize,
        fired_names: &mut BTreeSet<String>,
    ) -> (usize, usize) {
        let mut const_merges: Vec<(Id, i64)> = Vec::new();
        let mut id_merges: Vec<(Id, Id)> = Vec::new();
        let mut clamp_swaps: Vec<(Id, Id, Id, Id)> = Vec::new(); // (cid, lo, hi, x) -> Max(lo, Min(hi, x))
        let mut if_clamp_min_max: Vec<(Id, Id, Id, Id)> = Vec::new(); // (cid, lo, hi, x) -> Min(hi, Max(lo, x))

        for (&cid, cls) in &self.classes {
            for node in &cls.nodes {
                match (node.op.as_str(), node.args.as_slice()) {
                    ("Neg", [a]) => {
                        if let Some(va) = self.class_const(*a)
                            && let Some(r) = va.checked_neg()
                        {
                            const_merges.push((cid, r));
                        }
                    }
                    ("Not", [a]) => {
                        if let Some(va) = self.class_const(*a) {
                            const_merges.push((cid, i64::from(va == 0)));
                        }
                    }
                    ("Add", [a, b]) => {
                        if let (Some(va), Some(vb)) = (self.class_const(*a), self.class_const(*b))
                            && let Some(r) = va.checked_add(vb)
                        {
                            const_merges.push((cid, r));
                        }
                    }
                    ("Sub", [a, b]) => {
                        if let (Some(va), Some(vb)) = (self.class_const(*a), self.class_const(*b))
                            && let Some(r) = va.checked_sub(vb)
                        {
                            const_merges.push((cid, r));
                        }
                    }
                    ("Mul", [a, b]) => {
                        if let (Some(va), Some(vb)) = (self.class_const(*a), self.class_const(*b))
                            && let Some(r) = va.checked_mul(vb)
                        {
                            const_merges.push((cid, r));
                        }
                    }
                    ("Div", [a, b]) => {
                        if let (Some(va), Some(vb)) = (self.class_const(*a), self.class_const(*b))
                            && va >= 0
                            && vb > 0
                        {
                            const_merges.push((cid, va / vb));
                        }
                    }
                    ("Mod", [a, b]) => {
                        if let (Some(va), Some(vb)) = (self.class_const(*a), self.class_const(*b))
                            && va >= 0
                            && vb > 0
                        {
                            const_merges.push((cid, va % vb));
                        }
                    }
                    ("Min", [a, b]) => {
                        if let (Some(va), Some(vb)) = (self.class_const(*a), self.class_const(*b)) {
                            const_merges.push((cid, va.min(vb)));
                        }
                        // Guarded clamp swap: Min(hi, Max(lo, x)) == Max(lo, Min(hi, x)) when lo <= hi
                        let hi = self.uf.find(*a);
                        let inner = self.uf.find(*b);
                        if let Some(icls) = self.classes.get(&inner) {
                            for inode in &icls.nodes {
                                if inode.op == "Max" && inode.args.len() == 2 {
                                    let lo = self.uf.find(inode.args[0]);
                                    let x = self.uf.find(inode.args[1]);
                                    if self.provably_le(lo, hi) {
                                        clamp_swaps.push((cid, lo, hi, x));
                                    }
                                }
                            }
                        }
                    }
                    ("Max", [a, b]) => {
                        if let (Some(va), Some(vb)) = (self.class_const(*a), self.class_const(*b)) {
                            const_merges.push((cid, va.max(vb)));
                        }
                    }
                    ("Eq", [a, b]) => {
                        if let (Some(va), Some(vb)) = (self.class_const(*a), self.class_const(*b)) {
                            const_merges.push((cid, i64::from(va == vb)));
                        }
                    }
                    ("Neq", [a, b]) => {
                        if let (Some(va), Some(vb)) = (self.class_const(*a), self.class_const(*b)) {
                            const_merges.push((cid, i64::from(va != vb)));
                        }
                    }
                    ("Lt", [a, b]) => {
                        if let (Some(va), Some(vb)) = (self.class_const(*a), self.class_const(*b)) {
                            const_merges.push((cid, i64::from(va < vb)));
                        }
                    }
                    ("Le", [a, b]) => {
                        if let (Some(va), Some(vb)) = (self.class_const(*a), self.class_const(*b)) {
                            const_merges.push((cid, i64::from(va <= vb)));
                        }
                    }
                    ("Gt", [a, b]) => {
                        if let (Some(va), Some(vb)) = (self.class_const(*a), self.class_const(*b)) {
                            const_merges.push((cid, i64::from(va > vb)));
                        }
                    }
                    ("Ge", [a, b]) => {
                        if let (Some(va), Some(vb)) = (self.class_const(*a), self.class_const(*b)) {
                            const_merges.push((cid, i64::from(va >= vb)));
                        }
                    }
                    ("And", [a, b]) => {
                        if let Some(va) = self.class_const(*a) {
                            if va == 0 {
                                const_merges.push((cid, 0));
                            } else {
                                id_merges.push((cid, *b));
                            }
                        }
                    }
                    ("Or", [a, b]) => {
                        if let Some(va) = self.class_const(*a) {
                            if va != 0 {
                                const_merges.push((cid, 1));
                            } else {
                                id_merges.push((cid, *b));
                            }
                        }
                    }
                    ("If", [c, t, e]) => {
                        if let Some(vc) = self.class_const(*c) {
                            id_merges.push((cid, if vc != 0 { *t } else { *e }));
                        }
                        // Guarded `if x < lo { lo } else { min(hi, x) } == max(lo, min(hi, x))` when lo <= hi
                        // and `if x > hi { hi } else { max(lo, x) } == min(hi, max(lo, x))` when lo <= hi
                        let c_root = self.uf.find(*c);
                        let t_root = self.uf.find(*t);
                        let e_root = self.uf.find(*e);
                        if let (Some(ccls), Some(ecls)) =
                            (self.classes.get(&c_root), self.classes.get(&e_root))
                        {
                            for cnode in &ccls.nodes {
                                if (cnode.op == "Lt" || cnode.op == "Le")
                                    && cnode.args.len() == 2
                                    && self.uf.find(cnode.args[1]) == t_root
                                {
                                    let x = self.uf.find(cnode.args[0]);
                                    let lo = t_root;
                                    for enode in &ecls.nodes {
                                        if enode.op == "Min" && enode.args.len() == 2 {
                                            let a0 = self.uf.find(enode.args[0]);
                                            let a1 = self.uf.find(enode.args[1]);
                                            let hi_opt = if a0 == x {
                                                Some(a1)
                                            } else if a1 == x {
                                                Some(a0)
                                            } else {
                                                None
                                            };
                                            if let Some(hi) = hi_opt
                                                && self.provably_le(lo, hi)
                                            {
                                                clamp_swaps.push((cid, lo, hi, x));
                                            }
                                        }
                                    }
                                }
                                if (cnode.op == "Gt" || cnode.op == "Ge")
                                    && cnode.args.len() == 2
                                    && self.uf.find(cnode.args[1]) == t_root
                                {
                                    let x = self.uf.find(cnode.args[0]);
                                    let hi = t_root;
                                    for enode in &ecls.nodes {
                                        if enode.op == "Max" && enode.args.len() == 2 {
                                            let a0 = self.uf.find(enode.args[0]);
                                            let a1 = self.uf.find(enode.args[1]);
                                            let lo_opt = if a0 == x {
                                                Some(a1)
                                            } else if a1 == x {
                                                Some(a0)
                                            } else {
                                                None
                                            };
                                            if let Some(lo) = lo_opt
                                                && self.provably_le(lo, hi)
                                            {
                                                if_clamp_min_max.push((cid, lo, hi, x));
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
        }

        let mut folds = 0usize;
        let mut unions = 0usize;
        for (cid, val) in const_merges {
            if self.node_count() >= max_nodes {
                break;
            }
            let c_id = self.add_const(val);
            if self.union(cid, c_id) {
                folds += 1;
                unions += 1;
                fired_names.insert("const_fold".into());
            }
        }
        for (a, b) in id_merges {
            if self.union(a, b) {
                folds += 1;
                unions += 1;
                fired_names.insert("const_branch_fold".into());
            }
        }
        for (cid, lo, hi, x) in clamp_swaps {
            if self.node_count() >= max_nodes {
                break;
            }
            let m_hi_x = self.add(ENode::app("Min", vec![hi, x]));
            let swapped = self.add(ENode::app("Max", vec![lo, m_hi_x]));
            if self.union(cid, swapped) {
                unions += 1;
                fired_names.insert("guarded_clamp_max_min".into());
            }
        }
        for (cid, lo, hi, x) in if_clamp_min_max {
            if self.node_count() >= max_nodes {
                break;
            }
            let m_lo_x = self.add(ENode::app("Max", vec![lo, x]));
            let swapped = self.add(ENode::app("Min", vec![hi, m_lo_x]));
            if self.union(cid, swapped) {
                unions += 1;
                fired_names.insert("guarded_clamp_min_max".into());
            }
        }
        (folds, unions)
    }

    fn saturate(
        &mut self,
        rules: &[RewriteRule],
        active_facts: &BTreeSet<String>,
        max_iters: usize,
        max_nodes: usize,
        early_stop_pair: Option<(Id, Id)>,
    ) -> SaturationStatsV2 {
        let mut iterations = 0usize;
        let mut rules_fired = 0usize;
        let mut all_fired_names: BTreeSet<String> = BTreeSet::new();
        let mut constant_folds = 0usize;
        let mut unions_performed = 0usize;
        let mut saturated_cleanly = false;
        let mut early_stopped_proved = false;

        if let Some((a, b)) = early_stop_pair
            && self.find(a) == self.find(b)
        {
            return SaturationStatsV2 {
                iterations: 0,
                saturated_cleanly: true,
                early_stopped_proved: true,
                rules_fired: 0,
                fired_rule_names: Vec::new(),
                constant_folds: 0,
                unions_performed: 0,
                eclasses: self.class_count(),
                enodes: self.node_count(),
            };
        }

        for _ in 0..max_iters {
            iterations += 1;
            let mut changed_this_iter = false;

            let (folds, fold_unions) =
                self.apply_constant_folding_and_guards(max_nodes, &mut all_fired_names);
            if fold_unions > 0 {
                constant_folds += folds;
                unions_performed += fold_unions;
                changed_this_iter = true;
                self.rebuild();
                if let Some((a, b)) = early_stop_pair
                    && self.find(a) == self.find(b)
                {
                    early_stopped_proved = true;
                    break;
                }
            }

            let mut planned: Vec<(Id, Pat, BTreeMap<String, Id>, String)> = Vec::new();
            for rule in rules {
                if !rule
                    .required_facts
                    .iter()
                    .all(|req| active_facts.contains(req))
                {
                    continue;
                }
                for (matched_id, subst) in self.ematch(&rule.lhs, MAX_MATCHES_PER_RULE_PER_ITER) {
                    planned.push((matched_id, rule.rhs.clone(), subst, rule.name.clone()));
                }
            }

            let mut applied_rules_this_iter = BTreeSet::new();
            for (lhs_id, rhs_pat, subst, rule_name) in planned {
                if self.node_count() >= max_nodes {
                    break;
                }
                let before_nodes = self.node_count();
                if let Some(rhs_id) = self.instantiate(&rhs_pat, &subst) {
                    if self.node_count() > before_nodes {
                        changed_this_iter = true;
                    }
                    if self.union(lhs_id, rhs_id) {
                        unions_performed += 1;
                        changed_this_iter = true;
                        applied_rules_this_iter.insert(rule_name.clone());
                        all_fired_names.insert(rule_name);
                    }
                }
            }

            rules_fired += applied_rules_this_iter.len();
            self.rebuild();

            if let Some((a, b)) = early_stop_pair
                && self.find(a) == self.find(b)
            {
                early_stopped_proved = true;
                break;
            }
            if !changed_this_iter {
                saturated_cleanly = true;
                break;
            }
            if self.node_count() >= max_nodes {
                break;
            }
        }

        SaturationStatsV2 {
            iterations,
            saturated_cleanly,
            early_stopped_proved,
            rules_fired,
            fired_rule_names: all_fired_names.into_iter().collect(),
            constant_folds,
            unions_performed,
            eclasses: self.class_count(),
            enodes: self.node_count(),
        }
    }

    fn compute_best_nodes(&self, cost_model: &CostModel) -> BTreeMap<Id, (u64, ENode)> {
        let mut best: BTreeMap<Id, (u64, ENode)> = BTreeMap::new();
        loop {
            let mut changed = false;
            for (&cid, cls) in &self.classes {
                for node in &cls.nodes {
                    let mut total = cost_model.op_cost(&node.op);
                    let mut all_ready = true;
                    for &child in &node.args {
                        let croot = self.uf.find(child);
                        if let Some(&(child_cost, _)) = best.get(&croot) {
                            total = total.saturating_add(child_cost);
                        } else {
                            all_ready = false;
                            break;
                        }
                    }
                    if !all_ready {
                        continue;
                    }
                    let replace = match best.get(&cid) {
                        None => true,
                        Some((cur_cost, cur_node)) => {
                            total < *cur_cost || (total == *cur_cost && node < cur_node)
                        }
                    };
                    if replace {
                        best.insert(cid, (total, node.clone()));
                        changed = true;
                    }
                }
            }
            if !changed {
                break;
            }
        }
        best
    }

    fn reconstruct(
        &self,
        cid: Id,
        best: &BTreeMap<Id, (u64, ENode)>,
        depth: usize,
    ) -> Option<RecExpr> {
        if depth > 64 {
            return None;
        }
        let root = self.uf.find(cid);
        let (_, node) = best.get(&root)?;
        if node.args.is_empty() {
            Some(RecExpr::Atom(node.op.clone()))
        } else {
            let mut args = Vec::with_capacity(node.args.len());
            for &child in &node.args {
                args.push(self.reconstruct(child, best, depth + 1)?);
            }
            Some(RecExpr::App(node.op.clone(), args))
        }
    }
}

/// Expanded sound algebraic, boolean, comparison, and control-flow rewrite rules for Wave E4.
pub fn ast_equivalence_rules_v2() -> Vec<RewriteRule> {
    let a = || Pat::var("a");
    let b = || Pat::var("b");
    let c = || Pat::var("c");
    let x = || Pat::var("x");
    let y = || Pat::var("y");
    let lo = || Pat::var("lo");
    let hi = || Pat::var("hi");
    let c0 = || Pat::leaf("const:0");
    let c1 = || Pat::leaf("const:1");
    let c2 = || Pat::leaf("const:2");
    let c3 = || Pat::leaf("const:3");
    let app = |op: &str, args: Vec<Pat>| Pat::app(op, args);

    vec![
        // Commutativity
        RewriteRule::new("add_comm", app("Add", vec![a(), b()]), app("Add", vec![b(), a()])),
        RewriteRule::new("mul_comm", app("Mul", vec![a(), b()]), app("Mul", vec![b(), a()])),
        RewriteRule::new("min_comm", app("Min", vec![a(), b()]), app("Min", vec![b(), a()])),
        RewriteRule::new("max_comm", app("Max", vec![a(), b()]), app("Max", vec![b(), a()])),
        RewriteRule::new("eq_comm", app("Eq", vec![a(), b()]), app("Eq", vec![b(), a()])),
        RewriteRule::new("neq_comm", app("Neq", vec![a(), b()]), app("Neq", vec![b(), a()])),
        RewriteRule::new("and_comm", app("And", vec![a(), b()]), app("And", vec![b(), a()])),
        RewriteRule::new("or_comm", app("Or", vec![a(), b()]), app("Or", vec![b(), a()])),
        // Associativity
        RewriteRule::new(
            "add_assoc_r",
            app("Add", vec![app("Add", vec![a(), b()]), c()]),
            app("Add", vec![a(), app("Add", vec![b(), c()])]),
        ),
        RewriteRule::new(
            "mul_assoc_r",
            app("Mul", vec![app("Mul", vec![a(), b()]), c()]),
            app("Mul", vec![a(), app("Mul", vec![b(), c()])]),
        ),
        RewriteRule::new(
            "min_assoc_r",
            app("Min", vec![app("Min", vec![a(), b()]), c()]),
            app("Min", vec![a(), app("Min", vec![b(), c()])]),
        ),
        RewriteRule::new(
            "max_assoc_r",
            app("Max", vec![app("Max", vec![a(), b()]), c()]),
            app("Max", vec![a(), app("Max", vec![b(), c()])]),
        ),
        RewriteRule::new(
            "and_assoc_r",
            app("And", vec![app("And", vec![a(), b()]), c()]),
            app("And", vec![a(), app("And", vec![b(), c()])]),
        ),
        RewriteRule::new(
            "or_assoc_r",
            app("Or", vec![app("Or", vec![a(), b()]), c()]),
            app("Or", vec![a(), app("Or", vec![b(), c()])]),
        ),
        // Identity, zero, negation, doubling/tripling, distributive
        RewriteRule::new("add_zero", app("Add", vec![x(), c0()]), x()),
        RewriteRule::new("sub_zero", app("Sub", vec![x(), c0()]), x()),
        RewriteRule::new("sub_self", app("Sub", vec![x(), x()]), c0()),
        RewriteRule::new("zero_sub", app("Sub", vec![c0(), x()]), app("Neg", vec![x()])),
        RewriteRule::new("mul_one", app("Mul", vec![x(), c1()]), x()),
        RewriteRule::new("mul_zero", app("Mul", vec![x(), c0()]), c0()),
        RewriteRule::new("div_one", app("Div", vec![x(), c1()]), x()),
        RewriteRule::new("neg_neg", app("Neg", vec![app("Neg", vec![x()])]), x()),
        RewriteRule::new(
            "neg_sub",
            app("Neg", vec![app("Sub", vec![a(), b()])]),
            app("Sub", vec![b(), a()]),
        ),
        RewriteRule::new(
            "neg_add",
            app("Neg", vec![app("Add", vec![a(), b()])]),
            app("Sub", vec![app("Neg", vec![a()]), b()]),
        ),
        RewriteRule::new(
            "add_neg",
            app("Add", vec![x(), app("Neg", vec![y()])]),
            app("Sub", vec![x(), y()]),
        ),
        RewriteRule::new(
            "sub_neg",
            app("Sub", vec![x(), app("Neg", vec![y()])]),
            app("Add", vec![x(), y()]),
        ),
        RewriteRule::new(
            "add_self_mul2",
            app("Add", vec![x(), x()]),
            app("Mul", vec![c2(), x()]),
        ),
        RewriteRule::new(
            "add_mul2_mul3",
            app("Add", vec![x(), app("Mul", vec![c2(), x()])]),
            app("Mul", vec![c3(), x()]),
        ),
        RewriteRule::new(
            "mul_add_dist_l",
            app("Mul", vec![a(), app("Add", vec![b(), c()])]),
            app("Add", vec![app("Mul", vec![a(), b()]), app("Mul", vec![a(), c()])]),
        ),
        RewriteRule::new(
            "mul_sub_dist_l",
            app("Mul", vec![a(), app("Sub", vec![b(), c()])]),
            app("Sub", vec![app("Mul", vec![a(), b()]), app("Mul", vec![a(), c()])]),
        ),
        // Richer subtraction / addition commutation, association & cancellation
        RewriteRule::new(
            "sub_add_assoc_1",
            app("Sub", vec![app("Add", vec![a(), b()]), c()]),
            app("Add", vec![a(), app("Sub", vec![b(), c()])]),
        ),
        RewriteRule::new(
            "add_sub_comm",
            app("Add", vec![app("Sub", vec![a(), b()]), c()]),
            app("Sub", vec![app("Add", vec![a(), c()]), b()]),
        ),
        RewriteRule::new(
            "sub_add_comm",
            app("Sub", vec![app("Add", vec![a(), b()]), c()]),
            app("Add", vec![app("Sub", vec![a(), c()]), b()]),
        ),
        RewriteRule::new(
            "add_sub_assoc_r",
            app("Add", vec![a(), app("Sub", vec![b(), c()])]),
            app("Sub", vec![app("Add", vec![a(), b()]), c()]),
        ),
        RewriteRule::new(
            "sub_sub_assoc_1",
            app("Sub", vec![app("Sub", vec![a(), b()]), c()]),
            app("Sub", vec![a(), app("Add", vec![b(), c()])]),
        ),
        RewriteRule::new(
            "sub_add_to_sub_sub",
            app("Sub", vec![a(), app("Add", vec![b(), c()])]),
            app("Sub", vec![app("Sub", vec![a(), b()]), c()]),
        ),
        RewriteRule::new(
            "sub_sub_comm",
            app("Sub", vec![app("Sub", vec![a(), b()]), c()]),
            app("Sub", vec![app("Sub", vec![a(), c()]), b()]),
        ),
        RewriteRule::new(
            "sub_add_cancel_l",
            app("Sub", vec![app("Add", vec![a(), b()]), a()]),
            b(),
        ),
        RewriteRule::new(
            "sub_add_cancel_r",
            app("Sub", vec![app("Add", vec![a(), b()]), b()]),
            a(),
        ),
        RewriteRule::new(
            "add_sub_cancel",
            app("Add", vec![app("Sub", vec![a(), b()]), b()]),
            a(),
        ),
        RewriteRule::new(
            "sub_min_to_max0",
            app("Sub", vec![a(), app("Min", vec![a(), c()])]),
            app("Max", vec![c0(), app("Sub", vec![a(), c()])]),
        ),
        // Idempotence
        RewriteRule::new("min_idem", app("Min", vec![x(), x()]), x()),
        RewriteRule::new("max_idem", app("Max", vec![x(), x()]), x()),
        RewriteRule::new("and_idem", app("And", vec![x(), x()]), x()),
        RewriteRule::new("or_idem", app("Or", vec![x(), x()]), x()),
        // Canonical comparison orientation & negation elimination
        RewriteRule::new("gt_to_lt", app("Gt", vec![a(), b()]), app("Lt", vec![b(), a()])),
        RewriteRule::new("ge_to_le", app("Ge", vec![a(), b()]), app("Le", vec![b(), a()])),
        RewriteRule::new(
            "not_lt",
            app("Not", vec![app("Lt", vec![a(), b()])]),
            app("Le", vec![b(), a()]),
        ),
        RewriteRule::new(
            "not_le",
            app("Not", vec![app("Le", vec![a(), b()])]),
            app("Lt", vec![b(), a()]),
        ),
        RewriteRule::new(
            "not_gt",
            app("Not", vec![app("Gt", vec![a(), b()])]),
            app("Le", vec![a(), b()]),
        ),
        RewriteRule::new(
            "not_ge",
            app("Not", vec![app("Ge", vec![a(), b()])]),
            app("Lt", vec![a(), b()]),
        ),
        RewriteRule::new(
            "not_eq",
            app("Not", vec![app("Eq", vec![a(), b()])]),
            app("Neq", vec![a(), b()]),
        ),
        RewriteRule::new(
            "not_neq",
            app("Not", vec![app("Neq", vec![a(), b()])]),
            app("Eq", vec![a(), b()]),
        ),
        RewriteRule::new("not_not", app("Not", vec![app("Not", vec![x()])]), x()),
        RewriteRule::new(
            "demorgan_and",
            app("Not", vec![app("And", vec![a(), b()])]),
            app("Or", vec![app("Not", vec![a()]), app("Not", vec![b()])]),
        ),
        RewriteRule::new(
            "demorgan_or",
            app("Not", vec![app("Or", vec![a(), b()])]),
            app("And", vec![app("Not", vec![a()]), app("Not", vec![b()])]),
        ),
        // Control-flow (`If`) branch flips & ALL 8 direct `If <-> Min/Max` laws + Clamp laws
        RewriteRule::new(
            "if_not",
            app("If", vec![app("Not", vec![c()]), a(), b()]),
            app("If", vec![c(), b(), a()]),
        ),
        RewriteRule::new(
            "if_neq_flip",
            app("If", vec![app("Neq", vec![a(), b()]), x(), y()]),
            app("If", vec![app("Eq", vec![a(), b()]), y(), x()]),
        ),
        RewriteRule::new(
            "if_eq_flip",
            app("If", vec![app("Eq", vec![a(), b()]), x(), y()]),
            app("If", vec![app("Neq", vec![a(), b()]), y(), x()]),
        ),
        RewriteRule::new(
            "if_le_flip",
            app("If", vec![app("Le", vec![a(), b()]), x(), y()]),
            app("If", vec![app("Lt", vec![b(), a()]), y(), x()]),
        ),
        RewriteRule::new(
            "if_lt_flip",
            app("If", vec![app("Lt", vec![a(), b()]), x(), y()]),
            app("If", vec![app("Le", vec![b(), a()]), y(), x()]),
        ),
        RewriteRule::new(
            "if_ge_flip",
            app("If", vec![app("Ge", vec![a(), b()]), x(), y()]),
            app("If", vec![app("Lt", vec![a(), b()]), y(), x()]),
        ),
        RewriteRule::new(
            "if_gt_flip",
            app("If", vec![app("Gt", vec![a(), b()]), x(), y()]),
            app("If", vec![app("Le", vec![a(), b()]), y(), x()]),
        ),
        RewriteRule::new("if_same", app("If", vec![c(), x(), x()]), x()),
        RewriteRule::new(
            "if_lt_max",
            app("If", vec![app("Lt", vec![a(), b()]), b(), a()]),
            app("Max", vec![a(), b()]),
        ),
        RewriteRule::new(
            "if_le_max",
            app("If", vec![app("Le", vec![a(), b()]), b(), a()]),
            app("Max", vec![a(), b()]),
        ),
        RewriteRule::new(
            "if_gt_max",
            app("If", vec![app("Gt", vec![a(), b()]), a(), b()]),
            app("Max", vec![a(), b()]),
        ),
        RewriteRule::new(
            "if_ge_max",
            app("If", vec![app("Ge", vec![a(), b()]), a(), b()]),
            app("Max", vec![a(), b()]),
        ),
        RewriteRule::new(
            "if_lt_min",
            app("If", vec![app("Lt", vec![a(), b()]), a(), b()]),
            app("Min", vec![a(), b()]),
        ),
        RewriteRule::new(
            "if_le_min",
            app("If", vec![app("Le", vec![a(), b()]), a(), b()]),
            app("Min", vec![a(), b()]),
        ),
        RewriteRule::new(
            "if_gt_min",
            app("If", vec![app("Gt", vec![a(), b()]), b(), a()]),
            app("Min", vec![a(), b()]),
        ),
        RewriteRule::new(
            "if_ge_min",
            app("If", vec![app("Ge", vec![a(), b()]), b(), a()]),
            app("Min", vec![a(), b()]),
        ),
        RewriteRule::new(
            "clamp_to_min_max",
            app("Clamp", vec![x(), lo(), hi()]),
            app("Min", vec![hi(), app("Max", vec![lo(), x()])]),
        ),
        RewriteRule::new(
            "min_max_to_clamp",
            app("Min", vec![hi(), app("Max", vec![lo(), x()])]),
            app("Clamp", vec![x(), lo(), hi()]),
        ),
        RewriteRule::guarded(
            "if_and_fuse",
            app("If", vec![a(), app("If", vec![b(), x(), y()]), y()]),
            app("If", vec![app("And", vec![a(), b()]), x(), y()]),
            &["pure_int_ssa"],
        ),
        RewriteRule::guarded(
            "if_or_fuse",
            app("If", vec![a(), x(), app("If", vec![b(), x(), y()])]),
            app("If", vec![app("Or", vec![a(), b()]), x(), y()]),
            &["pure_int_ssa"],
        ),
    ]
}

// ===========================================================================
// PART 2: Dual-AST Lowering (Rust-DSL & Python-AST -> Canonical SSA E-Graph)
// ===========================================================================

#[derive(Debug, Clone)]
enum IrStmt {
    Assign(String, IrExpr),
    MultiAssign(Vec<String>, Vec<IrExpr>),
    If {
        cond: IrExpr,
        then_body: Vec<IrStmt>,
        else_body: Vec<IrStmt>,
    },
    ForRange {
        var: String,
        start: IrExpr,
        end: IrExpr,
        body: Vec<IrStmt>,
    },
    Return(IrExpr),
}

#[derive(Debug, Clone)]
enum IrExpr {
    Int(i64),
    Var(String),
    Neg(Box<IrExpr>),
    Not(Box<IrExpr>),
    Bin(&'static str, Box<IrExpr>, Box<IrExpr>),
    Clamp(Box<IrExpr>, Box<IrExpr>, Box<IrExpr>),
    If {
        cond: Box<IrExpr>,
        then_br: Box<IrExpr>,
        else_br: Box<IrExpr>,
    },
}

fn dsl_expr_to_ir(e: &DslExpr) -> Result<IrExpr, String> {
    Ok(match e {
        DslExpr::Int(v) => IrExpr::Int(*v),
        DslExpr::Var(s) => IrExpr::Var(s.clone()),
        DslExpr::Neg(inner) => IrExpr::Neg(Box::new(dsl_expr_to_ir(inner)?)),
        DslExpr::Not(inner) => IrExpr::Not(Box::new(dsl_expr_to_ir(inner)?)),
        DslExpr::Bin(op, l, r) => {
            let op_name = match op {
                DslBinOp::Add => "Add",
                DslBinOp::Sub => "Sub",
                DslBinOp::Mul => "Mul",
                DslBinOp::Div => "Div",
                DslBinOp::Mod => "Mod",
                DslBinOp::Lt => "Lt",
                DslBinOp::Le => "Le",
                DslBinOp::Gt => "Gt",
                DslBinOp::Ge => "Ge",
                DslBinOp::Eq => "Eq",
                DslBinOp::Neq => "Neq",
            };
            IrExpr::Bin(
                op_name,
                Box::new(dsl_expr_to_ir(l)?),
                Box::new(dsl_expr_to_ir(r)?),
            )
        }
        DslExpr::LogicalAnd(l, r) => IrExpr::Bin(
            "And",
            Box::new(dsl_expr_to_ir(l)?),
            Box::new(dsl_expr_to_ir(r)?),
        ),
        DslExpr::LogicalOr(l, r) => IrExpr::Bin(
            "Or",
            Box::new(dsl_expr_to_ir(l)?),
            Box::new(dsl_expr_to_ir(r)?),
        ),
        DslExpr::Cond {
            cond,
            then_br,
            else_br,
        } => IrExpr::If {
            cond: Box::new(dsl_expr_to_ir(cond)?),
            then_br: Box::new(dsl_expr_to_ir(then_br)?),
            else_br: Box::new(dsl_expr_to_ir(else_br)?),
        },
        DslExpr::Call(name, args) => {
            let lname = name.to_ascii_lowercase();
            match lname.as_str() {
                "min" | "max" => {
                    if args.len() < 2 {
                        return Err(format!("{lname} requires >= 2 args"));
                    }
                    let op = if lname == "min" { "Min" } else { "Max" };
                    let mut acc = dsl_expr_to_ir(&args[0])?;
                    for a in &args[1..] {
                        acc = IrExpr::Bin(op, Box::new(acc), Box::new(dsl_expr_to_ir(a)?));
                    }
                    acc
                }
                "clamp" => {
                    if args.len() != 3 {
                        return Err("clamp requires 3 args".into());
                    }
                    IrExpr::Clamp(
                        Box::new(dsl_expr_to_ir(&args[0])?),
                        Box::new(dsl_expr_to_ir(&args[1])?),
                        Box::new(dsl_expr_to_ir(&args[2])?),
                    )
                }
                "abs" => {
                    if args.len() != 1 {
                        return Err("abs requires 1 arg".into());
                    }
                    let inner = dsl_expr_to_ir(&args[0])?;
                    IrExpr::Bin(
                        "Max",
                        Box::new(inner.clone()),
                        Box::new(IrExpr::Neg(Box::new(inner))),
                    )
                }
                "floor" | "int" => {
                    if args.len() != 1 {
                        return Err(format!("{lname} requires 1 arg"));
                    }
                    dsl_expr_to_ir(&args[0])?
                }
                "add" | "sub" | "mul" | "div" | "mod" => {
                    if args.len() != 2 {
                        return Err(format!("{lname} requires 2 args"));
                    }
                    let op = match lname.as_str() {
                        "add" => "Add",
                        "sub" => "Sub",
                        "mul" => "Mul",
                        "div" => "Div",
                        _ => "Mod",
                    };
                    IrExpr::Bin(
                        op,
                        Box::new(dsl_expr_to_ir(&args[0])?),
                        Box::new(dsl_expr_to_ir(&args[1])?),
                    )
                }
                other => return Err(format!("unsupported DSL call `{other}`")),
            }
        }
    })
}

fn dsl_stmts_to_ir(stmts: &[DslStmt]) -> Result<Vec<IrStmt>, String> {
    let mut out = Vec::with_capacity(stmts.len());
    for s in stmts {
        match s {
            DslStmt::Assign { name, expr } => {
                out.push(IrStmt::Assign(name.clone(), dsl_expr_to_ir(expr)?));
            }
            DslStmt::Return(expr) => {
                out.push(IrStmt::Return(dsl_expr_to_ir(expr)?));
            }
            DslStmt::If {
                cond,
                then_body,
                else_body,
            } => {
                out.push(IrStmt::If {
                    cond: dsl_expr_to_ir(cond)?,
                    then_body: dsl_stmts_to_ir(then_body)?,
                    else_body: dsl_stmts_to_ir(else_body)?,
                });
            }
            DslStmt::ForRange {
                var,
                start,
                end,
                inclusive,
                body,
            } => {
                let s_ir = dsl_expr_to_ir(start)?;
                let raw_e = dsl_expr_to_ir(end)?;
                let e_ir = if *inclusive {
                    IrExpr::Bin("Add", Box::new(raw_e), Box::new(IrExpr::Int(1)))
                } else {
                    raw_e
                };
                out.push(IrStmt::ForRange {
                    var: var.clone(),
                    start: s_ir,
                    end: e_ir,
                    body: dsl_stmts_to_ir(body)?,
                });
            }
        }
    }
    Ok(out)
}

fn py_binop_name(op: &PyBinOp) -> &'static str {
    match op {
        PyBinOp::Add => "Add",
        PyBinOp::Sub => "Sub",
        PyBinOp::Mul => "Mul",
        PyBinOp::FloorDiv => "Div",
        PyBinOp::Mod => "Mod",
    }
}

fn py_cmp_name(op: PyCmpOp) -> &'static str {
    match op {
        PyCmpOp::Eq => "Eq",
        PyCmpOp::Neq => "Neq",
        PyCmpOp::Lt => "Lt",
        PyCmpOp::Le => "Le",
        PyCmpOp::Gt => "Gt",
        PyCmpOp::Ge => "Ge",
    }
}

fn py_expr_to_ir(e: &PyExpr) -> Result<IrExpr, String> {
    Ok(match e {
        PyExpr::Int(v) => IrExpr::Int(*v),
        PyExpr::Var(s) => IrExpr::Var(s.clone()),
        PyExpr::UnaryPlus(inner) => py_expr_to_ir(inner)?,
        PyExpr::UnaryNeg(inner) => IrExpr::Neg(Box::new(py_expr_to_ir(inner)?)),
        PyExpr::UnaryNot(inner) => IrExpr::Not(Box::new(py_expr_to_ir(inner)?)),
        PyExpr::BinOp(op, l, r) => IrExpr::Bin(
            py_binop_name(op),
            Box::new(py_expr_to_ir(l)?),
            Box::new(py_expr_to_ir(r)?),
        ),
        PyExpr::Compare { first, rest } => {
            if rest.is_empty() {
                return py_expr_to_ir(first);
            }
            let mut prev = py_expr_to_ir(first)?;
            let mut acc: Option<IrExpr> = None;
            for (op, rhs_e) in rest {
                let rhs = py_expr_to_ir(rhs_e)?;
                let cmp = IrExpr::Bin(py_cmp_name(*op), Box::new(prev), Box::new(rhs.clone()));
                acc = Some(match acc {
                    None => cmp,
                    Some(a) => IrExpr::Bin("And", Box::new(a), Box::new(cmp)),
                });
                prev = rhs;
            }
            acc.unwrap()
        }
        PyExpr::BoolAnd(vals) => {
            let mut it = vals.iter();
            let mut acc = py_expr_to_ir(it.next().ok_or("empty and")?)?;
            for v in it {
                acc = IrExpr::Bin("And", Box::new(acc), Box::new(py_expr_to_ir(v)?));
            }
            acc
        }
        PyExpr::BoolOr(vals) => {
            let mut it = vals.iter();
            let mut acc = py_expr_to_ir(it.next().ok_or("empty or")?)?;
            for v in it {
                acc = IrExpr::Bin("Or", Box::new(acc), Box::new(py_expr_to_ir(v)?));
            }
            acc
        }
        PyExpr::IfExp { test, body, orelse } => IrExpr::If {
            cond: Box::new(py_expr_to_ir(test)?),
            then_br: Box::new(py_expr_to_ir(body)?),
            else_br: Box::new(py_expr_to_ir(orelse)?),
        },
        PyExpr::Call { func, args } => {
            if args.len() < 2 {
                return Err(format!("`{func}` requires >= 2 args"));
            }
            let op = match func.as_str() {
                "min" => "Min",
                "max" => "Max",
                other => return Err(format!("unsupported Python call `{other}`")),
            };
            let mut acc = py_expr_to_ir(&args[0])?;
            for a in &args[1..] {
                acc = IrExpr::Bin(op, Box::new(acc), Box::new(py_expr_to_ir(a)?));
            }
            acc
        }
    })
}

fn py_stmts_to_ir(stmts: &[PyStmt]) -> Result<Vec<IrStmt>, String> {
    let mut out = Vec::with_capacity(stmts.len());
    for s in stmts {
        match s {
            PyStmt::Pass => {}
            PyStmt::Assign { targets, values } => {
                if targets.len() == 1 && values.len() == 1 {
                    out.push(IrStmt::Assign(targets[0].clone(), py_expr_to_ir(&values[0])?));
                } else {
                    let mut ir_vals = Vec::with_capacity(values.len());
                    for v in values {
                        ir_vals.push(py_expr_to_ir(v)?);
                    }
                    out.push(IrStmt::MultiAssign(targets.clone(), ir_vals));
                }
            }
            PyStmt::AugAssign { target, op, value } => {
                let rhs = py_expr_to_ir(value)?;
                out.push(IrStmt::Assign(
                    target.clone(),
                    IrExpr::Bin(
                        py_binop_name(op),
                        Box::new(IrExpr::Var(target.clone())),
                        Box::new(rhs),
                    ),
                ));
            }
            PyStmt::If {
                cond,
                then_body,
                else_body,
            } => {
                out.push(IrStmt::If {
                    cond: py_expr_to_ir(cond)?,
                    then_body: py_stmts_to_ir(then_body)?,
                    else_body: py_stmts_to_ir(else_body)?,
                });
            }
            PyStmt::ForRange {
                var,
                range_args,
                body,
            } => {
                let (start, end) = match range_args.as_slice() {
                    [stop] => (IrExpr::Int(0), py_expr_to_ir(stop)?),
                    [start, stop] => (py_expr_to_ir(start)?, py_expr_to_ir(stop)?),
                    [start, stop, step] => {
                        if let PyExpr::Int(1) = step {
                            (py_expr_to_ir(start)?, py_expr_to_ir(stop)?)
                        } else {
                            return Err("non-unit range step not supported in symbolic loop".into());
                        }
                    }
                    _ => return Err("range requires 1..3 args".into()),
                };
                out.push(IrStmt::ForRange {
                    var: var.clone(),
                    start,
                    end,
                    body: py_stmts_to_ir(body)?,
                });
            }
            PyStmt::Return(expr) => {
                out.push(IrStmt::Return(py_expr_to_ir(expr)?));
            }
        }
    }
    Ok(out)
}

fn collect_assigned_vars(stmts: &[IrStmt], out: &mut BTreeSet<String>) {
    for s in stmts {
        match s {
            IrStmt::Assign(name, _) => {
                out.insert(name.clone());
            }
            IrStmt::MultiAssign(names, _) => {
                for n in names {
                    out.insert(n.clone());
                }
            }
            IrStmt::If {
                then_body,
                else_body,
                ..
            } => {
                collect_assigned_vars(then_body, out);
                collect_assigned_vars(else_body, out);
            }
            IrStmt::ForRange { body, .. } => {
                collect_assigned_vars(body, out);
            }
            IrStmt::Return(_) => {}
        }
    }
}

fn collect_read_vars_expr(e: &IrExpr, out: &mut BTreeSet<String>) {
    match e {
        IrExpr::Int(_) => {}
        IrExpr::Var(s) => {
            out.insert(s.clone());
        }
        IrExpr::Neg(a) | IrExpr::Not(a) => collect_read_vars_expr(a, out),
        IrExpr::Bin(_, a, b) => {
            collect_read_vars_expr(a, out);
            collect_read_vars_expr(b, out);
        }
        IrExpr::Clamp(a, b, c) => {
            collect_read_vars_expr(a, out);
            collect_read_vars_expr(b, out);
            collect_read_vars_expr(c, out);
        }
        IrExpr::If {
            cond,
            then_br,
            else_br,
        } => {
            collect_read_vars_expr(cond, out);
            collect_read_vars_expr(then_br, out);
            collect_read_vars_expr(else_br, out);
        }
    }
}

fn collect_read_vars_stmts(stmts: &[IrStmt], out: &mut BTreeSet<String>) {
    for s in stmts {
        match s {
            IrStmt::Assign(_, e) | IrStmt::Return(e) => collect_read_vars_expr(e, out),
            IrStmt::MultiAssign(_, vals) => {
                for v in vals {
                    collect_read_vars_expr(v, out);
                }
            }
            IrStmt::If {
                cond,
                then_body,
                else_body,
            } => {
                collect_read_vars_expr(cond, out);
                collect_read_vars_stmts(then_body, out);
                collect_read_vars_stmts(else_body, out);
            }
            IrStmt::ForRange {
                start, end, body, ..
            } => {
                collect_read_vars_expr(start, out);
                collect_read_vars_expr(end, out);
                collect_read_vars_stmts(body, out);
            }
        }
    }
}

fn lower_ir_expr(
    eg: &mut EGraphV2,
    env: &BTreeMap<String, Id>,
    expr: &IrExpr,
) -> Result<Id, String> {
    Ok(match expr {
        IrExpr::Int(v) => eg.add_const(*v),
        IrExpr::Var(name) => *env
            .get(name)
            .ok_or_else(|| format!("undefined variable `{name}` during SSA lowering"))?,
        IrExpr::Neg(a) => {
            let ia = lower_ir_expr(eg, env, a)?;
            eg.add(ENode::app("Neg", vec![ia]))
        }
        IrExpr::Not(a) => {
            let ia = lower_ir_expr(eg, env, a)?;
            eg.add(ENode::app("Not", vec![ia]))
        }
        IrExpr::Bin(op, a, b) => {
            let ia = lower_ir_expr(eg, env, a)?;
            let ib = lower_ir_expr(eg, env, b)?;
            eg.add(ENode::app(*op, vec![ia, ib]))
        }
        IrExpr::Clamp(x, lo, hi) => {
            let ix = lower_ir_expr(eg, env, x)?;
            let ilo = lower_ir_expr(eg, env, lo)?;
            let ihi = lower_ir_expr(eg, env, hi)?;
            eg.add(ENode::app("Clamp", vec![ix, ilo, ihi]))
        }
        IrExpr::If {
            cond,
            then_br,
            else_br,
        } => {
            let ic = lower_ir_expr(eg, env, cond)?;
            let it = lower_ir_expr(eg, env, then_br)?;
            let ie = lower_ir_expr(eg, env, else_br)?;
            eg.add(ENode::app("If", vec![ic, it, ie]))
        }
    })
}

fn lower_straight_or_branch_stmts(
    eg: &mut EGraphV2,
    env: &mut BTreeMap<String, Id>,
    stmts: &[IrStmt],
    last_assigned: &mut Option<Id>,
) -> Result<Option<Id>, String> {
    for (idx, stmt) in stmts.iter().enumerate() {
        match stmt {
            IrStmt::Assign(name, expr) => {
                let val = lower_ir_expr(eg, env, expr)?;
                env.insert(name.clone(), val);
                *last_assigned = Some(val);
            }
            IrStmt::MultiAssign(names, vals) => {
                let mut evaled = Vec::with_capacity(vals.len());
                for v in vals {
                    evaled.push(lower_ir_expr(eg, env, v)?);
                }
                for (n, v) in names.iter().zip(evaled) {
                    env.insert(n.clone(), v);
                    *last_assigned = Some(v);
                }
            }
            IrStmt::Return(expr) => {
                let val = lower_ir_expr(eg, env, expr)?;
                return Ok(Some(val));
            }
            IrStmt::If {
                cond,
                then_body,
                else_body,
            } => {
                let cond_id = lower_ir_expr(eg, env, cond)?;
                let mut then_env = env.clone();
                let mut else_env = env.clone();
                let mut then_last = *last_assigned;
                let mut else_last = *last_assigned;
                let then_ret =
                    lower_straight_or_branch_stmts(eg, &mut then_env, then_body, &mut then_last)?;
                let else_ret =
                    lower_straight_or_branch_stmts(eg, &mut else_env, else_body, &mut else_last)?;

                match (then_ret, else_ret) {
                    (Some(rt), Some(re)) => {
                        let merged = if eg.find(rt) == eg.find(re) {
                            rt
                        } else {
                            eg.add(ENode::app("If", vec![cond_id, rt, re]))
                        };
                        return Ok(Some(merged));
                    }
                    (Some(rt), None) => {
                        let rest = &stmts[idx + 1..];
                        let mut rest_env = else_env;
                        let mut rest_last = else_last;
                        let re = lower_straight_or_branch_stmts(
                            eg,
                            &mut rest_env,
                            rest,
                            &mut rest_last,
                        )?
                        .or(rest_last)
                        .ok_or("else fallthrough has no return value")?;
                        let merged = if eg.find(rt) == eg.find(re) {
                            rt
                        } else {
                            eg.add(ENode::app("If", vec![cond_id, rt, re]))
                        };
                        return Ok(Some(merged));
                    }
                    (None, Some(re)) => {
                        let rest = &stmts[idx + 1..];
                        let mut rest_env = then_env;
                        let mut rest_last = then_last;
                        let rt = lower_straight_or_branch_stmts(
                            eg,
                            &mut rest_env,
                            rest,
                            &mut rest_last,
                        )?
                        .or(rest_last)
                        .ok_or("then fallthrough has no return value")?;
                        let merged = if eg.find(rt) == eg.find(re) {
                            rt
                        } else {
                            eg.add(ENode::app("If", vec![cond_id, rt, re]))
                        };
                        return Ok(Some(merged));
                    }
                    (None, None) => {
                        let mut merged_env = BTreeMap::new();
                        for (k, &vt) in &then_env {
                            if let Some(&ve) = else_env.get(k) {
                                let v = if eg.find(vt) == eg.find(ve) {
                                    vt
                                } else {
                                    eg.add(ENode::app("If", vec![cond_id, vt, ve]))
                                };
                                merged_env.insert(k.clone(), v);
                            }
                        }
                        *env = merged_env;
                        if let (Some(lt), Some(le)) = (then_last, else_last) {
                            *last_assigned = Some(if eg.find(lt) == eg.find(le) {
                                lt
                            } else {
                                eg.add(ENode::app("If", vec![cond_id, lt, le]))
                            });
                        }
                    }
                }
            }
            IrStmt::ForRange { .. } => {
                return Err("nested/unexpected loop inside straight-line segment".into());
            }
        }
    }
    Ok(None)
}

fn compute_live_loop_vars(
    pre_env: &BTreeMap<String, Id>,
    loop_var: &str,
    body: &[IrStmt],
    post_stmts: &[IrStmt],
) -> Result<Vec<String>, String> {
    let mut assigned_in_loop = BTreeSet::new();
    collect_assigned_vars(body, &mut assigned_in_loop);
    assigned_in_loop.remove(loop_var);

    let candidates: Vec<String> = pre_env
        .keys()
        .filter(|k| assigned_in_loop.contains(*k))
        .cloned()
        .collect();
    if candidates.is_empty() {
        return Ok(Vec::new());
    }

    let mut scratch_eg = EGraphV2::new();
    let mut scratch_env = BTreeMap::new();
    for k in pre_env.keys() {
        let sym = if assigned_in_loop.contains(k) {
            scratch_eg.add(ENode::leaf(format!("cand:{k}")))
        } else {
            scratch_eg.add(ENode::leaf(format!("ro:{k}")))
        };
        scratch_env.insert(k.clone(), sym);
    }
    let idx_sym = scratch_eg.add(ENode::leaf("loop_idx:0"));
    scratch_env.insert(loop_var.to_string(), idx_sym);

    let mut last_a = None;
    let body_ret =
        lower_straight_or_branch_stmts(&mut scratch_eg, &mut scratch_env, body, &mut last_a)?;
    if body_ret.is_some() {
        return Err("early return inside loop not supported by inductive abstraction".into());
    }

    let mut deps: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    for c in &candidates {
        let mut used = BTreeSet::new();
        if let Some(&id) = scratch_env.get(c) {
            let mut visited = BTreeSet::new();
            collect_cand_leaves(&scratch_eg, id, &mut visited, &mut used);
        }
        deps.insert(c.clone(), used);
    }

    let mut post_reads = BTreeSet::new();
    collect_read_vars_stmts(post_stmts, &mut post_reads);

    let mut live: BTreeSet<String> = candidates
        .iter()
        .filter(|c| post_reads.contains(*c))
        .cloned()
        .collect();

    loop {
        let before = live.len();
        let snapshot: Vec<String> = live.iter().cloned().collect();
        for u in snapshot {
            if let Some(u_deps) = deps.get(&u) {
                for v in u_deps {
                    live.insert(v.clone());
                }
            }
        }
        if live.len() == before {
            break;
        }
    }

    Ok(candidates.into_iter().filter(|c| live.contains(c)).collect())
}

fn collect_cand_leaves(
    eg: &EGraphV2,
    id: Id,
    visited: &mut BTreeSet<Id>,
    out: &mut BTreeSet<String>,
) {
    let root = eg.find(id);
    if !visited.insert(root) {
        return;
    }
    if let Some(cls) = eg.classes.get(&root) {
        for n in &cls.nodes {
            if let Some(name) = n.op.strip_prefix("cand:") {
                out.insert(name.to_string());
            }
            for &ch in &n.args {
                collect_cand_leaves(eg, ch, visited, out);
            }
        }
    }
}

#[derive(Debug, Clone)]
struct LoweredLoopInfo {
    start_id: Id,
    end_id: Id,
    state_vars: Vec<(String, Id, Id)>,
}

#[derive(Debug, Clone)]
struct LoweredProgram {
    loop_info: Option<LoweredLoopInfo>,
    return_id: Id,
}

fn split_single_top_loop(
    stmts: &[IrStmt],
) -> Option<(&[IrStmt], &str, &IrExpr, &IrExpr, &[IrStmt], &[IrStmt])> {
    let loop_positions: Vec<usize> = stmts
        .iter()
        .enumerate()
        .filter_map(|(i, s)| matches!(s, IrStmt::ForRange { .. }).then_some(i))
        .collect();
    if loop_positions.len() != 1 {
        return None;
    }
    let idx = loop_positions[0];
    if let IrStmt::ForRange {
        var,
        start,
        end,
        body,
    } = &stmts[idx]
    {
        Some((
            &stmts[..idx],
            var.as_str(),
            start,
            end,
            body.as_slice(),
            &stmts[idx + 1..],
        ))
    } else {
        None
    }
}

fn build_init_env(eg: &mut EGraphV2, param_names: &[String]) -> BTreeMap<String, Id> {
    let mut env = BTreeMap::new();
    for (idx, name) in param_names.iter().enumerate() {
        let id = eg.add(ENode::leaf(format!("param:{idx}")));
        eg.tag_class(id, "nonneg");
        env.insert(name.clone(), id);
    }
    env
}

#[allow(clippy::too_many_arguments)]
fn lower_program_with_loop_order(
    eg: &mut EGraphV2,
    param_names: &[String],
    pre: &[IrStmt],
    loop_var: &str,
    start: &IrExpr,
    end: &IrExpr,
    body: &[IrStmt],
    post: &[IrStmt],
    ordered_live_vars: &[String],
) -> Result<LoweredProgram, String> {
    let mut env = build_init_env(eg, param_names);
    let mut last_a = None;
    if let Some(early) = lower_straight_or_branch_stmts(eg, &mut env, pre, &mut last_a)? {
        return Ok(LoweredProgram {
            loop_info: None,
            return_id: early,
        });
    }
    let start_id = lower_ir_expr(eg, &env, start)?;
    let end_id = lower_ir_expr(eg, &env, end)?;

    let mut init_ids = Vec::with_capacity(ordered_live_vars.len());
    let mut body_env = env.clone();
    for (slot, vname) in ordered_live_vars.iter().enumerate() {
        let init_id = *env
            .get(vname)
            .ok_or_else(|| format!("missing init for loop var `{vname}`"))?;
        init_ids.push(init_id);
        let sym = eg.add(ENode::leaf(format!("state:{slot}")));
        body_env.insert(vname.clone(), sym);
    }
    let idx_sym = eg.add(ENode::leaf("loop_idx:0"));
    body_env.insert(loop_var.to_string(), idx_sym);

    let mut body_last = None;
    let body_ret = lower_straight_or_branch_stmts(eg, &mut body_env, body, &mut body_last)?;
    if body_ret.is_some() {
        return Err("early return inside loop not supported".into());
    }

    let mut next_ids = Vec::with_capacity(ordered_live_vars.len());
    let mut state_vars = Vec::with_capacity(ordered_live_vars.len());
    for (slot, vname) in ordered_live_vars.iter().enumerate() {
        let nxt = *body_env
            .get(vname)
            .ok_or_else(|| format!("loop var `{vname}` lost after body"))?;
        next_ids.push(nxt);
        state_vars.push((vname.clone(), init_ids[slot], nxt));
    }

    let init_tuple = eg.add(ENode::app("Init", init_ids));
    let step_tuple = eg.add(ENode::app("Step", next_ids));
    let loop_id = eg.add(ENode::app(
        "Loop",
        vec![start_id, end_id, init_tuple, step_tuple],
    ));

    let mut post_env = env;
    for (slot, vname) in ordered_live_vars.iter().enumerate() {
        let slot_c = eg.add_const(slot as i64);
        let out_id = eg.add(ENode::app("LoopOut", vec![loop_id, slot_c]));
        post_env.insert(vname.clone(), out_id);
    }
    let mut post_last = None;
    let ret_id = lower_straight_or_branch_stmts(eg, &mut post_env, post, &mut post_last)?
        .or(post_last)
        .ok_or("program has no return value after loop")?;

    Ok(LoweredProgram {
        loop_info: Some(LoweredLoopInfo {
            start_id,
            end_id,
            state_vars,
        }),
        return_id: ret_id,
    })
}

fn generate_permutations(n: usize) -> Vec<Vec<usize>> {
    fn rec(cur: &mut Vec<usize>, used: &mut [bool], out: &mut Vec<Vec<usize>>) {
        if cur.len() == used.len() {
            out.push(cur.clone());
            return;
        }
        for i in 0..used.len() {
            if !used[i] {
                used[i] = true;
                cur.push(i);
                rec(cur, used, out);
                cur.pop();
                used[i] = false;
            }
        }
    }
    let mut out = Vec::new();
    let mut cur = Vec::with_capacity(n);
    let mut used = vec![false; n];
    rec(&mut cur, &mut used, &mut out);
    out
}

fn candidate_py_orders(
    eg: &EGraphV2,
    r_live: &[String],
    r_pre_env: &BTreeMap<String, Id>,
    p_live: &[String],
    p_pre_env: &BTreeMap<String, Id>,
) -> Vec<Vec<String>> {
    let m = r_live.len();
    if m != p_live.len() || m == 0 {
        return vec![p_live.to_vec()];
    }
    let mut orders: Vec<Vec<String>> = Vec::new();
    let p_set: BTreeSet<&str> = p_live.iter().map(String::as_str).collect();
    if r_live.iter().all(|v| p_set.contains(v.as_str())) {
        orders.push(r_live.to_vec());
    }
    if m <= 4 {
        let r_inits: Vec<Id> = r_live.iter().map(|v| eg.find(r_pre_env[v])).collect();
        let p_inits: Vec<Id> = p_live.iter().map(|v| eg.find(p_pre_env[v])).collect();
        for perm in generate_permutations(m) {
            if (0..m).all(|j| r_inits[j] == p_inits[perm[j]]) {
                let ord: Vec<String> = perm.iter().map(|&idx| p_live[idx].clone()).collect();
                if !orders.contains(&ord) {
                    orders.push(ord);
                }
            }
        }
    }
    if orders.is_empty() {
        orders.push(p_live.to_vec());
    }
    orders
}

// ===========================================================================
// PART 3: Minimal E-Class Diff Extractor & Formal Prover API
// ===========================================================================

fn pretty_recexpr(expr: &RecExpr, param_names: &[String], state_names: &[String]) -> String {
    match expr {
        RecExpr::Atom(s) => {
            if let Some(v) = s.strip_prefix("const:") {
                v.to_string()
            } else if let Some(idx_s) = s.strip_prefix("param:") {
                if let Ok(idx) = idx_s.parse::<usize>()
                    && let Some(name) = param_names.get(idx)
                {
                    return name.clone();
                }
                s.clone()
            } else if let Some(idx_s) = s.strip_prefix("state:") {
                if let Ok(idx) = idx_s.parse::<usize>()
                    && let Some(name) = state_names.get(idx)
                {
                    return name.clone();
                }
                s.clone()
            } else if s == "loop_idx:0" {
                "i".to_string()
            } else {
                s.clone()
            }
        }
        RecExpr::App(op, args) => {
            let p = |i: usize| pretty_recexpr(&args[i], param_names, state_names);
            match (op.as_str(), args.len()) {
                ("Add", 2) => format!("({} + {})", p(0), p(1)),
                ("Sub", 2) => format!("({} - {})", p(0), p(1)),
                ("Mul", 2) => format!("({} * {})", p(0), p(1)),
                ("Div", 2) => format!("({} / {})", p(0), p(1)),
                ("Mod", 2) => format!("({} % {})", p(0), p(1)),
                ("Neg", 1) => format!("(-{})", p(0)),
                ("Not", 1) => format!("not({})", p(0)),
                ("Eq", 2) => format!("({} == {})", p(0), p(1)),
                ("Neq", 2) => format!("({} != {})", p(0), p(1)),
                ("Lt", 2) => format!("({} < {})", p(0), p(1)),
                ("Le", 2) => format!("({} <= {})", p(0), p(1)),
                ("Gt", 2) => format!("({} > {})", p(0), p(1)),
                ("Ge", 2) => format!("({} >= {})", p(0), p(1)),
                ("And", 2) => format!("({} and {})", p(0), p(1)),
                ("Or", 2) => format!("({} or {})", p(0), p(1)),
                ("Min", 2) => format!("min({}, {})", p(0), p(1)),
                ("Max", 2) => format!("max({}, {})", p(0), p(1)),
                ("Clamp", 3) => format!("clamp({}, {}, {})", p(0), p(1), p(2)),
                ("If", 3) => format!("if {} {{ {} }} else {{ {} }}", p(0), p(1), p(2)),
                ("LoopOut", 2) => {
                    if let RecExpr::Atom(a) = &args[1]
                        && let Some(idx_s) = a.strip_prefix("const:")
                        && let Ok(idx) = idx_s.parse::<usize>()
                        && let Some(name) = state_names.get(idx)
                    {
                        return name.clone();
                    }
                    format!("loop_out({})", p(1))
                }
                _ => {
                    let parts: Vec<String> = args
                        .iter()
                        .map(|a| pretty_recexpr(a, param_names, state_names))
                        .collect();
                    format!("{op}({})", parts.join(", "))
                }
            }
        }
    }
}

fn pretty_eclass(
    eg: &EGraphV2,
    best: &BTreeMap<Id, (u64, ENode)>,
    id: Id,
    param_names: &[String],
    state_names: &[String],
) -> String {
    let root = eg.find(id);
    if let Some(expr) = eg.reconstruct(root, best, 0) {
        let s = pretty_recexpr(&expr, param_names, state_names);
        if s.len() > 140 {
            format!("{}...", &s[..137])
        } else {
            s
        }
    } else {
        format!("{root}")
    }
}

#[allow(clippy::too_many_arguments)]
fn descend_minimal_diff(
    eg: &EGraphV2,
    best: &BTreeMap<Id, (u64, ENode)>,
    r_id: Id,
    p_id: Id,
    param_names: &[String],
    state_names: &[String],
    path: &mut Vec<String>,
    depth: usize,
) -> (String, String, Vec<String>) {
    let rr = eg.find(r_id);
    let pr = eg.find(p_id);
    if depth >= 16 {
        return (
            pretty_eclass(eg, best, rr, param_names, state_names),
            pretty_eclass(eg, best, pr, param_names, state_names),
            path.clone(),
        );
    }
    let (Some((_, r_node)), Some((_, p_node))) = (best.get(&rr), best.get(&pr)) else {
        return (
            pretty_eclass(eg, best, rr, param_names, state_names),
            pretty_eclass(eg, best, pr, param_names, state_names),
            path.clone(),
        );
    };

    if r_node.op == "If" && p_node.op == "If" && r_node.args.len() == 3 && p_node.args.len() == 3 {
        let c_eq = eg.find(r_node.args[0]) == eg.find(p_node.args[0]);
        let t_eq = eg.find(r_node.args[1]) == eg.find(p_node.args[1]);
        let e_eq = eg.find(r_node.args[2]) == eg.find(p_node.args[2]);
        if !c_eq && t_eq && e_eq {
            path.push("branch condition".into());
            return descend_minimal_diff(
                eg,
                best,
                r_node.args[0],
                p_node.args[0],
                param_names,
                state_names,
                path,
                depth + 1,
            );
        }
        if c_eq && !t_eq && e_eq {
            let cond_s = pretty_eclass(eg, best, r_node.args[0], param_names, state_names);
            path.push(format!("then-branch of {cond_s}"));
            return descend_minimal_diff(
                eg,
                best,
                r_node.args[1],
                p_node.args[1],
                param_names,
                state_names,
                path,
                depth + 1,
            );
        }
        if c_eq && t_eq && !e_eq {
            let cond_s = pretty_eclass(eg, best, r_node.args[0], param_names, state_names);
            path.push(format!("else-branch of {cond_s}"));
            return descend_minimal_diff(
                eg,
                best,
                r_node.args[2],
                p_node.args[2],
                param_names,
                state_names,
                path,
                depth + 1,
            );
        }
        if !c_eq {
            path.push("branch condition".into());
            return (
                pretty_eclass(eg, best, r_node.args[0], param_names, state_names),
                pretty_eclass(eg, best, p_node.args[0], param_names, state_names),
                path.clone(),
            );
        }
    }

    if r_node.op == p_node.op && r_node.args.len() == p_node.args.len() && !r_node.args.is_empty() {
        let diff_indices: Vec<usize> = r_node
            .args
            .iter()
            .zip(p_node.args.iter())
            .enumerate()
            .filter_map(|(i, (&ra, &pa))| (eg.find(ra) != eg.find(pa)).then_some(i))
            .collect();
        if diff_indices.len() == 1 {
            let di = diff_indices[0];
            path.push(format!("inside {}", r_node.op));
            return descend_minimal_diff(
                eg,
                best,
                r_node.args[di],
                p_node.args[di],
                param_names,
                state_names,
                path,
                depth + 1,
            );
        }
    }

    (
        pretty_eclass(eg, best, rr, param_names, state_names),
        pretty_eclass(eg, best, pr, param_names, state_names),
        path.clone(),
    )
}

fn extract_minimal_eclass_diffs(
    eg: &EGraphV2,
    rust_prog: &LoweredProgram,
    py_prog: &LoweredProgram,
    param_names: &[String],
) -> Vec<String> {
    let cost_model = CostModel::default();
    let best = eg.compute_best_nodes(&cost_model);
    let mut diffs = Vec::new();
    let state_names: Vec<String> = rust_prog
        .loop_info
        .as_ref()
        .map(|l| l.state_vars.iter().map(|(n, _, _)| n.clone()).collect())
        .unwrap_or_default();

    match (&rust_prog.loop_info, &py_prog.loop_info) {
        (Some(rl), Some(pl)) => {
            if eg.find(rl.start_id) != eg.find(pl.start_id) {
                diffs.push(format!(
                    "loop start bound differs: Rust='{}' vs Python='{}'",
                    pretty_eclass(eg, &best, rl.start_id, param_names, &state_names),
                    pretty_eclass(eg, &best, pl.start_id, param_names, &state_names)
                ));
            }
            if eg.find(rl.end_id) != eg.find(pl.end_id) {
                diffs.push(format!(
                    "loop end bound differs: Rust='{}' vs Python='{}'",
                    pretty_eclass(eg, &best, rl.end_id, param_names, &state_names),
                    pretty_eclass(eg, &best, pl.end_id, param_names, &state_names)
                ));
            }
            if rl.state_vars.len() != pl.state_vars.len() {
                let r_names: Vec<&str> = rl.state_vars.iter().map(|(n, _, _)| n.as_str()).collect();
                let p_names: Vec<&str> = pl.state_vars.iter().map(|(n, _, _)| n.as_str()).collect();
                diffs.push(format!(
                    "loop state variable count differs: Rust={r_names:?} vs Python={p_names:?}"
                ));
            } else {
                for ((rname, r_init, r_next), (pname, p_init, p_next)) in
                    rl.state_vars.iter().zip(pl.state_vars.iter())
                {
                    let label = if rname == pname {
                        rname.clone()
                    } else {
                        format!("{rname}/{pname}")
                    };
                    if eg.find(*r_init) != eg.find(*p_init) {
                        diffs.push(format!(
                            "initial value of state var '{label}' differs: Rust='{}' vs Python='{}'",
                            pretty_eclass(eg, &best, *r_init, param_names, &state_names),
                            pretty_eclass(eg, &best, *p_init, param_names, &state_names),
                        ));
                    }
                    if eg.find(*r_next) != eg.find(*p_next) {
                        let mut path = Vec::new();
                        let (r_sub, p_sub, pth) = descend_minimal_diff(
                            eg,
                            &best,
                            *r_next,
                            *p_next,
                            param_names,
                            &state_names,
                            &mut path,
                            0,
                        );
                        let loc = if pth.is_empty() {
                            String::new()
                        } else {
                            format!(" [at {}]", pth.join(" -> "))
                        };
                        diffs.push(format!(
                            "loop update of state var '{label}' differs{loc}: Rust='{r_sub}' vs Python='{p_sub}'"
                        ));
                    }
                }
            }
        }
        (Some(_), None) => {
            diffs.push("loop structure differs: Rust has a for-loop, Python has none".into())
        }
        (None, Some(_)) => {
            diffs.push("loop structure differs: Python has a for-loop, Rust has none".into())
        }
        (None, None) => {}
    }

    if diffs.is_empty() && eg.find(rust_prog.return_id) != eg.find(py_prog.return_id) {
        let mut path = Vec::new();
        let (r_sub, p_sub, pth) = descend_minimal_diff(
            eg,
            &best,
            rust_prog.return_id,
            py_prog.return_id,
            param_names,
            &state_names,
            &mut path,
            0,
        );
        let loc = if pth.is_empty() {
            String::new()
        } else {
            format!(" [at {}]", pth.join(" -> "))
        };
        diffs.push(format!(
            "final return expression differs{loc}: Rust='{r_sub}' vs Python='{p_sub}'"
        ));
    }

    if diffs.is_empty() {
        diffs.push("root e-classes did not unify within saturation budget".into());
    }
    diffs
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EgglogEquivVerdictV2 {
    FormallyProved {
        pre_sat_root_equal: bool,
        post_sat_root_equal: bool,
        syntactically_different_before_sat: bool,
        stats: SaturationStatsV2,
    },
    NotUnified {
        pre_sat_root_equal: bool,
        post_sat_root_equal: bool,
        minimal_diffs: Vec<String>,
        stats: SaturationStatsV2,
    },
    LoweringUnsupported(String),
}

pub fn prove_rust_python_equivalence_v2(
    raw_rust_dsl: &str,
    raw_python: &str,
    param_names: &[String],
) -> EgglogEquivVerdictV2 {
    let rust_stmts = match parse_dsl_ast(raw_rust_dsl) {
        Ok(s) => s,
        Err(e) => return EgglogEquivVerdictV2::LoweringUnsupported(format!("rust parse: {e}")),
    };
    let py_fn = match compile_sandboxed_python_ast(raw_python, param_names) {
        Ok(f) => f,
        Err(e) => return EgglogEquivVerdictV2::LoweringUnsupported(format!("python parse: {e}")),
    };
    let rust_ir = match dsl_stmts_to_ir(&rust_stmts) {
        Ok(ir) => ir,
        Err(e) => return EgglogEquivVerdictV2::LoweringUnsupported(format!("rust IR: {e}")),
    };
    let py_ir = match py_stmts_to_ir(&py_fn.body) {
        Ok(ir) => ir,
        Err(e) => return EgglogEquivVerdictV2::LoweringUnsupported(format!("python IR: {e}")),
    };

    let rules = ast_equivalence_rules_v2();
    let mut facts = BTreeSet::new();
    facts.insert("pure_int_ssa".to_string());

    let rust_split = split_single_top_loop(&rust_ir);
    let py_split = split_single_top_loop(&py_ir);

    match (rust_split, py_split) {
        (None, None) => {
            let mut eg = EGraphV2::new();
            let mut r_env = build_init_env(&mut eg, param_names);
            let mut p_env = build_init_env(&mut eg, param_names);
            let mut r_last = None;
            let mut p_last = None;
            let r_ret =
                match lower_straight_or_branch_stmts(&mut eg, &mut r_env, &rust_ir, &mut r_last)
                    .and_then(|o| o.or(r_last).ok_or_else(|| "rust missing return".into()))
                {
                    Ok(id) => id,
                    Err(e) => return EgglogEquivVerdictV2::LoweringUnsupported(e),
                };
            let p_ret =
                match lower_straight_or_branch_stmts(&mut eg, &mut p_env, &py_ir, &mut p_last)
                    .and_then(|o| o.or(p_last).ok_or_else(|| "python missing return".into()))
                {
                    Ok(id) => id,
                    Err(e) => return EgglogEquivVerdictV2::LoweringUnsupported(e),
                };
            let pre_sat_equal = eg.find(r_ret) == eg.find(p_ret);
            let stats = eg.saturate(
                &rules,
                &facts,
                V2_SAT_MAX_ITERS,
                V2_SAT_MAX_NODES,
                Some((r_ret, p_ret)),
            );
            let post_sat_equal = eg.find(r_ret) == eg.find(p_ret);
            if post_sat_equal {
                EgglogEquivVerdictV2::FormallyProved {
                    pre_sat_root_equal: pre_sat_equal,
                    post_sat_root_equal: true,
                    syntactically_different_before_sat: !pre_sat_equal,
                    stats,
                }
            } else {
                let r_prog = LoweredProgram {
                    loop_info: None,
                    return_id: r_ret,
                };
                let p_prog = LoweredProgram {
                    loop_info: None,
                    return_id: p_ret,
                };
                let diffs = extract_minimal_eclass_diffs(&eg, &r_prog, &p_prog, param_names);
                EgglogEquivVerdictV2::NotUnified {
                    pre_sat_root_equal: pre_sat_equal,
                    post_sat_root_equal: false,
                    minimal_diffs: diffs,
                    stats,
                }
            }
        }
        (
            Some((r_pre, r_lvar, r_start, r_end, r_body, r_post)),
            Some((p_pre, p_lvar, p_start, p_end, p_body, p_post)),
        ) => {
            let mut pre_eg = EGraphV2::new();
            let mut r_pre_env = build_init_env(&mut pre_eg, param_names);
            let mut p_pre_env = build_init_env(&mut pre_eg, param_names);
            let mut r_last = None;
            let mut p_last = None;
            if let Err(e) =
                lower_straight_or_branch_stmts(&mut pre_eg, &mut r_pre_env, r_pre, &mut r_last)
            {
                return EgglogEquivVerdictV2::LoweringUnsupported(format!("rust pre-loop: {e}"));
            }
            if let Err(e) =
                lower_straight_or_branch_stmts(&mut pre_eg, &mut p_pre_env, p_pre, &mut p_last)
            {
                return EgglogEquivVerdictV2::LoweringUnsupported(format!("py pre-loop: {e}"));
            }
            pre_eg.saturate(&rules, &facts, 4, 2_000, None);

            let r_live = match compute_live_loop_vars(&r_pre_env, r_lvar, r_body, r_post) {
                Ok(v) => v,
                Err(e) => {
                    return EgglogEquivVerdictV2::LoweringUnsupported(format!("rust live: {e}"));
                }
            };
            let p_live = match compute_live_loop_vars(&p_pre_env, p_lvar, p_body, p_post) {
                Ok(v) => v,
                Err(e) => {
                    return EgglogEquivVerdictV2::LoweringUnsupported(format!("py live: {e}"));
                }
            };

            let py_orders = candidate_py_orders(&pre_eg, &r_live, &r_pre_env, &p_live, &p_pre_env);
            let mut best_fallback: Option<(usize, Vec<String>, SaturationStatsV2)> = None;

            for p_order in py_orders {
                let mut eg = EGraphV2::new();
                let r_prog = match lower_program_with_loop_order(
                    &mut eg,
                    param_names,
                    r_pre,
                    r_lvar,
                    r_start,
                    r_end,
                    r_body,
                    r_post,
                    &r_live,
                ) {
                    Ok(p) => p,
                    Err(e) => {
                        return EgglogEquivVerdictV2::LoweringUnsupported(format!(
                            "rust lower: {e}"
                        ));
                    }
                };
                let p_prog = match lower_program_with_loop_order(
                    &mut eg,
                    param_names,
                    p_pre,
                    p_lvar,
                    p_start,
                    p_end,
                    p_body,
                    p_post,
                    &p_order,
                ) {
                    Ok(p) => p,
                    Err(e) => {
                        return EgglogEquivVerdictV2::LoweringUnsupported(format!("py lower: {e}"));
                    }
                };

                let pre_sat_equal = eg.find(r_prog.return_id) == eg.find(p_prog.return_id);
                let stats = eg.saturate(
                    &rules,
                    &facts,
                    V2_SAT_MAX_ITERS,
                    V2_SAT_MAX_NODES,
                    Some((r_prog.return_id, p_prog.return_id)),
                );
                let post_sat_equal = eg.find(r_prog.return_id) == eg.find(p_prog.return_id);

                if post_sat_equal {
                    return EgglogEquivVerdictV2::FormallyProved {
                        pre_sat_root_equal: pre_sat_equal,
                        post_sat_root_equal: true,
                        syntactically_different_before_sat: !pre_sat_equal,
                        stats,
                    };
                }

                let matched_slots = match (&r_prog.loop_info, &p_prog.loop_info) {
                    (Some(rl), Some(pl)) if rl.state_vars.len() == pl.state_vars.len() => rl
                        .state_vars
                        .iter()
                        .zip(pl.state_vars.iter())
                        .filter(|((_, _, rn), (_, _, pn))| eg.find(*rn) == eg.find(*pn))
                        .count(),
                    _ => 0,
                };
                let diffs = extract_minimal_eclass_diffs(&eg, &r_prog, &p_prog, param_names);
                let replace = match &best_fallback {
                    None => true,
                    Some((best_m, best_d, _)) => {
                        matched_slots > *best_m
                            || (matched_slots == *best_m && diffs.len() < best_d.len())
                    }
                };
                if replace {
                    best_fallback = Some((matched_slots, diffs, stats));
                }
            }

            let (_, minimal_diffs, stats) = best_fallback.unwrap();
            EgglogEquivVerdictV2::NotUnified {
                pre_sat_root_equal: false,
                post_sat_root_equal: false,
                minimal_diffs,
                stats,
            }
        }
        (Some(_), None) => EgglogEquivVerdictV2::NotUnified {
            pre_sat_root_equal: false,
            post_sat_root_equal: false,
            minimal_diffs: vec![
                "loop structure differs: Rust-DSL has a for-loop, Python-AST does not".into(),
            ],
            stats: SaturationStatsV2::default(),
        },
        (None, Some(_)) => EgglogEquivVerdictV2::NotUnified {
            pre_sat_root_equal: false,
            post_sat_root_equal: false,
            minimal_diffs: vec![
                "loop structure differs: Python-AST has a for-loop, Rust-DSL does not".into(),
            ],
            stats: SaturationStatsV2::default(),
        },
    }
}

/// Mandatory pre-GPU self-tests proving Egglog V2 formally unifies non-trivial idiomatic
/// Rust `if/else` vs Python `min`/`max` + algebraic rewrites (`pre_sat_root_equal == false &&
/// post_sat_root_equal == true`) AND rejects + localizes subtle bugs.
pub fn run_egglog_equiv_v2_self_tests() -> Result<()> {
    // 1. Explicit Rust `if/else` floor/ceiling guards vs Python `min`/`max` + clamp
    let p3 = vec!["x".to_string(), "lo".to_string(), "hi".to_string()];
    let rust_if_guard = "\
v = x
if v < lo {
    v = lo
}
if v > hi {
    v = hi
}
return v";
    let py_minmax = "\
def solve(x, lo, hi):
    return min(max(x, lo), hi)
";
    match prove_rust_python_equivalence_v2(rust_if_guard, py_minmax, &p3) {
        EgglogEquivVerdictV2::FormallyProved {
            pre_sat_root_equal,
            post_sat_root_equal,
            syntactically_different_before_sat,
            stats,
        } => {
            if pre_sat_root_equal || !post_sat_root_equal || !syntactically_different_before_sat {
                bail!("expected pre_sat=false && post_sat=true for if-guard clamp vs min/max");
            }
            if stats.unions_performed == 0 {
                bail!("expected non-zero rewrite unions for if-guard clamp vs min/max");
            }
        }
        other => bail!("Egglog V2 failed to prove if-guard clamp vs min/max: {other:?}"),
    }

    // 2. Algebraic laws: `a - b + c == a + c - b`, `(a + b) - b == a`, `if a >= b { a } else { b } == max(b, a)`
    let p_abc = vec!["a".to_string(), "b".to_string(), "c".to_string()];
    let rust_alg = "\
t1 = a - b + c
t2 = (t1 + b) - b
if t2 >= c {
    return t2
} else {
    return c
}";
    let py_alg = "\
def solve(a, b, c):
    return max(c, a + c - b)
";
    match prove_rust_python_equivalence_v2(rust_alg, py_alg, &p_abc) {
        EgglogEquivVerdictV2::FormallyProved {
            pre_sat_root_equal,
            post_sat_root_equal,
            syntactically_different_before_sat,
            ..
        } => {
            if pre_sat_root_equal || !post_sat_root_equal || !syntactically_different_before_sat {
                bail!("expected pre_sat=false && post_sat=true for algebraic + if_ge_max proof");
            }
        }
        other => bail!("Egglog V2 failed algebraic + if_ge_max proof: {other:?}"),
    }

    // 3. Reject subtle boundary bug (`>` vs `>=`)
    let rust_buggy = "if a > b { return a + 1 } else { return b }";
    let py_ref = "def solve(a, b, c):\n    return max(a, b)\n";
    match prove_rust_python_equivalence_v2(rust_buggy, py_ref, &p_abc) {
        EgglogEquivVerdictV2::NotUnified { .. } => {}
        other => bail!("Egglog V2 FAILED to reject off-by-one bug: {other:?}"),
    }

    Ok(())
}

// ===========================================================================
// PART 4: Thinking-Enabled + Thinking-Off Dual-Mode Inkling Client & Stripper
// ===========================================================================

#[derive(Debug, Clone)]
pub struct ThinkingSolveOutput {
    pub content: String,
    pub reasoning_content: String,
    pub finish_reason: String,
    pub prompt_tokens: usize,
    pub generated_tokens: usize,
    pub wall_ms: f64,
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct DualInklingTelemetry {
    pub nothink_calls: usize,
    pub thinking_calls: usize,
    pub thinking_hit_length_cap: usize,
    pub prompt_tokens: usize,
    pub generated_tokens: usize,
    pub prompt_ms: f64,
    pub decode_ms: f64,
    pub wall_ms: f64,
}

pub trait InklingDualModeCompleter: Sync {
    fn complete_nothink(
        &self,
        user_msg: &str,
        asst_prefix: &str,
        max_tokens: usize,
        stops: &[&str],
    ) -> Result<LlmSolveOutput>;

    fn complete_thinking(
        &self,
        user_msg: &str,
        effort: &str,
        max_tokens: usize,
    ) -> Result<ThinkingSolveOutput>;

    fn telemetry(&self) -> DualInklingTelemetry;
}

/// Cleanly strip `<think>...</think>` or `<|content_thinking|>...<|end_message|>` tags and extract
/// the final Rust-DSL code block from a thinking-enabled completion.
pub fn strip_thinking_and_extract_dsl(raw: &str) -> String {
    let mut s = raw;

    // 1. Strip `<think>...</think>` blocks cleanly (fail-closed if unclosed `<think>`).
    if let Some(last_close) = s.rfind("</think>") {
        s = &s[last_close + "</think>".len()..];
    } else if s.contains("<think>") {
        return String::new();
    }

    // 2. Strip raw Inkling special tags if ever echoed through `/completion`.
    if let Some(pos) = s.rfind("<|content_text|>") {
        s = &s[pos + "<|content_text|>".len()..];
    } else if s.contains("<|content_thinking|>") {
        return String::new();
    }
    for end_tok in ["<|content_model_end_sampling|>", "<|end_message|>"] {
        if let Some(idx) = s.find(end_tok) {
            s = &s[..idx];
        }
    }

    let trimmed = s.trim();
    if trimmed.is_empty() {
        return String::new();
    }

    // 3. Prefer the LAST fenced code block (in case preamble contains an inline snippet).
    if let Some(first_fence) = trimmed.find("```") {
        let mut cursor = first_fence;
        let mut last_block: Option<&str> = None;
        while let Some(rel) = trimmed[cursor..].find("```") {
            let start = cursor + rel + 3;
            let after = &trimmed[start..];
            let body_start = after.find('\n').map_or(after.len(), |nl| nl + 1);
            let body_rest = &after[body_start..];
            if let Some(end_rel) = body_rest.find("```") {
                let candidate = body_rest[..end_rel].trim();
                if !candidate.is_empty() {
                    last_block = Some(candidate);
                }
                cursor = start + body_start + end_rel + 3;
            } else {
                let candidate = body_rest.trim();
                if !candidate.is_empty() {
                    last_block = Some(candidate);
                }
                break;
            }
        }
        if let Some(code) = last_block {
            return code.to_string();
        }
    }

    // 4. Otherwise, if `fn solve(` appears after brief prose, slice from `fn solve(`.
    if let Some(fn_idx) = trimmed.find("fn solve(") {
        return trimmed[fn_idx..].trim().to_string();
    }

    trimmed.to_string()
}

pub struct InklingDualHttpClient {
    addr: String,
    host_header: String,
    completion_path: String,
    chat_path: String,
    stats: Mutex<DualInklingTelemetry>,
}

impl InklingDualHttpClient {
    pub fn from_url(url: &str) -> Result<Self> {
        let rest = url
            .strip_prefix("http://")
            .ok_or_else(|| anyhow::anyhow!("llama_url must start with http://"))?;
        let (host_port, raw_path) = match rest.find('/') {
            Some(idx) => (&rest[..idx], &rest[idx..]),
            None => (rest, "/completion"),
        };
        if host_port.is_empty() {
            bail!("llama_url missing host:port");
        }
        let completion_path = if raw_path.is_empty() || raw_path == "/" {
            "/completion".to_string()
        } else {
            raw_path.to_string()
        };
        Ok(Self {
            addr: host_port.to_string(),
            host_header: host_port.to_string(),
            completion_path,
            chat_path: "/v1/chat/completions".to_string(),
            stats: Mutex::new(DualInklingTelemetry::default()),
        })
    }

    fn decode_chunked(body: &[u8]) -> Result<Vec<u8>> {
        let mut out = Vec::new();
        let mut i = 0usize;
        while i < body.len() {
            let mut crlf = i;
            while crlf + 1 < body.len() && !(body[crlf] == b'\r' && body[crlf + 1] == b'\n') {
                crlf += 1;
            }
            if crlf + 1 >= body.len() {
                break;
            }
            let size_hex = std::str::from_utf8(&body[i..crlf])?
                .split(';')
                .next()
                .unwrap_or("")
                .trim();
            let chunk_len = usize::from_str_radix(size_hex, 16)
                .with_context(|| format!("invalid HTTP chunk size `{size_hex}`"))?;
            i = crlf + 2;
            if chunk_len == 0 {
                break;
            }
            if i + chunk_len > body.len() {
                bail!("truncated HTTP chunked response");
            }
            out.extend_from_slice(&body[i..i + chunk_len]);
            i += chunk_len + 2;
        }
        Ok(out)
    }

    fn post_json(&self, path: &str, payload: &Value) -> Result<(Value, f64)> {
        let body_bytes = serde_json::to_vec(payload)?;
        let req = format!(
            "POST {path} HTTP/1.1\r\nHost: {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            self.host_header,
            body_bytes.len()
        );
        let t0 = Instant::now();
        let mut stream = TcpStream::connect(&self.addr)
            .with_context(|| format!("connect llama-server at {}", self.addr))?;
        stream.set_read_timeout(Some(Duration::from_secs(300)))?;
        stream.set_write_timeout(Some(Duration::from_secs(60)))?;
        stream.write_all(req.as_bytes())?;
        stream.write_all(&body_bytes)?;
        stream.flush()?;

        let mut reader = BufReader::new(stream);
        let mut status_line = String::new();
        reader.read_line(&mut status_line)?;
        if !status_line.contains(" 200 ") {
            bail!("llama-server HTTP error on {path}: {}", status_line.trim());
        }
        let mut is_chunked = false;
        loop {
            let mut hdr = String::new();
            let n = reader.read_line(&mut hdr)?;
            if n == 0 || hdr == "\r\n" || hdr == "\n" {
                break;
            }
            if hdr.to_ascii_lowercase().starts_with("transfer-encoding:")
                && hdr.to_ascii_lowercase().contains("chunked")
            {
                is_chunked = true;
            }
        }
        let mut raw_body = Vec::new();
        reader.read_to_end(&mut raw_body)?;
        let wall_ms = t0.elapsed().as_secs_f64() * 1e3;

        let json_bytes = if is_chunked {
            Self::decode_chunked(&raw_body)?
        } else {
            raw_body
        };
        let v: Value = serde_json::from_slice(&json_bytes)
            .with_context(|| format!("parse llama-server JSON response from {path}"))?;
        Ok((v, wall_ms))
    }
}

impl InklingDualModeCompleter for InklingDualHttpClient {
    fn complete_nothink(
        &self,
        user_msg: &str,
        asst_prefix: &str,
        max_tokens: usize,
        stops: &[&str],
    ) -> Result<LlmSolveOutput> {
        let full_prompt = format!(
            "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>\
             <|message_user|><|content_text|>{user_msg}<|end_message|>\
             <|message_model|><|content_text|>{asst_prefix}"
        );
        let mut all_stops: Vec<&str> = vec!["<|end_message|>", "<|content_model_end_sampling|>"];
        all_stops.extend_from_slice(stops);
        let payload = json!({
            "prompt": full_prompt,
            "n_predict": max_tokens,
            "temperature": 0.0,
            "top_p": 1.0,
            "top_k": 1,
            "seed": 42,
            "cache_prompt": false,
            "stop": all_stops,
        });
        let (v, wall_ms) = self.post_json(&self.completion_path, &payload)?;
        let content = v["content"].as_str().unwrap_or("").to_string();
        let tim = &v["timings"];
        let pt = tim["prompt_n"].as_u64().unwrap_or(0) as usize;
        let gt = tim["predicted_n"].as_u64().unwrap_or(0) as usize;
        let pms = tim["prompt_ms"].as_f64().unwrap_or(0.0);
        let dms = tim["predicted_ms"].as_f64().unwrap_or(0.0);

        if let Ok(mut st) = self.stats.lock() {
            st.nothink_calls += 1;
            st.prompt_tokens += pt;
            st.generated_tokens += gt;
            st.prompt_ms += pms;
            st.decode_ms += dms;
            st.wall_ms += wall_ms;
        }
        Ok(LlmSolveOutput {
            parsed_answer: None,
            raw_completion: content,
            prompt_tokens: pt,
            generated_tokens: gt,
            wall_ms,
        })
    }

    fn complete_thinking(
        &self,
        user_msg: &str,
        effort: &str,
        max_tokens: usize,
    ) -> Result<ThinkingSolveOutput> {
        let payload = json!({
            "messages": [{"role": "user", "content": user_msg}],
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "top_p": 1.0,
            "top_k": 1,
            "seed": 42,
            "cache_prompt": false,
            "chat_template_kwargs": {
                "reasoning_effort": effort,
            },
        });
        let (v, wall_ms) = self.post_json(&self.chat_path, &payload)?;
        let choice = &v["choices"][0];
        let msg = &choice["message"];
        let content = msg["content"].as_str().unwrap_or("").to_string();
        let reasoning_content = msg["reasoning_content"].as_str().unwrap_or("").to_string();
        let finish_reason = choice["finish_reason"]
            .as_str()
            .unwrap_or("unknown")
            .to_string();
        let tim = &v["timings"];
        let usage = &v["usage"];
        let pt = tim["prompt_n"]
            .as_u64()
            .or_else(|| usage["prompt_tokens"].as_u64())
            .unwrap_or(0) as usize;
        let gt = tim["predicted_n"]
            .as_u64()
            .or_else(|| usage["completion_tokens"].as_u64())
            .unwrap_or(0) as usize;
        let pms = tim["prompt_ms"].as_f64().unwrap_or(0.0);
        let dms = tim["predicted_ms"].as_f64().unwrap_or(0.0);

        if let Ok(mut st) = self.stats.lock() {
            st.thinking_calls += 1;
            if finish_reason == "length" {
                st.thinking_hit_length_cap += 1;
            }
            st.prompt_tokens += pt;
            st.generated_tokens += gt;
            st.prompt_ms += pms;
            st.decode_ms += dms;
            st.wall_ms += wall_ms;
        }
        Ok(ThinkingSolveOutput {
            content,
            reasoning_content,
            finish_reason,
            prompt_tokens: pt,
            generated_tokens: gt,
            wall_ms,
        })
    }

    fn telemetry(&self) -> DualInklingTelemetry {
        self.stats
            .lock()
            .map(|s| s.clone())
            .unwrap_or_default()
    }
}

// ===========================================================================
// PART 5: Domain-Neutral Idiomatic Style Prompts (Zero Task Leakage!)
// ===========================================================================

/// Idiomatic explicit `if/else` Rust-DSL prompt for thinking-enabled `Inkling-2-Mini`.
/// Strictly domain-neutral (unrelated toy rectangle/clamp/counter examples only).
pub fn build_idiomatic_rust_thinking_prompt(
    task_prompt: &str,
    param_names: &[String],
    repair_fb: Option<(&str, &str)>,
) -> String {
    let sig = param_names.join(", ");
    let examples = "\
Unrelated syntax examples (showing idiomatic explicit `if` guards):
Example A (rectangle perimeter):
```dsl
fn solve(width, height) {
    perim = width * 2 + height * 2
    return perim
}
```
Example B (explicit floor/ceiling guard clamping):
```dsl
fn solve(x, lo, hi) {
    v = x
    if v < lo {
        v = lo
    }
    if v > hi {
        v = hi
    }
    return v
}
```
Example C (bounded counter loop with explicit ceiling guard):
```dsl
fn solve(start, inc, reps, hi) {
    total = start
    for i in 0..reps {
        total = total + inc
        if total > hi {
            total = hi
        }
    }
    return total
}
```";

    if let Some((prev_code, prev_err)) = repair_fb {
        format!(
            "Fix your previous integer `fn solve({sig})` function so it compiles and matches every rule of the task on all inputs. \
             Keep your reasoning concise so your final code fits cleanly within budget. \
             Prefer idiomatic explicit `if cond {{ ... }}` floor/ceiling guards (`if v < 0 {{ v = 0 }}`, `if v > hi {{ v = hi }}`) and named step variables. \
             Use ONLY the given parameters, `+ - * / %`, `min`, `max`, `clamp`, `for i in 0..n {{ ... }}`, `if / else if / else` (`&&`, `||`, `!`), and `return`. \
             Do NOT assign constants to input parameters. Output your final function inside a single ```dsl ... ``` code block.\n\n\
             {examples}\n\nTask:\n{task_prompt}\n\nYour previous attempt:\n```dsl\n{prev_code}\n```\n\
             Observed issue:\n{prev_err}\n\nOutput ONLY the corrected ```dsl ... ``` function block."
        )
    } else {
        format!(
            "Implement `fn solve({sig})` in idiomatic pure-integer Rust-DSL. \
             Style preference: use clear named intermediate step variables and prefer explicit `if` guards for floor/ceiling clamping (e.g., `if v < 0 {{ v = 0 }}` or `if v > cap {{ v = cap }}` after computing `v`) instead of `min`/`max` when updating state variables, keeping standard left-to-right operand order (`a + b`, `a >= b`). \
             Use ONLY the given function parameters, `+`, `-`, `*`, `/` (integer division), `%` (modulo), `min(a, b)`, `max(a, b)`, `clamp(x, lo, hi)`, `for i in 0..n {{ ... }}`, `if / else if / else` (`&&`, `||`, `!`), and `return`. \
             Pay careful attention to nested `if/else` braces, statements outside `if/else` inside the loop, compound boolean precedence (`&&`, `||`, `!`), and integer division. \
             Do NOT assign constant numbers to input parameters and do NOT compute the target query by hand. \
             Keep your reasoning concise, then output the final function in a single ```dsl ... ``` code block.\n\n\
             {examples}\n\nNow write `fn solve({sig})` for this task:\n{task_prompt}"
        )
    }
}

/// Idiomatic concise `min`/`max` + expression-first Python-AST prompt for `Qwen3-8B`.
/// Strictly domain-neutral (unrelated toy rectangle/counter examples only).
pub fn build_idiomatic_python_prompt(
    task_prompt: &str,
    param_names: &[String],
    repair_fb: Option<(&str, &str)>,
) -> (String, String) {
    let sig = param_names.join(", ");
    let examples = "\
Syntax examples (unrelated toy functions in concise idiomatic Python):
Example 1 (rectangle perimeter):
```python
def solve(width, height):
    return 2 * (height + width)
```
Example 2 (bounded counter loop using expression-first min):
```python
def solve(start, inc, reps, hi):
    acc = start
    for i in range(reps):
        acc = min(inc + i + acc, hi)
    return acc
```";

    let user_msg = if let Some((prev_code, prev_err)) = repair_fb {
        format!(
            "Fix your previous pure-integer Python function body so it compiles and matches the specification on all inputs. \
             Use concise idiomatic Python: tuple unpacking for initial state, `min(expr, hi)` / `max(expr, lo)` with the computed expression first, multi-arg `min(a, b, c)` where natural, `+=`/`-=`, `+ - * // %` (NEVER `/` float division!), `if/elif/else` (`and`/`or`/`not`), `for i in range(n):`, and `return`. \
             NO imports, NO floats, NO `clamp`, NO `abs`. Pay close attention to nested `if/else` indentation and statements after an `if/elif/else` block inside a loop.\n\n\
             {examples}\n\nTask:\n{task_prompt}\n\nYour previous attempt:\n```python\n{prev_code}\n```\n\
             Observed issue:\n{prev_err}\n\nOutput the corrected function body only."
        )
    } else {
        format!(
            "Implement `def solve({sig})` in concise idiomatic pure-integer Python using ONLY the given parameters, `+`, `-`, `*`, `//` (integer floor division — NEVER `/`), `%`, `min(...)`, `max(...)`, `if/elif/else` (`and`/`or`/`not`), `for i in range(n):`, tuple unpacking (`a, b = a0, b0`), augmented assignments (`+=`, `-=`), and `return`. \
             Style preference: always use `min(expr, bound)` and `max(expr, bound)` with the computed expression FIRST (e.g., `v = min(v + delta, cap)`, `v = max(v - drop, 0)`), use multi-arg `min(a, b, c)` for 3-way minimums, and write clean compact expressions (e.g., `2 * x`, `b + a`). \
             NO imports, NO floats, NO `clamp`, NO `abs`. Pay strict attention to nested `if/else` indentation and statements that execute after an `if/elif/else` block inside the loop. Do NOT evaluate the target query by hand.\n\n\
             {examples}\n\nNow write the function for this task:\n{task_prompt}"
        )
    };
    let asst_prefix = format!("```python\ndef solve({sig}):\n");
    (user_msg, asst_prefix)
}

// ===========================================================================
// PART 6: Probe Helpers, Parallel Dispatch & Arm Evaluation
// ===========================================================================

fn generate_48_extended_boundary_probes(target_args: &[i64], task_idx: usize) -> Vec<Vec<i64>> {
    let n = target_args.len();
    let mut out = Vec::with_capacity(48);
    let mut state: u64 =
        0x9E37_79B9_7F4A_7C15_u64 ^ ((task_idx as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9));
    let mut next_u64 = || {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    };
    for k in 0..48 {
        let mut p = target_args.to_vec();
        for (j, val) in p.iter_mut().enumerate() {
            let r = next_u64();
            if j == 2 && *val <= 20 {
                *val = 1 + (r % 16) as i64;
            } else if *val <= 12 {
                *val = 3 + (r % 8) as i64;
            } else if k < 16 {
                let delta = (r % 9) as i64 - 4;
                *val = (*val + delta).max(3);
            } else {
                let scale = 25 + (r % 176) as i64;
                *val = ((*val * scale) / 100).max(3);
            }
        }
        if k < 8 && n >= 5 {
            p[0] = p[3 + (k % 2)].max(3);
            p[1] = (p[0] + (k as i64 % 3) - 1).max(3);
        }
        out.push(p);
    }
    out
}

#[derive(Debug, Clone)]
enum ProbeEvalResult {
    Ok(Vec<i64>),
    Err { stage: &'static str, error: String },
}

fn eval_rust_dsl_on_probes(
    raw_code: &str,
    param_names: &[String],
    probes: &[Vec<i64>],
) -> ProbeEvalResult {
    let prog = match compile_dsl_to_bytecode(raw_code, param_names, "e4_rust_dsl") {
        Ok(p) => p,
        Err(e) => {
            return ProbeEvalResult::Err {
                stage: "compile",
                error: e,
            };
        }
    };
    let mut vals = Vec::with_capacity(probes.len());
    for (pi, pr) in probes.iter().enumerate() {
        let sv: Vec<SkillValue> = pr.iter().copied().map(SkillValue::Int).collect();
        if let Err(e) = validate_preconditions(&prog.schema, &sv) {
            return ProbeEvalResult::Err {
                stage: "runtime",
                error: format!("probe {pi} precondition error: {e}"),
            };
        }
        match execute_bytecode(&prog, &sv, true) {
            Ok((v, _)) => vals.push(v),
            Err(e) => {
                return ProbeEvalResult::Err {
                    stage: "runtime",
                    error: format!("probe {pi} runtime error: {e}"),
                };
            }
        }
    }
    ProbeEvalResult::Ok(vals)
}

fn eval_python_ast_on_probes(
    raw_py: &str,
    param_names: &[String],
    probes: &[Vec<i64>],
) -> ProbeEvalResult {
    let func = match compile_sandboxed_python_ast(raw_py, param_names) {
        Ok(f) => f,
        Err(e) => {
            return ProbeEvalResult::Err {
                stage: e.stage,
                error: e.msg,
            };
        }
    };
    let mut vals = Vec::with_capacity(probes.len());
    for (pi, pr) in probes.iter().enumerate() {
        match eval_sandboxed_python_ast(&func, pr) {
            Ok(v) => vals.push(v),
            Err(e) => {
                return ProbeEvalResult::Err {
                    stage: e.stage,
                    error: format!("probe {pi}: {}", e.msg),
                };
            }
        }
    }
    ProbeEvalResult::Ok(vals)
}

fn format_probe(pnames: &[String], args: &[i64]) -> String {
    pnames
        .iter()
        .zip(args.iter())
        .map(|(k, v)| format!("{k}={v}"))
        .collect::<Vec<_>>()
        .join(", ")
}

fn run_inkling_nothink_parallel<I: InklingDualModeCompleter>(
    client: &I,
    jobs: &[(String, String)],
    max_tokens: usize,
    stops: &[&str],
    max_workers: usize,
) -> Result<Vec<LlmSolveOutput>> {
    if jobs.is_empty() {
        return Ok(Vec::new());
    }
    let workers = max_workers.max(1).min(jobs.len());
    let next_idx = Mutex::new(0usize);
    let results: Mutex<Vec<Option<Result<LlmSolveOutput>>>> =
        Mutex::new((0..jobs.len()).map(|_| None).collect());

    std::thread::scope(|s| {
        for _ in 0..workers {
            s.spawn(|| loop {
                let idx = {
                    let mut g = next_idx.lock().unwrap();
                    if *g >= jobs.len() {
                        break;
                    }
                    let cur = *g;
                    *g += 1;
                    cur
                };
                let (ref um, ref ap) = jobs[idx];
                let res = client.complete_nothink(um, ap, max_tokens, stops);
                let mut r = results.lock().unwrap();
                r[idx] = Some(res);
            });
        }
    });

    let mut out = Vec::with_capacity(jobs.len());
    for (idx, slot) in results.into_inner().unwrap().into_iter().enumerate() {
        let item = slot
            .ok_or_else(|| anyhow::anyhow!("missing Inkling nothink completion for job {idx}"))??;
        out.push(item);
    }
    Ok(out)
}

fn run_inkling_thinking_parallel<I: InklingDualModeCompleter>(
    client: &I,
    prompts: &[String],
    effort: &str,
    max_tokens: usize,
    max_workers: usize,
) -> Result<Vec<ThinkingSolveOutput>> {
    if prompts.is_empty() {
        return Ok(Vec::new());
    }
    let workers = max_workers.max(1).min(prompts.len());
    let next_idx = Mutex::new(0usize);
    let results: Mutex<Vec<Option<Result<ThinkingSolveOutput>>>> =
        Mutex::new((0..prompts.len()).map(|_| None).collect());

    std::thread::scope(|s| {
        for _ in 0..workers {
            s.spawn(|| loop {
                let idx = {
                    let mut g = next_idx.lock().unwrap();
                    if *g >= prompts.len() {
                        break;
                    }
                    let cur = *g;
                    *g += 1;
                    cur
                };
                let res = client.complete_thinking(&prompts[idx], effort, max_tokens);
                let mut r = results.lock().unwrap();
                r[idx] = Some(res);
            });
        }
    });

    let mut out = Vec::with_capacity(prompts.len());
    for (idx, slot) in results.into_inner().unwrap().into_iter().enumerate() {
        let item = slot.ok_or_else(|| {
            anyhow::anyhow!("missing Inkling thinking completion for job {idx}")
        })??;
        out.push(item);
    }
    Ok(out)
}

#[derive(Debug, Clone, Default, Serialize)]
struct TaskProofTrace {
    task_id: String,
    pre_sat_root_equal: bool,
    post_sat_root_equal: bool,
    syntactic_diff_proved: bool,
    unions_performed: usize,
    rules_fired: usize,
    fired_rule_names: Vec<String>,
    rounds_used: usize,
}

#[derive(Debug, Clone, Default, Serialize)]
struct CrossModelArmStatsV2 {
    llm_calls: usize,
    rust_dsl_calls: usize,
    python_subset_calls: usize,
    total_llm_tokens: usize,
    thinking_hit_length_cap: usize,
    consensus_reached: usize,
    consensus_round_0: usize,
    consensus_round_1_plus: usize,
    abstained_no_consensus: usize,
    compile_faults_caught_rust: usize,
    compile_faults_caught_py: usize,
    runtime_faults_caught_rust: usize,
    runtime_faults_caught_py: usize,
    differential_disagreements_caught: usize,
    repaired_from_disagreement: usize,
    repaired_from_fault: usize,
    formal_egraph_proofs: usize,
    formal_proofs_with_syntactic_diff: usize,
    pre_sat_equal_proofs: usize,
    fuzz_only_agreements: usize,
    egraph_disagreements_caught: usize,
    egraph_caught_beyond_12_fuzz: usize,
    egraph_diff_repairs_succeeded: usize,
    egraph_lowering_unsupported: usize,
    total_egraph_sat_ms: f64,
    total_egraph_unions: usize,
    max_egraph_enodes: usize,
    fired_rule_task_counts: BTreeMap<String, usize>,
    per_task_proof_traces: Vec<TaskProofTrace>,
}

#[derive(Debug, Clone, Default)]
struct TaskCrossStateV2 {
    rust_fb: Option<(String, String)>,
    py_fb: Option<(String, String)>,
    had_disagreement: bool,
    had_egraph_disagreement: bool,
    had_fault: bool,
    agreed_ans: Option<i64>,
    formal_egraph_proved: bool,
    formal_proof_syntactic_diff: bool,
    pre_sat_root_equal: bool,
    post_sat_root_equal: bool,
    last_unions_performed: usize,
    last_rules_fired: usize,
    last_fired_rule_names: Vec<String>,
    fuzz_only_agreed: bool,
    rounds_used: usize,
    llm_calls: usize,
    llm_tokens: usize,
    wall_ms: f64,
}

#[allow(clippy::too_many_arguments)]
fn eval_egglog_formal_round_v2(
    task: &BlindZeroChkTask,
    probes12: &[Vec<i64>],
    ext_probes48: &[Vec<i64>],
    rnd: usize,
    raw_r: &str,
    r_tokens: usize,
    r_wall_ms: f64,
    raw_p: &str,
    p_tokens: usize,
    p_wall_ms: f64,
    st: &mut TaskCrossStateV2,
    stats: &mut CrossModelArmStatsV2,
) {
    st.rounds_used = rnd + 1;
    st.llm_calls += 2;
    st.llm_tokens += r_tokens + p_tokens;
    st.wall_ms += r_wall_ms + p_wall_ms;
    stats.llm_calls += 2;
    stats.rust_dsl_calls += 1;
    stats.python_subset_calls += 1;
    stats.total_llm_tokens += r_tokens + p_tokens;

    let ev_r = eval_rust_dsl_on_probes(raw_r, &task.parsed.param_names, probes12);
    let ev_p = eval_python_ast_on_probes(raw_p, &task.parsed.param_names, probes12);

    let (rvals12, pvals12) = match (ev_r, ev_p) {
        (ProbeEvalResult::Ok(rv), ProbeEvalResult::Ok(pv)) => (rv, pv),
        (ev_r, ev_p) => {
            record_compile_or_runtime_fault_v2(raw_r, raw_p, ev_r, ev_p, st, stats);
            return;
        }
    };

    let t_eg = Instant::now();
    let verdict = prove_rust_python_equivalence_v2(raw_r, raw_p, &task.parsed.param_names);
    let eg_ms = t_eg.elapsed().as_secs_f64() * 1e3;
    stats.total_egraph_sat_ms += eg_ms;

    match verdict {
        EgglogEquivVerdictV2::FormallyProved {
            pre_sat_root_equal,
            post_sat_root_equal,
            syntactically_different_before_sat,
            stats: sstats,
        } => {
            stats.total_egraph_unions += sstats.unions_performed;
            stats.max_egraph_enodes = stats.max_egraph_enodes.max(sstats.enodes);
            st.pre_sat_root_equal = pre_sat_root_equal;
            st.post_sat_root_equal = post_sat_root_equal;
            st.last_unions_performed = sstats.unions_performed;
            st.last_rules_fired = sstats.rules_fired;
            st.last_fired_rule_names = sstats.fired_rule_names.clone();

            if rvals12 == pvals12 {
                st.agreed_ans = Some(rvals12[0]);
                st.formal_egraph_proved = true;
                st.formal_proof_syntactic_diff = syntactically_different_before_sat;
                stats.consensus_reached += 1;
                stats.formal_egraph_proofs += 1;
                if syntactically_different_before_sat {
                    stats.formal_proofs_with_syntactic_diff += 1;
                } else {
                    stats.pre_sat_equal_proofs += 1;
                }
                for rn in &sstats.fired_rule_names {
                    *stats.fired_rule_task_counts.entry(rn.clone()).or_insert(0) += 1;
                }
                if rnd == 0 {
                    stats.consensus_round_0 += 1;
                } else {
                    stats.consensus_round_1_plus += 1;
                }
                if st.had_egraph_disagreement {
                    stats.egraph_diff_repairs_succeeded += 1;
                }
                if st.had_disagreement {
                    stats.repaired_from_disagreement += 1;
                } else if st.had_fault {
                    stats.repaired_from_fault += 1;
                }
                return;
            }
            st.had_disagreement = true;
            st.had_egraph_disagreement = true;
            stats.differential_disagreements_caught += 1;
            stats.egraph_disagreements_caught += 1;
        }
        EgglogEquivVerdictV2::NotUnified {
            pre_sat_root_equal,
            post_sat_root_equal,
            minimal_diffs,
            stats: sstats,
        } => {
            stats.total_egraph_unions += sstats.unions_performed;
            stats.max_egraph_enodes = stats.max_egraph_enodes.max(sstats.enodes);
            st.pre_sat_root_equal = pre_sat_root_equal;
            st.post_sat_root_equal = post_sat_root_equal;
            st.last_unions_performed = sstats.unions_performed;
            st.last_rules_fired = sstats.rules_fired;
            st.last_fired_rule_names = sstats.fired_rule_names.clone();
            let diff_summary = minimal_diffs.join("; ");

            let base_diff = rvals12
                .iter()
                .zip(pvals12.iter())
                .position(|(a, b)| a != b)
                .map(|i| (probes12[i].clone(), rvals12[i], pvals12[i], false));

            let witness = if base_diff.is_some() {
                base_diff
            } else {
                match (
                    eval_rust_dsl_on_probes(raw_r, &task.parsed.param_names, ext_probes48),
                    eval_python_ast_on_probes(raw_p, &task.parsed.param_names, ext_probes48),
                ) {
                    (ProbeEvalResult::Ok(rv48), ProbeEvalResult::Ok(pv48)) => rv48
                        .iter()
                        .zip(pv48.iter())
                        .position(|(a, b)| a != b)
                        .map(|i| (ext_probes48[i].clone(), rv48[i], pv48[i], true)),
                    _ => None,
                }
            };

            if let Some((w_probe, rv, pv, beyond_12)) = witness {
                st.had_disagreement = true;
                st.had_egraph_disagreement = true;
                stats.differential_disagreements_caught += 1;
                stats.egraph_disagreements_caught += 1;
                if beyond_12 {
                    stats.egraph_caught_beyond_12_fuzz += 1;
                }
                let pstr = format_probe(&task.parsed.param_names, &w_probe);
                st.rust_fb = Some((
                    raw_r.to_string(),
                    format!(
                        "Egglog E-Graph equivalence check localized a semantic disagreement: {diff_summary}. Concrete witness ({pstr}): your Rust-DSL returned {rv}, whereas Python returned {pv}. Re-read the exact specification for that localized expression/branch and fix any bug."
                    ),
                ));
                st.py_fb = Some((
                    raw_p.to_string(),
                    format!(
                        "Egglog E-Graph equivalence check localized a semantic disagreement: {diff_summary}. Concrete witness ({pstr}): your Python function returned {pv}, whereas Rust-DSL returned {rv}. Re-read the exact specification for that localized expression/branch and fix any bug."
                    ),
                ));
                return;
            }

            // Tier 3 graceful fuzz fallback: no concrete counterexample across all 60 probes
            st.agreed_ans = Some(rvals12[0]);
            st.fuzz_only_agreed = true;
            stats.consensus_reached += 1;
            stats.fuzz_only_agreements += 1;
            if rnd == 0 {
                stats.consensus_round_0 += 1;
            } else {
                stats.consensus_round_1_plus += 1;
            }
            if st.had_egraph_disagreement {
                stats.egraph_diff_repairs_succeeded += 1;
            }
            if st.had_disagreement {
                stats.repaired_from_disagreement += 1;
            } else if st.had_fault {
                stats.repaired_from_fault += 1;
            }
        }
        EgglogEquivVerdictV2::LoweringUnsupported(_) => {
            stats.egraph_lowering_unsupported += 1;
            if let Some(di) = rvals12.iter().zip(pvals12.iter()).position(|(a, b)| a != b) {
                st.had_disagreement = true;
                stats.differential_disagreements_caught += 1;
                let pstr = format_probe(&task.parsed.param_names, &probes12[di]);
                let rv = rvals12[di];
                let pv = pvals12[di];
                st.rust_fb = Some((
                    raw_r.to_string(),
                    format!(
                        "Differential counterexample on probe ({pstr}): your Rust-DSL returned {rv}, whereas Python returned {pv}. Re-read every step carefully and fix any bug."
                    ),
                ));
                st.py_fb = Some((
                    raw_p.to_string(),
                    format!(
                        "Differential counterexample on probe ({pstr}): your Python function returned {pv}, whereas Rust-DSL returned {rv}. Re-read every step carefully and fix any bug."
                    ),
                ));
            } else {
                st.agreed_ans = Some(rvals12[0]);
                st.fuzz_only_agreed = true;
                stats.consensus_reached += 1;
                stats.fuzz_only_agreements += 1;
                if rnd == 0 {
                    stats.consensus_round_0 += 1;
                } else {
                    stats.consensus_round_1_plus += 1;
                }
                if st.had_disagreement {
                    stats.repaired_from_disagreement += 1;
                } else if st.had_fault {
                    stats.repaired_from_fault += 1;
                }
            }
        }
    }
}

fn record_compile_or_runtime_fault_v2(
    raw_r: &str,
    raw_p: &str,
    ev_r: ProbeEvalResult,
    ev_p: ProbeEvalResult,
    st: &mut TaskCrossStateV2,
    stats: &mut CrossModelArmStatsV2,
) {
    st.had_fault = true;
    match ev_r {
        ProbeEvalResult::Err { stage, error } => {
            if stage == "compile" {
                stats.compile_faults_caught_rust += 1;
            } else {
                stats.runtime_faults_caught_rust += 1;
            }
            st.rust_fb = Some((
                raw_r.to_string(),
                format!(
                    "{stage} error: {error}. Fix syntax/bounds using `if/else` (`&&`, `||`, `!`), `for i in 0..n`, `+ - * / %`, `min`, `max`, `clamp`, `return`."
                ),
            ));
        }
        ProbeEvalResult::Ok(_) => {
            st.rust_fb = Some((
                raw_r.to_string(),
                "Re-check nested `if/else` braces, post-branch state updates, compound boolean conditions (`&&`, `||`, `!`), and integer division carefully.".to_string(),
            ));
        }
    }
    match ev_p {
        ProbeEvalResult::Err { stage, error } => {
            if stage == "compile" {
                stats.compile_faults_caught_py += 1;
            } else {
                stats.runtime_faults_caught_py += 1;
            }
            st.py_fb = Some((
                raw_p.to_string(),
                format!(
                    "{stage} error: {error}. Use ONLY pure int literals, `+ - * // %` (NEVER `/`), `min`, `max` (NO `clamp`/`abs`), `if/elif/else` (`and`/`or`/`not`), `for i in range(n):`, `return`."
                ),
            ));
        }
        ProbeEvalResult::Ok(_) => {
            st.py_fb = Some((
                raw_p.to_string(),
                "Re-check nested `if/else` indentation, post-branch state updates, compound boolean conditions (`and`/`or`/`not`), and integer `//` division carefully.".to_string(),
            ));
        }
    }
}

fn finalize_cross_responses_v2(
    tasks: &[BlindZeroChkTask],
    states: &[TaskCrossStateV2],
    stats: &mut CrossModelArmStatsV2,
) -> Vec<Value> {
    let mut out = Vec::with_capacity(tasks.len());
    stats.per_task_proof_traces.clear();
    for (t, st) in tasks.iter().zip(states.iter()) {
        if st.agreed_ans.is_none() {
            stats.abstained_no_consensus += 1;
        }
        stats.per_task_proof_traces.push(TaskProofTrace {
            task_id: t.task_id.clone(),
            pre_sat_root_equal: st.pre_sat_root_equal,
            post_sat_root_equal: st.post_sat_root_equal,
            syntactic_diff_proved: st.formal_proof_syntactic_diff,
            unions_performed: st.last_unions_performed,
            rules_fired: st.last_rules_fired,
            fired_rule_names: st.last_fired_rule_names.clone(),
            rounds_used: st.rounds_used,
        });
        out.push(json!({
            "task_id": t.task_id,
            "answer": st.agreed_ans,
            "abstained": st.agreed_ans.is_none(),
            "consensus_reached": st.agreed_ans.is_some(),
            "formal_egraph_proved": st.formal_egraph_proved,
            "formal_proof_syntactic_diff": st.formal_proof_syntactic_diff,
            "fuzz_only_agreed": st.fuzz_only_agreed,
            "claimed_pass": false,
            "repair_rounds": st.rounds_used.saturating_sub(1),
            "wall_ms": (st.wall_ms * 100.0).round() / 100.0,
            "llm_calls": st.llm_calls,
            "llm_tokens": st.llm_tokens,
        }));
    }
    out
}

// ===========================================================================
// PART 7: 4-Arm Live Execution & Single-Use Blind Lockbox Grading
// ===========================================================================

pub fn run_egglog_equiv_v2_with_backends<I, Q>(
    cfg: &EgglogEquivV2Config,
    inkling: &I,
    qwen3: &mut Q,
) -> Result<Value>
where
    I: InklingDualModeCompleter,
    Q: Qwen3BatchCompleter,
{
    if !cfg.enabled {
        return Ok(disabled_report());
    }
    assert_writable_autonomous_loop_dir(&cfg.run_root, "egglog_equiv_v2_run_root")?;
    assert_writable_skill_cache_dir(&cfg.run_root, "egglog_equiv_v2_run_root")?;
    if let Some(ref out) = cfg.results_out {
        assert_writable_cross_model_out_path(out, "egglog_equiv_v2_results_out")?;
    }

    // Mandatory pre-GPU self-verifications
    run_python_sandbox_security_tests()?;
    verify_rust_python_boolean_cross_vm_parity()?;
    run_egglog_equiv_v2_self_tests()?;

    let envlab_bin = cfg
        .envlab_bin
        .as_deref()
        .ok_or_else(|| anyhow::anyhow!("--envlab-bin is required"))?;
    let pop_dir = cfg
        .population_dir
        .as_deref()
        .ok_or_else(|| anyhow::anyhow!("--population-dir is required"))?;

    fs::create_dir_all(&cfg.run_root)?;

    let export_dir = cfg.run_root.join("exported_public");
    if export_dir.exists() {
        fs::remove_dir_all(&export_dir)?;
    }
    let exp_out = Command::new(envlab_bin)
        .arg("export-zero-chk-sym-tasks")
        .arg("--population-dir")
        .arg(pop_dir)
        .arg("--out")
        .arg(&export_dir)
        .output()
        .with_context(|| format!("spawn {}", envlab_bin.display()))?;
    if !exp_out.status.success() {
        bail!(
            "environment-lab export-zero-chk-sym-tasks failed: {}",
            String::from_utf8_lossy(&exp_out.stderr)
        );
    }
    if !export_dir.join("COMPLETE").is_file() {
        bail!("export-zero-chk-sym-tasks did not write COMPLETE marker");
    }

    let (manifest, tasks) = load_and_verify_stripped_zero_chk_tasks(&export_dir)?;
    let lockbox_id = manifest["lockbox_id"]
        .as_str()
        .unwrap_or(DEFAULT_E4_LOCKBOX_ID)
        .to_string();

    let probes12_all: Vec<Vec<Vec<i64>>> = tasks
        .iter()
        .enumerate()
        .map(|(idx, t)| generate_12_fuzz_probes(&t.parsed.target_args, idx))
        .collect();
    let ext_probes48_all: Vec<Vec<Vec<i64>>> = tasks
        .iter()
        .enumerate()
        .map(|(idx, t)| generate_48_extended_boundary_probes(&t.parsed.target_args, idx))
        .collect();

    if cfg.pre_gpu_only {
        return Ok(sort_json_value(&json!({
            "format": EGGLOG_EQUIV_V2_FORMAT,
            "status": "pre_gpu_verified",
            "lockbox_id": lockbox_id,
            "tasks_verified": tasks.len(),
            "public_checks_per_prompt": 0,
            "sandbox_security_tests_passed": true,
            "boolean_cross_vm_parity_passed": true,
            "egglog_equiv_v2_self_tests_passed": true,
            "public_tasks_sha256": manifest["public_tasks_sha256"],
        })));
    }

    let sealed_dir = cfg
        .sealed_dir
        .as_deref()
        .ok_or_else(|| anyhow::anyhow!("--sealed-dir is required"))?;
    let ledger_path = cfg
        .lockbox_ledger
        .as_deref()
        .ok_or_else(|| anyhow::anyhow!("--lockbox-ledger is required"))?;

    let t_total = Instant::now();
    let nothink_tok = cfg.nothink_max_new_tokens;
    let think_tok = cfg.inkling_thinking_max_new_tokens;
    let think_effort = cfg.inkling_thinking_effort.as_str();
    let max_rounds = cfg.max_rounds.max(1);
    let slots = cfg.inkling_parallel_slots.max(1);

    // -----------------------------------------------------------------------
    // Arm 1: `arm_e4_raw_inkling_nothink` (Raw zero-check Inkling-2-Mini baseline, 480 tok)
    // -----------------------------------------------------------------------
    let t_arm1 = Instant::now();
    let arm1_jobs: Vec<(String, String)> = tasks
        .iter()
        .map(|t| {
            (
                format!(
                    "{}\nDo not restate inputs or use LaTeX/markdown. Compute carefully and finish with `Final Answer: <integer>`.",
                    t.prompt
                ),
                "Calculation:\n".to_string(),
            )
        })
        .collect();
    let arm1_outs =
        run_inkling_nothink_parallel(inkling, &arm1_jobs, nothink_tok, &RAW_STOPS, slots)?;
    let mut arm1_responses = Vec::with_capacity(tasks.len());
    for (t, o) in tasks.iter().zip(arm1_outs.iter()) {
        let ans = parse_llm_integer_answer(&o.raw_completion);
        arm1_responses.push(json!({
            "task_id": t.task_id,
            "answer": ans,
            "abstained": ans.is_none(),
            "consensus_reached": false,
            "formal_egraph_proved": false,
            "formal_proof_syntactic_diff": false,
            "fuzz_only_agreed": false,
            "claimed_pass": false,
            "repair_rounds": 0,
            "wall_ms": (o.wall_ms * 100.0).round() / 100.0,
            "llm_calls": 1,
            "llm_tokens": o.prompt_tokens + o.generated_tokens,
        }));
    }
    let arm1_wall_sec = t_arm1.elapsed().as_secs_f64();
    eprintln!("[wave-e4] Arm 1/4 (arm_e4_raw_inkling_nothink) done in {arm1_wall_sec:.1}s");

    // -----------------------------------------------------------------------
    // Arm 2: `arm_e4_qwen3_single_py` (Standalone native CUDA Qwen3-8B Python-AST, 480 tok)
    // -----------------------------------------------------------------------
    let t_arm2 = Instant::now();
    let arm2_prompts: Vec<String> = tasks
        .iter()
        .map(|t| {
            let (um, ap) = build_python_synthesis_prompt(&t.prompt, &t.parsed.param_names, 0, None);
            format_qwen3_python_chat_prompt(&um, &ap)
        })
        .collect();
    let arm2_outs = qwen3.complete_batch(&arm2_prompts, nothink_tok, &SYNTH_STOPS)?;
    let mut arm2_responses = Vec::with_capacity(tasks.len());
    let mut arm2_cerr = 0usize;
    let mut arm2_rerr = 0usize;
    for (t, o) in tasks.iter().zip(arm2_outs.iter()) {
        let ev = eval_python_ast_on_probes(
            &o.raw_completion,
            &t.parsed.param_names,
            std::slice::from_ref(&t.parsed.target_args),
        );
        let ans = match ev {
            ProbeEvalResult::Ok(vals) => Some(vals[0]),
            ProbeEvalResult::Err { stage, .. } => {
                if stage == "compile" {
                    arm2_cerr += 1;
                } else {
                    arm2_rerr += 1;
                }
                None
            }
        };
        arm2_responses.push(json!({
            "task_id": t.task_id,
            "answer": ans,
            "abstained": ans.is_none(),
            "consensus_reached": false,
            "formal_egraph_proved": false,
            "formal_proof_syntactic_diff": false,
            "fuzz_only_agreed": false,
            "claimed_pass": false,
            "repair_rounds": 0,
            "wall_ms": (o.wall_ms * 100.0).round() / 100.0,
            "llm_calls": 1,
            "llm_tokens": o.prompt_tokens + o.generated_tokens,
        }));
    }
    let arm2_wall_sec = t_arm2.elapsed().as_secs_f64();
    eprintln!(
        "[wave-e4] Arm 2/4 (arm_e4_qwen3_single_py) done in {arm2_wall_sec:.1}s (cerr={arm2_cerr}, rerr={arm2_rerr})"
    );

    // -----------------------------------------------------------------------
    // Arm 3: `arm_e4_egglog_nothink_pair` (Wave E1 Baseline: Inkling thinking-off <-> Qwen3 + Egglog)
    // Strictly ZERO cross-arm memoization: fresh independent Inkling & Qwen3 passes!
    // -----------------------------------------------------------------------
    let t_arm3 = Instant::now();
    let mut arm3_states: Vec<TaskCrossStateV2> = (0..tasks.len())
        .map(|_| TaskCrossStateV2::default())
        .collect();
    let mut arm3_stats = CrossModelArmStatsV2::default();
    for rnd in 0..max_rounds {
        let active: Vec<usize> = (0..tasks.len())
            .filter(|&i| arm3_states[i].agreed_ans.is_none())
            .collect();
        if active.is_empty() {
            break;
        }
        let rust_jobs: Vec<(String, String)> = active
            .iter()
            .map(|&idx| {
                let t = &tasks[idx];
                let st = &arm3_states[idx];
                let r_chat = build_synthesis_chat_prompt(
                    &t.prompt,
                    rnd % 2,
                    st.rust_fb.as_ref().map(|(c, e)| (c.as_str(), e.as_str())),
                );
                split_rust_chat_prompt(&r_chat)
            })
            .collect();
        let rust_outs =
            run_inkling_nothink_parallel(inkling, &rust_jobs, nothink_tok, &SYNTH_STOPS, slots)?;

        let py_prompts: Vec<String> = active
            .iter()
            .map(|&idx| {
                let t = &tasks[idx];
                let st = &arm3_states[idx];
                let (um, ap) = build_python_synthesis_prompt(
                    &t.prompt,
                    &t.parsed.param_names,
                    rnd % 2,
                    st.py_fb.as_ref().map(|(c, e)| (c.as_str(), e.as_str())),
                );
                format_qwen3_python_chat_prompt(&um, &ap)
            })
            .collect();
        let py_outs = qwen3.complete_batch(&py_prompts, nothink_tok, &SYNTH_STOPS)?;

        for (pos, &idx) in active.iter().enumerate() {
            let r_out = &rust_outs[pos];
            let p_out = &py_outs[pos];
            eval_egglog_formal_round_v2(
                &tasks[idx],
                &probes12_all[idx],
                &ext_probes48_all[idx],
                rnd,
                &r_out.raw_completion,
                r_out.prompt_tokens + r_out.generated_tokens,
                r_out.wall_ms,
                &p_out.raw_completion,
                p_out.prompt_tokens + p_out.generated_tokens,
                p_out.wall_ms,
                &mut arm3_states[idx],
                &mut arm3_stats,
            );
        }
    }
    let arm3_responses = finalize_cross_responses_v2(&tasks, &arm3_states, &mut arm3_stats);
    let arm3_wall_sec = t_arm3.elapsed().as_secs_f64();
    eprintln!(
        "[wave-e4] Arm 3/4 (arm_e4_egglog_nothink_pair) done in {arm3_wall_sec:.1}s (consensus={}/{}, formal={} [syn_diff={}], fuzz_fb={}, eg_dis={}, beyond12={}, abstained={})",
        arm3_stats.consensus_reached,
        tasks.len(),
        arm3_stats.formal_egraph_proofs,
        arm3_stats.formal_proofs_with_syntactic_diff,
        arm3_stats.fuzz_only_agreements,
        arm3_stats.egraph_disagreements_caught,
        arm3_stats.egraph_caught_beyond_12_fuzz,
        arm3_stats.abstained_no_consensus,
    );

    // -----------------------------------------------------------------------
    // Arm 4: `arm_e4_egglog_thinking_pair` (Strong-Pair: Inkling Thinking-Enabled Idiomatic
    // Rust-DSL <-> Qwen3-8B Idiomatic Python-AST + Egglog V2 Formal Rewrite Proofs!)
    // Strictly ZERO cross-arm memoization: fresh independent Inkling & Qwen3 passes!
    // -----------------------------------------------------------------------
    let t_arm4 = Instant::now();
    let mut arm4_states: Vec<TaskCrossStateV2> = (0..tasks.len())
        .map(|_| TaskCrossStateV2::default())
        .collect();
    let mut arm4_stats = CrossModelArmStatsV2::default();
    for rnd in 0..max_rounds {
        let active: Vec<usize> = (0..tasks.len())
            .filter(|&i| arm4_states[i].agreed_ans.is_none())
            .collect();
        if active.is_empty() {
            break;
        }
        let rust_prompts: Vec<String> = active
            .iter()
            .map(|&idx| {
                let t = &tasks[idx];
                let st = &arm4_states[idx];
                build_idiomatic_rust_thinking_prompt(
                    &t.prompt,
                    &t.parsed.param_names,
                    st.rust_fb.as_ref().map(|(c, e)| (c.as_str(), e.as_str())),
                )
            })
            .collect();
        let rust_outs = run_inkling_thinking_parallel(
            inkling,
            &rust_prompts,
            think_effort,
            think_tok,
            slots,
        )?;

        let py_prompts: Vec<String> = active
            .iter()
            .map(|&idx| {
                let t = &tasks[idx];
                let st = &arm4_states[idx];
                let (um, ap) = build_idiomatic_python_prompt(
                    &t.prompt,
                    &t.parsed.param_names,
                    st.py_fb.as_ref().map(|(c, e)| (c.as_str(), e.as_str())),
                );
                format_qwen3_python_chat_prompt(&um, &ap)
            })
            .collect();
        let py_outs = qwen3.complete_batch(&py_prompts, nothink_tok, &SYNTH_STOPS)?;

        for (pos, &idx) in active.iter().enumerate() {
            let r_out = &rust_outs[pos];
            if r_out.finish_reason == "length" {
                arm4_stats.thinking_hit_length_cap += 1;
            }
            let cleaned_rust = strip_thinking_and_extract_dsl(&r_out.content);
            let p_out = &py_outs[pos];
            eval_egglog_formal_round_v2(
                &tasks[idx],
                &probes12_all[idx],
                &ext_probes48_all[idx],
                rnd,
                &cleaned_rust,
                r_out.prompt_tokens + r_out.generated_tokens,
                r_out.wall_ms,
                &p_out.raw_completion,
                p_out.prompt_tokens + p_out.generated_tokens,
                p_out.wall_ms,
                &mut arm4_states[idx],
                &mut arm4_stats,
            );
        }
    }
    let arm4_responses = finalize_cross_responses_v2(&tasks, &arm4_states, &mut arm4_stats);
    let arm4_wall_sec = t_arm4.elapsed().as_secs_f64();
    let total_gpu_wall_sec = t_total.elapsed().as_secs_f64();
    eprintln!(
        "[wave-e4] Arm 4/4 (arm_e4_egglog_thinking_pair) done in {arm4_wall_sec:.1}s (total GPU wall={total_gpu_wall_sec:.1}s, consensus={}/{}, formal={} [syn_diff={}], fuzz_fb={}, eg_dis={}, beyond12={}, eg_rep={}, eg_sat_ms={:.2})",
        arm4_stats.consensus_reached,
        tasks.len(),
        arm4_stats.formal_egraph_proofs,
        arm4_stats.formal_proofs_with_syntactic_diff,
        arm4_stats.fuzz_only_agreements,
        arm4_stats.egraph_disagreements_caught,
        arm4_stats.egraph_caught_beyond_12_fuzz,
        arm4_stats.egraph_diff_repairs_succeeded,
        arm4_stats.total_egraph_sat_ms,
    );

    // -----------------------------------------------------------------------
    // Build 4-Arm Submission & Grade ONCE via External Single-Use Lockbox Grader
    // -----------------------------------------------------------------------
    let candidate_arm_id = "arm_e4_egglog_thinking_pair";
    let root_arm_id = "arm_e4_raw_inkling_nothink";
    let combined_model_name = format!(
        "{} (thinking={think_effort}) + {}",
        cfg.inkling_model_name, cfg.qwen3_model_name
    );
    let combined_model_sha = sha256_bytes(
        format!("{}:{}", cfg.inkling_model_sha256, cfg.qwen3_model_sha256).as_bytes(),
    );
    let engine_name = format!(
        "llama.cpp llama-server (-np {slots}, thinking={think_effort}) + swarm-cuda ResidentQwen3Encoder (B={}) + pure-rust-egglog-egraph-v2",
        cfg.qwen3_batch_size
    );
    let device_name = qwen3.device_name();

    let submission = json!({
        "schema_version": ENVLAB_ZERO_CHK_SUBMISSION_SCHEMA,
        "lockbox_id": lockbox_id,
        "attempt_id": cfg.attempt_id,
        "candidate_arm_id": candidate_arm_id,
        "candidate_sha256": sha256_bytes(format!("{}:{candidate_arm_id}:{think_tok}:{think_effort}", cfg.rsilab_commit).as_bytes()),
        "root_arm_id": root_arm_id,
        "root_sha256": sha256_bytes(format!("{}:{root_arm_id}:{nothink_tok}", cfg.rsilab_commit).as_bytes()),
        "model_name": combined_model_name,
        "model_sha256": combined_model_sha,
        "engine_name": engine_name,
        "device_name": device_name,
        "max_new_tokens": think_tok,
        "arms": [
            {
                "arm_id": "arm_e4_raw_inkling_nothink",
                "state_sha256": sha256_bytes(format!("arm_e4_raw_inkling_nothink:{nothink_tok}").as_bytes()),
                "compile_errors": 0,
                "runtime_errors": 0,
                "differential_disagreements_caught": 0,
                "formal_egraph_proofs": 0,
                "formal_proofs_with_syntactic_diff": 0,
                "fuzz_only_agreements": 0,
                "egraph_disagreements_caught": 0,
                "egraph_caught_beyond_12_fuzz": 0,
                "egraph_diff_repairs_succeeded": 0,
                "repaired_from_disagreement": 0,
                "repaired_from_fault": 0,
                "responses": arm1_responses,
            },
            {
                "arm_id": "arm_e4_qwen3_single_py",
                "state_sha256": sha256_bytes(format!("arm_e4_qwen3_single_py:{nothink_tok}").as_bytes()),
                "compile_errors": arm2_cerr,
                "runtime_errors": arm2_rerr,
                "differential_disagreements_caught": 0,
                "formal_egraph_proofs": 0,
                "formal_proofs_with_syntactic_diff": 0,
                "fuzz_only_agreements": 0,
                "egraph_disagreements_caught": 0,
                "egraph_caught_beyond_12_fuzz": 0,
                "egraph_diff_repairs_succeeded": 0,
                "repaired_from_disagreement": 0,
                "repaired_from_fault": 0,
                "responses": arm2_responses,
            },
            {
                "arm_id": "arm_e4_egglog_nothink_pair",
                "state_sha256": sha256_bytes(format!("arm_e4_egglog_nothink_pair:{nothink_tok}:{max_rounds}").as_bytes()),
                "compile_errors": arm3_stats.compile_faults_caught_rust + arm3_stats.compile_faults_caught_py,
                "runtime_errors": arm3_stats.runtime_faults_caught_rust + arm3_stats.runtime_faults_caught_py,
                "differential_disagreements_caught": arm3_stats.differential_disagreements_caught,
                "formal_egraph_proofs": arm3_stats.formal_egraph_proofs,
                "formal_proofs_with_syntactic_diff": arm3_stats.formal_proofs_with_syntactic_diff,
                "fuzz_only_agreements": arm3_stats.fuzz_only_agreements,
                "egraph_disagreements_caught": arm3_stats.egraph_disagreements_caught,
                "egraph_caught_beyond_12_fuzz": arm3_stats.egraph_caught_beyond_12_fuzz,
                "egraph_diff_repairs_succeeded": arm3_stats.egraph_diff_repairs_succeeded,
                "repaired_from_disagreement": arm3_stats.repaired_from_disagreement,
                "repaired_from_fault": arm3_stats.repaired_from_fault,
                "responses": arm3_responses,
            },
            {
                "arm_id": "arm_e4_egglog_thinking_pair",
                "state_sha256": sha256_bytes(format!("arm_e4_egglog_thinking_pair:{think_tok}:{think_effort}:{max_rounds}").as_bytes()),
                "compile_errors": arm4_stats.compile_faults_caught_rust + arm4_stats.compile_faults_caught_py,
                "runtime_errors": arm4_stats.runtime_faults_caught_rust + arm4_stats.runtime_faults_caught_py,
                "differential_disagreements_caught": arm4_stats.differential_disagreements_caught,
                "formal_egraph_proofs": arm4_stats.formal_egraph_proofs,
                "formal_proofs_with_syntactic_diff": arm4_stats.formal_proofs_with_syntactic_diff,
                "fuzz_only_agreements": arm4_stats.fuzz_only_agreements,
                "egraph_disagreements_caught": arm4_stats.egraph_disagreements_caught,
                "egraph_caught_beyond_12_fuzz": arm4_stats.egraph_caught_beyond_12_fuzz,
                "egraph_diff_repairs_succeeded": arm4_stats.egraph_diff_repairs_succeeded,
                "repaired_from_disagreement": arm4_stats.repaired_from_disagreement,
                "repaired_from_fault": arm4_stats.repaired_from_fault,
                "responses": arm4_responses,
            },
        ],
    });

    let sub_path = cfg.run_root.join("submission.json");
    let sub_str = serde_json::to_string_pretty(&submission)? + "\n";
    fs::write(&sub_path, sub_str.as_bytes())?;
    let sub_sha256 = sha256_file(&sub_path)?;

    let grade_dir = cfg.run_root.join("external_grade");
    if grade_dir.exists() {
        fs::remove_dir_all(&grade_dir)?;
    }
    let g1 = Command::new(envlab_bin)
        .arg("grade-zero-chk-sym-submission")
        .arg("--submission")
        .arg(&sub_path)
        .arg("--lockbox-ledger")
        .arg(ledger_path)
        .arg("--population-dir")
        .arg(pop_dir)
        .arg("--sealed-dir")
        .arg(sealed_dir)
        .arg("--out")
        .arg(&grade_dir)
        .output()
        .with_context(|| format!("spawn {} grade 1", envlab_bin.display()))?;
    if !g1.status.success() {
        bail!(
            "1st external grade failed (rc={:?}): {}",
            g1.status.code(),
            String::from_utf8_lossy(&g1.stderr)
        );
    }
    if !grade_dir.join("COMPLETE").is_file() {
        bail!("1st external grade missing COMPLETE marker");
    }

    // Strictly verify 2nd replay is REFUSED with rc = 1!
    let replay_dir = cfg.run_root.join("external_replay_check");
    if replay_dir.exists() {
        fs::remove_dir_all(&replay_dir)?;
    }
    let g2 = Command::new(envlab_bin)
        .arg("grade-zero-chk-sym-submission")
        .arg("--submission")
        .arg(&sub_path)
        .arg("--lockbox-ledger")
        .arg(ledger_path)
        .arg("--population-dir")
        .arg(pop_dir)
        .arg("--sealed-dir")
        .arg(sealed_dir)
        .arg("--out")
        .arg(&replay_dir)
        .output()
        .with_context(|| format!("spawn {} grade 2 replay check", envlab_bin.display()))?;
    let replay_rc = g2.status.code().unwrap_or(-1);
    let replay_stderr = String::from_utf8_lossy(&g2.stderr).to_string();
    if replay_rc != 1 || !replay_stderr.contains("ALREADY been consumed") || replay_dir.exists() {
        bail!(
            "2nd replay refusal invariant failed: rc={replay_rc}, dir_exists={}, stderr={replay_stderr}",
            replay_dir.exists()
        );
    }

    let verdict_bytes = fs::read(grade_dir.join("aggregate_verdict.json"))?;
    let receipt_bytes = fs::read(grade_dir.join("receipt.json"))?;
    let external_verdict: Value = serde_json::from_slice(&verdict_bytes)?;
    let external_receipt: Value = serde_json::from_slice(&receipt_bytes)?;

    let result = sort_json_value(&json!({
        "format": EGGLOG_EQUIV_V2_FORMAT,
        "wave": "wave-e4",
        "title": "Wave E4: Strong-Pair Egglog Formal Equivalence (Inkling-2-Mini Thinking-Enabled Idiomatic Rust-DSL <-> Qwen3-8B Idiomatic Python-AST) Proving Non-Trivial Syntactic Rewrites on Blind Single-Use External Lockbox v5",
        "date_utc": "2026-11-29",
        "scope_qualifier": "Standalone blind single-use external `environment-lab` lockbox (`envlab-zero-chk-sym-lockbox-v5`, 4x8=32 stripped `expected=={}` tasks, 0 public checks, 100% disjoint from v1/v2/v3/v4, 2 deeply nested multi-priority dispatch families + 2 algebraic/guard families including 4-register `plasma_coil_stabilizer` with preserved 2/4-space indentation) evaluated on Inkling-2-Mini-UD-Q4_K_M (llama.cpp CUDA, thinking enabled vs disabled) + Qwen3-8B (native swarm-cuda) + Pure-Rust Egglog V2 E-Graph on DGX Spark GB10; separate from Pure-Rust simulator VAL campaigns.",
        "target_provenance": {
            "regime": "egglog_v2_strong_pair_formal_equivalence_cross_model_zero_check_blind_external_lockbox",
            "teacher_calls": 0,
            "optimizer_updates": 0,
            "retries_beyond_protocol": 0,
            "sidecar": Value::Null,
            "alpha_spent": 0.0,
            "public_checks_per_prompt": 0,
            "ground_truth_peeking": false,
            "cross_arm_memoization": false,
            "prompt_caching_disabled": true,
            "decoding": {
                "temperature": 0.0,
                "seed": 42,
                "inkling_nothink_effort": 0,
                "inkling_thinking_effort": think_effort,
                "qwen3_thinking_disabled": true,
                "nothink_max_new_tokens": nothink_tok,
                "inkling_thinking_max_new_tokens": think_tok,
                "max_rounds": max_rounds,
                "base_fuzz_probes_per_task": 12,
                "egglog_extended_witness_probes": 48,
                "egglog_sat_max_iters": V2_SAT_MAX_ITERS,
                "egglog_sat_max_nodes": V2_SAT_MAX_NODES,
                "inkling_parallel_slots": slots,
                "qwen3_batch_size": cfg.qwen3_batch_size,
            },
        },
        "campaign_ledger_status": {
            "campaign_id": "continual-multitask-20261125",
            "status": "ACTIVE",
            "latest_verdict": "ADVANCE",
            "latest_promoted_checkpoint": "f5d0ef27",
            "remaining_alpha": 0.04,
            "no_advance_streak": "0/5",
            "wave_e4_alpha_spent": 0.0,
            "production_bundle_untouched": true,
        },
        "frozen_provenance_commits": {
            "environment_lab_pre_consumption_commit": cfg.envlab_commit,
            "rsi_lab_pre_consumption_commit": cfg.rsilab_commit,
        },
        "models_and_engines": {
            "model_a_rust_dsl": {
                "name": cfg.inkling_model_name,
                "sha256": cfg.inkling_model_sha256,
                "engine": format!("llama.cpp llama-server CUDA SM121a (-np {slots}, /completion effort=0 & /v1/chat/completions effort={think_effort})"),
            },
            "model_b_python_ast": {
                "name": cfg.qwen3_model_name,
                "sha256": cfg.qwen3_model_sha256,
                "engine": format!("swarm-cuda ResidentQwen3Encoder (BF16 KV-cached greedy batch B={})", cfg.qwen3_batch_size),
            },
            "egglog_egraph_prover": "Zero-dependency `#![forbid(unsafe_code)]` Pure-Rust Egglog V2 E-Graph engine (union-find + congruence closure + expanded algebraic/subtraction/distributive/comparison/all-8-if-minmax/guarded-clamp saturation + per-task pre/post-saturation proof telemetry + minimal e-class diff extractor)",
            "rust_dsl_vm": "Pure-Rust compile_dsl_to_bytecode (&&, ||, !, and/or/not, bounded for-loops, checked i64) + execute_bytecode",
            "python_ast_sandbox": "Independent pure-Rust indentation-sensitive Python-subset AST parser & tree-walking interpreter (0 eval/exec, 0 Python subprocess, whitelisted min/max/range only, floor-div // only, AST<=512, loop<=512, fuel<=4096, checked i64)",
        },
        "pre_gpu_verifications": {
            "python_sandbox_security_negative_tests_passed": true,
            "boolean_logic_cross_vm_parity_passed": true,
            "egglog_v2_syntactic_diff_and_bug_reject_tests_passed": true,
            "stripped_public_tasks_verified_zero_check_32_of_32": tasks.len() == 32,
        },
        "timing_and_cap_disclosure": {
            "total_gpu_wall_sec": (total_gpu_wall_sec * 1000.0).round() / 1000.0,
            "arm_wall_sec": {
                "arm_e4_raw_inkling_nothink": (arm1_wall_sec * 1000.0).round() / 1000.0,
                "arm_e4_qwen3_single_py": (arm2_wall_sec * 1000.0).round() / 1000.0,
                "arm_e4_egglog_nothink_pair": (arm3_wall_sec * 1000.0).round() / 1000.0,
                "arm_e4_egglog_thinking_pair": (arm4_wall_sec * 1000.0).round() / 1000.0,
            },
            "dev_gpu_cap_sec": DEFAULT_E4_DEV_GPU_HARD_CAP_SECS,
            "wave_e4_wall_cap_sec": cfg.gpu_wall_cap_secs,
            "within_dev_gpu_cap": total_gpu_wall_sec <= DEFAULT_E4_DEV_GPU_HARD_CAP_SECS,
            "within_wave_e4_wall_cap": total_gpu_wall_sec <= cfg.gpu_wall_cap_secs,
            "inkling_telemetry": inkling.telemetry(),
            "qwen3_telemetry": qwen3.telemetry(),
        },
        "arms_internal_telemetry": {
            "arm_e4_egglog_nothink_pair": arm3_stats,
            "arm_e4_egglog_thinking_pair": arm4_stats,
        },
        "external_lockbox_audit": {
            "lockbox_id": lockbox_id,
            "public_tasks_sha256": manifest["public_tasks_sha256"],
            "sealed_contracts_sha256": manifest["sealed_contracts_sha256"],
            "submission_sha256": sub_sha256,
            "aggregate_verdict_sha256": sha256_bytes(&verdict_bytes),
            "receipt_sha256": sha256_bytes(&receipt_bytes),
            "second_replay_refused_rc1": true,
            "second_replay_exit_code": replay_rc,
            "cohort_digests": manifest["cohort_digests"],
            "external_receipt": external_receipt,
            "external_aggregate_verdict": external_verdict,
        },
        "verdict": external_verdict["decision"],
    }));

    let serialized = serde_json::to_string_pretty(&result)? + "\n";
    assert_no_host_or_ip_leaks(&result, &serialized)?;

    let out_path = cfg
        .results_out
        .clone()
        .unwrap_or_else(|| cfg.run_root.join(EGGLOG_EQUIV_V2_RESULTS_FILE));
    if let Some(parent) = out_path.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::write(&out_path, serialized.as_bytes())?;
    Ok(result)
}

pub fn run_egglog_equiv_v2(cfg: &EgglogEquivV2Config) -> Result<Value> {
    if !cfg.enabled {
        return Ok(disabled_report());
    }
    if cfg.pre_gpu_only {
        struct DummyInkling;
        impl InklingDualModeCompleter for DummyInkling {
            fn complete_nothink(
                &self,
                _: &str,
                _: &str,
                _: usize,
                _: &[&str],
            ) -> Result<LlmSolveOutput> {
                bail!("dummy inkling should not be called in --pre-gpu-only mode");
            }
            fn complete_thinking(&self, _: &str, _: &str, _: usize) -> Result<ThinkingSolveOutput> {
                bail!("dummy inkling should not be called in --pre-gpu-only mode");
            }
            fn telemetry(&self) -> DualInklingTelemetry {
                DualInklingTelemetry::default()
            }
        }
        struct DummyQwen3;
        impl Qwen3BatchCompleter for DummyQwen3 {
            fn complete_batch(
                &mut self,
                _: &[String],
                _: usize,
                _: &[&str],
            ) -> Result<Vec<LlmSolveOutput>> {
                bail!("dummy qwen3 should not be called in --pre-gpu-only mode");
            }
            fn telemetry(&self) -> ModelTelemetry {
                ModelTelemetry::default()
            }
            fn device_name(&self) -> String {
                "pre_gpu_check".into()
            }
        }
        let mut q = DummyQwen3;
        return run_egglog_equiv_v2_with_backends(cfg, &DummyInkling, &mut q);
    }

    #[cfg(feature = "cuda")]
    {
        let llama_url = cfg
            .llama_url
            .as_deref()
            .ok_or_else(|| anyhow::anyhow!("--llama-url is required for live GPU run"))?;
        let qwen3_dir = cfg
            .qwen3_dir
            .as_deref()
            .ok_or_else(|| anyhow::anyhow!("--qwen3-dir is required for live GPU run"))?;
        let inkling = InklingDualHttpClient::from_url(llama_url)?;
        let mut qwen3 = Qwen3LiveBatchClient::load(
            qwen3_dir,
            cfg.max_qwen3_layers,
            cfg.require_cuda,
            cfg.nothink_max_new_tokens,
            cfg.qwen3_batch_size,
        )?;
        run_egglog_equiv_v2_with_backends(cfg, &inkling, &mut qwen3)
    }
    #[cfg(not(feature = "cuda"))]
    {
        bail!("egglog-equiv-v2 live GPU mode requires `--features cuda`");
    }
}

// ===========================================================================
// Comprehensive CPU Unit Tests
// ===========================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_off_returns_zero_side_effects() {
        let cfg = EgglogEquivV2Config::default();
        assert!(!cfg.enabled);
        let rep = run_egglog_equiv_v2(&cfg).unwrap();
        assert_eq!(rep["status"], "disabled_default_off");
        assert_eq!(rep["alpha_spent"], 0.0);
        assert_eq!(rep["teacher_calls"], 0);
        assert_eq!(rep["optimizer_updates"], 0);
        assert_eq!(rep["formal_egraph_proofs"], 0);
        assert_eq!(rep["formal_proofs_with_syntactic_diff"], 0);
    }

    #[test]
    fn egglog_v2_self_tests_pass() {
        run_egglog_equiv_v2_self_tests().unwrap();
    }

    #[test]
    fn egglog_v2_proves_idiomatic_rust_if_guards_vs_python_minmax_with_syntactic_diff_on_dispatch_loop()
    {
        // Idiomatic Rust-DSL using explicit `if v > cap { v = cap }` / `if v < 0 { v = 0 }` guards
        // vs idiomatic Python-AST using `min(expr, cap)` / `max(expr, 0)` + reversed guards!
        let params: Vec<String> = [
            "brine0",
            "demand0",
            "steps",
            "low_res",
            "peak_res",
            "intake_base",
            "rate_k",
            "fault_fee",
            "tank_max",
        ]
        .into_iter()
        .map(String::from)
        .collect();

        let rust_idiomatic = "
res = brine0
dm = demand0
pen = 0
for i in 0..steps {
    feed = intake_base + (i % 4) * 11
    if res >= peak_res && feed >= dm {
        surplus = feed - dm
        res = res + surplus / 4
        if res > tank_max {
            res = tank_max
        }
        pen = pen - surplus / 3
        if pen < 0 {
            pen = 0
        }
    } else if res < low_res || dm > feed + res {
        gap = dm - feed
        if gap < 0 {
            gap = 0
        }
        pen = pen + (gap * rate_k) / 9 + fault_fee
        res = res + low_res / 2 + 4
        if res > tank_max {
            res = tank_max
        }
    } else {
        if feed >= dm {
            res = res + feed - dm
            if res > tank_max {
                res = tank_max
            }
            pen = pen - (feed - dm) / 5
            if pen < 0 {
                pen = 0
            }
        } else {
            diff = dm - feed
            if res < diff {
                pull = res
            } else {
                pull = diff
            }
            res = res - pull
            pen = pen + ((dm - feed - pull) * rate_k) / 9
        }
    }
    dm = dm + (res % 12) - 5
    if dm < 14 {
        dm = 14
    }
}
if res >= low_res && pen <= fault_fee * 2 {
    if res < pen / 2 {
        cut = res
    } else {
        cut = pen / 2
    }
    return res * 2 + fault_fee * 3 - cut
} else if res < low_res && pen > fault_fee * 2 {
    return res + pen / 2 + low_res
} else {
    return res + tank_max / 5 + pen / 4
}
";
        let py_idiomatic = "\
def solve(brine0, demand0, steps, low_res, peak_res, intake_base, rate_k, fault_fee, tank_max):
    res, dm, pen = brine0, demand0, 0
    for i in range(steps):
        feed = 11 * (i % 4) + intake_base
        if feed >= dm and peak_res <= res:
            surplus = feed - dm
            res = min(res + surplus // 4, tank_max)
            pen = max(pen - surplus // 3, 0)
        elif dm > res + feed or low_res > res:
            gap = max(dm - feed, 0)
            pen += fault_fee + (rate_k * gap) // 9
            res = min(4 + res + low_res // 2, tank_max)
        elif dm <= feed:
            res = min(res + (feed - dm), tank_max)
            pen = max(pen - (feed - dm) // 5, 0)
        else:
            pull = min(dm - feed, res)
            res -= pull
            pen += ((dm - (feed + pull)) * rate_k) // 9
        dm = max(dm + ((res % 12) - 5), 14)
    if 2 * fault_fee >= pen and low_res <= res:
        return 3 * fault_fee + 2 * res - min(pen // 2, res)
    elif pen > 2 * fault_fee and res < low_res:
        return low_res + pen // 2 + res
    else:
        return pen // 4 + tank_max // 5 + res
";

        match prove_rust_python_equivalence_v2(rust_idiomatic, py_idiomatic, &params) {
            EgglogEquivVerdictV2::FormallyProved {
                pre_sat_root_equal,
                post_sat_root_equal,
                syntactically_different_before_sat,
                stats,
            } => {
                assert!(
                    !pre_sat_root_equal,
                    "idiomatic if-guards MUST differ from min/max before saturation"
                );
                assert!(post_sat_root_equal);
                assert!(syntactically_different_before_sat);
                assert!(stats.unions_performed > 0);
                assert!(
                    stats
                        .fired_rule_names
                        .iter()
                        .any(|r| r.starts_with("if_") && (r.ends_with("_min") || r.ends_with("_max"))),
                    "expected if<->min/max rewrite rule to fire, got {:?}",
                    stats.fired_rule_names
                );
            }
            other => panic!("expected formal proof with syntactic diff, got {other:?}"),
        }
    }

    #[test]
    fn egglog_v2_proves_idiomatic_4reg_plasma_coil_with_syntactic_diff_and_rejects_bug() {
        let params: Vec<String> = [
            "charge0",
            "plasma0",
            "steps",
            "min_chg",
            "pulse_cap",
            "inject",
            "cycle_mod",
            "ring_lim",
        ]
        .into_iter()
        .map(String::from)
        .collect();

        let rust_code = "
ch = charge0
pl = plasma0
locked = 0
streak = 0
for i in 0..steps {
    pl = pl + inject + (i % 6) * 4
    if pl > ring_lim * 3 {
        pl = ring_lim * 3
    }
    phase = (i + ch) % cycle_mod
    if (phase == 0 || streak >= 2) && ch >= min_chg {
        lim = pulse_cap + streak * 6
        if pl < lim {
            tx = pl
        } else {
            tx = lim
        }
        pl = pl - tx
        locked = locked + tx
        ch = ch - min_chg / 2 - 5
        if ch < 0 {
            ch = 0
        }
        streak = streak + 1
    } else if ch < min_chg && !(pl == 0) {
        ch = ch + min_chg + 8
        if ch > ring_lim {
            ch = ring_lim
        }
        cap4 = pulse_cap / 4
        if pl < cap4 {
            drip = pl
        } else {
            drip = cap4
        }
        pl = pl - drip
        locked = locked + drip
        streak = 0
    } else {
        ch = ch + min_chg / 3 + 4
        if ch > ring_lim {
            ch = ring_lim
        }
        streak = 0
    }
}
if ch >= min_chg && pl <= pulse_cap {
    return locked * 2 + ch + streak * 8
} else if locked >= ring_lim || streak >= 2 {
    return locked + ch / 3 + pl / 4
} else {
    return locked + ch + pl / 5
}
";
        let py_code = "\
def solve(charge0, plasma0, steps, min_chg, pulse_cap, inject, cycle_mod, ring_lim):
    ch, pl, locked, streak = charge0, plasma0, 0, 0
    for i in range(steps):
        pl = min(pl + 4 * (i % 6) + inject, 3 * ring_lim)
        phase = (ch + i) % cycle_mod
        if min_chg <= ch and (streak >= 2 or phase == 0):
            tx = min(6 * streak + pulse_cap, pl)
            pl -= tx
            locked += tx
            ch = max(ch - (min_chg // 2 + 5), 0)
            streak += 1
        elif pl != 0 and ch < min_chg:
            ch = min(ch + 8 + min_chg, ring_lim)
            drip = min(pulse_cap // 4, pl)
            pl -= drip
            locked += drip
            streak = 0
        else:
            ch = min(4 + min_chg // 3 + ch, ring_lim)
            streak = 0
    if pulse_cap >= pl and ch >= min_chg:
        return ch + locked + locked + 8 * streak
    elif streak >= 2 or locked >= ring_lim:
        return pl // 4 + locked + ch // 3
    else:
        return pl // 5 + ch + locked
";

        match prove_rust_python_equivalence_v2(rust_code, py_code, &params) {
            EgglogEquivVerdictV2::FormallyProved {
                pre_sat_root_equal,
                post_sat_root_equal,
                syntactically_different_before_sat,
                ..
            } => {
                assert!(!pre_sat_root_equal);
                assert!(post_sat_root_equal);
                assert!(syntactically_different_before_sat);
            }
            other => panic!("expected formal proof for 4-reg plasma coil, got {other:?}"),
        }

        // Inject subtle `streak` bug (forgetting `streak = 0` in `else`) -> MUST reject!
        let buggy_rust = rust_code.replacen("        streak = 0\n    }\n}", "    }\n}", 1);
        match prove_rust_python_equivalence_v2(&buggy_rust, py_code, &params) {
            EgglogEquivVerdictV2::NotUnified { minimal_diffs, .. } => {
                assert!(
                    minimal_diffs.iter().any(|d| d.contains("streak")),
                    "expected localized diff on streak, got {minimal_diffs:?}"
                );
            }
            other => panic!("Egglog V2 MUST reject missing streak reset, got {other:?}"),
        }
    }

    #[test]
    fn strip_thinking_extracts_clean_dsl_and_fails_closed_on_unclosed_think() {
        let with_think = "<think>Let's trace carefully.\n```dsl\nbad = 1\n```\n</think>\nHere is the solution:\n```dsl\nfn solve(a, b) {\n    return a + b\n}\n```\n";
        let extracted = strip_thinking_and_extract_dsl(with_think);
        assert!(extracted.contains("return a + b"));
        assert!(!extracted.contains("bad = 1"));
        assert!(parse_dsl_ast(&extracted).is_ok());

        let unclosed = "<think>still thinking without closing tag";
        assert!(strip_thinking_and_extract_dsl(unclosed).is_empty());

        let inkling_tags = "<|content_thinking|>step 1<|end_message|><|message_model|><|content_text|>```dsl\nfn solve(x) {\n    return x * 2\n}\n```<|end_message|>";
        let ext2 = strip_thinking_and_extract_dsl(inkling_tags);
        assert!(ext2.contains("return x * 2"));
        assert!(parse_dsl_ast(&ext2).is_ok());
    }

    #[test]
    fn host_ip_leak_guard_blocks_paths_and_ips() {
        let clean = json!({"wave": "wave-e4", "formal_proofs_with_syntactic_diff": 32});
        assert!(assert_no_host_or_ip_leaks(&clean, &clean.to_string()).is_ok());
        for bad in [
            json!({"p": "/home/alice/model"}),
            json!({"p": "http://192.168.0.12:8080"}),
            json!({"p": "http://127.0.0.1:18181"}),
        ] {
            assert!(assert_no_host_or_ip_leaks(&bad, &bad.to_string()).is_err());
        }
    }
}
