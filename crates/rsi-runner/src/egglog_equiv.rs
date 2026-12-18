#![forbid(unsafe_code)]

//! Wave E1: Live Pure-Rust Egglog E-Graph Formal Equivalence Verification & Minimal E-Class Diff
//! Repair for Zero-Check Cross-Model Synthesis (`Inkling-2-Mini` Rust-DSL <-> `Qwen3-8B`
//! Python-AST) on a Brand-New Blind Single-Use External Lockbox (`envlab-zero-chk-sym-lockbox-v4`).
//!
//! Architecture:
//! - Zero external crates, `#![forbid(unsafe_code)]`, deterministic `BTreeMap`/`BTreeSet`
//!   Egglog E-Graph engine (union-find + hash-consed congruence-closure `rebuild` + Datalog-guarded
//!   algebraic/boolean/control-flow rewrite saturation + exact integer constant folding +
//!   bottom-up minimal-cost AST extraction).
//! - Lowers BOTH parsed `Rust-DSL` AST (`tts_synthesis::parse_dsl_ast`) AND parsed `Python-AST`
//!   (`cross_model_lockbox::compile_sandboxed_python_ast`) into a single canonical functional/SSA
//!   Expression E-Graph using symbolic loop abstraction (inductive equivalence across ALL inputs)
//!   and fixed-point live loop-state detection.
//! - Formal Proof Check: `egraph.find(rust_root) == egraph.find(py_root)` -> 100% formal
//!   equivalence proof across ALL inputs (not just 12 fuzz samples!).
//! - Minimal E-Class Diff Extractor: when roots do NOT unify, descends canonical minimal-cost
//!   trees skipping already-unified e-classes to localize the exact minimal differing variable
//!   update / sub-expression for surgical cross-model repair.
//!
//! Strictly default-off (`--enable-experiment`, `alpha_spent = 0.0`, `teacher_calls = 0`,
//! `optimizer_updates = 0`, `public_checks_per_prompt = 0`, `ground_truth_peeking = false`,
//! `cross_arm_memoization = false`, CLI-only model/server/lockbox paths, zero host-local paths
//! or IPs in code or JSON output, strict GPU wall-clock budget `<= 1,400s` < `1,800s` dev cap).

use crate::autonomous_loop::assert_writable_autonomous_loop_dir;
use crate::backend::sort_json_value;
#[cfg(feature = "cuda")]
use crate::cross_model_lockbox::{InklingHttpClient, Qwen3LiveBatchClient};
use crate::cross_model_lockbox::{
    BlindZeroChkTask, ENVLAB_ZERO_CHK_SUBMISSION_SCHEMA, InklingCompleter,
    ModelTelemetry, PyBinOp, PyCmpOp, PyExpr, PyStmt, Qwen3BatchCompleter,
    assert_writable_cross_model_out_path, build_python_synthesis_prompt,
    compile_sandboxed_python_ast, eval_sandboxed_python_ast, format_qwen3_python_chat_prompt,
    load_and_verify_stripped_zero_chk_tasks, run_python_sandbox_security_tests,
    split_rust_chat_prompt, verify_rust_python_boolean_cross_vm_parity,
};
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
use std::path::PathBuf;
use std::process::Command;
use std::sync::Mutex;
use std::time::Instant;

pub const EGGLOG_EQUIV_LOCKBOX_FORMAT: &str = "rwkv-clm-egglog-equiv-zero-chk-lockbox/1";
pub const EGGLOG_EQUIV_RESULTS_FILE: &str = "WAVE_E1_EGGLOG_EQUIV_RESULTS.json";
pub const DEFAULT_EGGLOG_EQUIV_RUN_ROOT: &str = "runs/wave-e1/20261128-egglog-run";
pub const DEFAULT_EGGLOG_EQUIV_LOCKBOX_ID: &str = "envlab-zero-chk-sym-lockbox-v4";
pub const DEFAULT_EGGLOG_MAX_NEW_TOKENS: usize = 480;
pub const DEFAULT_EGGLOG_MAX_ROUNDS: usize = 2;
pub const DEFAULT_EGGLOG_WALL_CAP_SECS: f64 = 1400.0;
pub const DEV_GPU_HARD_CAP_SECS: f64 = 1800.0;
pub const DEFAULT_E1_INKLING_PARALLEL_SLOTS: usize = 4;
pub const DEFAULT_E1_QWEN3_BATCH_SIZE: usize = 8;

const DEFAULT_SAT_MAX_ITERS: usize = 6;
const DEFAULT_SAT_MAX_NODES: usize = 2_500;
const MAX_SUBSTS_PER_CLASS: usize = 32;
const MAX_MATCHES_PER_RULE_PER_ITER: usize = 256;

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
// Configuration, Default-Off Contract & Path Firewalls
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EgglogEquivLockboxConfig {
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
    pub max_new_tokens: usize,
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

impl Default for EgglogEquivLockboxConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            pre_gpu_only: false,
            run_root: PathBuf::from(DEFAULT_EGGLOG_EQUIV_RUN_ROOT),
            results_out: None,
            llama_url: None,
            qwen3_dir: None,
            max_qwen3_layers: None,
            require_cuda: true,
            envlab_bin: None,
            population_dir: None,
            sealed_dir: None,
            lockbox_ledger: None,
            attempt_id: "wave-e1-egglog-formal-equiv-lockbox-v4".into(),
            max_new_tokens: DEFAULT_EGGLOG_MAX_NEW_TOKENS,
            max_rounds: DEFAULT_EGGLOG_MAX_ROUNDS,
            gpu_wall_cap_secs: DEFAULT_EGGLOG_WALL_CAP_SECS,
            inkling_parallel_slots: DEFAULT_E1_INKLING_PARALLEL_SLOTS,
            qwen3_batch_size: DEFAULT_E1_QWEN3_BATCH_SIZE,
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
        "format": EGGLOG_EQUIV_LOCKBOX_FORMAT,
        "status": "disabled_default_off",
        "enabled": false,
        "alpha_spent": 0.0,
        "teacher_calls": 0,
        "optimizer_updates": 0,
        "inkling_calls": 0,
        "qwen3_calls": 0,
        "tasks_evaluated": 0,
        "formal_egraph_proofs": 0,
        "message": "egglog-equiv-lockbox is strictly default-off; pass --enable-experiment to execute"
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
// PART 1: Pure-Rust Egglog E-Graph Engine (Zero External Crates, No Unsafe)
// Adapted cleanly from research-lab's union-find + congruence-closure engine.
// ===========================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Id(pub usize);

impl fmt::Display for Id {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "e{}", self.0)
    }
}

#[derive(Debug, Clone, Default)]
pub struct UnionFind {
    parents: Vec<usize>,
}

impl UnionFind {
    pub fn make_set(&mut self) -> Id {
        let id = self.parents.len();
        self.parents.push(id);
        Id(id)
    }

    pub fn find(&self, mut id: Id) -> Id {
        while self.parents[id.0] != id.0 {
            id = Id(self.parents[id.0]);
        }
        id
    }

    pub fn find_mut(&mut self, id: Id) -> Id {
        let root = self.find(id);
        let mut cur = id;
        while self.parents[cur.0] != root.0 {
            let next = Id(self.parents[cur.0]);
            self.parents[cur.0] = root.0;
            cur = next;
        }
        root
    }

    /// Deterministically union two e-classes (smaller root ID wins for canonical stability).
    pub fn union(&mut self, a: Id, b: Id) -> Id {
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
pub struct ENode {
    pub op: String,
    pub args: Vec<Id>,
}

impl ENode {
    pub fn leaf(op: impl Into<String>) -> Self {
        Self {
            op: op.into(),
            args: Vec::new(),
        }
    }

    pub fn app(op: impl Into<String>, args: Vec<Id>) -> Self {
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
pub struct EClass {
    pub id: Id,
    pub nodes: BTreeSet<ENode>,
    pub parents: Vec<(ENode, Id)>,
    pub tags: BTreeSet<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub enum RecExpr {
    Atom(String),
    App(String, Vec<RecExpr>),
}

impl RecExpr {
    pub fn to_sexpr(&self) -> String {
        match self {
            RecExpr::Atom(s) => s.clone(),
            RecExpr::App(op, args) if args.is_empty() => op.clone(),
            RecExpr::App(op, args) => {
                let parts: Vec<String> = args.iter().map(RecExpr::to_sexpr).collect();
                format!("({op} {})", parts.join(" "))
            }
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Pat {
    Var(String),
    App(String, Vec<Pat>),
}

impl Pat {
    pub fn var(name: &str) -> Self {
        Pat::Var(name.to_string())
    }

    pub fn leaf(op: &str) -> Self {
        Pat::App(op.to_string(), Vec::new())
    }

    pub fn app(op: &str, args: Vec<Pat>) -> Self {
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
pub struct SaturationStats {
    pub iterations: usize,
    pub saturated_cleanly: bool,
    pub early_stopped_proved: bool,
    pub rules_fired: usize,
    pub constant_folds: usize,
    pub unions_performed: usize,
    pub eclasses: usize,
    pub enodes: usize,
}

#[derive(Debug, Clone)]
pub struct CostModel {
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
    pub fn op_cost(&self, op: &str) -> u64 {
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
pub struct EGraph {
    uf: UnionFind,
    hashcons: BTreeMap<ENode, Id>,
    classes: BTreeMap<Id, EClass>,
    worklist: Vec<Id>,
}

impl EGraph {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn find(&self, id: Id) -> Id {
        self.uf.find(id)
    }

    pub fn class_count(&self) -> usize {
        self.classes.len()
    }

    pub fn node_count(&self) -> usize {
        self.classes.values().map(|c| c.nodes.len()).sum()
    }

    pub fn add_const(&mut self, v: i64) -> Id {
        let id = self.add(ENode::leaf(const_op(v)));
        if v >= 0 {
            self.tag_class(id, "nonneg");
        }
        id
    }

    pub fn add(&mut self, node: ENode) -> Id {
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
                id,
                nodes,
                parents: Vec::new(),
                tags: BTreeSet::new(),
            },
        );
        self.hashcons.insert(canon, id);
        id
    }

    pub fn tag_class(&mut self, id: Id, tag: &str) {
        let root = self.uf.find_mut(id);
        if let Some(cls) = self.classes.get_mut(&root) {
            cls.tags.insert(tag.to_string());
        }
    }

    pub fn class_has_tag(&self, id: Id, tag: &str) -> bool {
        let root = self.uf.find(id);
        self.classes
            .get(&root)
            .is_some_and(|c| c.tags.contains(tag))
    }

    pub fn class_const(&self, id: Id) -> Option<i64> {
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

    pub fn union(&mut self, a: Id, b: Id) -> bool {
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

    pub fn rebuild(&mut self) {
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

    /// Built-in exact integer constant folding + Datalog-guarded clamp ordering pass.
    fn apply_constant_folding_and_guards(&mut self, max_nodes: usize) -> (usize, usize) {
        let mut const_merges: Vec<(Id, i64)> = Vec::new();
        let mut id_merges: Vec<(Id, Id)> = Vec::new();
        let mut clamp_swaps: Vec<(Id, ENode)> = Vec::new();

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
                        // Datalog-guarded clamp swap: Min(hi, Max(lo, x)) == Max(lo, Min(hi, x)) when lo <= hi
                        let hi = self.uf.find(*a);
                        let inner = self.uf.find(*b);
                        if let Some(icls) = self.classes.get(&inner) {
                            for inode in &icls.nodes {
                                if inode.op == "Max" && inode.args.len() == 2 {
                                    let lo = self.uf.find(inode.args[0]);
                                    let x = self.uf.find(inode.args[1]);
                                    let lo_le_hi = match (self.class_const(lo), self.class_const(hi))
                                    {
                                        (Some(clo), Some(chi)) => clo <= chi,
                                        (Some(0), None) => self.class_has_tag(hi, "nonneg"),
                                        _ => false,
                                    };
                                    if lo_le_hi {
                                        clamp_swaps.push((
                                            cid,
                                            ENode::app("ClampSwapMaxMin", vec![lo, hi, x]),
                                        ));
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
            }
        }
        for (a, b) in id_merges {
            if self.union(a, b) {
                folds += 1;
                unions += 1;
            }
        }
        for (cid, marker) in clamp_swaps {
            if self.node_count() >= max_nodes {
                break;
            }
            let lo = marker.args[0];
            let hi = marker.args[1];
            let x = marker.args[2];
            let m_hi_x = self.add(ENode::app("Min", vec![hi, x]));
            let swapped = self.add(ENode::app("Max", vec![lo, m_hi_x]));
            if self.union(cid, swapped) {
                unions += 1;
            }
        }
        (folds, unions)
    }

    pub fn saturate(
        &mut self,
        rules: &[RewriteRule],
        active_facts: &BTreeSet<String>,
        max_iters: usize,
        max_nodes: usize,
        early_stop_pair: Option<(Id, Id)>,
    ) -> SaturationStats {
        let mut iterations = 0usize;
        let mut rules_fired = 0usize;
        let mut constant_folds = 0usize;
        let mut unions_performed = 0usize;
        let mut saturated_cleanly = false;
        let mut early_stopped_proved = false;

        if let Some((a, b)) = early_stop_pair
            && self.find(a) == self.find(b)
        {
            return SaturationStats {
                iterations: 0,
                saturated_cleanly: true,
                early_stopped_proved: true,
                rules_fired: 0,
                constant_folds: 0,
                unions_performed: 0,
                eclasses: self.class_count(),
                enodes: self.node_count(),
            };
        }

        for _ in 0..max_iters {
            iterations += 1;
            let mut changed_this_iter = false;

            let (folds, fold_unions) = self.apply_constant_folding_and_guards(max_nodes);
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
                        applied_rules_this_iter.insert(rule_name);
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

        SaturationStats {
            iterations,
            saturated_cleanly,
            early_stopped_proved,
            rules_fired,
            constant_folds,
            unions_performed,
            eclasses: self.class_count(),
            enodes: self.node_count(),
        }
    }

    pub fn compute_best_nodes(&self, cost_model: &CostModel) -> BTreeMap<Id, (u64, ENode)> {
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

    pub fn extract_best(&self, cost_model: &CostModel, root: Id) -> Option<(u64, RecExpr)> {
        let best = self.compute_best_nodes(cost_model);
        let target = self.uf.find(root);
        let (cost, _) = best.get(&target)?;
        let expr = self.reconstruct(target, &best, 0)?;
        Some((*cost, expr))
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

/// Sound algebraic, boolean, comparison, and control-flow rewrite rules for integer SSA programs.
pub fn ast_equivalence_rules() -> Vec<RewriteRule> {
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
        // Associativity (canonical right-association; combined with commutativity covers full AC)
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
        // Identity, zero, negation, doubling
        RewriteRule::new("add_zero", app("Add", vec![x(), c0()]), x()),
        RewriteRule::new("sub_zero", app("Sub", vec![x(), c0()]), x()),
        RewriteRule::new("sub_self", app("Sub", vec![x(), x()]), c0()),
        RewriteRule::new("zero_sub", app("Sub", vec![c0(), x()]), app("Neg", vec![x()])),
        RewriteRule::new("mul_one", app("Mul", vec![x(), c1()]), x()),
        RewriteRule::new("mul_zero", app("Mul", vec![x(), c0()]), c0()),
        RewriteRule::new("div_one", app("Div", vec![x(), c1()]), x()),
        RewriteRule::new("neg_neg", app("Neg", vec![app("Neg", vec![x()])]), x()),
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
        // Subtraction / addition canonical right-association & cancellation
        RewriteRule::new(
            "sub_add_assoc_1",
            app("Sub", vec![app("Add", vec![a(), b()]), c()]),
            app("Add", vec![a(), app("Sub", vec![b(), c()])]),
        ),
        RewriteRule::new(
            "sub_sub_assoc_1",
            app("Sub", vec![app("Sub", vec![a(), b()]), c()]),
            app("Sub", vec![a(), app("Add", vec![b(), c()])]),
        ),
        RewriteRule::new(
            "sub_add_cancel_l",
            app("Sub", vec![app("Add", vec![a(), b()]), a()]),
            b(),
        ),
        RewriteRule::new(
            "add_sub_cancel",
            app("Add", vec![app("Sub", vec![a(), b()]), b()]),
            a(),
        ),
        // Idempotence
        RewriteRule::new("min_idem", app("Min", vec![x(), x()]), x()),
        RewriteRule::new("max_idem", app("Max", vec![x(), x()]), x()),
        RewriteRule::new("and_idem", app("And", vec![x(), x()]), x()),
        RewriteRule::new("or_idem", app("Or", vec![x(), x()]), x()),
        // Canonical comparison orientation (`Gt -> Lt`, `Ge -> Le`) & negation elimination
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
        // Control-flow (`If`) & Min/Max/Clamp equivalences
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
            "if_le_flip",
            app("If", vec![app("Le", vec![a(), b()]), x(), y()]),
            app("If", vec![app("Lt", vec![b(), a()]), y(), x()]),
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
            "clamp_to_min_max",
            app("Clamp", vec![x(), lo(), hi()]),
            app("Min", vec![hi(), app("Max", vec![lo(), x()])]),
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
// PART 2: Dual-AST (Rust-DSL & Python-AST) -> Canonical SSA E-Graph Lowering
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
        end: IrExpr, // strictly exclusive upper bound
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
    eg: &mut EGraph,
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

/// Execute straight-line + branching (loop-free) statements symbolically into an E-Graph.
/// Handles both branch-level returns (`if c { return A } else { return B }`) and early returns
/// (`if c { return A }; return B`) cleanly by merging them into `(If c A B)`.
fn lower_straight_or_branch_stmts(
    eg: &mut EGraph,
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
                        // Merge variables defined in BOTH branches (so branch-local temps don't leak!)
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

/// Identify live loop-carried state variables via fixed-point liveness analysis.
fn compute_live_loop_vars(
    pre_env: &BTreeMap<String, Id>,
    loop_var: &str,
    body: &[IrStmt],
    post_stmts: &[IrStmt],
) -> Result<Vec<String>, String> {
    let mut assigned_in_loop = BTreeSet::new();
    collect_assigned_vars(body, &mut assigned_in_loop);
    assigned_in_loop.remove(loop_var);

    // Candidates: pre-existing variables mutated inside the loop
    let candidates: Vec<String> = pre_env
        .keys()
        .filter(|k| assigned_in_loop.contains(*k))
        .cloned()
        .collect();

    if candidates.is_empty() {
        return Ok(Vec::new());
    }

    // Dry-run symbolic lowering of the loop body to see exact state dependencies!
    let mut scratch_eg = EGraph::new();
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
    let body_ret = lower_straight_or_branch_stmts(&mut scratch_eg, &mut scratch_env, body, &mut last_a)?;
    if body_ret.is_some() {
        return Err("early return inside loop not supported by inductive abstraction".into());
    }

    // Build dependency map: for each candidate u, which `cand:v` leaves appear in scratch_env[u]?
    let mut deps: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    for c in &candidates {
        let mut used = BTreeSet::new();
        if let Some(&id) = scratch_env.get(c) {
            let mut visited = BTreeSet::new();
            collect_cand_leaves(&scratch_eg, id, &mut visited, &mut used);
        }
        deps.insert(c.clone(), used);
    }

    // Base live set: candidates read in post_stmts
    let mut post_reads = BTreeSet::new();
    collect_read_vars_stmts(post_stmts, &mut post_reads);

    let mut live: BTreeSet<String> = candidates
        .iter()
        .filter(|c| post_reads.contains(*c))
        .cloned()
        .collect();

    // Fixed-point backward closure through loop-body dependencies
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

    // Preserve deterministic order
    Ok(candidates.into_iter().filter(|c| live.contains(c)).collect())
}

fn collect_cand_leaves(
    eg: &EGraph,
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
    state_vars: Vec<(String, Id /* init */, Id /* next */)>,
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
        Some((&stmts[..idx], var.as_str(), start, end, body.as_slice(), &stmts[idx + 1..]))
    } else {
        None
    }
}

fn build_init_env(eg: &mut EGraph, param_names: &[String]) -> BTreeMap<String, Id> {
    let mut env = BTreeMap::new();
    for (idx, name) in param_names.iter().enumerate() {
        let id = eg.add(ENode::leaf(format!("param:{idx}")));
        eg.tag_class(id, "nonneg");
        env.insert(name.clone(), id);
    }
    env
}

fn lower_program_with_loop_order(
    eg: &mut EGraph,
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

    // Bind post-loop state variables to `(LoopOut loop_id slot)`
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
    eg: &EGraph,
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

    // 1. Exact variable-name alignment first (handles 95%+ of cases in 1 attempt!)
    let p_set: BTreeSet<&str> = p_live.iter().map(String::as_str).collect();
    if r_live.iter().all(|v| p_set.contains(v.as_str())) {
        orders.push(r_live.to_vec());
    }

    // 2. Permutations matching canonical pre-loop initial e-classes (handles alpha-renaming!)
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
// PART 3: Pretty Printer & Minimal E-Class Diff Extractor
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
    eg: &EGraph,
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

/// Descend two non-unified e-classes along their minimal-cost ASTs, skipping already-unified
/// sub-expressions, to extract the exact minimal differing e-class pair!
fn descend_minimal_diff(
    eg: &EGraph,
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

    // Special-case `If(cond, then, else)` for clear branch-localized diagnostics!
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

    // Same operator & arity with exactly ONE differing child -> descend directly into that child!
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
    eg: &EGraph,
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
        (Some(_), None) => diffs.push("loop structure differs: Rust has a for-loop, Python has none".into()),
        (None, Some(_)) => diffs.push("loop structure differs: Python has a for-loop, Rust has none".into()),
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

// ===========================================================================
// PART 4: Public Egglog Formal Equivalence Verifier API
// ===========================================================================

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EgglogEquivVerdict {
    /// `egraph.find(rust_root) == egraph.find(py_root)` -> 100% formal equivalence across ALL inputs!
    FormallyProved {
        syntactically_different_before_sat: bool,
        stats: SaturationStats,
    },
    /// Roots did NOT unify; returns localized minimal differing e-classes!
    NotUnified {
        minimal_diffs: Vec<String>,
        stats: SaturationStats,
    },
    /// Lowering not applicable (e.g., unsupported multi-loop or early-return-in-loop structure).
    LoweringUnsupported(String),
}

pub fn prove_rust_python_equivalence(
    raw_rust_dsl: &str,
    raw_python: &str,
    param_names: &[String],
) -> EgglogEquivVerdict {
    let rust_stmts = match parse_dsl_ast(raw_rust_dsl) {
        Ok(s) => s,
        Err(e) => return EgglogEquivVerdict::LoweringUnsupported(format!("rust parse: {e}")),
    };
    let py_fn = match compile_sandboxed_python_ast(raw_python, param_names) {
        Ok(f) => f,
        Err(e) => return EgglogEquivVerdict::LoweringUnsupported(format!("python parse: {e}")),
    };
    let rust_ir = match dsl_stmts_to_ir(&rust_stmts) {
        Ok(ir) => ir,
        Err(e) => return EgglogEquivVerdict::LoweringUnsupported(format!("rust IR: {e}")),
    };
    let py_ir = match py_stmts_to_ir(&py_fn.body) {
        Ok(ir) => ir,
        Err(e) => return EgglogEquivVerdict::LoweringUnsupported(format!("python IR: {e}")),
    };

    let rules = ast_equivalence_rules();
    let mut facts = BTreeSet::new();
    facts.insert("pure_int_ssa".to_string());

    let rust_split = split_single_top_loop(&rust_ir);
    let py_split = split_single_top_loop(&py_ir);

    match (rust_split, py_split) {
        (None, None) => {
            // Loop-free programs
            let mut eg = EGraph::new();
            let mut r_env = build_init_env(&mut eg, param_names);
            let mut p_env = build_init_env(&mut eg, param_names);
            let mut r_last = None;
            let mut p_last = None;
            let r_ret = match lower_straight_or_branch_stmts(&mut eg, &mut r_env, &rust_ir, &mut r_last)
                .and_then(|o| o.or(r_last).ok_or_else(|| "rust missing return".into()))
            {
                Ok(id) => id,
                Err(e) => return EgglogEquivVerdict::LoweringUnsupported(e),
            };
            let p_ret = match lower_straight_or_branch_stmts(&mut eg, &mut p_env, &py_ir, &mut p_last)
                .and_then(|o| o.or(p_last).ok_or_else(|| "python missing return".into()))
            {
                Ok(id) => id,
                Err(e) => return EgglogEquivVerdict::LoweringUnsupported(e),
            };
            let pre_sat_diff = eg.find(r_ret) != eg.find(p_ret);
            let stats = eg.saturate(
                &rules,
                &facts,
                DEFAULT_SAT_MAX_ITERS,
                DEFAULT_SAT_MAX_NODES,
                Some((r_ret, p_ret)),
            );
            if eg.find(r_ret) == eg.find(p_ret) {
                EgglogEquivVerdict::FormallyProved {
                    syntactically_different_before_sat: pre_sat_diff,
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
                EgglogEquivVerdict::NotUnified {
                    minimal_diffs: diffs,
                    stats,
                }
            }
        }
        (
            Some((r_pre, r_lvar, r_start, r_end, r_body, r_post)),
            Some((p_pre, p_lvar, p_start, p_end, p_body, p_post)),
        ) => {
            // Single top-level symbolic loop in both programs (inductive equivalence!)
            let mut pre_eg = EGraph::new();
            let mut r_pre_env = build_init_env(&mut pre_eg, param_names);
            let mut p_pre_env = build_init_env(&mut pre_eg, param_names);
            let mut r_last = None;
            let mut p_last = None;
            if let Err(e) =
                lower_straight_or_branch_stmts(&mut pre_eg, &mut r_pre_env, r_pre, &mut r_last)
            {
                return EgglogEquivVerdict::LoweringUnsupported(format!("rust pre-loop: {e}"));
            }
            if let Err(e) =
                lower_straight_or_branch_stmts(&mut pre_eg, &mut p_pre_env, p_pre, &mut p_last)
            {
                return EgglogEquivVerdict::LoweringUnsupported(format!("py pre-loop: {e}"));
            }
            pre_eg.saturate(&rules, &facts, 4, 2_000, None);

            let r_live = match compute_live_loop_vars(&r_pre_env, r_lvar, r_body, r_post) {
                Ok(v) => v,
                Err(e) => return EgglogEquivVerdict::LoweringUnsupported(format!("rust live: {e}")),
            };
            let p_live = match compute_live_loop_vars(&p_pre_env, p_lvar, p_body, p_post) {
                Ok(v) => v,
                Err(e) => return EgglogEquivVerdict::LoweringUnsupported(format!("py live: {e}")),
            };

            let py_orders = candidate_py_orders(&pre_eg, &r_live, &r_pre_env, &p_live, &p_pre_env);
            let mut best_fallback: Option<(usize, Vec<String>, SaturationStats)> = None;

            for p_order in py_orders {
                let mut eg = EGraph::new();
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
                    Err(e) => return EgglogEquivVerdict::LoweringUnsupported(format!("rust lower: {e}")),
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
                    Err(e) => return EgglogEquivVerdict::LoweringUnsupported(format!("py lower: {e}")),
                };

                let pre_sat_diff = eg.find(r_prog.return_id) != eg.find(p_prog.return_id);
                let stats = eg.saturate(
                    &rules,
                    &facts,
                    DEFAULT_SAT_MAX_ITERS,
                    DEFAULT_SAT_MAX_NODES,
                    Some((r_prog.return_id, p_prog.return_id)),
                );

                if eg.find(r_prog.return_id) == eg.find(p_prog.return_id) {
                    return EgglogEquivVerdict::FormallyProved {
                        syntactically_different_before_sat: pre_sat_diff,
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
            EgglogEquivVerdict::NotUnified {
                minimal_diffs,
                stats,
            }
        }
        (Some(_), None) => EgglogEquivVerdict::NotUnified {
            minimal_diffs: vec![
                "loop structure differs: Rust-DSL has a for-loop, Python-AST does not".into(),
            ],
            stats: SaturationStats::default(),
        },
        (None, Some(_)) => EgglogEquivVerdict::NotUnified {
            minimal_diffs: vec![
                "loop structure differs: Python-AST has a for-loop, Rust-DSL does not".into(),
            ],
            stats: SaturationStats::default(),
        },
    }
}

/// Mandatory pre-GPU self-verification proving the Egglog E-Graph engine formally proves
/// non-trivial syntactic equivalences AND rejects + localizes subtle bugs.
pub fn run_egglog_equiv_self_tests() -> Result<()> {
    // 1. Non-trivial syntactic equivalence: `if a > b { a } else { b }` == `max(b, a)`
    let p2 = vec!["a".to_string(), "b".to_string()];
    match prove_rust_python_equivalence(
        "if a > b { return a } else { return b }",
        "def solve(a, b):\n    return max(b, a)\n",
        &p2,
    ) {
        EgglogEquivVerdict::FormallyProved {
            syntactically_different_before_sat,
            ..
        } => {
            if !syntactically_different_before_sat {
                bail!("expected syntactic diff before saturation for if-gt vs max");
            }
        }
        other => bail!("Egglog failed to prove `if a > b {{ a }} else {{ b }} == max(b, a)`: {other:?}"),
    }

    // 2. Clamp + algebraic reorder + boolean negation equivalence inside a symbolic loop
    let p5 = vec![
        "x0".into(),
        "y0".into(),
        "n".into(),
        "lo".into(),
        "cap".into(),
    ];
    let rust_loop = "\
a = x0
b = y0
for i in 0..=(n - 1) {
    if a >= lo && !(b < lo) {
        a = clamp(a + b - lo, 0, cap)
        b = max(0, b - lo / 2 - 4)
    } else {
        a = min(cap, a + lo)
        b = b + 2 * lo
    }
}
if a >= lo { return a + a + b } else { return b + a }";
    let py_loop = "\
def solve(x0, y0, n, lo, cap):
    u, v = x0, y0
    for k in range(n):
        if v >= lo and lo <= u:
            u = min(cap, max(0, u + (v - lo)))
            v = max(v - (lo // 2 + 4), 0)
        else:
            u = min(lo + u, cap)
            v += lo * 2
    if lo > u:
        return u + v
    return u * 2 + v
";
    match prove_rust_python_equivalence(rust_loop, py_loop, &p5) {
        EgglogEquivVerdict::FormallyProved {
            syntactically_different_before_sat,
            ..
        } => {
            if !syntactically_different_before_sat {
                bail!("expected syntactic diff before saturation for alpha-renamed loop");
            }
        }
        other => bail!("Egglog failed to prove alpha-renamed symbolic loop equivalence: {other:?}"),
    }

    // 3. Reject subtle off-by-one bug (`max(0, ...)` vs `max(10, ...)`) AND localize it!
    let buggy_py = py_loop.replace("max(v - (lo // 2 + 4), 0)", "max(v - (lo // 2 + 4), 10)");
    match prove_rust_python_equivalence(rust_loop, &buggy_py, &p5) {
        EgglogEquivVerdict::NotUnified { minimal_diffs, .. } => {
            let joined = minimal_diffs.join(" | ");
            if !joined.contains("0") || !joined.contains("10") {
                bail!("Egglog diff extractor did not pinpoint 0 vs 10 bug: {joined}");
            }
        }
        other => bail!("Egglog FAILED to reject off-by-10 bug: {other:?}"),
    }

    // 4. Reject subtle boundary bug (`>=` vs `>`)!
    let buggy_cmp = py_loop.replace("if v >= lo", "if v > lo");
    match prove_rust_python_equivalence(rust_loop, &buggy_cmp, &p5) {
        EgglogEquivVerdict::NotUnified { .. } => {}
        other => bail!("Egglog FAILED to reject `>=` vs `>` bug: {other:?}"),
    }

    Ok(())
}

// ===========================================================================
// PART 5: Probe Generation (12 Base Fuzz Probes + 48 Extended Boundary Probes)
// ===========================================================================

pub fn generate_12_fuzz_probes(target_args: &[i64], task_idx: usize) -> Vec<Vec<i64>> {
    let n = target_args.len();
    let mut probes = vec![
        target_args.to_vec(),
        target_args.iter().map(|&v| (v / 2).max(3)).collect(),
        target_args
            .iter()
            .map(|&v| if v <= 20 { (v + 1).min(20) } else { v + (v / 4).max(1) })
            .collect(),
        target_args
            .iter()
            .map(|&v| if v <= 20 { (v - 1).max(3) } else { ((v * 3) / 4).max(3) })
            .collect(),
    ];
    let mut p4 = target_args.to_vec();
    if !p4.is_empty() {
        p4[0] = (p4[0] / 3).max(3);
    }
    probes.push(p4);
    let mut p5 = target_args.to_vec();
    if !p5.is_empty() {
        p5[0] = p5[0] * 2 + 13;
    }
    probes.push(p5);
    let mut p6 = target_args.to_vec();
    if !p6.is_empty() {
        p6[0] += 1;
    }
    if n >= 2 {
        p6[1] += 1;
    }
    probes.push(p6);
    let mut p7 = target_args.to_vec();
    if !p7.is_empty() {
        let ref_idx = if n >= 3 && target_args[2] > 20 { 2 } else { 1.min(n - 1) };
        p7[0] = (target_args[ref_idx] + (task_idx % 3) as i64 - 1).max(3);
    }
    probes.push(p7);
    // 4 boundary probes exercising threshold crossovers & low/high state regimes
    let mut p8 = target_args.to_vec();
    if n >= 5 {
        p8[0] = p8[3].max(3); // tank0 == low_mark
        p8[1] = (p8[5] + 1).max(3);
    }
    probes.push(p8);
    let mut p9 = target_args.to_vec();
    if n >= 5 {
        p9[0] = p9[4].max(3); // tank0 == high_mark
        p9[1] = (p9[5].saturating_sub(1)).max(3);
    }
    probes.push(p9);
    let mut p10 = target_args.to_vec();
    if n >= 4 {
        p10[0] = (p10[3].saturating_sub(1)).max(3);
        p10[1] = p10[0] * 2 + 5;
    }
    probes.push(p10);
    let mut p11 = target_args.to_vec();
    if n >= 3 {
        p11[2] = 12; // longer step horizon
        p11[0] = (p11[0] + 37).max(3);
    }
    probes.push(p11);
    probes
}

fn generate_48_extended_boundary_probes(target_args: &[i64], task_idx: usize) -> Vec<Vec<i64>> {
    let n = target_args.len();
    let mut out = Vec::with_capacity(48);
    let mut state: u64 = 0x9E37_79B9_7F4A_7C15_u64 ^ ((task_idx as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9));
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
                // steps parameter: test 1..16
                *val = 1 + (r % 16) as i64;
            } else if *val <= 12 {
                // small modulo / divisor parameter: keep >= 3
                *val = 3 + (r % 8) as i64;
            } else if k < 16 {
                // boundary perturbations around target_args and pairwise threshold matches
                let delta = (r % 9) as i64 - 4;
                *val = (*val + delta).max(3);
            } else {
                // wide multiplicative range [25%, 200%]
                let scale = 25 + (r % 176) as i64;
                *val = ((*val * scale) / 100).max(3);
            }
        }
        // Explicitly pin threshold equalities on probes 0..8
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
    let prog = match compile_dsl_to_bytecode(raw_code, param_names, "e1_rust_dsl") {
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

fn run_inkling_parallel<I: InklingCompleter>(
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
                let res = client.complete(um, ap, max_tokens, stops);
                let mut r = results.lock().unwrap();
                r[idx] = Some(res);
            });
        }
    });

    let mut out = Vec::with_capacity(jobs.len());
    for (idx, slot) in results.into_inner().unwrap().into_iter().enumerate() {
        let item = slot
            .ok_or_else(|| anyhow::anyhow!("missing Inkling completion for job {idx}"))??;
        out.push(item);
    }
    Ok(out)
}

// ===========================================================================
// PART 6: 4-Arm Execution & Telemetry (Zero Memoization, Zero GT Peeking)
// ===========================================================================

#[derive(Debug, Clone, Default, Serialize)]
struct CrossModelArmStats {
    llm_calls: usize,
    rust_dsl_calls: usize,
    python_subset_calls: usize,
    total_llm_tokens: usize,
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
    // Egglog-specific formal verification telemetry
    formal_egraph_proofs: usize,
    formal_proofs_with_syntactic_diff: usize,
    fuzz_only_agreements: usize,
    egraph_disagreements_caught: usize,
    egraph_caught_beyond_12_fuzz: usize,
    egraph_diff_repairs_succeeded: usize,
    egraph_lowering_unsupported: usize,
    total_egraph_sat_ms: f64,
    total_egraph_unions: usize,
    max_egraph_enodes: usize,
}

#[derive(Debug, Clone, Default)]
struct TaskCrossState {
    rust_fb: Option<(String, String)>,
    py_fb: Option<(String, String)>,
    had_disagreement: bool,
    had_egraph_disagreement: bool,
    had_fault: bool,
    agreed_ans: Option<i64>,
    formal_egraph_proved: bool,
    fuzz_only_agreed: bool,
    rounds_used: usize,
    llm_calls: usize,
    llm_tokens: usize,
    wall_ms: f64,
}

/// Arm 3 evaluator: Wave X6 fuzz-only cross-model baseline (12 fuzz probes ONLY, NO e-graph).
fn eval_fuzz_only_round(
    task: &BlindZeroChkTask,
    probes12: &[Vec<i64>],
    rnd: usize,
    raw_r: &str,
    r_tokens: usize,
    r_wall_ms: f64,
    raw_p: &str,
    p_tokens: usize,
    p_wall_ms: f64,
    st: &mut TaskCrossState,
    stats: &mut CrossModelArmStats,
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

    match (ev_r, ev_p) {
        (ProbeEvalResult::Ok(rvals), ProbeEvalResult::Ok(pvals)) => {
            if let Some(di) = rvals.iter().zip(pvals.iter()).position(|(a, b)| a != b) {
                st.had_disagreement = true;
                stats.differential_disagreements_caught += 1;
                let pstr = format_probe(&task.parsed.param_names, &probes12[di]);
                let rv = rvals[di];
                let pv = pvals[di];
                st.rust_fb = Some((
                    raw_r.to_string(),
                    format!(
                        "Differential counterexample on synthetic probe ({pstr}): your Rust-DSL returned {rv}, whereas an independent Python implementation returned {pv}. Re-read every step carefully — especially nested `if/else` braces, statements outside `if/elif/else` inside the loop, compound boolean `&&`/`||`/`!` precedence, branch boundaries (`<=` vs `<`), state update order, and integer division — and fix any bug."
                    ),
                ));
                st.py_fb = Some((
                    raw_p.to_string(),
                    format!(
                        "Differential counterexample on synthetic probe ({pstr}): your Python function returned {pv}, whereas an independent Rust-DSL implementation returned {rv}. Re-read every step carefully — especially nested `if/else` indentation, statements outside `if/elif/else` inside the loop, compound boolean `and`/`or`/`not` precedence, branch boundaries (`<=` vs `<`), state update order, and integer `//` division — and fix any bug."
                    ),
                ));
            } else {
                st.agreed_ans = Some(rvals[0]);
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
        (ev_r, ev_p) => record_compile_or_runtime_fault(raw_r, raw_p, ev_r, ev_p, st, stats),
    }
}

/// Arm 4 evaluator: Live Pure-Rust Egglog E-Graph Formal Equivalence + Minimal E-Class Diff Repair!
fn eval_egglog_formal_round(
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
    st: &mut TaskCrossState,
    stats: &mut CrossModelArmStats,
) {
    st.rounds_used = rnd + 1;
    st.llm_calls += 2;
    st.llm_tokens += r_tokens + p_tokens;
    st.wall_ms += r_wall_ms + p_wall_ms;
    stats.llm_calls += 2;
    stats.rust_dsl_calls += 1;
    stats.python_subset_calls += 1;
    stats.total_llm_tokens += r_tokens + p_tokens;

    // 1. Compile & evaluate on base 12 probes (ensures both programs are well-typed & runtime-safe!)
    let ev_r = eval_rust_dsl_on_probes(raw_r, &task.parsed.param_names, probes12);
    let ev_p = eval_python_ast_on_probes(raw_p, &task.parsed.param_names, probes12);

    let (rvals12, pvals12) = match (ev_r, ev_p) {
        (ProbeEvalResult::Ok(rv), ProbeEvalResult::Ok(pv)) => (rv, pv),
        (ev_r, ev_p) => {
            record_compile_or_runtime_fault(raw_r, raw_p, ev_r, ev_p, st, stats);
            return;
        }
    };

    // 2. Run Pure-Rust Egglog E-Graph Formal Equivalence Prover across ALL inputs!
    let t_eg = Instant::now();
    let verdict = prove_rust_python_equivalence(raw_r, raw_p, &task.parsed.param_names);
    let eg_ms = t_eg.elapsed().as_secs_f64() * 1e3;
    stats.total_egraph_sat_ms += eg_ms;

    match verdict {
        EgglogEquivVerdict::FormallyProved {
            syntactically_different_before_sat,
            stats: sstats,
        } => {
            stats.total_egraph_unions += sstats.unions_performed;
            stats.max_egraph_enodes = stats.max_egraph_enodes.max(sstats.enodes);
            // Defense-in-depth sanity check: formal proof MUST agree on all 12 probes (incl. target)
            if rvals12 == pvals12 {
                st.agreed_ans = Some(rvals12[0]);
                st.formal_egraph_proved = true;
                stats.consensus_reached += 1;
                stats.formal_egraph_proofs += 1;
                if syntactically_different_before_sat {
                    stats.formal_proofs_with_syntactic_diff += 1;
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
            // Should never happen for sound rewrites; if it did, fall through to diff repair!
            st.had_disagreement = true;
            st.had_egraph_disagreement = true;
            stats.differential_disagreements_caught += 1;
            stats.egraph_disagreements_caught += 1;
        }
        EgglogEquivVerdict::NotUnified {
            minimal_diffs,
            stats: sstats,
        } => {
            stats.total_egraph_unions += sstats.unions_performed;
            stats.max_egraph_enodes = stats.max_egraph_enodes.max(sstats.enodes);
            let diff_summary = minimal_diffs.join("; ");

            // Check 12 base probes first, then 48 extended boundary probes!
            let base_diff = rvals12
                .iter()
                .zip(pvals12.iter())
                .position(|(a, b)| a != b)
                .map(|i| (probes12[i].clone(), rvals12[i], pvals12[i], false));

            let witness = if base_diff.is_some() {
                base_diff
            } else {
                // All 12 base fuzz probes agreed, BUT Egglog E-Graph did NOT unify -> run 48 extended boundary probes!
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

            // Tier 3 graceful fuzz fallback: no concrete counterexample across all 60 probes (12 base + 48 extended)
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
        EgglogEquivVerdict::LoweringUnsupported(_) => {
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

fn record_compile_or_runtime_fault(
    raw_r: &str,
    raw_p: &str,
    ev_r: ProbeEvalResult,
    ev_p: ProbeEvalResult,
    st: &mut TaskCrossState,
    stats: &mut CrossModelArmStats,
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

fn finalize_cross_responses(
    tasks: &[BlindZeroChkTask],
    states: &[TaskCrossState],
    stats: &mut CrossModelArmStats,
) -> Vec<Value> {
    let mut out = Vec::with_capacity(tasks.len());
    for (t, st) in tasks.iter().zip(states.iter()) {
        if st.agreed_ans.is_none() {
            stats.abstained_no_consensus += 1;
        }
        out.push(json!({
            "task_id": t.task_id,
            "answer": st.agreed_ans,
            "abstained": st.agreed_ans.is_none(),
            "consensus_reached": st.agreed_ans.is_some(),
            "formal_egraph_proved": st.formal_egraph_proved,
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

pub fn run_egglog_equiv_lockbox_with_backends<I, Q>(
    cfg: &EgglogEquivLockboxConfig,
    inkling: &I,
    qwen3: &mut Q,
) -> Result<Value>
where
    I: InklingCompleter,
    Q: Qwen3BatchCompleter,
{
    if !cfg.enabled {
        return Ok(disabled_report());
    }
    assert_writable_autonomous_loop_dir(&cfg.run_root, "egglog_equiv_run_root")?;
    assert_writable_skill_cache_dir(&cfg.run_root, "egglog_equiv_run_root")?;
    if let Some(ref out) = cfg.results_out {
        assert_writable_cross_model_out_path(out, "egglog_equiv_results_out")?;
    }

    // Mandatory pre-GPU self-verifications
    run_python_sandbox_security_tests()?;
    verify_rust_python_boolean_cross_vm_parity()?;
    run_egglog_equiv_self_tests()?;

    let envlab_bin = cfg
        .envlab_bin
        .as_deref()
        .ok_or_else(|| anyhow::anyhow!("--envlab-bin is required"))?;
    let pop_dir = cfg
        .population_dir
        .as_deref()
        .ok_or_else(|| anyhow::anyhow!("--population-dir is required"))?;

    fs::create_dir_all(&cfg.run_root)?;

    // 1. Export strictly stripped public tasks via external `environment-lab` CLI.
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
        .unwrap_or(DEFAULT_EGGLOG_EQUIV_LOCKBOX_ID)
        .to_string();

    // Generate 12 base fuzz probes + 48 extended boundary probes per task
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
            "format": EGGLOG_EQUIV_LOCKBOX_FORMAT,
            "status": "pre_gpu_verified",
            "lockbox_id": lockbox_id,
            "tasks_verified": tasks.len(),
            "public_checks_per_prompt": 0,
            "sandbox_security_tests_passed": true,
            "boolean_cross_vm_parity_passed": true,
            "egglog_equiv_self_tests_passed": true,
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
    let max_tok = cfg.max_new_tokens;
    let max_rounds = cfg.max_rounds.max(1);
    let slots = cfg.inkling_parallel_slots.max(1);

    // -----------------------------------------------------------------------
    // Arm 1: `arm_e1_raw_inkling_480` (Raw zero-check Inkling-2-Mini baseline)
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
    let arm1_outs = run_inkling_parallel(inkling, &arm1_jobs, max_tok, &RAW_STOPS, slots)?;
    let mut arm1_responses = Vec::with_capacity(tasks.len());
    for (t, o) in tasks.iter().zip(arm1_outs.iter()) {
        let ans = parse_llm_integer_answer(&o.raw_completion);
        arm1_responses.push(json!({
            "task_id": t.task_id,
            "answer": ans,
            "abstained": ans.is_none(),
            "consensus_reached": false,
            "formal_egraph_proved": false,
            "fuzz_only_agreed": false,
            "claimed_pass": false,
            "repair_rounds": 0,
            "wall_ms": (o.wall_ms * 100.0).round() / 100.0,
            "llm_calls": 1,
            "llm_tokens": o.prompt_tokens + o.generated_tokens,
        }));
    }
    let arm1_wall_sec = t_arm1.elapsed().as_secs_f64();
    eprintln!("[wave-e1] Arm 1/4 (arm_e1_raw_inkling_480) done in {arm1_wall_sec:.1}s");

    // -----------------------------------------------------------------------
    // Arm 2: `arm_e1_qwen3_single_py` (Standalone native CUDA Qwen3-8B Python-AST)
    // -----------------------------------------------------------------------
    let t_arm2 = Instant::now();
    let arm2_prompts: Vec<String> = tasks
        .iter()
        .map(|t| {
            let (um, ap) = build_python_synthesis_prompt(&t.prompt, &t.parsed.param_names, 0, None);
            format_qwen3_python_chat_prompt(&um, &ap)
        })
        .collect();
    let arm2_outs = qwen3.complete_batch(&arm2_prompts, max_tok, &SYNTH_STOPS)?;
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
        "[wave-e1] Arm 2/4 (arm_e1_qwen3_single_py) done in {arm2_wall_sec:.1}s (cerr={arm2_cerr}, rerr={arm2_rerr})"
    );

    // -----------------------------------------------------------------------
    // Arm 3: `arm_e1_fuzz_only_cross_model` (12 Fuzz Probes ONLY, NO E-Graph)
    // Strictly ZERO cross-arm memoization: fresh independent Inkling & Qwen3 passes!
    // -----------------------------------------------------------------------
    let t_arm3 = Instant::now();
    let mut arm3_states: Vec<TaskCrossState> = (0..tasks.len())
        .map(|_| TaskCrossState::default())
        .collect();
    let mut arm3_stats = CrossModelArmStats::default();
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
        let rust_outs = run_inkling_parallel(inkling, &rust_jobs, max_tok, &SYNTH_STOPS, slots)?;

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
        let py_outs = qwen3.complete_batch(&py_prompts, max_tok, &SYNTH_STOPS)?;

        for (pos, &idx) in active.iter().enumerate() {
            let r_out = &rust_outs[pos];
            let p_out = &py_outs[pos];
            eval_fuzz_only_round(
                &tasks[idx],
                &probes12_all[idx],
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
    let arm3_responses = finalize_cross_responses(&tasks, &arm3_states, &mut arm3_stats);
    let arm3_wall_sec = t_arm3.elapsed().as_secs_f64();
    eprintln!(
        "[wave-e1] Arm 3/4 (arm_e1_fuzz_only_cross_model) done in {arm3_wall_sec:.1}s (consensus={}/{}, dis={}, repaired_dis={}, abstained={})",
        arm3_stats.consensus_reached,
        tasks.len(),
        arm3_stats.differential_disagreements_caught,
        arm3_stats.repaired_from_disagreement,
        arm3_stats.abstained_no_consensus,
    );

    // -----------------------------------------------------------------------
    // Arm 4: `arm_e1_egglog_formal_cross_model` (Pure-Rust Egglog E-Graph Formal Proof + Minimal E-Class Diff Repair!)
    // Strictly ZERO cross-arm memoization: fresh independent Inkling & Qwen3 passes!
    // -----------------------------------------------------------------------
    let t_arm4 = Instant::now();
    let mut arm4_states: Vec<TaskCrossState> = (0..tasks.len())
        .map(|_| TaskCrossState::default())
        .collect();
    let mut arm4_stats = CrossModelArmStats::default();
    for rnd in 0..max_rounds {
        let active: Vec<usize> = (0..tasks.len())
            .filter(|&i| arm4_states[i].agreed_ans.is_none())
            .collect();
        if active.is_empty() {
            break;
        }
        let rust_jobs: Vec<(String, String)> = active
            .iter()
            .map(|&idx| {
                let t = &tasks[idx];
                let st = &arm4_states[idx];
                let r_chat = build_synthesis_chat_prompt(
                    &t.prompt,
                    rnd % 2,
                    st.rust_fb.as_ref().map(|(c, e)| (c.as_str(), e.as_str())),
                );
                split_rust_chat_prompt(&r_chat)
            })
            .collect();
        let rust_outs = run_inkling_parallel(inkling, &rust_jobs, max_tok, &SYNTH_STOPS, slots)?;

        let py_prompts: Vec<String> = active
            .iter()
            .map(|&idx| {
                let t = &tasks[idx];
                let st = &arm4_states[idx];
                let (um, ap) = build_python_synthesis_prompt(
                    &t.prompt,
                    &t.parsed.param_names,
                    rnd % 2,
                    st.py_fb.as_ref().map(|(c, e)| (c.as_str(), e.as_str())),
                );
                format_qwen3_python_chat_prompt(&um, &ap)
            })
            .collect();
        let py_outs = qwen3.complete_batch(&py_prompts, max_tok, &SYNTH_STOPS)?;

        for (pos, &idx) in active.iter().enumerate() {
            let r_out = &rust_outs[pos];
            let p_out = &py_outs[pos];
            eval_egglog_formal_round(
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
                &mut arm4_states[idx],
                &mut arm4_stats,
            );
        }
    }
    let arm4_responses = finalize_cross_responses(&tasks, &arm4_states, &mut arm4_stats);
    let arm4_wall_sec = t_arm4.elapsed().as_secs_f64();
    let total_gpu_wall_sec = t_total.elapsed().as_secs_f64();
    eprintln!(
        "[wave-e1] Arm 4/4 (arm_e1_egglog_formal_cross_model) done in {arm4_wall_sec:.1}s (total GPU wall={total_gpu_wall_sec:.1}s, consensus={}/{}, formal_proofs={} [syntactic_diff={}], fuzz_fallback={}, eg_dis={}, eg_rep={}, eg_sat_ms={:.2})",
        arm4_stats.consensus_reached,
        tasks.len(),
        arm4_stats.formal_egraph_proofs,
        arm4_stats.formal_proofs_with_syntactic_diff,
        arm4_stats.fuzz_only_agreements,
        arm4_stats.egraph_disagreements_caught,
        arm4_stats.egraph_diff_repairs_succeeded,
        arm4_stats.total_egraph_sat_ms,
    );

    // -----------------------------------------------------------------------
    // Build 4-Arm Submission & Grade ONCE via External Single-Use Lockbox Grader
    // -----------------------------------------------------------------------
    let candidate_arm_id = "arm_e1_egglog_formal_cross_model";
    let root_arm_id = "arm_e1_raw_inkling_480";
    let combined_model_name = format!("{} + {}", cfg.inkling_model_name, cfg.qwen3_model_name);
    let combined_model_sha = sha256_bytes(
        format!("{}:{}", cfg.inkling_model_sha256, cfg.qwen3_model_sha256).as_bytes(),
    );
    let engine_name = format!(
        "llama.cpp llama-server (-np {slots}) + swarm-cuda ResidentQwen3Encoder (B={}) + pure-rust-egglog-egraph",
        cfg.qwen3_batch_size
    );
    let device_name = qwen3.device_name();

    let submission = json!({
        "schema_version": ENVLAB_ZERO_CHK_SUBMISSION_SCHEMA,
        "lockbox_id": lockbox_id,
        "attempt_id": cfg.attempt_id,
        "candidate_arm_id": candidate_arm_id,
        "candidate_sha256": sha256_bytes(format!("{}:{candidate_arm_id}:{max_tok}", cfg.rsilab_commit).as_bytes()),
        "root_arm_id": root_arm_id,
        "root_sha256": sha256_bytes(format!("{}:{root_arm_id}:{max_tok}", cfg.rsilab_commit).as_bytes()),
        "model_name": combined_model_name,
        "model_sha256": combined_model_sha,
        "engine_name": engine_name,
        "device_name": device_name,
        "max_new_tokens": max_tok,
        "arms": [
            {
                "arm_id": "arm_e1_raw_inkling_480",
                "state_sha256": sha256_bytes(format!("arm_e1_raw_inkling_480:{max_tok}").as_bytes()),
                "compile_errors": 0,
                "runtime_errors": 0,
                "differential_disagreements_caught": 0,
                "formal_egraph_proofs": 0,
                "fuzz_only_agreements": 0,
                "egraph_disagreements_caught": 0,
                "egraph_diff_repairs_succeeded": 0,
                "repaired_from_disagreement": 0,
                "repaired_from_fault": 0,
                "responses": arm1_responses,
            },
            {
                "arm_id": "arm_e1_qwen3_single_py",
                "state_sha256": sha256_bytes(format!("arm_e1_qwen3_single_py:{max_tok}").as_bytes()),
                "compile_errors": arm2_cerr,
                "runtime_errors": arm2_rerr,
                "differential_disagreements_caught": 0,
                "formal_egraph_proofs": 0,
                "fuzz_only_agreements": 0,
                "egraph_disagreements_caught": 0,
                "egraph_diff_repairs_succeeded": 0,
                "repaired_from_disagreement": 0,
                "repaired_from_fault": 0,
                "responses": arm2_responses,
            },
            {
                "arm_id": "arm_e1_fuzz_only_cross_model",
                "state_sha256": sha256_bytes(format!("arm_e1_fuzz_only_cross_model:{max_tok}:{max_rounds}").as_bytes()),
                "compile_errors": arm3_stats.compile_faults_caught_rust + arm3_stats.compile_faults_caught_py,
                "runtime_errors": arm3_stats.runtime_faults_caught_rust + arm3_stats.runtime_faults_caught_py,
                "differential_disagreements_caught": arm3_stats.differential_disagreements_caught,
                "formal_egraph_proofs": 0,
                "fuzz_only_agreements": arm3_stats.fuzz_only_agreements,
                "egraph_disagreements_caught": 0,
                "egraph_diff_repairs_succeeded": 0,
                "repaired_from_disagreement": arm3_stats.repaired_from_disagreement,
                "repaired_from_fault": arm3_stats.repaired_from_fault,
                "responses": arm3_responses,
            },
            {
                "arm_id": "arm_e1_egglog_formal_cross_model",
                "state_sha256": sha256_bytes(format!("arm_e1_egglog_formal_cross_model:{max_tok}:{max_rounds}").as_bytes()),
                "compile_errors": arm4_stats.compile_faults_caught_rust + arm4_stats.compile_faults_caught_py,
                "runtime_errors": arm4_stats.runtime_faults_caught_rust + arm4_stats.runtime_faults_caught_py,
                "differential_disagreements_caught": arm4_stats.differential_disagreements_caught,
                "formal_egraph_proofs": arm4_stats.formal_egraph_proofs,
                "fuzz_only_agreements": arm4_stats.fuzz_only_agreements,
                "egraph_disagreements_caught": arm4_stats.egraph_disagreements_caught,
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
        "format": EGGLOG_EQUIV_LOCKBOX_FORMAT,
        "wave": "wave-e1",
        "title": "Wave E1: Live Pure-Rust Egglog E-Graph Formal Equivalence Verification & Minimal E-Class Diff Repair (Inkling-2-Mini Rust-DSL <-> Qwen3-8B Python-AST) on Blind Single-Use External Lockbox v4",
        "date_utc": "2026-11-28",
        "scope_qualifier": "Standalone blind single-use external `environment-lab` lockbox (`envlab-zero-chk-sym-lockbox-v4`, 4x8=32 stripped `expected=={}` tasks, 0 public checks, 100% disjoint from v1/v2/v3, 2 deeply nested multi-priority dispatch families + 2 algebraic/guard families with preserved 2/4-space indentation) evaluated on Inkling-2-Mini-UD-Q4_K_M (llama.cpp CUDA) + Qwen3-8B (native swarm-cuda) + Pure-Rust Egglog E-Graph on DGX Spark GB10; separate from Pure-Rust simulator VAL campaigns.",
        "target_provenance": {
            "regime": "egglog_egraph_formal_equivalence_cross_model_zero_check_blind_external_lockbox",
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
                "inkling_thinking_effort_level": 0,
                "qwen3_thinking_disabled": true,
                "max_new_tokens_all_4_arms": max_tok,
                "exact_token_budget_parity_across_all_4_arms": true,
                "max_rounds": max_rounds,
                "base_fuzz_probes_per_task": 12,
                "egglog_extended_witness_probes": 48,
                "egglog_sat_max_iters": DEFAULT_SAT_MAX_ITERS,
                "egglog_sat_max_nodes": DEFAULT_SAT_MAX_NODES,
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
            "wave_e1_alpha_spent": 0.0,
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
                "engine": format!("llama.cpp llama-server CUDA SM121a (-np {slots})"),
            },
            "model_b_python_ast": {
                "name": cfg.qwen3_model_name,
                "sha256": cfg.qwen3_model_sha256,
                "engine": format!("swarm-cuda ResidentQwen3Encoder (BF16 KV-cached greedy batch B={})", cfg.qwen3_batch_size),
            },
            "egglog_egraph_prover": "Zero-dependency `#![forbid(unsafe_code)]` Pure-Rust Egglog E-Graph engine (union-find + hash-consed congruence closure + Datalog-guarded rewrite saturation + constant folding + inductive symbolic loop abstraction + minimal e-class diff extractor)",
            "rust_dsl_vm": "Pure-Rust compile_dsl_to_bytecode (&&, ||, !, and/or/not, bounded for-loops, checked i64) + execute_bytecode",
            "python_ast_sandbox": "Independent pure-Rust indentation-sensitive Python-subset AST parser & tree-walking interpreter (0 eval/exec, 0 Python subprocess, whitelisted min/max/range only, floor-div // only, AST<=512, loop<=512, fuel<=4096, checked i64)",
        },
        "pre_gpu_verifications": {
            "python_sandbox_security_negative_tests_passed": true,
            "boolean_logic_cross_vm_parity_passed": true,
            "egglog_egraph_formal_and_diff_self_tests_passed": true,
            "stripped_public_tasks_verified_zero_check_32_of_32": tasks.len() == 32,
        },
        "timing_and_cap_disclosure": {
            "total_gpu_wall_sec": (total_gpu_wall_sec * 1000.0).round() / 1000.0,
            "arm_wall_sec": {
                "arm_e1_raw_inkling_480": (arm1_wall_sec * 1000.0).round() / 1000.0,
                "arm_e1_qwen3_single_py": (arm2_wall_sec * 1000.0).round() / 1000.0,
                "arm_e1_fuzz_only_cross_model": (arm3_wall_sec * 1000.0).round() / 1000.0,
                "arm_e1_egglog_formal_cross_model": (arm4_wall_sec * 1000.0).round() / 1000.0,
            },
            "dev_gpu_cap_sec": DEV_GPU_HARD_CAP_SECS,
            "wave_e1_wall_cap_sec": cfg.gpu_wall_cap_secs,
            "within_dev_gpu_cap": total_gpu_wall_sec <= DEV_GPU_HARD_CAP_SECS,
            "within_wave_e1_wall_cap": total_gpu_wall_sec <= cfg.gpu_wall_cap_secs,
            "inkling_telemetry": inkling.telemetry(),
            "qwen3_telemetry": qwen3.telemetry(),
        },
        "arms_internal_telemetry": {
            "arm_e1_fuzz_only_cross_model": arm3_stats,
            "arm_e1_egglog_formal_cross_model": arm4_stats,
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
        .unwrap_or_else(|| cfg.run_root.join(EGGLOG_EQUIV_RESULTS_FILE));
    if let Some(parent) = out_path.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::write(&out_path, serialized.as_bytes())?;
    Ok(result)
}

pub fn run_egglog_equiv_lockbox(cfg: &EgglogEquivLockboxConfig) -> Result<Value> {
    if !cfg.enabled {
        return Ok(disabled_report());
    }
    if cfg.pre_gpu_only {
        struct DummyInkling;
        impl InklingCompleter for DummyInkling {
            fn complete(&self, _: &str, _: &str, _: usize, _: &[&str]) -> Result<LlmSolveOutput> {
                bail!("dummy inkling should not be called in --pre-gpu-only mode");
            }
            fn telemetry(&self) -> ModelTelemetry {
                ModelTelemetry::default()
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
        return run_egglog_equiv_lockbox_with_backends(cfg, &DummyInkling, &mut q);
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
        let inkling = InklingHttpClient::from_url(llama_url)?;
        let mut qwen3 = Qwen3LiveBatchClient::load(
            qwen3_dir,
            cfg.max_qwen3_layers,
            cfg.require_cuda,
            cfg.max_new_tokens,
            cfg.qwen3_batch_size,
        )?;
        run_egglog_equiv_lockbox_with_backends(cfg, &inkling, &mut qwen3)
    }
    #[cfg(not(feature = "cuda"))]
    {
        bail!("egglog-equiv-lockbox live GPU mode requires `--features cuda`");
    }
}

// ===========================================================================
// Comprehensive CPU Unit Tests
// ===========================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tts_synthesis::parse_prompt_problem;

    #[test]
    fn default_off_returns_zero_side_effects() {
        let cfg = EgglogEquivLockboxConfig::default();
        assert!(!cfg.enabled);
        let rep = run_egglog_equiv_lockbox(&cfg).unwrap();
        assert_eq!(rep["status"], "disabled_default_off");
        assert_eq!(rep["alpha_spent"], 0.0);
        assert_eq!(rep["teacher_calls"], 0);
        assert_eq!(rep["optimizer_updates"], 0);
        assert_eq!(rep["formal_egraph_proofs"], 0);
    }

    #[test]
    fn egglog_self_tests_prove_nontrivial_equivalences_and_reject_subtle_bugs() {
        run_egglog_equiv_self_tests().unwrap();
    }

    #[test]
    fn egglog_proves_full_nested_dispatch_equivalence_with_syntactic_differences() {
        let params: Vec<String> = [
            "tank0",
            "draw0",
            "steps",
            "low_mark",
            "high_mark",
            "boil_in",
            "rate_k",
            "alarm_fee",
            "tank_cap",
        ]
        .into_iter()
        .map(String::from)
        .collect();

        // Rust-DSL uses nested else { if }, clamp, extra/gap/tap temps, `tk * 2`, `0..steps`
        let rust_code = "
tk = tank0
dr = draw0
pen = 0
for i in 0..steps {
    boil = boil_in + (i % 4) * 12
    if tk >= high_mark && boil >= dr {
        extra = boil - dr
        tk = min(tank_cap, tk + extra / 4)
        pen = max(0, pen - extra / 3)
    } else if tk < low_mark || dr > boil + tk {
        gap = max(0, dr - boil)
        pen = pen + (gap * rate_k) / 10 + alarm_fee
        tk = min(tank_cap, tk + low_mark / 2 + 5)
    } else {
        if boil >= dr {
            tk = min(tank_cap, tk + boil - dr)
            pen = max(0, pen - (boil - dr) / 5)
        } else {
            tap = min(tk, dr - boil)
            tk = tk - tap
            pen = pen + ((dr - boil - tap) * rate_k) / 10
        }
    }
    dr = max(16, dr + (tk % 11) - 5)
}
if tk >= low_mark && pen <= alarm_fee * 2 {
    return tk * 2 + alarm_fee * 3 - min(tk, pen / 2)
} else if tk < low_mark && pen > alarm_fee * 2 {
    return tk + pen / 2 + low_mark
} else {
    return tk + tank_cap / 5 + pen / 4
}
";
        // Python-AST uses tuple unpack, different var names, flattened elif, reordered args,
        // `+=`/`-=`, `(dr - boil) - tap` vs `dr - (boil + tap)`, `2 * t`, `12 * (k % 4)`, `inlined` temps!
        let py_code = "\
def solve(tank0, draw0, steps, low_mark, high_mark, boil_in, rate_k, alarm_fee, tank_cap):
    t, d, p = tank0, draw0, 0
    for k in range(0, steps):
        b = 12 * (k % 4) + boil_in
        if b >= d and t >= high_mark:
            t = min(t + (b - d) // 4, tank_cap)
            p = max(p - (b - d) // 3, 0)
        elif d > t + b or low_mark > t:
            p += alarm_fee + (rate_k * max(d - b, 0)) // 10
            t = min(tank_cap, 5 + t + low_mark // 2)
        elif d <= b:
            t = min(tank_cap, t + (b - d))
            p = max(0, p - (b - d) // 5)
        else:
            pull = min(d - b, t)
            t -= pull
            p += ((d - (b + pull)) * rate_k) // 10
        d = max(d + ((t % 11) - 5), 16)
    if alarm_fee * 2 >= p and t >= low_mark:
        return t + t + 3 * alarm_fee - min(p // 2, t)
    elif p > 2 * alarm_fee and t < low_mark:
        return low_mark + t + p // 2
    else:
        return p // 4 + t + tank_cap // 5
";
        let verdict = prove_rust_python_equivalence(rust_code, py_code, &params);
        match verdict {
            EgglogEquivVerdict::FormallyProved {
                syntactically_different_before_sat,
                stats,
            } => {
                assert!(syntactically_different_before_sat);
                assert!(stats.unions_performed > 0);
            }
            other => panic!("expected formal proof for syntactically diverse dispatch programs, got {other:?}"),
        }

        // Now inject the classic Wave X5/X6 indentation bug (moving `d = max(...)` inside `else`)!
        let buggy_py = py_code.replace(
            "        d = max(d + ((t % 11) - 5), 16)",
            "            d = max(d + ((t % 11) - 5), 16)",
        );
        match prove_rust_python_equivalence(rust_code, &buggy_py, &params) {
            EgglogEquivVerdict::NotUnified { minimal_diffs, .. } => {
                let joined = minimal_diffs.join(" | ");
                assert!(
                    joined.contains("dr/d") || joined.contains("dr"),
                    "diff must localize loop update of state var dr/d: {joined}"
                );
            }
            other => panic!("Egglog MUST reject misplaced post-branch `d` update, got {other:?}"),
        }
    }

    #[test]
    fn egglog_diff_repair_catches_bug_missed_by_weak_probe_and_recovers_formal_proof() {
        let prompt = "Compute the final integer demo score using exact integer division.\n\
Given integer inputs: x, y, n.\n\
Rule:\n\
Start with a = x.\n\
Repeat for i = 0, 1, ..., n - 1:\n\
- If a >= y: a = max(0, a - 2)\n\
- Else: a = a + 3\n\
Return a.\n\
Target query: x = 10, y = 12, n = 5.\n\
Return the exact integer answer for the target query.";
        let parsed = parse_prompt_problem(prompt).unwrap();
        let probes12 = generate_12_fuzz_probes(&parsed.target_args, 0);
        let ext48 = generate_48_extended_boundary_probes(&parsed.target_args, 0);
        let task = BlindZeroChkTask {
            task_id: "demo_e1_0".into(),
            cohort_index: 0,
            episode_index: 0,
            prompt: prompt.into(),
            parsed,
            probes: probes12.clone(),
        };

        let mut st = TaskCrossState::default();
        let mut stats = CrossModelArmStats::default();

        // Round 0: subtle bug in Rust (`max(10, a - 2)` instead of `max(0, a - 2)`)
        let buggy_rust = "a = x\nfor i in 0..n {\n  if a >= y { a = max(10, a - 2) } else { a = a + 3 }\n}\nreturn a";
        let good_py = "    a = x\n    for i in range(n):\n        if a >= y:\n            a = max(0, a - 2)\n        else:\n            a = a + 3\n    return a";
        eval_egglog_formal_round(
            &task,
            &probes12,
            &ext48,
            0,
            buggy_rust,
            100,
            5.0,
            good_py,
            100,
            5.0,
            &mut st,
            &mut stats,
        );
        assert!(st.agreed_ans.is_none());
        assert_eq!(stats.egraph_disagreements_caught, 1);
        let fb = &st.rust_fb.as_ref().unwrap().1;
        assert!(fb.contains("Egglog E-Graph"), "expected Egglog diff feedback, got: {fb}");
        assert!(fb.contains("10") && fb.contains("0"), "expected 10 vs 0 localized diff: {fb}");

        // Round 1: repaired with syntactically different `if a - 2 > 0 { a - 2 } else { 0 }` -> FORMAL PROOF!
        let fixed_rust = "a = x\nfor i in 0..n {\n  if a >= y {\n    if a - 2 > 0 { a = a - 2 } else { a = 0 }\n  } else {\n    a = 3 + a\n  }\n}\nreturn a";
        eval_egglog_formal_round(
            &task,
            &probes12,
            &ext48,
            1,
            fixed_rust,
            110,
            5.0,
            good_py,
            100,
            5.0,
            &mut st,
            &mut stats,
        );
        assert!(st.agreed_ans.is_some());
        assert!(st.formal_egraph_proved);
        assert_eq!(stats.formal_egraph_proofs, 1);
        assert_eq!(stats.formal_proofs_with_syntactic_diff, 1);
        assert_eq!(stats.egraph_diff_repairs_succeeded, 1);
    }

    #[test]
    fn egglog_proves_algebraic_guard_families_multiarg_min_and_not_eq_equivalence() {
        // Multi-arg Python min(qt, bg, band_cap // 3) vs nested Rust min(qt, min(bg, band_cap / 3))
        // AND `!(bg < min_quota)` vs `bg >= min_quota`
        let p9: Vec<String> = [
            "quota0", "backlog0", "steps", "band_cap", "grant", "min_quota", "drop_ceil",
            "lag_wt", "bonus",
        ]
        .into_iter()
        .map(String::from)
        .collect();
        let rust_sat = "
qt = quota0
bg = backlog0
sent = 0
for i in 0..steps {
    arr = (i * 11 + bg) % 23 + 12
    qt = min(band_cap, qt + grant)
    bg = bg + arr
    if qt >= min_quota && !(bg < min_quota) {
        tx = min(qt, min(bg, band_cap / 3))
        qt = qt - tx
        bg = bg - tx
        sent = sent + tx
    } else if bg > drop_ceil || qt == 0 {
        shed = bg / 4 + 6
        bg = max(0, bg - shed)
    } else {
        tx = min(qt, min(bg, grant / 2))
        qt = qt - tx
        bg = bg - tx
        sent = sent + tx
    }
}
if bg <= drop_ceil && sent >= band_cap {
    return sent + qt * 2 + bonus
} else if bg > drop_ceil || sent == 0 {
    return sent + (bg * lag_wt) / 10 + qt / 2
} else {
    return sent + qt / 3 + bonus / 2
}
";
        let py_sat = "\
def solve(quota0, backlog0, steps, band_cap, grant, min_quota, drop_ceil, lag_wt, bonus):
    qt, bg, sent = quota0, backlog0, 0
    for i in range(steps):
        arr = 12 + (bg + 11 * i) % 23
        qt = min(grant + qt, band_cap)
        bg += arr
        if bg >= min_quota and qt >= min_quota:
            tx = min(band_cap // 3, qt, bg)
            qt -= tx
            bg -= tx
            sent += tx
        elif qt == 0 or drop_ceil < bg:
            bg = max(bg - bg // 4 - 6, 0)
        else:
            tx = min(grant // 2, bg, qt)
            qt -= tx
            bg -= tx
            sent += tx
    if sent >= band_cap and bg <= drop_ceil:
        return bonus + sent + 2 * qt
    elif sent == 0 or bg > drop_ceil:
        return qt // 2 + (lag_wt * bg) // 10 + sent
    else:
        return bonus // 2 + qt // 3 + sent
";
        match prove_rust_python_equivalence(rust_sat, py_sat, &p9) {
            EgglogEquivVerdict::FormallyProved {
                syntactically_different_before_sat,
                ..
            } => assert!(syntactically_different_before_sat),
            other => panic!("expected formal proof for satellite_band_scheduler: {other:?}"),
        }

        // Fusion magnet balancer: `!(cl == 0)` vs `cl != 0`, `fl - min_flux / 2 - 4` vs `fl - (min_flux // 2 + 4)`
        let p8: Vec<String> = [
            "flux0", "coil0", "steps", "min_flux", "pulse_lim", "feed", "cycle_mod", "ring_cap",
        ]
        .into_iter()
        .map(String::from)
        .collect();
        let rust_fus = "
fl = flux0
cl = coil0
synced = 0
streak = 0
for i in 0..steps {
    cl = min(ring_cap * 3, cl + feed + (i % 6) * 5)
    phase = (i + fl) % cycle_mod
    if (phase == 0 || streak >= 2) && fl >= min_flux {
        tx = min(cl, pulse_lim + streak * 7)
        cl = cl - tx
        synced = synced + tx
        fl = max(0, fl - min_flux / 2 - 4)
        streak = streak + 1
    } else if fl < min_flux && !(cl == 0) {
        fl = min(ring_cap, fl + min_flux + 9)
        drip = min(cl, pulse_lim / 4)
        cl = cl - drip
        synced = synced + drip
        streak = 0
    } else {
        fl = min(ring_cap, fl + min_flux / 3 + 5)
        streak = 0
    }
}
if fl >= min_flux && cl <= pulse_lim {
    return synced * 2 + fl + streak * 9
} else if synced >= ring_cap || streak >= 2 {
    return synced + fl / 3 + cl / 4
} else {
    return synced + fl + cl / 5
}
";
        let py_fus = "\
def solve(flux0, coil0, steps, min_flux, pulse_lim, feed, cycle_mod, ring_cap):
    fl, cl, synced, streak = flux0, coil0, 0, 0
    for i in range(steps):
        cl = min(3 * ring_cap, cl + (i % 6) * 5 + feed)
        phase = (fl + i) % cycle_mod
        if fl >= min_flux and (streak >= 2 or phase == 0):
            tx = min(7 * streak + pulse_lim, cl)
            cl -= tx
            synced += tx
            fl = max(fl - (min_flux // 2 + 4), 0)
            streak += 1
        elif cl != 0 and fl < min_flux:
            fl = min(fl + 9 + min_flux, ring_cap)
            drip = min(pulse_lim // 4, cl)
            cl -= drip
            synced += drip
            streak = 0
        else:
            fl = min(5 + min_flux // 3 + fl, ring_cap)
            streak = 0
    if pulse_lim >= cl and fl >= min_flux:
        return fl + synced + synced + 9 * streak
    elif streak >= 2 or synced >= ring_cap:
        return cl // 4 + synced + fl // 3
    else:
        return cl // 5 + fl + synced
";
        match prove_rust_python_equivalence(rust_fus, py_fus, &p8) {
            EgglogEquivVerdict::FormallyProved {
                syntactically_different_before_sat,
                ..
            } => assert!(syntactically_different_before_sat),
            other => panic!("expected formal proof for fusion_magnet_balancer: {other:?}"),
        }
    }

    #[test]
    fn host_ip_leak_guard_blocks_paths_and_ips() {
        let clean = json!({"wave": "wave-e1", "formal_egraph_proofs": 32});
        assert!(assert_no_host_or_ip_leaks(&clean, &clean.to_string()).is_ok());
        for bad in [
            json!({"p": "/home/alice/model"}),
            json!({"p": "http://192.168.0.12:8080"}),
            json!({"p": "http://127.0.0.1:8080"}),
        ] {
            assert!(assert_no_host_or_ip_leaks(&bad, &bad.to_string()).is_err());
        }
    }
}
