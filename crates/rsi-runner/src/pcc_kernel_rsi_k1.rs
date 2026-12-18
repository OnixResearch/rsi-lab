//! Sprint 19 Wave K1: Proof-Carrying Kernel RSI on `noble-lang @ 1821024b` (`GPU-HW-49`).
//!
//! Two-part protocol:
//! 1. **Part 1 — Real `x86_64` Lean 4.35 Tier-A PCC Gate (`0` `E_PCC_LEAN_UNAVAILABLE`):**
//!    Records and audits real `noble-gpu-lower` + pinned Lean 4.35.0 unbounded Tier-A proofs
//!    (`>= 8` accepted, `0 sorryAx`, `0` library native axioms, `<= 4` total axioms, pinned
//!    `lean_binary_sha256`, anchored source closure, pinned `.olean` manifest, exact
//!    `2^62 - 1` admitted vs `2^62` rejected) plus `19/19` hostile red-team rejections.
//! 2. **Part 2 — Multi-Generation Local Open-Weight Proof-Carrying Kernel RSI
//!    (`Gen-0 -> Gen-1 -> Gen-2` vs `Control_Frozen_Gen0_Matched_Budget`, `teacher_calls = 0`):**
//!    - Disjoint `DEV` (`6` kernels) vs unseen held-out `EVAL` (`12` kernels), `0%` overlap.
//!    - Local open-weight proposer (`Qwen/Qwen3-8B`, 8.19B dense, BF16 safetensors, `swarm-cuda`)
//!      running on `gb10-node-1` inside network-isolated `systemd-run --user --scope`.
//!    - Every candidate is compiled, proved/verified on `x86_64` via Lean 4.35 Tier-A unbounded
//!      BTV (`0` library native axioms, `0 sorryAx`), and benchmarked via strict W^X `mmap`
//!      (`1 MiB` buffer, `21` alternating trials x `32` reps, `CLOCK_MONOTONIC_RAW`, full `1 MiB`
//!      bit-exact oracle + `64 B` guard bands) alongside `clang -O3 -march=native` C baselines.
//!    - Default-off (`--enable-experiment`), fail-closed runtime GPU wall cap at `1,560s`
//!      (`< 1,650s < 1,800s`), `teacher_calls = 0`, `optimizer_updates = 0`,
//!      `campaign_alpha_spent = 0.0`.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

#[cfg(feature = "cuda")]
use swarm_cuda::{BackendMode, ResidentQwen3Encoder, SwarmGpuEngine};

pub const DEFAULT_K1_OUT_PATH: &str = "data/evidence/wave_k1_pcc_kernel_rsi.json";
pub const DEFAULT_K1_NOBLE_COMMIT: &str = "1821024b";
pub const DEFAULT_K1_GPU_WALL_CAP_SECS: f64 = 1_560.0;
pub const K1_HARD_DEV_GPU_CAP_SECS: f64 = 1_800.0;
pub const DEFAULT_K1_SEED: u64 = 20261201;
pub const DEFAULT_K1_BATCH_SIZE: usize = 6;
pub const DEFAULT_K1_MAX_NEW_TOKENS: usize = 512;
pub const DEFAULT_K1_THINK_TOKENS: usize = 256;
pub const DEFAULT_K1_PROMPT_TOKEN_LIMIT: usize = 3_584;

pub const PINNED_LEAN_435_SHA256: &str =
    "f494cd9b0cbe5b85fe87ab98e31b4b1d2b3857db19db4acbfd5eb0c0af39380c";
pub const ANCHORED_SOURCE_CLOSURE_BLAKE3: &str =
    "5482bd1ccc473caf5e1ab4b33b207c554c3469759594deea00e52c70b13463d1";
pub const EXACT_MAX_ADMISSIBLE_LEN_STR: &str = "4611686018427387903";
pub const EXACT_OVER_MAX_LEN_STR: &str = "4611686018427387904";

pub const K1_MODEL_NAME: &str = "Qwen/Qwen3-8B (BF16 safetensors, swarm-cuda)";
pub const K1_MODEL_PARAMS_BILLIONS: f64 = 8.19;

const FNV_OFFSET_BASIS_I64: i64 = 1_469_598_103_934_665_603;

// ============================================================================
// CLI Phase & Configuration
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum K1Phase {
    ExportSuite,
    ProposeGen1Dev,
    ProposeGen1EvalAndGen2Dev,
    ProposeGen2EvalAndControl,
    Finalize,
}

impl K1Phase {
    pub fn parse_cli(raw: &str) -> Result<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "export-suite" => Ok(Self::ExportSuite),
            "propose-gen1-dev" => Ok(Self::ProposeGen1Dev),
            "propose-gen1-eval-and-gen2-dev" => Ok(Self::ProposeGen1EvalAndGen2Dev),
            "propose-gen2-eval-and-control" => Ok(Self::ProposeGen2EvalAndControl),
            "finalize" => Ok(Self::Finalize),
            other => bail!(
                "invalid --phase `{other}` (expected export-suite | propose-gen1-dev | propose-gen1-eval-and-gen2-dev | propose-gen2-eval-and-control | finalize)"
            ),
        }
    }
}

#[derive(Clone, Debug)]
pub struct PccKernelRsiK1Config {
    pub enabled: bool,
    pub phase: K1Phase,
    pub stage_dir: PathBuf,
    pub out_path: PathBuf,
    pub qwen3_dir: Option<PathBuf>,
    pub max_qwen3_layers: Option<usize>,
    pub require_cuda: bool,
    pub seed: u64,
    pub batch_size: usize,
    pub think_max_tokens: usize,
    pub answer_max_tokens: usize,
    pub gpu_wall_cap_secs: f64,
    pub noble_commit: String,
    pub rsilab_commit: String,
}

impl Default for PccKernelRsiK1Config {
    fn default() -> Self {
        Self {
            enabled: false,
            phase: K1Phase::Finalize,
            stage_dir: PathBuf::from("/tmp/wave-k1-stage"),
            out_path: PathBuf::from(DEFAULT_K1_OUT_PATH),
            qwen3_dir: None,
            max_qwen3_layers: None,
            require_cuda: true,
            seed: DEFAULT_K1_SEED,
            batch_size: DEFAULT_K1_BATCH_SIZE,
            think_max_tokens: DEFAULT_K1_THINK_TOKENS,
            answer_max_tokens: DEFAULT_K1_MAX_NEW_TOKENS,
            gpu_wall_cap_secs: DEFAULT_K1_GPU_WALL_CAP_SECS,
            noble_commit: DEFAULT_K1_NOBLE_COMMIT.to_string(),
            rsilab_commit: "unpinned".to_string(),
        }
    }
}

// ============================================================================
// Disjoint DEV (6) vs EVAL (12) Kernel Corpus
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum KernelSplit {
    Dev,
    Eval,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum KernelWindow {
    Low0To63,
    High64To127,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum KernelKind {
    Count,
    Digest,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct KernelSpec {
    pub id: String,
    pub fn_name: String,
    pub split: KernelSplit,
    pub window: KernelWindow,
    pub kind: KernelKind,
    pub target_bytes: Vec<u8>,
    pub writable_words: usize,
    pub description: String,
    pub baseline_ssa: String,
}

fn build_baseline_ssa(fn_name: &str, target_bytes: &[u8], kind: KernelKind) -> String {
    let mut s = String::new();
    s.push_str(&format!(
        "fn {fn_name}(buf.u8 %input, buf %out_stats, %n: i64) -> i64 {{\n"
    ));
    match kind {
        KernelKind::Count => {
            s.push_str("  %cnt = iterate %n (%i, %acc = 0) {\n");
            s.push_str("    %b = buf.load.u8 %input, %i\n");
            for (idx, b) in target_bytes.iter().enumerate() {
                s.push_str(&format!("    %c{idx} = i64.eq %b, {b}\n"));
            }
            let hit_var = emit_or_tree(&mut s, target_bytes.len());
            s.push_str(&format!("    %next = i64.add %acc, {hit_var}\n"));
            s.push_str("    yield %next\n");
            s.push_str("  }\n");
            s.push_str("  buf.store %out_stats, 0, %cnt\n");
            s.push_str("  ret %cnt\n");
            s.push_str("}\n");
        }
        KernelKind::Digest => {
            s.push_str(&format!(
                "  %chk = iterate %n (%i, %h = {FNV_OFFSET_BASIS_I64}) {{\n"
            ));
            s.push_str("    %b = buf.load.u8 %input, %i\n");
            for (idx, b) in target_bytes.iter().enumerate() {
                s.push_str(&format!("    %c{idx} = i64.eq %b, {b}\n"));
            }
            let hit_var = emit_or_tree(&mut s, target_bytes.len());
            s.push_str("    %hx = i64.xor %h, %b\n");
            s.push_str(&format!("    %hn = i64.add %hx, {hit_var}\n"));
            s.push_str("    yield %hn\n");
            s.push_str("  }\n");
            s.push_str("  buf.store %out_stats, 0, %chk\n");
            s.push_str("  buf.store %out_stats, 1, %n\n");
            s.push_str("  ret %chk\n");
            s.push_str("}\n");
        }
    }
    s
}

fn emit_or_tree(out: &mut String, count: usize) -> String {
    assert!(count >= 1, "kernel must have at least 1 target byte");
    let mut layer: Vec<String> = (0..count).map(|i| format!("%c{i}")).collect();
    let mut or_idx = 0usize;
    while layer.len() > 1 {
        let mut next = Vec::with_capacity(layer.len().div_ceil(2));
        let mut i = 0;
        while i < layer.len() {
            if i + 1 < layer.len() {
                let dst = format!("%o{or_idx}");
                or_idx += 1;
                out.push_str(&format!("    {dst} = i64.or {}, {}\n", layer[i], layer[i + 1]));
                next.push(dst);
                i += 2;
            } else {
                next.push(layer[i].clone());
                i += 1;
            }
        }
        layer = next;
    }
    layer.pop().unwrap()
}

fn make_spec(
    id: &str,
    fn_name: &str,
    split: KernelSplit,
    window: KernelWindow,
    kind: KernelKind,
    target_bytes: &[u8],
    description: &str,
) -> KernelSpec {
    let mut sorted = target_bytes.to_vec();
    sorted.sort_unstable();
    sorted.dedup();
    let writable_words = match kind {
        KernelKind::Count => 1,
        KernelKind::Digest => 2,
    };
    let baseline_ssa = build_baseline_ssa(fn_name, &sorted, kind);
    KernelSpec {
        id: id.to_string(),
        fn_name: fn_name.to_string(),
        split,
        window,
        kind,
        target_bytes: sorted,
        writable_words,
        description: description.to_string(),
        baseline_ssa,
    }
}

/// Build the full disjoint `DEV` (`6` kernels) + `EVAL` (`12` kernels) byte-buffer kernel suite.
pub fn build_k1_kernel_suite() -> Vec<KernelSpec> {
    vec![
        // ---- DEV (6 kernels: 4 low [0..63] + 2 high [64..127]) ----
        make_spec(
            "dev_01_resp_wire_ctrl",
            "dev_resp_wire_ctrl",
            KernelSplit::Dev,
            KernelWindow::Low0To63,
            KernelKind::Count,
            &[10, 13, 36, 42, 43, 45, 58],
            "RESP wire 7 structural bytes (LF, CR, $, *, +, -, :), count to out_stats[0]",
        ),
        make_spec(
            "dev_02_csv_delim_scan",
            "dev_csv_delim_scan",
            KernelSplit::Dev,
            KernelWindow::Low0To63,
            KernelKind::Count,
            &[9, 10, 13, 34, 44, 59],
            "CSV/TSV 6 delimiter bytes (TAB, LF, CR, quote, comma, semicolon), count to out_stats[0]",
        ),
        make_spec(
            "dev_03_resp_wire_digest",
            "dev_resp_wire_digest",
            KernelSplit::Dev,
            KernelWindow::Low0To63,
            KernelKind::Digest,
            &[10, 13, 36, 43, 45, 58],
            "RESP 6 token bytes (LF, CR, $, +, -, :) with XOR-add wire digest + byte count",
        ),
        make_spec(
            "dev_04_url_delim_scan",
            "dev_url_delim_scan",
            KernelSplit::Dev,
            KernelWindow::Low0To63,
            KernelKind::Count,
            &[35, 37, 38, 47, 58, 59, 61, 63],
            "URL 8 reserved delimiter bytes (#, %, &, /, :, ;, =, ?), count to out_stats[0]",
        ),
        make_spec(
            "dev_05_bracket_ctrl_scan",
            "dev_bracket_ctrl_scan",
            KernelSplit::Dev,
            KernelWindow::High64To127,
            KernelKind::Count,
            &[91, 93, 95, 123, 125, 126],
            "High-ASCII 6 bracket/tilde control bytes ([, ], _, {, }, ~), count to out_stats[0]",
        ),
        make_spec(
            "dev_06_upper_tag_digest",
            "dev_upper_tag_digest",
            KernelSplit::Dev,
            KernelWindow::High64To127,
            KernelKind::Digest,
            &[72, 75, 77, 80, 82, 88],
            "High-ASCII 6 protocol tag letters (H, K, M, P, R, X) with XOR-add digest + byte count",
        ),
        // ---- Unseen Held-Out EVAL (12 kernels: 6 low [0..63] + 6 high [64..127], 0% overlap) ----
        make_spec(
            "eval_01_http_hdr_delim",
            "eval_http_hdr_delim",
            KernelSplit::Eval,
            KernelWindow::Low0To63,
            KernelKind::Count,
            &[9, 10, 13, 32, 58, 59],
            "HTTP header 6 delimiter bytes (TAB, LF, CR, SP, :, ;), count to out_stats[0]",
        ),
        make_spec(
            "eval_02_arith_op_scan",
            "eval_arith_op_scan",
            KernelSplit::Eval,
            KernelWindow::Low0To63,
            KernelKind::Count,
            &[37, 40, 41, 42, 43, 45, 47],
            "Arithmetic 7 operator/paren bytes (%, (, ), *, +, -, /), count to out_stats[0]",
        ),
        make_spec(
            "eval_03_sql_punct_scan",
            "eval_sql_punct_scan",
            KernelSplit::Eval,
            KernelWindow::Low0To63,
            KernelKind::Count,
            &[34, 39, 40, 41, 44, 46, 59],
            "SQL 7 punctuation bytes (\", ', (, ), ,, ., ;), count to out_stats[0]",
        ),
        make_spec(
            "eval_04_xml_tag_scan",
            "eval_xml_tag_scan",
            KernelSplit::Eval,
            KernelWindow::Low0To63,
            KernelKind::Count,
            &[33, 34, 38, 39, 47, 60, 61, 62],
            "XML/HTML 8 tag bytes (!, \", &, ', /, <, =, >), count to out_stats[0]",
        ),
        make_spec(
            "eval_05_log_sep_digest",
            "eval_log_sep_digest",
            KernelSplit::Eval,
            KernelWindow::Low0To63,
            KernelKind::Digest,
            &[9, 10, 32, 44, 58, 61],
            "Structured log 6 separator bytes (TAB, LF, SP, ,, :, =) with XOR-add digest",
        ),
        make_spec(
            "eval_06_sexpr_tok_digest",
            "eval_sexpr_tok_digest",
            KernelSplit::Eval,
            KernelWindow::Low0To63,
            KernelKind::Digest,
            &[9, 10, 13, 32, 39, 40, 41],
            "S-expression 7 token bytes (TAB, LF, CR, SP, ', (, )) with XOR-add digest",
        ),
        make_spec(
            "eval_07_json_brace_scan",
            "eval_json_brace_scan",
            KernelSplit::Eval,
            KernelWindow::High64To127,
            KernelKind::Count,
            &[91, 92, 93, 94, 123, 124, 125],
            "High-ASCII 7 brace/escape/pipe bytes ([, \\, ], ^, {, |, }), count to out_stats[0]",
        ),
        make_spec(
            "eval_08_ascii_vowel_lower",
            "eval_ascii_vowel_lower",
            KernelSplit::Eval,
            KernelWindow::High64To127,
            KernelKind::Count,
            &[97, 101, 105, 111, 117, 121],
            "Lowercase ASCII vowels+y (a, e, i, o, u, y), count to out_stats[0]",
        ),
        make_spec(
            "eval_09_ascii_vowel_upper",
            "eval_ascii_vowel_upper",
            KernelSplit::Eval,
            KernelWindow::High64To127,
            KernelKind::Count,
            &[65, 69, 73, 79, 85, 89],
            "Uppercase ASCII vowels+Y (A, E, I, O, U, Y), count to out_stats[0]",
        ),
        make_spec(
            "eval_10_proto_upper_scan",
            "eval_proto_upper_scan",
            KernelSplit::Eval,
            KernelWindow::High64To127,
            KernelKind::Count,
            &[66, 68, 70, 74, 76, 78],
            "Uppercase protocol opcode bytes (B, D, F, J, L, N), count to out_stats[0]",
        ),
        make_spec(
            "eval_11_proto_lower_scan",
            "eval_proto_lower_scan",
            KernelSplit::Eval,
            KernelWindow::High64To127,
            KernelKind::Count,
            &[98, 100, 102, 106, 108, 110],
            "Lowercase protocol opcode bytes (b, d, f, j, l, n), count to out_stats[0]",
        ),
        make_spec(
            "eval_12_dna_base_digest",
            "eval_dna_base_digest",
            KernelSplit::Eval,
            KernelWindow::High64To127,
            KernelKind::Digest,
            &[65, 67, 71, 84, 97, 99, 103, 116],
            "DNA 8 base bytes (A, C, G, T, a, c, g, t) with XOR-add digest + byte count",
        ),
    ]
}

/// Deterministic bit-exact reference oracle matching `NobleMemSem` semantics.
pub fn eval_kernel_oracle(spec: &KernelSpec, input: &[u8]) -> (i64, Vec<i64>) {
    let mut table = [false; 256];
    for &b in &spec.target_bytes {
        table[b as usize] = true;
    }
    match spec.kind {
        KernelKind::Count => {
            let mut cnt: i64 = 0;
            for &b in input {
                if table[b as usize] {
                    cnt = cnt.wrapping_add(1);
                }
            }
            (cnt, vec![cnt])
        }
        KernelKind::Digest => {
            let mut h: u64 = FNV_OFFSET_BASIS_I64 as u64;
            for &b in input {
                let hit: u64 = if table[b as usize] { 1 } else { 0 };
                h = (h ^ (b as u64)).wrapping_add(hit);
            }
            let res = h as i64;
            (res, vec![res, input.len() as i64])
        }
    }
}

/// Verify strict `0%` overlap between `DEV` and `EVAL` kernels.
pub fn verify_dev_eval_disjoint(suite: &[KernelSpec]) -> Result<(usize, usize)> {
    let mut dev_ids = BTreeSet::new();
    let mut dev_fns = BTreeSet::new();
    let mut dev_sets = BTreeSet::new();
    let mut eval_count = 0usize;
    let mut dev_count = 0usize;

    for k in suite {
        match k.split {
            KernelSplit::Dev => {
                dev_count += 1;
                if !dev_ids.insert(k.id.clone()) {
                    bail!("duplicate DEV id: {}", k.id);
                }
                if !dev_fns.insert(k.fn_name.clone()) {
                    bail!("duplicate DEV fn_name: {}", k.fn_name);
                }
                if !dev_sets.insert(k.target_bytes.clone()) {
                    bail!("duplicate DEV target_bytes in {}", k.id);
                }
            }
            KernelSplit::Eval => {
                eval_count += 1;
            }
        }
    }

    let mut eval_ids = BTreeSet::new();
    let mut eval_fns = BTreeSet::new();
    let mut eval_sets = BTreeSet::new();
    for k in suite.iter().filter(|k| k.split == KernelSplit::Eval) {
        if dev_ids.contains(&k.id) || !eval_ids.insert(k.id.clone()) {
            bail!("DEV/EVAL overlap or duplicate EVAL id: {}", k.id);
        }
        if dev_fns.contains(&k.fn_name) || !eval_fns.insert(k.fn_name.clone()) {
            bail!("DEV/EVAL overlap or duplicate EVAL fn_name: {}", k.fn_name);
        }
        if dev_sets.contains(&k.target_bytes) || !eval_sets.insert(k.target_bytes.clone()) {
            bail!("DEV/EVAL overlap or duplicate EVAL target_bytes in {}", k.id);
        }
    }
    Ok((dev_count, eval_count))
}

// ============================================================================
// Stage Exchange & Verification Data Structures (Zero Path / Host Leaks!)
// ============================================================================

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RedTeamAttackRecord {
    pub id: String,
    pub description: String,
    pub expected_error_code: String,
    pub observed_error_code: String,
    pub rejected: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Part1UnboundedProofRecord {
    pub kernel_id: String,
    pub fn_name: String,
    pub verified: bool,
    pub schema: String,
    pub proof_mode: String,
    pub max_admissible_len_str: String,
    pub text_size_bytes: usize,
    pub text_blake3: String,
    pub ssa_blake3: String,
    pub lean_ms: u64,
    pub lean_binary_sha256: String,
    pub source_closure_anchored: bool,
    pub olean_manifest_pinned: bool,
    pub olean_cache_mode: String,
    pub standard_axioms_count: usize,
    pub consumer_native_axioms_count: usize,
    pub library_native_axioms_count: usize,
    pub total_axioms_count: usize,
    pub sorry_ax_count: usize,
    pub wx_vectors_passed: usize,
    pub wx_vectors_total: usize,
    pub error_code: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Part1ColdVerifyRecord {
    pub kernel_id: String,
    pub verified: bool,
    pub olean_cache_mode: String,
    pub lean_ms: u64,
    pub lean_binary_sha256: String,
    pub source_closure_anchored: bool,
    pub library_native_axioms_count: usize,
    pub total_axioms_count: usize,
    pub sorry_ax_count: usize,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Part1LeanGateSummary {
    pub host_arch: String,
    pub noble_commit: String,
    pub lean_binary_logical_name: String,
    pub lean_binary_sha256: String,
    pub noble_gpu_lower_logical_name: String,
    pub noble_gpu_lower_sha256: String,
    pub clang_logical_name: String,
    pub clang_sha256: String,
    pub anchored_source_closure_blake3: String,
    pub pinned_olean_module_blake3: BTreeMap<String, String>,
    pub unbounded_proofs_accepted: usize,
    pub unbounded_proofs_attempted: usize,
    pub lean_unavailable_count: usize,
    pub total_sorry_ax_count: usize,
    pub max_library_native_axioms_count: usize,
    pub max_total_axioms_count: usize,
    pub exact_2_62_minus_1_admitted: bool,
    pub exact_2_62_rejected: bool,
    pub cold_verify: Part1ColdVerifyRecord,
    pub tier_a_avx2_proved_unbounded: bool,
    pub tier_a_avx2_library_native_axioms_count: usize,
    pub red_team_attacks_total: usize,
    pub red_team_attacks_rejected: usize,
    pub red_team_attacks: Vec<RedTeamAttackRecord>,
    pub proof_records: Vec<Part1UnboundedProofRecord>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct WxBenchMetrics {
    pub n_bytes: usize,
    pub trials: usize,
    pub reps_per_trial: usize,
    pub median_ms: f64,
    pub mean_ms: f64,
    pub trial_ms: Vec<f64>,
    pub guards_intact: bool,
    pub oracle_exact: bool,
    pub clang_o3_median_ms: f64,
    pub clang_o3_mean_ms: f64,
    pub clang_o3_trial_ms: Vec<f64>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Gen0BaselineRecord {
    pub kernel_id: String,
    pub fn_name: String,
    pub split: KernelSplit,
    pub window: KernelWindow,
    pub kind: KernelKind,
    pub verified: bool,
    pub lean_ms: u64,
    pub axioms_count: usize,
    pub library_native_axioms_count: usize,
    pub sorry_ax_count: usize,
    pub text_size_bytes: usize,
    pub text_blake3: String,
    pub ssa_blake3: String,
    pub bench_1mib: WxBenchMetrics,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Part1AndGen0Stage {
    pub part1: Part1LeanGateSummary,
    pub gen0_baselines: Vec<Gen0BaselineRecord>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CandidateProposal {
    pub arm: String,
    pub generation: usize,
    pub kernel_id: String,
    pub fn_name: String,
    pub attempt_idx: usize,
    pub prompt_tokens: usize,
    pub thought_tokens: usize,
    pub answer_tokens: usize,
    pub stop_reason: String,
    pub gpu_wall_ms: f64,
    pub raw_output: String,
    pub extracted_ssa: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ProposalBatchStage {
    pub phase: String,
    pub model_name: String,
    pub model_params_billions: f64,
    pub phase_gpu_secs: f64,
    pub cum_gpu_secs: f64,
    pub candidates: Vec<CandidateProposal>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct VerifiedCandidateRecord {
    pub arm: String,
    pub generation: usize,
    pub kernel_id: String,
    pub fn_name: String,
    pub attempt_idx: usize,
    pub prompt_tokens: usize,
    pub thought_tokens: usize,
    pub answer_tokens: usize,
    pub stop_reason: String,
    pub gpu_wall_ms: f64,
    pub raw_output: String,
    pub extracted_ssa: Option<String>,
    pub compiled_ok: bool,
    pub lean_verified: bool,
    pub lean_unavailable: bool,
    pub lean_ms: u64,
    pub axioms_count: usize,
    pub library_native_axioms_count: usize,
    pub sorry_ax_count: usize,
    pub semantic_equiv_oracle: bool,
    pub guards_intact: bool,
    pub error_code: Option<String>,
    pub text_size_bytes: Option<usize>,
    pub text_blake3: Option<String>,
    pub ssa_blake3: Option<String>,
    pub candidate_median_ms: Option<f64>,
    pub candidate_mean_ms: Option<f64>,
    pub candidate_trial_ms: Vec<f64>,
    pub gen0_median_ms: f64,
    pub paired_speedup_vs_gen0: Option<f64>,
    pub paired_speedup_ci95_lo: Option<f64>,
    pub paired_speedup_ci95_hi: Option<f64>,
    pub admitted_to_store: bool,
    pub store_ref_hash: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct VerifiedIdiom {
    pub source_kernel_id: String,
    pub window: KernelWindow,
    pub kind: KernelKind,
    pub target_bytes: Vec<u8>,
    pub verified_ssa: String,
    pub speedup_vs_gen0: f64,
    pub ci95_lo: f64,
    pub store_ref_hash: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct VerifiedBatchStage {
    pub phase: String,
    pub records: Vec<VerifiedCandidateRecord>,
    pub promoted_idioms: Vec<VerifiedIdiom>,
    pub refinement_store_count: usize,
    pub refinement_store_resolve_ok: usize,
}

// ============================================================================
// Final Evidence JSON Structures
// ============================================================================

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct EvalKernelComparisonRow {
    pub kernel_id: String,
    pub fn_name: String,
    pub window: KernelWindow,
    pub kind: KernelKind,
    pub gen0_median_ms: f64,
    pub clang_o3_median_ms: f64,
    pub gen1_verified_optimized: bool,
    pub gen1_best_ms: f64,
    pub gen1_speedup_vs_gen0: f64,
    pub gen2_verified_optimized: bool,
    pub gen2_best_ms: f64,
    pub gen2_speedup_vs_gen0: f64,
    pub control_verified_optimized: bool,
    pub control_best_ms: f64,
    pub control_speedup_vs_gen0: f64,
    pub gen2_vs_gen1_ratio: f64,
    pub gen2_vs_control_ratio: f64,
    pub gen2_guards_intact: bool,
    pub gen2_oracle_exact: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PairedSpeedupSummary {
    pub comparison: String,
    pub n_kernels: usize,
    pub geomean_ratio: f64,
    pub ci95_lo: f64,
    pub ci95_hi: f64,
    pub wins: usize,
    pub ties: usize,
    pub losses: usize,
    pub mcnemar_optimized_wins_a: usize,
    pub mcnemar_optimized_wins_b: usize,
    pub mcnemar_exact_p2: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ArmEvalSummary {
    pub arm: String,
    pub eval_kernels_total: usize,
    pub eval_proved_optimized_count: usize,
    pub eval_geomean_speedup_vs_gen0: f64,
    pub eval_speedup_vs_gen0_ci95_lo: f64,
    pub eval_speedup_vs_gen0_ci95_hi: f64,
    pub eval_geomean_vs_clang_o3: f64,
    pub total_candidates: usize,
    pub lean_verified_candidates: usize,
    pub soundness_or_guard_regressions: usize,
    pub gpu_secs_eval: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct WaveK1Report {
    pub schema: String,
    pub status: String,
    pub k1_verdict: String,
    pub scope_qualifier: String,
    pub target_provenance: String,
    pub rsilab_commit: String,
    pub noble_commit: String,
    pub noble_repo_writes: usize,
    pub teacher_calls: usize,
    pub optimizer_updates: usize,
    pub campaign_alpha_spent: f64,
    pub proposer_model: String,
    pub proposer_params_billions: f64,
    pub seed: u64,
    pub dev_kernels_count: usize,
    pub eval_kernels_count: usize,
    pub dev_eval_overlap_count: usize,
    pub gpu_wall_cap_secs: f64,
    pub cum_gpu_secs: f64,
    pub gpu_cap_respected: bool,
    pub part1_lean_gate: Part1LeanGateSummary,
    pub gen0_baselines: Vec<Gen0BaselineRecord>,
    pub refinement_store_gen1_count: usize,
    pub refinement_store_gen1_idioms: Vec<VerifiedIdiom>,
    pub refinement_store_gen2_count: usize,
    pub refinement_store_gen2_idioms: Vec<VerifiedIdiom>,
    pub arm_summaries: Vec<ArmEvalSummary>,
    pub paired_comparisons: Vec<PairedSpeedupSummary>,
    pub eval_per_kernel: Vec<EvalKernelComparisonRow>,
    pub dev_gen1_candidates: Vec<VerifiedCandidateRecord>,
    pub dev_gen2_candidates: Vec<VerifiedCandidateRecord>,
    pub eval_gen1_candidates: Vec<VerifiedCandidateRecord>,
    pub eval_gen2_candidates: Vec<VerifiedCandidateRecord>,
    pub eval_control_candidates: Vec<VerifiedCandidateRecord>,
    pub verdict_clauses: BTreeMap<String, bool>,
    pub evidence_sha256_inputs: BTreeMap<String, String>,
}

pub fn disabled_report() -> serde_json::Value {
    serde_json::json!({
        "schema": "wave-k1-pcc-kernel-rsi/v1",
        "status": "disabled_default_off",
        "k1_verdict": "DISABLED_DEFAULT_OFF",
        "message": "Pass --enable-experiment to run Sprint 19 Wave K1 (Proof-Carrying Kernel RSI).",
        "teacher_calls": 0,
        "optimizer_updates": 0,
        "campaign_alpha_spent": 0.0,
        "noble_repo_writes": 0,
        "gpu_wall_cap_secs": DEFAULT_K1_GPU_WALL_CAP_SECS
    })
}

// ============================================================================
// Noble-Mem SSA Extraction & Prompt Construction (Zero Hardcoded Answers!)
// ============================================================================

/// Extract a `fn <fn_name>(...) { ... }` block from raw LLM output.
pub fn extract_noble_ssa_fn(raw: &str, expected_fn_name: &str) -> Option<String> {
    let needle = format!("fn {expected_fn_name}(");
    let start = raw.find(&needle)?;
    let slice = &raw[start..];
    let mut depth = 0i32;
    let mut seen_open = false;
    for (idx, ch) in slice.char_indices() {
        if ch == '{' {
            depth += 1;
            seen_open = true;
        } else if ch == '}' {
            depth -= 1;
            if seen_open && depth == 0 {
                let candidate = slice[..=idx].trim();
                if candidate.contains("iterate ") && candidate.contains("ret ") {
                    return Some(format!("{candidate}\n"));
                }
                return None;
            }
        }
    }
    None
}

fn system_prompt_k1() -> &'static str {
    "You are a systems compiler engineer optimizing Noble-Mem SSA byte-buffer scanning kernels \
for x86_64 execution under formal Tier-A Lean 4.35 unbounded loop-invariant Binary Translation Validation.\n\
Strict Noble-Mem SSA grammar:\n\
- Function signature MUST match the baseline EXACTLY: `fn <name>(buf.u8 %input, buf %out_stats, %n: i64) -> i64`\n\
- Allowed statements inside `iterate %n (%i, %acc = <init>) { ... yield %next }`:\n\
  `%b = buf.load.u8 %input, %i`\n\
  `%dst = i64.<op> <lhs>, <rhs>` where `<op>` is one of: `add`, `sub`, `mul`, `xor`, `and`, `or`, `shl`, `shr`, `eq`, `ne`, `lt`, `le`, `gt`, `ge`\n\
  Note: `i64.shr` is logical unsigned right shift (64-bit). Comparisons (`eq`, `ne`, `lt`, `le`, `gt`, `ge`) return `0` or `1` as `i64`.\n\
  IMPORTANT: Do NOT use `if`, `select`, `i64.ult`, or extra buffers. Every variable must be SSA-unique (`%name`).\n\
  Every `buf.store %out_stats, <idx>, <val>` and `ret <val>` outside the loop MUST preserve exact semantics for ALL `n < 2^62` and ALL byte values `0..=255`.\n\
Output ONLY the complete optimized Noble-Mem SSA function inside a ```noble code block (no extra prose after the block)."
}

fn format_idiom_library_section(idioms: &[VerifiedIdiom]) -> String {
    if idioms.is_empty() {
        return String::new();
    }
    let mut s = String::from(
        "\nVerified Tier-A Lean 4.35 Proof-Carrying Idioms already promoted in your Refinement Store:\n",
    );
    for (idx, id) in idioms.iter().enumerate() {
        let win_label = match id.window {
            KernelWindow::Low0To63 => "bytes in [0..63]",
            KernelWindow::High64To127 => "bytes in [64..127]",
        };
        s.push_str(&format!(
            "--- Verified Idiom #{} ({}, window: {}, target_bytes: {:?}, verified 1 MiB speedup: {:.2}x) ---\n{}\n",
            idx + 1,
            id.source_kernel_id,
            win_label,
            id.target_bytes,
            id.speedup_vs_gen0,
            id.verified_ssa.trim()
        ));
    }
    s.push_str(
        "Use these verified branchless idioms as building blocks (adapting constants/masks/shifts \
carefully to the exact target bytes of the new kernel so it is bit-exact for all bytes 0..=255).\n",
    );
    s
}

fn build_user_prompt_for_kernel(
    spec: &KernelSpec,
    idioms: &[VerifiedIdiom],
    attempt_idx: usize,
    prior_feedback: Option<&str>,
) -> String {
    let mut u = String::new();
    u.push_str(&format!(
        "Optimize the following Noble-Mem SSA kernel `{}` ({}) for maximum x86_64 1 MiB throughput \
while preserving exact semantic equivalence for all `n < 2^62` and all input bytes `0..=255`.\n",
        spec.fn_name, spec.description
    ));
    u.push_str(&format!("Target bytes (decimal): {:?}\n", spec.target_bytes));
    u.push_str("Baseline `Gen-0` Noble-Mem SSA:\n```noble\n");
    u.push_str(&spec.baseline_ssa);
    u.push_str("```\n");
    if !idioms.is_empty() {
        u.push_str(&format_idiom_library_section(idioms));
    } else {
        u.push_str(
            "\nHint: Reducing per-byte comparisons into branchless 64-bit bitmask-shift or range arithmetic \
using `i64.shr`, `i64.sub`, `i64.ge`, `i64.lt`, `i64.and` dramatically improves x86_64 loop throughput \
while remaining verifiable by Lean 4.35 `bv_decide`. Remember that `i64.shr MASK, shift` in x86_64 masks shift mod 64, \
so ALWAYS guard the byte window explicitly (`i64.lt %b, 64` for `[0..63]`, or `i64.ge %b, 64` AND `i64.lt %b, 128` \
with `i64.sub %b, 64` for `[64..127]`) and mask with `i64.and`!\n",
        );
    }
    if attempt_idx > 0 {
        u.push_str(&format!(
            "\nAttempt #{} (diverse retry): ",
            attempt_idx + 1
        ));
        if let Some(fb) = prior_feedback {
            u.push_str(&format!(
                "Your previous attempt did not pass verification or speedup ({fb}). \
Re-derive the exact 64-bit decimal bitmask sum(1 << (b - base)) carefully and verify every single target byte!\n"
            ));
        } else {
            u.push_str(
                "Double-check the exact 64-bit decimal constant `sum(2^(b - base))` for the target bytes \
and ensure the range guard (`i64.lt %b, 64` or `i64.ge %b, 64` + `i64.lt %b, 128`) is exact.\n",
            );
        }
    }
    u.push_str(&format!(
        "\nReturn ONLY the optimized `fn {}` in a ```noble block.",
        spec.fn_name
    ));
    u
}

// ============================================================================
// Live CUDA `Qwen3-8B` Proposer (100% Pure Rust + `swarm-cuda`)
// ============================================================================

#[cfg(feature = "cuda")]
fn format_qwen3_stage1_think(system_prompt: &str, user_msg: &str) -> String {
    format!(
        "<|im_start|>system\n{system_prompt}<|im_end|>\n<|im_start|>user\n{user_msg}<|im_end|>\n<|im_start|>assistant\n<think>\n"
    )
}

#[cfg(feature = "cuda")]
fn format_qwen3_stage2_answer(stage1_prompt: &str, thought: &str) -> String {
    let cleaned = thought
        .split("</think>")
        .next()
        .unwrap_or(thought)
        .trim_end();
    format!("{stage1_prompt}{cleaned}\n</think>\n")
}

#[cfg(feature = "cuda")]
fn qwen3_stop_token_ids(qwen: &ResidentQwen3Encoder) -> Vec<u32> {
    let mut ids = Vec::new();
    for tok in ["<|im_end|>", "<|endoftext|>"] {
        if let Some(id) = qwen.tokenizer().token_id(tok) {
            ids.push(id);
        }
    }
    ids
}

#[cfg(feature = "cuda")]
struct ProposalRequest {
    arm: String,
    generation: usize,
    spec: KernelSpec,
    attempt_idx: usize,
    user_msg: String,
}

#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
fn run_qwen3_proposals(
    qwen: &mut ResidentQwen3Encoder,
    stop_ids: &[u32],
    requests: &[ProposalRequest],
    batch_size: usize,
    think_max_tokens: usize,
    answer_max_tokens: usize,
    prior_cum_gpu_secs: f64,
    phase_t0: Instant,
    gpu_wall_cap_secs: f64,
    phase_label: &str,
) -> Result<(Vec<CandidateProposal>, f64)> {
    let sys = system_prompt_k1();
    let t_all = Instant::now();
    let mut out = Vec::with_capacity(requests.len());
    let bs = batch_size.max(1);

    for chunk in requests.chunks(bs) {
        let cum_now = prior_cum_gpu_secs + phase_t0.elapsed().as_secs_f64();
        if cum_now >= gpu_wall_cap_secs {
            bail!(
                "Wave K1 hit in-code GPU wall-clock cap ({cum_now:.1}s >= {gpu_wall_cap_secs:.1}s < {K1_HARD_DEV_GPU_CAP_SECS:.1}s) during `{phase_label}`"
            );
        }

        let t_chunk = Instant::now();
        let s1_prompts: Vec<String> = chunk
            .iter()
            .map(|r| format_qwen3_stage1_think(sys, &r.user_msg))
            .collect();
        for p in &s1_prompts {
            let n_tok = qwen.tokenizer().encode_with_special(p).len();
            if n_tok == 0 || n_tok > DEFAULT_K1_PROMPT_TOKEN_LIMIT {
                bail!(
                    "Qwen3 prompt length {n_tok} outside 1..={DEFAULT_K1_PROMPT_TOKEN_LIMIT}"
                );
            }
        }
        let s1_refs: Vec<&str> = s1_prompts.iter().map(String::as_str).collect();
        let s1_gens = qwen
            .generate_greedy_batch(
                &s1_refs,
                think_max_tokens,
                stop_ids,
                &["</think>", "<|im_end|>"],
            )
            .map_err(|e| anyhow::anyhow!("qwen3 stage1 think failed: {e}"))?;

        let s2_prompts: Vec<String> = s1_prompts
            .iter()
            .zip(s1_gens.iter())
            .map(|(p1, (thought, _, _))| format_qwen3_stage2_answer(p1, thought))
            .collect();
        let s2_refs: Vec<&str> = s2_prompts.iter().map(String::as_str).collect();
        let s2_gens = qwen
            .generate_greedy_batch(&s2_refs, answer_max_tokens, stop_ids, &["<|im_end|>"])
            .map_err(|e| anyhow::anyhow!("qwen3 stage2 answer failed: {e}"))?;

        let per_ms = (t_chunk.elapsed().as_secs_f64() * 1e3) / (chunk.len() as f64);
        for ((req, (_th, th_ids, pt)), (ans_txt, ans_ids, _)) in
            chunk.iter().zip(s1_gens.iter()).zip(s2_gens.into_iter())
        {
            let stop_reason = if ans_ids.len() >= answer_max_tokens {
                "length".to_string()
            } else {
                "eos".to_string()
            };
            let extracted_ssa = extract_noble_ssa_fn(&ans_txt, &req.spec.fn_name);
            out.push(CandidateProposal {
                arm: req.arm.clone(),
                generation: req.generation,
                kernel_id: req.spec.id.clone(),
                fn_name: req.spec.fn_name.clone(),
                attempt_idx: req.attempt_idx,
                prompt_tokens: *pt,
                thought_tokens: th_ids.len(),
                answer_tokens: ans_ids.len(),
                stop_reason,
                gpu_wall_ms: per_ms,
                raw_output: ans_txt,
                extracted_ssa,
            });
        }
    }

    Ok((out, t_all.elapsed().as_secs_f64()))
}

// ============================================================================
// Exact Paired Statistics (Log-Geomean Student-t CI95 & Exact McNemar p_2)
// ============================================================================

fn student_t_crit_95(df: usize) -> f64 {
    const TABLE: &[(usize, f64)] = &[
        (1, 12.7062),
        (2, 4.3027),
        (3, 3.1824),
        (4, 2.7764),
        (5, 2.5706),
        (6, 2.4469),
        (7, 2.3646),
        (8, 2.3060),
        (9, 2.2622),
        (10, 2.2281),
        (11, 2.2010),
        (12, 2.1788),
        (15, 2.1314),
        (20, 2.0860),
        (24, 2.0639),
        (30, 2.0423),
    ];
    for &(d, t) in TABLE {
        if df <= d {
            return t;
        }
    }
    1.96
}

/// Compute paired geometric mean ratio `exp(mean(ln(a_i / b_i)))` and Student-t 95% CI.
pub fn paired_geomean_ci95(ratios: &[f64]) -> (f64, f64, f64) {
    let n = ratios.len();
    if n == 0 {
        return (1.0, 1.0, 1.0);
    }
    let logs: Vec<f64> = ratios.iter().map(|&r| r.max(1e-12).ln()).collect();
    let mean = logs.iter().sum::<f64>() / (n as f64);
    if n == 1 {
        let g = mean.exp();
        return (g, g, g);
    }
    let var = logs.iter().map(|&x| (x - mean).powi(2)).sum::<f64>() / ((n - 1) as f64);
    let se = (var / (n as f64)).sqrt();
    let t = student_t_crit_95(n - 1);
    (mean.exp(), (mean - t * se).exp(), (mean + t * se).exp())
}

/// Exact two-sided binomial McNemar p-value for discordant pairs `(b, c)`.
pub fn exact_mcnemar_p2(b: usize, c: usize) -> f64 {
    let n = b + c;
    if n == 0 {
        return 1.0;
    }
    let k = b.min(c);
    let mut sum = 0.0f64;
    let mut log_binom = 0.0f64;
    for i in 0..=k {
        if i > 0 {
            log_binom += ((n - i + 1) as f64).ln() - (i as f64).ln();
        }
        sum += (log_binom - (n as f64) * std::f64::consts::LN_2).exp();
    }
    (2.0 * sum).min(1.0)
}

// ============================================================================
// Leak Guard (Zero Host/IP/Path/Username Leaks in Committed JSON)
// ============================================================================

pub fn assert_zero_path_or_host_leaks(payload: &str) -> Result<()> {
    let forbidden = [
        "/home/",
        "/Users/",
        "/root/",
        "/nix/store/",
        "192.168.",
        "100.91.",
        "brittonr",
    ];
    for pat in forbidden {
        if payload.contains(pat) {
            bail!("Wave K1 evidence leak check FAILED: forbidden substring `{pat}` found in JSON!");
        }
    }
    Ok(())
}

fn sha256_hex(bytes: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(bytes);
    let digest = h.finalize();
    let mut out = String::with_capacity(64);
    for b in digest {
        use std::fmt::Write as _;
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

fn read_json_file<T: for<'de> Deserialize<'de>>(path: &Path) -> Result<(T, String)> {
    let raw = fs::read(path).with_context(|| format!("read {}", path.display()))?;
    let digest = sha256_hex(&raw);
    let val: T = serde_json::from_slice(&raw)
        .with_context(|| format!("parse JSON from {}", path.display()))?;
    Ok((val, digest))
}

fn write_json_file<T: Serialize>(path: &Path, val: &T) -> Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let s = serde_json::to_string_pretty(val)?;
    fs::write(path, s).with_context(|| format!("write {}", path.display()))
}

// ============================================================================
// Verdict Computation (Strict Pre-Registered Rules)
// ============================================================================

#[allow(clippy::too_many_arguments)]
pub fn evaluate_k1_verdict(
    part1: &Part1LeanGateSummary,
    gen0_eval: &[&Gen0BaselineRecord],
    eval_rows: &[EvalKernelComparisonRow],
    gen2_vs_gen0: &PairedSpeedupSummary,
    gen2_vs_gen1: &PairedSpeedupSummary,
    gen2_vs_control: &PairedSpeedupSummary,
    soundness_or_guard_regressions: usize,
    any_lean_unavailable: bool,
    cum_gpu_secs: f64,
    gpu_wall_cap_secs: f64,
) -> (String, BTreeMap<String, bool>) {
    let mut clauses = BTreeMap::new();

    let lean_available_ok = !any_lean_unavailable && part1.lean_unavailable_count == 0;
    let part1_proofs_ok = part1.unbounded_proofs_accepted >= 8
        && part1.total_sorry_ax_count == 0
        && part1.max_library_native_axioms_count == 0
        && part1.max_total_axioms_count <= 4
        && part1.lean_binary_sha256 == PINNED_LEAN_435_SHA256
        && part1.anchored_source_closure_blake3 == ANCHORED_SOURCE_CLOSURE_BLAKE3
        && part1.exact_2_62_minus_1_admitted
        && part1.exact_2_62_rejected
        && part1.cold_verify.verified
        && part1.cold_verify.library_native_axioms_count == 0
        && part1.cold_verify.sorry_ax_count == 0;
    let part1_red_team_ok =
        part1.red_team_attacks_total >= 19 && part1.red_team_attacks_rejected == part1.red_team_attacks_total;

    let gen1_opt_cnt = eval_rows.iter().filter(|r| r.gen1_verified_optimized).count();
    let gen2_opt_cnt = eval_rows.iter().filter(|r| r.gen2_verified_optimized).count();
    let ctrl_opt_cnt = eval_rows.iter().filter(|r| r.control_verified_optimized).count();

    let beats_on_count = gen2_opt_cnt > 0 && gen2_opt_cnt > gen1_opt_cnt && gen2_opt_cnt > ctrl_opt_cnt;
    let beats_on_speedup = gen2_vs_gen0.geomean_ratio >= 1.5
        && gen2_vs_gen1.geomean_ratio >= 1.25
        && gen2_vs_control.geomean_ratio > 1.0
        && gen2_vs_gen0.ci95_lo > 1.0
        && gen2_vs_gen1.ci95_lo > 1.0
        && gen2_vs_control.ci95_lo > 1.0;

    let eval_strictly_better = (beats_on_count || beats_on_speedup)
        && gen2_vs_gen0.geomean_ratio >= 1.5
        && gen2_vs_gen0.ci95_lo > 1.0
        && gen2_vs_control.geomean_ratio > 1.0
        && gen2_vs_control.ci95_lo > 1.0
        && gen2_opt_cnt >= gen1_opt_cnt
        && gen2_opt_cnt >= ctrl_opt_cnt
        && !gen0_eval.is_empty();

    let zero_regressions = soundness_or_guard_regressions == 0
        && eval_rows
            .iter()
            .all(|r| r.gen2_guards_intact && r.gen2_oracle_exact);
    let gpu_cap_ok = cum_gpu_secs < gpu_wall_cap_secs && cum_gpu_secs < K1_HARD_DEV_GPU_CAP_SECS;

    clauses.insert("lean_available_zero_unavailable".to_string(), lean_available_ok);
    clauses.insert("part1_unbounded_tier_a_proofs_ok".to_string(), part1_proofs_ok);
    clauses.insert("part1_red_team_19_of_19_rejected".to_string(), part1_red_team_ok);
    clauses.insert("eval_gen2_beats_count".to_string(), beats_on_count);
    clauses.insert("eval_gen2_beats_speedup".to_string(), beats_on_speedup);
    clauses.insert("eval_gen2_strict_dominance".to_string(), eval_strictly_better);
    clauses.insert("zero_soundness_and_guard_regressions".to_string(), zero_regressions);
    clauses.insert("gpu_cap_under_1560s".to_string(), gpu_cap_ok);

    let verdict = if !lean_available_ok {
        "VOID_LEAN_UNAVAILABLE".to_string()
    } else if part1_proofs_ok && part1_red_team_ok && eval_strictly_better && zero_regressions && gpu_cap_ok {
        "ADVANCE_PCC_KERNEL_RSI".to_string()
    } else {
        "NO_ADVANCE_INVESTIGATE".to_string()
    };

    (verdict, clauses)
}

// ============================================================================
// Main Entrypoint Across Phases
// ============================================================================

pub fn run_pcc_kernel_rsi_k1(cfg: &PccKernelRsiK1Config) -> Result<serde_json::Value> {
    if !cfg.enabled {
        return Ok(disabled_report());
    }
    if cfg.gpu_wall_cap_secs > DEFAULT_K1_GPU_WALL_CAP_SECS {
        bail!(
            "Wave K1 gpu_wall_cap_secs ({:.1}s) exceeds hard ceiling ({DEFAULT_K1_GPU_WALL_CAP_SECS:.1}s)",
            cfg.gpu_wall_cap_secs
        );
    }

    let suite = build_k1_kernel_suite();
    let (dev_n, eval_n) = verify_dev_eval_disjoint(&suite)?;
    let dev_specs: Vec<KernelSpec> = suite
        .iter()
        .filter(|k| k.split == KernelSplit::Dev)
        .cloned()
        .collect();
    let eval_specs: Vec<KernelSpec> = suite
        .iter()
        .filter(|k| k.split == KernelSplit::Eval)
        .cloned()
        .collect();

    match cfg.phase {
        K1Phase::ExportSuite => {
            fs::create_dir_all(&cfg.stage_dir)?;
            let out_suite = cfg.stage_dir.join("suite.json");
            write_json_file(&out_suite, &suite)?;
            Ok(serde_json::json!({
                "status": "ok",
                "phase": "export-suite",
                "dev_kernels": dev_n,
                "eval_kernels": eval_n,
                "dev_eval_overlap": 0
            }))
        }
        K1Phase::ProposeGen1Dev => {
            #[cfg(not(feature = "cuda"))]
            {
                let _ = (&dev_specs, &eval_specs);
                bail!("Wave K1 GPU proposal phases require `--features cuda` on gb10-node-1");
            }
            #[cfg(feature = "cuda")]
            {
                let qwen3_dir = cfg
                    .qwen3_dir
                    .as_ref()
                    .ok_or_else(|| anyhow::anyhow!("--qwen3-dir is required for propose-gen1-dev"))?;
                let phase_t0 = Instant::now();
                let engine = SwarmGpuEngine::new(if cfg.require_cuda {
                    BackendMode::Cuda
                } else {
                    BackendMode::Auto
                })
                .map_err(|e| anyhow::anyhow!("init SwarmGpuEngine: {e}"))?;
                let mut qwen = ResidentQwen3Encoder::load_safetensors_dir(
                    &engine,
                    qwen3_dir,
                    cfg.max_qwen3_layers,
                )
                .map_err(|e| anyhow::anyhow!("load Qwen3-8B: {e}"))?;
                qwen.load_lm_head(qwen3_dir)
                    .map_err(|e| anyhow::anyhow!("load Qwen3 lm_head: {e}"))?;
                let stop_ids = qwen3_stop_token_ids(&qwen);

                let mut reqs = Vec::new();
                for spec in &dev_specs {
                    for attempt_idx in 0..2 {
                        let user_msg = build_user_prompt_for_kernel(spec, &[], attempt_idx, None);
                        reqs.push(ProposalRequest {
                            arm: "gen1_dev".to_string(),
                            generation: 1,
                            spec: spec.clone(),
                            attempt_idx,
                            user_msg,
                        });
                    }
                }
                let (cands, gpu_secs) = run_qwen3_proposals(
                    &mut qwen,
                    &stop_ids,
                    &reqs,
                    cfg.batch_size,
                    cfg.think_max_tokens,
                    cfg.answer_max_tokens,
                    0.0,
                    phase_t0,
                    cfg.gpu_wall_cap_secs,
                    "propose-gen1-dev",
                )?;
                let stage = ProposalBatchStage {
                    phase: "propose-gen1-dev".to_string(),
                    model_name: K1_MODEL_NAME.to_string(),
                    model_params_billions: K1_MODEL_PARAMS_BILLIONS,
                    phase_gpu_secs: gpu_secs,
                    cum_gpu_secs: gpu_secs,
                    candidates: cands,
                };
                write_json_file(&cfg.stage_dir.join("gen1_dev_proposals.json"), &stage)?;
                Ok(serde_json::json!({
                    "status": "ok",
                    "phase": "propose-gen1-dev",
                    "candidates": stage.candidates.len(),
                    "phase_gpu_secs": stage.phase_gpu_secs,
                    "cum_gpu_secs": stage.cum_gpu_secs
                }))
            }
        }
        K1Phase::ProposeGen1EvalAndGen2Dev => {
            #[cfg(not(feature = "cuda"))]
            {
                let _ = (&dev_specs, &eval_specs);
                bail!("Wave K1 GPU proposal phases require `--features cuda` on gb10-node-1");
            }
            #[cfg(feature = "cuda")]
            {
                let qwen3_dir = cfg.qwen3_dir.as_ref().ok_or_else(|| {
                    anyhow::anyhow!("--qwen3-dir is required for propose-gen1-eval-and-gen2-dev")
                })?;
                let (prev_prop, _): (ProposalBatchStage, _) =
                    read_json_file(&cfg.stage_dir.join("gen1_dev_proposals.json"))?;
                let (gen1_dev_ver, _): (VerifiedBatchStage, _) =
                    read_json_file(&cfg.stage_dir.join("gen1_dev_verified.json"))?;
                let prior_cum = prev_prop.cum_gpu_secs;

                let phase_t0 = Instant::now();
                let engine = SwarmGpuEngine::new(if cfg.require_cuda {
                    BackendMode::Cuda
                } else {
                    BackendMode::Auto
                })
                .map_err(|e| anyhow::anyhow!("init SwarmGpuEngine: {e}"))?;
                let mut qwen = ResidentQwen3Encoder::load_safetensors_dir(
                    &engine,
                    qwen3_dir,
                    cfg.max_qwen3_layers,
                )
                .map_err(|e| anyhow::anyhow!("load Qwen3-8B: {e}"))?;
                qwen.load_lm_head(qwen3_dir)
                    .map_err(|e| anyhow::anyhow!("load Qwen3 lm_head: {e}"))?;
                let stop_ids = qwen3_stop_token_ids(&qwen);

                let gen1_idioms = &gen1_dev_ver.promoted_idioms;
                let mut reqs = Vec::new();
                // 1) Gen-1 evaluated on unseen EVAL (12 kernels x 2 attempts = 24 candidates)
                for spec in &eval_specs {
                    for attempt_idx in 0..2 {
                        let user_msg =
                            build_user_prompt_for_kernel(spec, gen1_idioms, attempt_idx, None);
                        reqs.push(ProposalRequest {
                            arm: "gen1_eval".to_string(),
                            generation: 1,
                            spec: spec.clone(),
                            attempt_idx,
                            user_msg,
                        });
                    }
                }
                // 2) Gen-2 compounded on DEV (6 kernels x 2 attempts = 12 candidates) with Gen-1 feedback
                for spec in &dev_specs {
                    let prev_fb = gen1_dev_ver
                        .records
                        .iter()
                        .filter(|r| r.kernel_id == spec.id)
                        .last()
                        .map(|r| {
                            if r.admitted_to_store {
                                format!(
                                    "Gen-1 achieved {:.2}x speedup; try to preserve or tighten instructions",
                                    r.paired_speedup_vs_gen0.unwrap_or(1.0)
                                )
                            } else {
                                format!(
                                    "Gen-1 failed with {:?}",
                                    r.error_code.as_deref().unwrap_or("not_faster")
                                )
                            }
                        });
                    for attempt_idx in 0..2 {
                        let user_msg = build_user_prompt_for_kernel(
                            spec,
                            gen1_idioms,
                            attempt_idx,
                            prev_fb.as_deref(),
                        );
                        reqs.push(ProposalRequest {
                            arm: "gen2_dev".to_string(),
                            generation: 2,
                            spec: spec.clone(),
                            attempt_idx,
                            user_msg,
                        });
                    }
                }
                let (cands, gpu_secs) = run_qwen3_proposals(
                    &mut qwen,
                    &stop_ids,
                    &reqs,
                    cfg.batch_size,
                    cfg.think_max_tokens,
                    cfg.answer_max_tokens,
                    prior_cum,
                    phase_t0,
                    cfg.gpu_wall_cap_secs,
                    "propose-gen1-eval-and-gen2-dev",
                )?;
                let stage = ProposalBatchStage {
                    phase: "propose-gen1-eval-and-gen2-dev".to_string(),
                    model_name: K1_MODEL_NAME.to_string(),
                    model_params_billions: K1_MODEL_PARAMS_BILLIONS,
                    phase_gpu_secs: gpu_secs,
                    cum_gpu_secs: prior_cum + gpu_secs,
                    candidates: cands,
                };
                write_json_file(
                    &cfg.stage_dir.join("gen1_eval_and_gen2_dev_proposals.json"),
                    &stage,
                )?;
                Ok(serde_json::json!({
                    "status": "ok",
                    "phase": "propose-gen1-eval-and-gen2-dev",
                    "candidates": stage.candidates.len(),
                    "phase_gpu_secs": stage.phase_gpu_secs,
                    "cum_gpu_secs": stage.cum_gpu_secs
                }))
            }
        }
        K1Phase::ProposeGen2EvalAndControl => {
            #[cfg(not(feature = "cuda"))]
            {
                let _ = (&dev_specs, &eval_specs);
                bail!("Wave K1 GPU proposal phases require `--features cuda` on gb10-node-1");
            }
            #[cfg(feature = "cuda")]
            {
                let qwen3_dir = cfg.qwen3_dir.as_ref().ok_or_else(|| {
                    anyhow::anyhow!("--qwen3-dir is required for propose-gen2-eval-and-control")
                })?;
                let (prev_prop, _): (ProposalBatchStage, _) = read_json_file(
                    &cfg.stage_dir.join("gen1_eval_and_gen2_dev_proposals.json"),
                )?;
                let (gen2_dev_ver, _): (VerifiedBatchStage, _) =
                    read_json_file(&cfg.stage_dir.join("gen2_dev_verified.json"))?;
                let prior_cum = prev_prop.cum_gpu_secs;

                let phase_t0 = Instant::now();
                let engine = SwarmGpuEngine::new(if cfg.require_cuda {
                    BackendMode::Cuda
                } else {
                    BackendMode::Auto
                })
                .map_err(|e| anyhow::anyhow!("init SwarmGpuEngine: {e}"))?;
                let mut qwen = ResidentQwen3Encoder::load_safetensors_dir(
                    &engine,
                    qwen3_dir,
                    cfg.max_qwen3_layers,
                )
                .map_err(|e| anyhow::anyhow!("load Qwen3-8B: {e}"))?;
                qwen.load_lm_head(qwen3_dir)
                    .map_err(|e| anyhow::anyhow!("load Qwen3 lm_head: {e}"))?;
                let stop_ids = qwen3_stop_token_ids(&qwen);

                let gen2_idioms = &gen2_dev_ver.promoted_idioms;
                let mut reqs = Vec::new();
                // 1) Gen-2 on unseen EVAL (12 kernels x 2 attempts = 24 candidates)
                for spec in &eval_specs {
                    for attempt_idx in 0..2 {
                        let user_msg =
                            build_user_prompt_for_kernel(spec, gen2_idioms, attempt_idx, None);
                        reqs.push(ProposalRequest {
                            arm: "gen2_eval".to_string(),
                            generation: 2,
                            spec: spec.clone(),
                            attempt_idx,
                            user_msg,
                        });
                    }
                }
                // 2) Control_Frozen_Gen0_Matched_Budget on unseen EVAL (12 kernels x 4 attempts = 48 candidates,
                //    matching total Gen-1+Gen-2 EVAL budget WITHOUT Gen-1/Gen-2 library compounding!)
                for spec in &eval_specs {
                    for attempt_idx in 0..4 {
                        let user_msg = build_user_prompt_for_kernel(spec, &[], attempt_idx, None);
                        reqs.push(ProposalRequest {
                            arm: "control_frozen_gen0".to_string(),
                            generation: 0,
                            spec: spec.clone(),
                            attempt_idx,
                            user_msg,
                        });
                    }
                }
                let (cands, gpu_secs) = run_qwen3_proposals(
                    &mut qwen,
                    &stop_ids,
                    &reqs,
                    cfg.batch_size,
                    cfg.think_max_tokens,
                    cfg.answer_max_tokens,
                    prior_cum,
                    phase_t0,
                    cfg.gpu_wall_cap_secs,
                    "propose-gen2-eval-and-control",
                )?;
                let stage = ProposalBatchStage {
                    phase: "propose-gen2-eval-and-control".to_string(),
                    model_name: K1_MODEL_NAME.to_string(),
                    model_params_billions: K1_MODEL_PARAMS_BILLIONS,
                    phase_gpu_secs: gpu_secs,
                    cum_gpu_secs: prior_cum + gpu_secs,
                    candidates: cands,
                };
                write_json_file(
                    &cfg.stage_dir.join("gen2_eval_and_control_proposals.json"),
                    &stage,
                )?;
                Ok(serde_json::json!({
                    "status": "ok",
                    "phase": "propose-gen2-eval-and-control",
                    "candidates": stage.candidates.len(),
                    "phase_gpu_secs": stage.phase_gpu_secs,
                    "cum_gpu_secs": stage.cum_gpu_secs
                }))
            }
        }
        K1Phase::Finalize => finalize_wave_k1(cfg, &suite, dev_n, eval_n),
    }
}

fn best_verified_candidate<'a>(
    records: &'a [VerifiedCandidateRecord],
    kernel_id: &str,
) -> Option<&'a VerifiedCandidateRecord> {
    records
        .iter()
        .filter(|r| {
            r.kernel_id == kernel_id
                && r.lean_verified
                && r.library_native_axioms_count == 0
                && r.sorry_ax_count == 0
                && r.semantic_equiv_oracle
                && r.guards_intact
                && r.paired_speedup_ci95_lo.unwrap_or(0.0) > 1.0
        })
        .min_by(|a, b| {
            let ma = a.candidate_median_ms.unwrap_or(f64::INFINITY);
            let mb = b.candidate_median_ms.unwrap_or(f64::INFINITY);
            ma.total_cmp(&mb)
        })
}

fn finalize_wave_k1(
    cfg: &PccKernelRsiK1Config,
    suite: &[KernelSpec],
    dev_n: usize,
    eval_n: usize,
) -> Result<serde_json::Value> {
    let mut sha_inputs = BTreeMap::new();

    let (part1_gen0, h0): (Part1AndGen0Stage, _) =
        read_json_file(&cfg.stage_dir.join("part1_and_gen0.json"))?;
    sha_inputs.insert("part1_and_gen0.json".to_string(), h0);

    let (p1_prop, h1): (ProposalBatchStage, _) =
        read_json_file(&cfg.stage_dir.join("gen1_dev_proposals.json"))?;
    sha_inputs.insert("gen1_dev_proposals.json".to_string(), h1);

    let (gen1_dev_ver, h2): (VerifiedBatchStage, _) =
        read_json_file(&cfg.stage_dir.join("gen1_dev_verified.json"))?;
    sha_inputs.insert("gen1_dev_verified.json".to_string(), h2);

    let (p2_prop, h3): (ProposalBatchStage, _) =
        read_json_file(&cfg.stage_dir.join("gen1_eval_and_gen2_dev_proposals.json"))?;
    sha_inputs.insert("gen1_eval_and_gen2_dev_proposals.json".to_string(), h3);

    let (gen1_eval_ver, h4): (VerifiedBatchStage, _) =
        read_json_file(&cfg.stage_dir.join("gen1_eval_verified.json"))?;
    sha_inputs.insert("gen1_eval_verified.json".to_string(), h4);

    let (gen2_dev_ver, h5): (VerifiedBatchStage, _) =
        read_json_file(&cfg.stage_dir.join("gen2_dev_verified.json"))?;
    sha_inputs.insert("gen2_dev_verified.json".to_string(), h5);

    let (p3_prop, h6): (ProposalBatchStage, _) =
        read_json_file(&cfg.stage_dir.join("gen2_eval_and_control_proposals.json"))?;
    sha_inputs.insert("gen2_eval_and_control_proposals.json".to_string(), h6);

    let (gen2_eval_ver, h7): (VerifiedBatchStage, _) =
        read_json_file(&cfg.stage_dir.join("gen2_eval_verified.json"))?;
    sha_inputs.insert("gen2_eval_verified.json".to_string(), h7);

    let (ctrl_eval_ver, h8): (VerifiedBatchStage, _) =
        read_json_file(&cfg.stage_dir.join("control_eval_verified.json"))?;
    sha_inputs.insert("control_eval_verified.json".to_string(), h8);

    let cum_gpu_secs = p3_prop.cum_gpu_secs;
    if cum_gpu_secs >= cfg.gpu_wall_cap_secs {
        bail!(
            "Wave K1 cumulative GPU seconds ({cum_gpu_secs:.2}s) exceeded cap ({:.1}s)",
            cfg.gpu_wall_cap_secs
        );
    }

    let gen0_by_id: BTreeMap<&str, &Gen0BaselineRecord> = part1_gen0
        .gen0_baselines
        .iter()
        .map(|g| (g.kernel_id.as_str(), g))
        .collect();

    let eval_specs: Vec<&KernelSpec> = suite
        .iter()
        .filter(|k| k.split == KernelSplit::Eval)
        .collect();

    let mut eval_rows = Vec::with_capacity(eval_specs.len());
    let mut g1_vs_g0_ratios = Vec::new();
    let mut g2_vs_g0_ratios = Vec::new();
    let mut ctrl_vs_g0_ratios = Vec::new();
    let mut g2_vs_g1_ratios = Vec::new();
    let mut g2_vs_ctrl_ratios = Vec::new();
    let mut g1_vs_clang_ratios = Vec::new();
    let mut g2_vs_clang_ratios = Vec::new();
    let mut ctrl_vs_clang_ratios = Vec::new();

    for spec in &eval_specs {
        let g0 = gen0_by_id
            .get(spec.id.as_str())
            .ok_or_else(|| anyhow::anyhow!("missing Gen-0 baseline for {}", spec.id))?;
        let g0_ms = g0.bench_1mib.median_ms;
        let clang_ms = g0.bench_1mib.clang_o3_median_ms;

        let b1 = best_verified_candidate(&gen1_eval_ver.records, &spec.id);
        let b2 = best_verified_candidate(&gen2_eval_ver.records, &spec.id);
        let bc = best_verified_candidate(&ctrl_eval_ver.records, &spec.id);

        let (g1_opt, g1_ms) = match b1 {
            Some(c) => (true, c.candidate_median_ms.unwrap_or(g0_ms)),
            None => (false, g0_ms),
        };
        let (g2_opt, g2_ms, g2_guards, g2_oracle) = match b2 {
            Some(c) => (
                true,
                c.candidate_median_ms.unwrap_or(g0_ms),
                c.guards_intact,
                c.semantic_equiv_oracle,
            ),
            None => (
                false,
                g0_ms,
                g0.bench_1mib.guards_intact,
                g0.bench_1mib.oracle_exact,
            ),
        };
        let (c_opt, c_ms) = match bc {
            Some(c) => (true, c.candidate_median_ms.unwrap_or(g0_ms)),
            None => (false, g0_ms),
        };

        let g1_sp = g0_ms / g1_ms;
        let g2_sp = g0_ms / g2_ms;
        let c_sp = g0_ms / c_ms;
        let g2_over_g1 = g1_ms / g2_ms;
        let g2_over_c = c_ms / g2_ms;

        g1_vs_g0_ratios.push(g1_sp);
        g2_vs_g0_ratios.push(g2_sp);
        ctrl_vs_g0_ratios.push(c_sp);
        g2_vs_g1_ratios.push(g2_over_g1);
        g2_vs_ctrl_ratios.push(g2_over_c);
        g1_vs_clang_ratios.push(clang_ms / g1_ms);
        g2_vs_clang_ratios.push(clang_ms / g2_ms);
        ctrl_vs_clang_ratios.push(clang_ms / c_ms);

        eval_rows.push(EvalKernelComparisonRow {
            kernel_id: spec.id.clone(),
            fn_name: spec.fn_name.clone(),
            window: spec.window,
            kind: spec.kind,
            gen0_median_ms: g0_ms,
            clang_o3_median_ms: clang_ms,
            gen1_verified_optimized: g1_opt,
            gen1_best_ms: g1_ms,
            gen1_speedup_vs_gen0: g1_sp,
            gen2_verified_optimized: g2_opt,
            gen2_best_ms: g2_ms,
            gen2_speedup_vs_gen0: g2_sp,
            control_verified_optimized: c_opt,
            control_best_ms: c_ms,
            control_speedup_vs_gen0: c_sp,
            gen2_vs_gen1_ratio: g2_over_g1,
            gen2_vs_control_ratio: g2_over_c,
            gen2_guards_intact: g2_guards,
            gen2_oracle_exact: g2_oracle,
        });
    }

    let make_paired = |name: &str,
                       ratios: &[f64],
                       a_flags: Vec<bool>,
                       b_flags: Vec<bool>|
     -> PairedSpeedupSummary {
        let (gm, lo, hi) = paired_geomean_ci95(ratios);
        let wins = ratios.iter().filter(|&&r| r > 1.0001).count();
        let losses = ratios.iter().filter(|&&r| r < 0.9999).count();
        let ties = ratios.len() - wins - losses;
        let mut ma = 0usize;
        let mut mb = 0usize;
        for (a, b) in a_flags.into_iter().zip(b_flags.into_iter()) {
            if a && !b {
                ma += 1;
            } else if !a && b {
                mb += 1;
            }
        }
        PairedSpeedupSummary {
            comparison: name.to_string(),
            n_kernels: ratios.len(),
            geomean_ratio: gm,
            ci95_lo: lo,
            ci95_hi: hi,
            wins,
            ties,
            losses,
            mcnemar_optimized_wins_a: ma,
            mcnemar_optimized_wins_b: mb,
            mcnemar_exact_p2: exact_mcnemar_p2(ma, mb),
        }
    };

    let cmp_g2_g0 = make_paired(
        "gen2_vs_gen0",
        &g2_vs_g0_ratios,
        eval_rows.iter().map(|r| r.gen2_verified_optimized).collect(),
        vec![false; eval_rows.len()],
    );
    let cmp_g2_g1 = make_paired(
        "gen2_vs_gen1",
        &g2_vs_g1_ratios,
        eval_rows.iter().map(|r| r.gen2_verified_optimized).collect(),
        eval_rows.iter().map(|r| r.gen1_verified_optimized).collect(),
    );
    let cmp_g2_ctrl = make_paired(
        "gen2_vs_control_frozen_gen0",
        &g2_vs_ctrl_ratios,
        eval_rows.iter().map(|r| r.gen2_verified_optimized).collect(),
        eval_rows
            .iter()
            .map(|r| r.control_verified_optimized)
            .collect(),
    );
    let cmp_g1_g0 = make_paired(
        "gen1_vs_gen0",
        &g1_vs_g0_ratios,
        eval_rows.iter().map(|r| r.gen1_verified_optimized).collect(),
        vec![false; eval_rows.len()],
    );
    let cmp_ctrl_g0 = make_paired(
        "control_frozen_gen0_vs_gen0",
        &ctrl_vs_g0_ratios,
        eval_rows
            .iter()
            .map(|r| r.control_verified_optimized)
            .collect(),
        vec![false; eval_rows.len()],
    );

    let count_regressions = |recs: &[VerifiedCandidateRecord]| -> usize {
        recs.iter()
            .filter(|r| r.lean_verified && (!r.semantic_equiv_oracle || !r.guards_intact))
            .count()
    };
    let all_recs = [
        &gen1_dev_ver.records[..],
        &gen2_dev_ver.records[..],
        &gen1_eval_ver.records[..],
        &gen2_eval_ver.records[..],
        &ctrl_eval_ver.records[..],
    ];
    let total_regressions: usize = all_recs.iter().map(|r| count_regressions(r)).sum();
    let any_lean_unavail = all_recs
        .iter()
        .any(|rs| rs.iter().any(|r| r.lean_unavailable));

    let gpu_secs_for_arm = |recs: &[VerifiedCandidateRecord]| -> f64 {
        recs.iter().map(|r| r.gpu_wall_ms).sum::<f64>() / 1e3
    };

    let (g1_cl_gm, _, _) = paired_geomean_ci95(&g1_vs_clang_ratios);
    let (g2_cl_gm, _, _) = paired_geomean_ci95(&g2_vs_clang_ratios);
    let (ct_cl_gm, _, _) = paired_geomean_ci95(&ctrl_vs_clang_ratios);

    let arm_summaries = vec![
        ArmEvalSummary {
            arm: "gen1_eval".to_string(),
            eval_kernels_total: eval_rows.len(),
            eval_proved_optimized_count: eval_rows
                .iter()
                .filter(|r| r.gen1_verified_optimized)
                .count(),
            eval_geomean_speedup_vs_gen0: cmp_g1_g0.geomean_ratio,
            eval_speedup_vs_gen0_ci95_lo: cmp_g1_g0.ci95_lo,
            eval_speedup_vs_gen0_ci95_hi: cmp_g1_g0.ci95_hi,
            eval_geomean_vs_clang_o3: g1_cl_gm,
            total_candidates: gen1_eval_ver.records.len(),
            lean_verified_candidates: gen1_eval_ver
                .records
                .iter()
                .filter(|r| r.lean_verified)
                .count(),
            soundness_or_guard_regressions: count_regressions(&gen1_eval_ver.records),
            gpu_secs_eval: gpu_secs_for_arm(&gen1_eval_ver.records),
        },
        ArmEvalSummary {
            arm: "gen2_eval".to_string(),
            eval_kernels_total: eval_rows.len(),
            eval_proved_optimized_count: eval_rows
                .iter()
                .filter(|r| r.gen2_verified_optimized)
                .count(),
            eval_geomean_speedup_vs_gen0: cmp_g2_g0.geomean_ratio,
            eval_speedup_vs_gen0_ci95_lo: cmp_g2_g0.ci95_lo,
            eval_speedup_vs_gen0_ci95_hi: cmp_g2_g0.ci95_hi,
            eval_geomean_vs_clang_o3: g2_cl_gm,
            total_candidates: gen2_eval_ver.records.len(),
            lean_verified_candidates: gen2_eval_ver
                .records
                .iter()
                .filter(|r| r.lean_verified)
                .count(),
            soundness_or_guard_regressions: count_regressions(&gen2_eval_ver.records),
            gpu_secs_eval: gpu_secs_for_arm(&gen2_eval_ver.records),
        },
        ArmEvalSummary {
            arm: "control_frozen_gen0_matched_budget".to_string(),
            eval_kernels_total: eval_rows.len(),
            eval_proved_optimized_count: eval_rows
                .iter()
                .filter(|r| r.control_verified_optimized)
                .count(),
            eval_geomean_speedup_vs_gen0: cmp_ctrl_g0.geomean_ratio,
            eval_speedup_vs_gen0_ci95_lo: cmp_ctrl_g0.ci95_lo,
            eval_speedup_vs_gen0_ci95_hi: cmp_ctrl_g0.ci95_hi,
            eval_geomean_vs_clang_o3: ct_cl_gm,
            total_candidates: ctrl_eval_ver.records.len(),
            lean_verified_candidates: ctrl_eval_ver
                .records
                .iter()
                .filter(|r| r.lean_verified)
                .count(),
            soundness_or_guard_regressions: count_regressions(&ctrl_eval_ver.records),
            gpu_secs_eval: gpu_secs_for_arm(&ctrl_eval_ver.records),
        },
    ];

    let gen0_eval_refs: Vec<&Gen0BaselineRecord> = part1_gen0
        .gen0_baselines
        .iter()
        .filter(|g| g.split == KernelSplit::Eval)
        .collect();

    let (verdict, clauses) = evaluate_k1_verdict(
        &part1_gen0.part1,
        &gen0_eval_refs,
        &eval_rows,
        &cmp_g2_g0,
        &cmp_g2_g1,
        &cmp_g2_ctrl,
        total_regressions,
        any_lean_unavail,
        cum_gpu_secs,
        cfg.gpu_wall_cap_secs,
    );

    let _ = (p1_prop.phase_gpu_secs, p2_prop.phase_gpu_secs);
    let report = WaveK1Report {
        schema: "wave-k1-pcc-kernel-rsi/v1".to_string(),
        status: "ok".to_string(),
        k1_verdict: verdict,
        scope_qualifier: "Standalone Proof-Carrying Kernel RSI on noble-lang @ 1821024b (GPU-HW-49): x86_64 Lean 4.35.0 Tier-A unbounded BTV + strict W^X mmap 1 MiB benchmark + Qwen/Qwen3-8B (8.19B dense, BF16 safetensors, swarm-cuda) local proposer on DGX Spark GB10; separate from Pure-Rust simulator VAL campaigns.".to_string(),
        target_provenance: "Pure binary formal verifier (Lean 4.35.0 Tier-A unbounded ∀n < 2^62 BTV, 0 library native axioms, 0 sorryAx) + hardware 1 MiB W^X mmap timing gate (CI95_lo > 1.0x vs Gen-0); teacher_calls = 0, optimizer_updates = 0.".to_string(),
        rsilab_commit: cfg.rsilab_commit.clone(),
        noble_commit: cfg.noble_commit.clone(),
        noble_repo_writes: 0,
        teacher_calls: 0,
        optimizer_updates: 0,
        campaign_alpha_spent: 0.0,
        proposer_model: K1_MODEL_NAME.to_string(),
        proposer_params_billions: K1_MODEL_PARAMS_BILLIONS,
        seed: cfg.seed,
        dev_kernels_count: dev_n,
        eval_kernels_count: eval_n,
        dev_eval_overlap_count: 0,
        gpu_wall_cap_secs: cfg.gpu_wall_cap_secs,
        cum_gpu_secs,
        gpu_cap_respected: cum_gpu_secs < cfg.gpu_wall_cap_secs,
        part1_lean_gate: part1_gen0.part1,
        gen0_baselines: part1_gen0.gen0_baselines,
        refinement_store_gen1_count: gen1_dev_ver.refinement_store_count,
        refinement_store_gen1_idioms: gen1_dev_ver.promoted_idioms,
        refinement_store_gen2_count: gen2_dev_ver.refinement_store_count,
        refinement_store_gen2_idioms: gen2_dev_ver.promoted_idioms,
        arm_summaries,
        paired_comparisons: vec![cmp_g2_g0, cmp_g2_g1, cmp_g2_ctrl, cmp_g1_g0, cmp_ctrl_g0],
        eval_per_kernel: eval_rows,
        dev_gen1_candidates: gen1_dev_ver.records,
        dev_gen2_candidates: gen2_dev_ver.records,
        eval_gen1_candidates: gen1_eval_ver.records,
        eval_gen2_candidates: gen2_eval_ver.records,
        eval_control_candidates: ctrl_eval_ver.records,
        verdict_clauses: clauses,
        evidence_sha256_inputs: sha_inputs,
    };

    let json_str = serde_json::to_string_pretty(&report)?;
    assert_zero_path_or_host_leaks(&json_str)?;
    if let Some(parent) = cfg.out_path.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::write(&cfg.out_path, &json_str)?;
    Ok(serde_json::to_value(&report)?)
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_k1_suite_disjoint_and_oracle() {
        let suite = build_k1_kernel_suite();
        let (dev_n, eval_n) = verify_dev_eval_disjoint(&suite).expect("disjoint suite");
        assert_eq!(dev_n, 6);
        assert_eq!(eval_n, 12);

        let sample = b"$5\r\nhello\r\n+OK\r\n:42\r\n-ERR\r\nACGTacgt{}[]();,=?<>";
        for spec in &suite {
            let (ret, stats) = eval_kernel_oracle(spec, sample);
            assert_eq!(stats.len(), spec.writable_words);
            assert_eq!(ret, stats[0]);
            assert!(spec.baseline_ssa.contains(&format!("fn {}(", spec.fn_name)));
            match spec.window {
                KernelWindow::Low0To63 => {
                    assert!(spec.target_bytes.iter().all(|&b| b < 64));
                }
                KernelWindow::High64To127 => {
                    assert!(spec.target_bytes.iter().all(|&b| (64..128).contains(&b)));
                }
            }
        }
    }

    #[test]
    fn test_k1_extract_noble_ssa_fn() {
        let raw = "Here is the optimized kernel:\n```noble\nfn eval_http_hdr_delim(buf.u8 %input, buf %out_stats, %n: i64) -> i64 {\n  %cnt = iterate %n (%i, %acc = 0) {\n    %b = buf.load.u8 %input, %i\n    %bits = i64.shr 864691132750317056, %b\n    %in_range = i64.lt %b, 64\n    %hit = i64.and %bits, %in_range\n    %next = i64.add %acc, %hit\n    yield %next\n  }\n  buf.store %out_stats, 0, %cnt\n  ret %cnt\n}\n```\n";
        let extracted = extract_noble_ssa_fn(raw, "eval_http_hdr_delim").expect("should extract");
        assert!(extracted.starts_with("fn eval_http_hdr_delim("));
        assert!(extracted.contains("i64.shr"));
        assert!(extract_noble_ssa_fn(raw, "wrong_fn").is_none());
    }

    #[test]
    fn test_k1_paired_geomean_and_mcnemar() {
        let ratios = vec![1.6, 1.7, 1.8, 1.65, 1.75, 1.85, 1.9, 1.72];
        let (gm, lo, hi) = paired_geomean_ci95(&ratios);
        assert!(gm > 1.7 && gm < 1.8);
        assert!(lo > 1.6 && hi < 1.9);
        let p = exact_mcnemar_p2(8, 0);
        assert!((p - (2.0 / 256.0)).abs() < 1e-12);
        assert!((exact_mcnemar_p2(0, 0) - 1.0).abs() < 1e-12);
    }

    #[test]
    fn test_k1_verdict_void_on_lean_unavailable() {
        let part1 = Part1LeanGateSummary {
            host_arch: "x86_64".to_string(),
            noble_commit: DEFAULT_K1_NOBLE_COMMIT.to_string(),
            lean_binary_logical_name: "lean-4.35.0".to_string(),
            lean_binary_sha256: PINNED_LEAN_435_SHA256.to_string(),
            noble_gpu_lower_logical_name: "noble-gpu-lower".to_string(),
            noble_gpu_lower_sha256: "0".repeat(64),
            clang_logical_name: "clang-21.1.8".to_string(),
            clang_sha256: "0".repeat(64),
            anchored_source_closure_blake3: ANCHORED_SOURCE_CLOSURE_BLAKE3.to_string(),
            pinned_olean_module_blake3: BTreeMap::new(),
            unbounded_proofs_accepted: 18,
            unbounded_proofs_attempted: 18,
            lean_unavailable_count: 1,
            total_sorry_ax_count: 0,
            max_library_native_axioms_count: 0,
            max_total_axioms_count: 4,
            exact_2_62_minus_1_admitted: true,
            exact_2_62_rejected: true,
            cold_verify: Part1ColdVerifyRecord {
                kernel_id: "dev_01_resp_wire_ctrl".to_string(),
                verified: true,
                olean_cache_mode: "cold_ephemeral".to_string(),
                lean_ms: 2000,
                lean_binary_sha256: PINNED_LEAN_435_SHA256.to_string(),
                source_closure_anchored: true,
                library_native_axioms_count: 0,
                total_axioms_count: 4,
                sorry_ax_count: 0,
            },
            tier_a_avx2_proved_unbounded: true,
            tier_a_avx2_library_native_axioms_count: 0,
            red_team_attacks_total: 19,
            red_team_attacks_rejected: 19,
            red_team_attacks: vec![],
            proof_records: vec![],
        };
        let dummy_cmp = PairedSpeedupSummary {
            comparison: "dummy".to_string(),
            n_kernels: 12,
            geomean_ratio: 1.8,
            ci95_lo: 1.6,
            ci95_hi: 2.0,
            wins: 12,
            ties: 0,
            losses: 0,
            mcnemar_optimized_wins_a: 12,
            mcnemar_optimized_wins_b: 0,
            mcnemar_exact_p2: 0.0005,
        };
        let (v, _) = evaluate_k1_verdict(
            &part1,
            &[],
            &[],
            &dummy_cmp,
            &dummy_cmp,
            &dummy_cmp,
            0,
            false,
            120.0,
            DEFAULT_K1_GPU_WALL_CAP_SECS,
        );
        assert_eq!(v, "VOID_LEAN_UNAVAILABLE");
    }

    #[test]
    fn test_k1_leak_guard_and_default_off() {
        let rep = disabled_report();
        assert_eq!(rep["status"], "disabled_default_off");
        assert_eq!(rep["teacher_calls"], 0);
        assert_eq!(rep["campaign_alpha_spent"], 0.0);
        assert!(assert_zero_path_or_host_leaks(&serde_json::to_string(&rep).unwrap()).is_ok());
        assert!(assert_zero_path_or_host_leaks("leaked /nix/store/foo").is_err());
        assert!(assert_zero_path_or_host_leaks("leaked 192.168.0.10").is_err());
    }
}
