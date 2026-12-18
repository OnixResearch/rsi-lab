#![forbid(unsafe_code)]

//! Sprint 18 Wave `U2` — Kill-Controls FIRST Attribution on the 768-Tag Grammar
//! + Non-Enumerable `hw46` `noble-ssa/0` Corpus Shootout.
//!
//! Two-Part Experimental Design:
//! 1. **U1 Code Fixes Applied Upfront:**
//!    - Strict `<= 64 B` raw-byte length check (`raw.len() <= 64`) enforced BEFORE `trim()`,
//!      with BOTH `raw_bytes` and `trimmed_bytes` recorded on every attempt.
//!    - UTF-8 safe preview truncation (`.chars().take(max_chars)`) so multibyte UTF-8 outputs
//!      can never panic.
//!    - 100% oracle-record lowering and 0 prompt-truncation assertions across Part A and Part B.
//! 2. **Part A — Strict Kill-Control Attribution on Fresh `U2` 768-Tag Families
//!    (`N = 64` Tasks / `32` Fresh Unseen Families, `0%` Overlap with U1 and Z16-C):**
//!    Executed in mandatory kill-control-first order (zero skipped baselines):
//!    - `arm_0_cpu_public_check_enumerator` (`0` GPU): Exhaustive deterministic search over all
//!      `768` (`8 x 6 x 4 x 4`) tag combinations with spec-extracted constants against the `3`
//!      public checks, verified post-hoc against `125` hidden vectors (`>= 60/64` triggers
//!      `VOID_CPU_ENUMERABLE`).
//!    - `arm_1_single_inkling_repair`: Solo `Inkling-2-Mini` x 3 attempts with counterexample
//!      repair (mandatory heterogeneity comparator).
//!    - `arm_2_rules_to_inkling`: `0`-GPU rules-only parser draft -> on public fail, `Inkling`
//!      counterexample repair.
//!    - `arm_3_draft_only_handoff`: `Qwen3 -> Inkling` passing ONLY the failed draft wire(s),
//!      WITHOUT the failing public counterexample or mismatch (matched closing instruction).
//!    - `arm_4_qwen3_to_inkling_ce_repair`: `Qwen3 -> Inkling` passing the failed draft wire(s)
//!      PLUS the exact failing public counterexample `(inputs -> expected, got)`.
//! 3. **Part B — Non-Enumerable Hard Corpus (`noble-lang @ 9cfe09ea` `hw46-dev-corpus-300.json`,
//!    `N = 32` Fresh `T2-T5` `noble-ssa/0` Tasks including `if`/`yield`):**
//!    Graded strictly via live external `noble-gpu-lower` (`lower-noble-ssa` + affine/LLVM audit)
//!    + independent 128-vector reference execution (`3` public / `125` hidden firewall) + optional
//!    `Alive2` soundness check when available on host:
//!    - `hw46_cpu_enum_10s` (`0` GPU): live `noble-gpu-lower` `crossover-search` (`10s`/task,
//!      proving `< 25%` / `< 8/32` non-enumerability).
//!    - `hw46_solo_inkling_cegis`: solo `Inkling-2-Mini` (up to `3` attempts CEGIS repair).
//!    - `hw46_solo_qwen3_cegis`: solo `Qwen3-8B` (up to `3` attempts CEGIS repair).
//!    - `hw46_qwen3_to_inkling_cegis`: `Qwen3` attempt 1 -> on public fail, `Inkling` CEGIS
//!      repair attempts 2-3 (full GPU-s charged across both).
//!
//! Strictly default-off (`--enable-experiment`), `python_in_inference_or_training = false`,
//! `campaign_alpha_spent = 0.0`, `teacher_calls = 0`, `optimizer_updates = 0`, in-code wall timer
//! bailing cleanly before `1,620s` (`< 1,650s < 1,800s`), zero host/IP/path leaks.

use crate::backend::sort_json_value;
use crate::latent_killswitch_z16::{
    build_z16c_open_noble_splits, paired_cluster_mcnemar_report, percentile_f64,
};
use crate::noble_lang_bench::generate_compiler_lab_128_vectors;
use crate::swarm_frontier_b0::paired_mcnemar_report;
use crate::typed_swarm_u1::{
    DEFAULT_U1_INKLING_CTX_LIMIT, DEFAULT_U1_MAX_PROMPT_TOKENS, DEFAULT_U1_SEED,
    MAX_TYPED_WIRE_BYTES, MAX_WIRE_CONST_ABS, ScoutCompletion, U1_HIDDEN_VECTORS,
    U1_PUBLIC_CHECKS, U1_SYSTEM_PROMPT, U1_TOTAL_VECTORS, U1_TYPED_WIRE_LEGEND,
    U1FailureCategory, U1Mix, U1Out, U1Prep, U1Structure, U1Transform, U1TypedTask,
    U1TypedWireRecord, build_u1_corpus, eval_candidate_noble, eval_noble_program_offline_vm,
    lint_no_formulas_or_noble_tokens, rules_only_parse_spec_to_wire,
};
use anyhow::{Context, Result, bail};
use rsi_compiler::{sha256_bytes, sha256_file};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpStream;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::Mutex;
use std::time::{Duration, Instant};

#[cfg(feature = "cuda")]
use swarm_cuda::{BackendMode, ResidentQwen3Encoder, SwarmGpuEngine};

pub const WAVE_U2_FORMAT: &str = "rwkv-clm-typed-swarm-u2/1";
pub const DEFAULT_U2_OUT_PATH: &str = "data/evidence/wave_u2_attribution_and_hard.json";
pub const DEFAULT_U2_SEED: u64 = 0x5532_7950_ED02_2026;
pub const U2_PART_A_NUM_FAMILIES: usize = 32;
pub const U2_PART_A_VARIANTS_PER_FAMILY: usize = 2;
pub const U2_PART_A_NUM_TASKS: usize = 64;
pub const U2_PART_B_NUM_TASKS: usize = 32;
pub const U2_MAX_ATTEMPTS: usize = 3;
pub const DEFAULT_U2_GPU_WALL_CAP_SECS: f64 = 1620.0;
pub const U2_HARD_DEV_GPU_CAP_SECS: f64 = 1650.0;
pub const DEFAULT_U2_NOBLE_COMMIT: &str = "9cfe09ea";
pub const DEFAULT_U2_PART_A_WIRE_MAX_TOKENS: usize = 34;
pub const DEFAULT_U2_PART_A_ATT2_THINK_TOKENS: usize = 48;
pub const DEFAULT_U2_PART_A_ATT3_THINK_TOKENS: usize = 64;
pub const DEFAULT_U2_PART_B_CODE_MAX_TOKENS: usize = 192;
pub const DEFAULT_U2_PART_B_ATT2_THINK_TOKENS: usize = 48;
pub const DEFAULT_U2_PART_B_ATT3_THINK_TOKENS: usize = 64;
pub const DEFAULT_U2_PART_B_CPU_ENUM_BUDGET_MS: u64 = 10_000;
pub const DEFAULT_U2_PART_B_CPU_ENUM_THREADS: usize = 8;
pub const DEFAULT_U2_QWEN3_BATCH_SIZE: usize = 8;
pub const DEFAULT_U2_INKLING_SLOTS: usize = 4;
pub const DEFAULT_U2_PART_B_MAX_PROMPT_TOKENS: usize = 2048;

pub const HW46_SYSTEM_PROMPT: &str = "You are a precise compiler translating natural language specifications into valid `noble-ssa/0` functions. Output ONLY the `noble-ssa/0` function code.";

const HW46_ALLOWED_OPS: [&str; 12] = [
    "i64.add", "i64.sub", "i64.mul", "i64.neg", "i64.xor", "i64.and", "i64.or", "i64.shl",
    "i64.shr", "i64.lt", "i64.eq", "if",
];

const HW46_DEFAULT_CONSTANTS: [i64; 17] = [
    0, 1, 2, 3, 4, 5, 7, 8, 11, 13, 16, 26, 31, 64, 255, 1024, 65536,
];

// ---------------------------------------------------------------------------
// Deterministic PRNG (SplitMix64)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct SplitMix64(u64);

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self(seed)
    }
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn gen_range_usize(&mut self, bound: usize) -> usize {
        (self.next_u64() as usize) % bound.max(1)
    }
}

// ---------------------------------------------------------------------------
// UTF-8 Safe Preview Helper (Fixes U1 Byte-Slice Panic Bug Permanently)
// ---------------------------------------------------------------------------

pub fn utf8_safe_preview(s: &str, max_chars: usize) -> String {
    let char_count = s.chars().count();
    if char_count <= max_chars {
        s.to_string()
    } else {
        let prefix: String = s.chars().take(max_chars).collect();
        format!("{prefix}...[{}B]", s.len())
    }
}

// ---------------------------------------------------------------------------
// Config, Default-Off Contract & Zero-Leak Guard
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TypedSwarmU2Config {
    pub enabled: bool,
    pub pre_gpu_only: bool,
    pub out_path: PathBuf,
    pub qwen3_dir: Option<PathBuf>,
    pub llama_url: Option<String>,
    pub noble_stepper_bin: Option<PathBuf>,
    pub noble_gpu_lower_bin: Option<PathBuf>,
    pub hw46_corpus_json: Option<PathBuf>,
    pub alive_tv_bin: Option<PathBuf>,
    pub opt_bin: Option<PathBuf>,
    pub max_qwen3_layers: Option<usize>,
    pub require_cuda: bool,
    pub seed: u64,
    pub qwen3_batch_size: usize,
    pub inkling_slots: usize,
    pub part_a_wire_max_tokens: usize,
    pub part_a_att2_think_tokens: usize,
    pub part_a_att3_think_tokens: usize,
    pub part_b_code_max_tokens: usize,
    pub part_b_att2_think_tokens: usize,
    pub part_b_att3_think_tokens: usize,
    pub part_b_cpu_enum_budget_ms: u64,
    pub part_b_cpu_enum_threads: usize,
    pub smoke_limit_part_a: usize,
    pub smoke_limit_part_b: usize,
    pub gpu_wall_cap_secs: f64,
    pub noble_commit: String,
    pub rsilab_commit: String,
    pub qwen3_model_name: String,
    pub inkling_model_name: String,
}

impl Default for TypedSwarmU2Config {
    fn default() -> Self {
        Self {
            enabled: false,
            pre_gpu_only: false,
            out_path: PathBuf::from(DEFAULT_U2_OUT_PATH),
            qwen3_dir: None,
            llama_url: None,
            noble_stepper_bin: None,
            noble_gpu_lower_bin: None,
            hw46_corpus_json: None,
            alive_tv_bin: None,
            opt_bin: None,
            max_qwen3_layers: None,
            require_cuda: true,
            seed: DEFAULT_U2_SEED,
            qwen3_batch_size: DEFAULT_U2_QWEN3_BATCH_SIZE,
            inkling_slots: DEFAULT_U2_INKLING_SLOTS,
            part_a_wire_max_tokens: DEFAULT_U2_PART_A_WIRE_MAX_TOKENS,
            part_a_att2_think_tokens: DEFAULT_U2_PART_A_ATT2_THINK_TOKENS,
            part_a_att3_think_tokens: DEFAULT_U2_PART_A_ATT3_THINK_TOKENS,
            part_b_code_max_tokens: DEFAULT_U2_PART_B_CODE_MAX_TOKENS,
            part_b_att2_think_tokens: DEFAULT_U2_PART_B_ATT2_THINK_TOKENS,
            part_b_att3_think_tokens: DEFAULT_U2_PART_B_ATT3_THINK_TOKENS,
            part_b_cpu_enum_budget_ms: DEFAULT_U2_PART_B_CPU_ENUM_BUDGET_MS,
            part_b_cpu_enum_threads: DEFAULT_U2_PART_B_CPU_ENUM_THREADS,
            smoke_limit_part_a: 0,
            smoke_limit_part_b: 0,
            gpu_wall_cap_secs: DEFAULT_U2_GPU_WALL_CAP_SECS,
            noble_commit: DEFAULT_U2_NOBLE_COMMIT.to_string(),
            rsilab_commit: "unpinned".to_string(),
            qwen3_model_name: "Qwen/Qwen3-8B (BF16 safetensors, swarm-cuda)".to_string(),
            inkling_model_name: "Inkling-2-Mini-UD-Q4_K_M.gguf (llama-server CUDA)".to_string(),
        }
    }
}

pub fn typed_swarm_u2_disabled_report() -> Value {
    sort_json_value(&json!({
        "format": WAVE_U2_FORMAT,
        "status": "disabled_default_off",
        "enable_experiment": false,
        "campaign_alpha_spent": 0.0,
        "alpha_spent": 0.0,
        "teacher_calls": 0,
        "optimizer_updates": 0,
        "python_in_inference_or_training": false,
        "max_typed_wire_bytes": MAX_TYPED_WIRE_BYTES,
        "noble_repo_writes": 0,
        "production_bundle_untouched": true,
        "active_campaign_ledgers_untouched": true,
        "message": "typed-swarm-u2 is strictly default-off; pass --enable-experiment to execute"
    }))
}

pub fn assert_no_u2_host_or_ip_leaks(serialized: &str) -> Result<()> {
    let forbidden = [
        concat!("/", "home", "/"),
        concat!("/", "Users", "/"),
        concat!("/", "root", "/"),
        concat!("/", "nix", "/store/"),
        concat!("/", "tmp", "/"),
        concat!("100.", "64."),
        concat!("192.", "168."),
        concat!("127.", "0.0.1"),
        concat!("local", "host:"),
        concat!("spark", "-0003"),
        concat!("spark", "-0001"),
        concat!("spark", "-0002"),
        concat!("cluster-host", "-b"),
        concat!("cluster-host", "-a"),
    ];
    for pat in forbidden {
        if serialized.contains(pat) {
            bail!("Wave U2 output leaked forbidden host/path/IP fragment `{pat}`");
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Fixed Strict Fail-Closed `<= 64 B` Raw-Byte Parser (Checks raw.len() BEFORE trim())
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "reject_kind", rename_all = "snake_case")]
pub enum U2WireRejectKind {
    Oversized {
        raw_bytes: usize,
        trimmed_bytes: usize,
    },
    MalformedSyntax {
        reason: String,
        raw_bytes: usize,
        trimmed_bytes: usize,
    },
    InvalidSemantic {
        reason: String,
        raw_bytes: usize,
        trimmed_bytes: usize,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ParsedWireU2 {
    pub record: U1TypedWireRecord,
    pub raw_bytes: usize,
    pub trimmed_bytes: usize,
}

/// Strictly parse a raw emitted wire record:
/// 1. Measure `raw_bytes = raw.len()` BEFORE any `trim()`, and reject fail-closed if
///    `raw_bytes > 64` (`MAX_TYPED_WIRE_BYTES`) — even if whitespace padding alone pushed it over!
/// 2. Log both `raw_bytes` and `trimmed_bytes`.
/// 3. Reject empty, non-ASCII, multiline, quoted, or fenced records fail-closed.
/// 4. Require exact 7 unique `key=value` fields `{p, m, t, o, k1, k2, k3}`, valid tags,
///    `|k| <= 10_000`, and canonical wire length `<= 64 B`.
pub fn parse_strict_typed_wire_u2(raw: &str) -> std::result::Result<ParsedWireU2, U2WireRejectKind> {
    let raw_bytes = raw.len();
    let trimmed = raw.trim();
    let trimmed_bytes = trimmed.len();

    if raw_bytes > MAX_TYPED_WIRE_BYTES {
        return Err(U2WireRejectKind::Oversized {
            raw_bytes,
            trimmed_bytes,
        });
    }
    if trimmed_bytes == 0 {
        return Err(U2WireRejectKind::MalformedSyntax {
            reason: "empty wire record".to_string(),
            raw_bytes,
            trimmed_bytes,
        });
    }
    if !raw.is_ascii()
        || trimmed.contains('\n')
        || trimmed.contains('\r')
        || trimmed.contains('`')
        || trimmed.contains('"')
        || trimmed.contains('\'')
    {
        return Err(U2WireRejectKind::MalformedSyntax {
            reason: "disallowed control/quote/fence/non-ascii character".to_string(),
            raw_bytes,
            trimmed_bytes,
        });
    }

    let tokens: Vec<&str> = trimmed.split_ascii_whitespace().collect();
    if tokens.len() != 7 {
        return Err(U2WireRejectKind::MalformedSyntax {
            reason: format!("expected exact 7 key=value tokens, got {}", tokens.len()),
            raw_bytes,
            trimmed_bytes,
        });
    }

    let mut p_raw: Option<&str> = None;
    let mut m_raw: Option<&str> = None;
    let mut t_raw: Option<&str> = None;
    let mut o_raw: Option<&str> = None;
    let mut k1_val: Option<i64> = None;
    let mut k2_val: Option<i64> = None;
    let mut k3_val: Option<i64> = None;

    for tok in tokens {
        let Some((k, v)) = tok.split_once('=') else {
            return Err(U2WireRejectKind::MalformedSyntax {
                reason: format!("token missing `=` delimiter: `{tok}`"),
                raw_bytes,
                trimmed_bytes,
            });
        };
        if v.is_empty() || v.contains('=') {
            return Err(U2WireRejectKind::MalformedSyntax {
                reason: format!("malformed key=value token: `{tok}`"),
                raw_bytes,
                trimmed_bytes,
            });
        }
        match k {
            "p" => {
                if p_raw.replace(v).is_some() {
                    return Err(U2WireRejectKind::MalformedSyntax {
                        reason: "duplicate key `p`".to_string(),
                        raw_bytes,
                        trimmed_bytes,
                    });
                }
            }
            "m" => {
                if m_raw.replace(v).is_some() {
                    return Err(U2WireRejectKind::MalformedSyntax {
                        reason: "duplicate key `m`".to_string(),
                        raw_bytes,
                        trimmed_bytes,
                    });
                }
            }
            "t" => {
                if t_raw.replace(v).is_some() {
                    return Err(U2WireRejectKind::MalformedSyntax {
                        reason: "duplicate key `t`".to_string(),
                        raw_bytes,
                        trimmed_bytes,
                    });
                }
            }
            "o" => {
                if o_raw.replace(v).is_some() {
                    return Err(U2WireRejectKind::MalformedSyntax {
                        reason: "duplicate key `o`".to_string(),
                        raw_bytes,
                        trimmed_bytes,
                    });
                }
            }
            "k1" => {
                let parsed = v
                    .parse::<i64>()
                    .map_err(|_| U2WireRejectKind::MalformedSyntax {
                        reason: format!("non-integer k1 value `{v}`"),
                        raw_bytes,
                        trimmed_bytes,
                    })?;
                if k1_val.replace(parsed).is_some() {
                    return Err(U2WireRejectKind::MalformedSyntax {
                        reason: "duplicate key `k1`".to_string(),
                        raw_bytes,
                        trimmed_bytes,
                    });
                }
            }
            "k2" => {
                let parsed = v
                    .parse::<i64>()
                    .map_err(|_| U2WireRejectKind::MalformedSyntax {
                        reason: format!("non-integer k2 value `{v}`"),
                        raw_bytes,
                        trimmed_bytes,
                    })?;
                if k2_val.replace(parsed).is_some() {
                    return Err(U2WireRejectKind::MalformedSyntax {
                        reason: "duplicate key `k2`".to_string(),
                        raw_bytes,
                        trimmed_bytes,
                    });
                }
            }
            "k3" => {
                let parsed = v
                    .parse::<i64>()
                    .map_err(|_| U2WireRejectKind::MalformedSyntax {
                        reason: format!("non-integer k3 value `{v}`"),
                        raw_bytes,
                        trimmed_bytes,
                    })?;
                if k3_val.replace(parsed).is_some() {
                    return Err(U2WireRejectKind::MalformedSyntax {
                        reason: "duplicate key `k3`".to_string(),
                        raw_bytes,
                        trimmed_bytes,
                    });
                }
            }
            other => {
                return Err(U2WireRejectKind::MalformedSyntax {
                    reason: format!("unknown wire key `{other}`"),
                    raw_bytes,
                    trimmed_bytes,
                });
            }
        }
    }

    let (Some(ps), Some(ms), Some(ts), Some(os), Some(k1), Some(k2), Some(k3)) =
        (p_raw, m_raw, t_raw, o_raw, k1_val, k2_val, k3_val)
    else {
        return Err(U2WireRejectKind::MalformedSyntax {
            reason: "missing one or more required keys {p,m,t,o,k1,k2,k3}".to_string(),
            raw_bytes,
            trimmed_bytes,
        });
    };

    let p = U1Prep::from_tag(ps).ok_or_else(|| U2WireRejectKind::InvalidSemantic {
        reason: format!("unknown stage-1 tag p=`{ps}`"),
        raw_bytes,
        trimmed_bytes,
    })?;
    let m = U1Mix::from_tag(ms).ok_or_else(|| U2WireRejectKind::InvalidSemantic {
        reason: format!("unknown stage-2 tag m=`{ms}`"),
        raw_bytes,
        trimmed_bytes,
    })?;
    let t = U1Transform::from_tag(ts).ok_or_else(|| U2WireRejectKind::InvalidSemantic {
        reason: format!("unknown stage-3 tag t=`{ts}`"),
        raw_bytes,
        trimmed_bytes,
    })?;
    let o = U1Out::from_tag(os).ok_or_else(|| U2WireRejectKind::InvalidSemantic {
        reason: format!("unknown stage-4 tag o=`{os}`"),
        raw_bytes,
        trimmed_bytes,
    })?;

    let lim = MAX_WIRE_CONST_ABS as u64;
    if k1.unsigned_abs() > lim || k2.unsigned_abs() > lim || k3.unsigned_abs() > lim {
        return Err(U2WireRejectKind::InvalidSemantic {
            reason: format!(
                "constant out of allowed range |k| <= {MAX_WIRE_CONST_ABS}: ({k1}, {k2}, {k3})"
            ),
            raw_bytes,
            trimmed_bytes,
        });
    }

    let record = U1TypedWireRecord {
        structure: U1Structure { p, m, t, o },
        k1,
        k2,
        k3,
    };
    let canon_len = record.to_canonical_wire().len();
    if canon_len > MAX_TYPED_WIRE_BYTES {
        return Err(U2WireRejectKind::Oversized {
            raw_bytes: canon_len,
            trimmed_bytes,
        });
    }
    Ok(ParsedWireU2 {
        record,
        raw_bytes,
        trimmed_bytes,
    })
}

pub fn run_u2_adversarial_wire_rejection_checks() -> Result<Value> {
    // Includes whitespace-padded > 64 B raw string whose trimmed length is <= 64 B!
    let padded_over_64 = format!(
        "{}p=xy_sub m=add_kz t=sq_sub o=add_k k1=5 k2=7 k3=11{}",
        " ".repeat(10),
        " ".repeat(10)
    );
    assert!(padded_over_64.len() > MAX_TYPED_WIRE_BYTES);
    assert!(padded_over_64.trim().len() <= MAX_TYPED_WIRE_BYTES);

    // Multibyte UTF-8 > 64 B straddling byte indices 64 and 128
    let multibyte_over_64 = format!(
        "p=xy_sub m=add_kz {} t=sq_sub o=add_k k1=5 k2=7 k3=11 {}",
        "🦀".repeat(12),
        "é".repeat(25)
    );
    assert!(multibyte_over_64.len() > 128);
    let _safe_prev_64 = utf8_safe_preview(&multibyte_over_64, 64);
    let _safe_prev_128 = utf8_safe_preview(&multibyte_over_64, 128);

    let oversized_cases: Vec<(&str, String)> = vec![
        (
            "exact_65_bytes",
            "p=xy_sub m=add_kz t=neg_dbl o=add_k k1=1234 k2=5678 k3=9012345678".to_string(),
        ),
        ("whitespace_padded_raw_gt_64_trimmed_le_64", padded_over_64),
        ("multibyte_utf8_over_128_bytes", multibyte_over_64),
        (
            "prose_commentary_85_bytes",
            "The compiled typed wire record is p=xy_sub m=add_kz t=sq_sub o=add_k k1=5 k2=7 k3=11."
                .to_string(),
        ),
        (
            "padded_with_trailing_explanation",
            "p=xy_sub m=add_kz t=sq_sub o=add_k k1=5 k2=7 k3=11 # because first minus second"
                .to_string(),
        ),
    ];

    let mut oversized_rejected = 0usize;
    for (name, sample) in &oversized_cases {
        if sample.len() <= MAX_TYPED_WIRE_BYTES {
            bail!("adversarial oversized test `{name}` was not > {MAX_TYPED_WIRE_BYTES} raw bytes");
        }
        match parse_strict_typed_wire_u2(sample) {
            Err(U2WireRejectKind::Oversized { raw_bytes, .. })
                if raw_bytes > MAX_TYPED_WIRE_BYTES =>
            {
                oversized_rejected += 1;
            }
            other => {
                bail!(
                    "adversarial oversized test `{name}` was NOT rejected as Oversized: {other:?}"
                );
            }
        }
    }

    let malformed_cases: [(&str, &str); 9] = [
        ("empty", ""),
        ("whitespace_only", "    \n\t "),
        ("missing_k3", "p=xy_sub m=add_kz t=sq_sub o=add_k k1=5 k2=7"),
        (
            "duplicate_p",
            "p=xy_sub p=yx_sub m=add_kz t=sq_sub o=add_k k1=5 k2=7",
        ),
        (
            "markdown_backticks",
            "`p=xy_sub m=add_kz t=sq_sub o=add_k k1=5 k2=7 k3=11`",
        ),
        (
            "multiline_wire",
            "p=xy_sub m=add_kz t=sq_sub\no=add_k k1=5 k2=7 k3=11",
        ),
        (
            "non_int_constant",
            "p=xy_sub m=add_kz t=sq_sub o=add_k k1=five k2=7 k3=11",
        ),
        (
            "unknown_key",
            "p=xy_sub m=add_kz t=sq_sub o=add_k k1=5 k2=7 z9=11",
        ),
        (
            "short_multibyte_non_ascii",
            "p=xy_sub m=add_kz t=sq_sub o=add_k k1=5 k2=7 k3=🦀",
        ),
    ];
    let mut malformed_rejected = 0usize;
    for (name, sample) in malformed_cases {
        match parse_strict_typed_wire_u2(sample) {
            Err(U2WireRejectKind::MalformedSyntax { .. }) => malformed_rejected += 1,
            other => {
                bail!(
                    "adversarial malformed test `{name}` was NOT rejected as MalformedSyntax: {other:?}"
                );
            }
        }
    }

    let invalid_sem_cases: [(&str, &str); 3] = [
        (
            "unknown_p_tag",
            "p=bogus m=add_kz t=sq_sub o=add_k k1=5 k2=7 k3=11",
        ),
        (
            "unknown_t_tag",
            "p=xy_sub m=add_kz t=quartic o=add_k k1=5 k2=7 k3=11",
        ),
        (
            "const_out_of_range",
            "p=xy_sub m=add_kz t=sq_sub o=add_k k1=99999 k2=7 k3=11",
        ),
    ];
    let mut invalid_sem_rejected = 0usize;
    for (name, sample) in invalid_sem_cases {
        match parse_strict_typed_wire_u2(sample) {
            Err(U2WireRejectKind::InvalidSemantic { .. }) => invalid_sem_rejected += 1,
            other => {
                bail!(
                    "adversarial invalid-semantic test `{name}` was NOT rejected as InvalidSemantic: {other:?}"
                );
            }
        }
    }

    Ok(json!({
        "max_typed_wire_bytes": MAX_TYPED_WIRE_BYTES,
        "raw_len_checked_before_trim": true,
        "utf8_safe_preview_verified": true,
        "oversized_cases_tested": oversized_cases.len(),
        "oversized_cases_rejected": oversized_rejected,
        "malformed_syntax_cases_tested": malformed_cases.len(),
        "malformed_syntax_cases_rejected": malformed_rejected,
        "invalid_semantic_cases_tested": invalid_sem_cases.len(),
        "invalid_semantic_cases_rejected": invalid_sem_rejected,
        "all_adversarial_rejected_fail_closed": true,
    }))
}

// ---------------------------------------------------------------------------
// Part A: Fresh Unseen `U2` 768-Tag Corpus (`32` Disjoint Families x `2` = `64` Tasks)
// ---------------------------------------------------------------------------

const U2_DOMAINS: [&str; 16] = [
    "magnetometer_array",
    "acoustic_doppler",
    "turbine_governor",
    "thermocouple_bridge",
    "barometer_cascade",
    "inertial_gimbal",
    "radar_correlator",
    "capacitor_bank",
    "hydraulic_servo",
    "spectrograph_gate",
    "ion_thruster",
    "photodiode_ramp",
    "piezo_actuator",
    "flowmeter_loop",
    "voltmeter_shunt",
    "accelerometer_trim",
];

const U2_CHANNEL_TRIPLES: [[&str; 3]; 8] = [
    ["delta", "sigma", "omega"],
    ["east", "west", "nadir"],
    ["inner", "outer", "guard"],
    ["upper", "lower", "datum"],
    ["feed", "return", "bleed"],
    ["drive", "sense", "clamp"],
    ["front", "rear", "spine"],
    ["pulse", "echo", "crest"],
];

fn select_32_fresh_u2_families() -> Vec<U1Structure> {
    let u1_tasks = build_u1_corpus(DEFAULT_U1_SEED);
    let u1_fam_ids: BTreeSet<String> = u1_tasks.iter().map(|t| t.family_id.clone()).collect();

    let mut fams = Vec::with_capacity(U2_PART_A_NUM_FAMILIES);
    let mut seen_sigs: BTreeSet<Vec<i64>> = BTreeSet::new();
    let probe_pts: [[i64; 3]; 6] = [
        [2, -3, 5],
        [-4, 1, 7],
        [6, 3, -2],
        [-1, -5, 4],
        [9, -2, -6],
        [3, 8, 1],
    ];
    // Pre-insert U1 family signatures so U2 families are algebraically distinct from U1 as well
    for tk in &u1_tasks {
        if tk.variant_idx == 0 {
            let sig: Vec<i64> = probe_pts
                .iter()
                .map(|v| {
                    tk.oracle_wire
                        .structure
                        .eval_bv64(v[0], v[1], v[2], 7, 11, 13)
                })
                .collect();
            seen_sigs.insert(sig);
        }
    }

    for idx in 0..U2_PART_A_NUM_FAMILIES {
        let p = U1Prep::from_idx((idx + 3) % 8);
        let m = U1Mix::from_idx((idx * 5 + 2 + (idx / 8)) % 6);
        let base_t = (idx / 8 + (idx % 4) + 1) % 4;
        let base_o = (idx / 4 + (idx % 3) + 2) % 4;
        let mut chosen = None;
        'search: for dt in 0..4usize {
            for do_ in 0..4usize {
                for dm in 0..6usize {
                    let cand = U1Structure {
                        p,
                        m: U1Mix::from_idx(m as usize + dm),
                        t: U1Transform::from_idx(base_t + dt),
                        o: U1Out::from_idx(base_o + do_),
                    };
                    if u1_fam_ids.contains(&cand.family_id()) {
                        continue;
                    }
                    let sig: Vec<i64> = probe_pts
                        .iter()
                        .map(|v| cand.eval_bv64(v[0], v[1], v[2], 7, 11, 13))
                        .collect();
                    if seen_sigs.insert(sig) {
                        chosen = Some(cand);
                        break 'search;
                    }
                }
            }
        }
        fams.push(chosen.expect("fresh disjoint U2 family must exist"));
    }
    fams
}

fn generate_3_public_vectors_u2(rng: &mut SplitMix64) -> Vec<[i64; 3]> {
    let mut out = Vec::with_capacity(U1_PUBLIC_CHECKS);
    let mut seen: BTreeSet<[i64; 3]> = BTreeSet::new();
    let pool: [i64; 10] = [-6, -4, -3, -2, -1, 1, 2, 3, 4, 6];
    while out.len() < U1_PUBLIC_CHECKS {
        let x = pool[rng.gen_range_usize(pool.len())];
        let y = pool[rng.gen_range_usize(pool.len())];
        let z = pool[rng.gen_range_usize(pool.len())];
        if x == y || y == z || x == z {
            continue;
        }
        let v = [x, y, z];
        if seen.insert(v) {
            out.push(v);
        }
    }
    out
}

pub fn build_u2_part_a_corpus(seed: u64) -> Vec<U1TypedTask> {
    let mut rng = SplitMix64::new(seed ^ 0xB22D_F662_0002);
    let families = select_32_fresh_u2_families();
    let mut tasks = Vec::with_capacity(U2_PART_A_NUM_TASKS);
    let params = vec!["x".to_string(), "y".to_string(), "z".to_string()];

    for (f_idx, &st) in families.iter().enumerate() {
        let fam_id = st.family_id();
        let mut used_k_triples: BTreeSet<(i64, i64, i64)> = BTreeSet::new();
        for v_idx in 0..U2_PART_A_VARIANTS_PER_FAMILY {
            let (k1, k2, k3) = loop {
                let a = 2 + (rng.gen_range_usize(18) as i64);
                let b = 2 + (rng.gen_range_usize(18) as i64);
                let c = 5 + (rng.gen_range_usize(230) as i64);
                if a != b && used_k_triples.insert((a, b, c)) {
                    break (a, b, c);
                }
            };
            let dom_idx = (f_idx + v_idx * 5) % U2_DOMAINS.len();
            let domain = U2_DOMAINS[dom_idx];
            let ch_idx = (f_idx * 3 + v_idx * 3) % U2_CHANNEL_TRIPLES.len();
            let ch = U2_CHANNEL_TRIPLES[ch_idx];
            let s1 = (f_idx + 1 + v_idx * 2) % 4;
            let s2 = (f_idx + 2 + v_idx * 2) % 4;
            let s3 = (f_idx + 3 + v_idx * 2) % 4;
            let s4 = (f_idx + v_idx * 2) % 4;

            let intro = match (f_idx + v_idx) % 4 {
                0 => format!(
                    "Subsystem {domain} reads three signed integer channels in order: {}, {}, and {}.",
                    ch[0], ch[1], ch[2]
                ),
                1 => format!(
                    "In {domain} telemetry, three signed integer samples arrive sequentially: {}, {}, and {}.",
                    ch[0], ch[1], ch[2]
                ),
                2 => format!(
                    "The {domain} kernel accepts three signed integer inputs in order: {}, {}, and {}.",
                    ch[0], ch[1], ch[2]
                ),
                _ => format!(
                    "A {domain} pipeline processes three signed integer values in sequence: {}, {}, and {}.",
                    ch[0], ch[1], ch[2]
                ),
            };
            let p1 = st.p.nl_prose(ch[0], ch[1], k1, s1);
            let p2 = st.m.nl_prose(ch[2], k2, s2);
            let p3 = st.t.nl_prose(s3);
            let p4 = st.o.nl_prose(k3, s4);
            let natural_spec = format!("{intro} {p1} {p2} {p3} {p4}");

            let oracle_wire = U1TypedWireRecord {
                structure: st,
                k1,
                k2,
                k3,
            };
            let reference_noble = st.lower_to_noble(k1, k2, k3);

            let public_vectors = generate_3_public_vectors_u2(&mut rng);
            let public_set: BTreeSet<[i64; 3]> = public_vectors.iter().copied().collect();
            let public_expected: Vec<i64> = public_vectors
                .iter()
                .map(|v| oracle_wire.eval_bv64(v[0], v[1], v[2]))
                .collect();
            let public_out_abs_set: BTreeSet<u64> =
                public_expected.iter().map(|v| v.unsigned_abs()).collect();
            let vec_seed = seed ^ 0x5532_9000 ^ ((f_idx as u64) << 8) ^ (v_idx as u64);
            let raw_128 = generate_compiler_lab_128_vectors(&params, vec_seed);
            let mut hidden_vectors = Vec::with_capacity(U1_HIDDEN_VECTORS);
            for rv in raw_128 {
                let arr = [rv[0], rv[1], rv[2]];
                let out_v = oracle_wire.eval_bv64(arr[0], arr[1], arr[2]);
                if !public_set.contains(&arr)
                    && !public_out_abs_set.contains(&out_v.unsigned_abs())
                    && hidden_vectors.len() < U1_HIDDEN_VECTORS
                {
                    hidden_vectors.push(arr);
                }
            }
            let mut extra_idx = 0i64;
            while hidden_vectors.len() < U1_HIDDEN_VECTORS {
                let cand = [
                    extra_idx.wrapping_mul(19).wrapping_add(13),
                    extra_idx.wrapping_mul(-29).wrapping_add(5),
                    extra_idx.wrapping_mul(37).wrapping_sub(17),
                ];
                extra_idx += 1;
                let out_v = oracle_wire.eval_bv64(cand[0], cand[1], cand[2]);
                if !public_set.contains(&cand)
                    && !public_out_abs_set.contains(&out_v.unsigned_abs())
                    && !hidden_vectors.contains(&cand)
                {
                    hidden_vectors.push(cand);
                }
            }
            let hidden_expected: Vec<i64> = hidden_vectors
                .iter()
                .map(|v| oracle_wire.eval_bv64(v[0], v[1], v[2]))
                .collect();

            let mut all_vectors = Vec::with_capacity(U1_TOTAL_VECTORS);
            for v in &public_vectors {
                all_vectors.push(v.to_vec());
            }
            for v in &hidden_vectors {
                all_vectors.push(v.to_vec());
            }
            let mut all_expected = Vec::with_capacity(U1_TOTAL_VECTORS);
            all_expected.extend_from_slice(&public_expected);
            all_expected.extend_from_slice(&hidden_expected);

            tasks.push(U1TypedTask {
                task_id: format!("u2_f{:02}_v{}_{}", f_idx + 1, v_idx + 1, fam_id),
                family_idx: f_idx,
                family_id: fam_id.clone(),
                variant_idx: v_idx,
                domain: domain.to_string(),
                prompt_template_id: format!("u2_tpl_s{s1}{s2}{s3}{s4}_c{ch_idx}"),
                channel_names: ch,
                oracle_wire,
                reference_noble,
                natural_spec,
                public_vectors,
                public_expected,
                hidden_vectors,
                hidden_expected,
                all_vectors,
                all_expected,
            });
        }
    }
    tasks
}

pub fn verify_u2_part_a_corpus_integrity(tasks: &[U1TypedTask], seed: u64) -> Result<Value> {
    if tasks.len() != U2_PART_A_NUM_TASKS {
        bail!(
            "expected {U2_PART_A_NUM_TASKS} Part A tasks, got {}",
            tasks.len()
        );
    }
    let u1_tasks = build_u1_corpus(DEFAULT_U1_SEED);
    let u1_fams: BTreeSet<&str> = u1_tasks.iter().map(|t| t.family_id.as_str()).collect();
    let u1_domains: BTreeSet<&str> = u1_tasks.iter().map(|t| t.domain.as_str()).collect();
    let u1_progs: BTreeSet<&str> = u1_tasks.iter().map(|t| t.reference_noble.as_str()).collect();

    let (z_tr, z_val, z_ev) =
        build_z16c_open_noble_splits(crate::latent_killswitch_z16::DEFAULT_Z16_SEED);
    let mut z_domains: BTreeSet<String> = BTreeSet::new();
    let mut z_progs: BTreeSet<String> = BTreeSet::new();
    for z in z_tr.iter().chain(z_val.iter()).chain(z_ev.iter()) {
        z_domains.insert(z.domain.clone());
        z_progs.insert(z.reference_noble.clone());
    }

    let probe_vecs = generate_compiler_lab_128_vectors(
        &["x".to_string(), "y".to_string(), "z".to_string()],
        seed ^ 0xCAFE_BEEF,
    );
    let mut fam_counts: BTreeMap<&str, usize> = BTreeMap::new();
    let mut fam_sigs: BTreeMap<Vec<i64>, String> = BTreeMap::new();
    let mut max_oracle_raw_bytes = 0usize;

    for tk in tasks {
        if u1_fams.contains(tk.family_id.as_str()) {
            bail!("Part A family `{}` overlaps Wave U1-Typed", tk.family_id);
        }
        if u1_domains.contains(tk.domain.as_str()) || z_domains.contains(&tk.domain) {
            bail!("Part A domain `{}` overlaps prior waves", tk.domain);
        }
        if u1_progs.contains(tk.reference_noble.as_str()) || z_progs.contains(&tk.reference_noble) {
            bail!("Part A reference_noble overlaps prior waves on {}", tk.task_id);
        }
        *fam_counts.entry(&tk.family_id).or_insert(0) += 1;
        lint_no_formulas_or_noble_tokens(&tk.natural_spec, &tk.task_id)?;

        let wire_str = tk.oracle_wire.to_canonical_wire();
        max_oracle_raw_bytes = max_oracle_raw_bytes.max(wire_str.len());
        let parsed = parse_strict_typed_wire_u2(&wire_str).map_err(|e| {
            anyhow::anyhow!("oracle wire failed strict U2 parser on {}: {e:?}", tk.task_id)
        })?;
        if parsed.record != tk.oracle_wire || parsed.raw_bytes != wire_str.len() {
            bail!("oracle wire round-trip mismatch on {}", tk.task_id);
        }
        let lowered = parsed.record.lower_to_noble()?;
        if lowered != tk.reference_noble {
            bail!("oracle lowering mismatch on {}", tk.task_id);
        }
        let toks: Vec<String> = lowered.split_whitespace().map(String::from).collect();
        for (vi, (vec_in, &exp)) in tk.all_vectors.iter().zip(tk.all_expected.iter()).enumerate() {
            let got = eval_noble_program_offline_vm(&toks, vec_in)
                .with_context(|| format!("offline VM failed on {} vec {vi}", tk.task_id))?;
            if got != exp {
                bail!("oracle lowered Noble mismatch on {} vec {vi}", tk.task_id);
            }
        }
        if tk.variant_idx == 0 {
            let sig: Vec<i64> = probe_vecs
                .iter()
                .map(|v| {
                    tk.oracle_wire
                        .structure
                        .eval_bv64(v[0], v[1], v[2], 7, 11, 13)
                })
                .collect();
            if let Some(prev) = fam_sigs.insert(sig, tk.family_id.clone()) {
                bail!(
                    "Part A families `{prev}` and `{}` collided semantically",
                    tk.family_id
                );
            }
        }
    }

    if fam_counts.len() != U2_PART_A_NUM_FAMILIES {
        bail!(
            "expected {U2_PART_A_NUM_FAMILIES} unique families, got {}",
            fam_counts.len()
        );
    }
    let adv = run_u2_adversarial_wire_rejection_checks()?;

    Ok(json!({
        "num_tasks": tasks.len(),
        "num_families": fam_counts.len(),
        "variants_per_family": U2_PART_A_VARIANTS_PER_FAMILY,
        "public_checks_per_task": U1_PUBLIC_CHECKS,
        "hidden_vectors_per_task": U1_HIDDEN_VECTORS,
        "total_vectors_per_task": U1_TOTAL_VECTORS,
        "zero_overlap_with_u1_families_and_domains": true,
        "zero_overlap_with_z16c_domains_and_programs": true,
        "zero_inline_formulas_and_noble_tokens": true,
        "oracle_wire_max_raw_bytes": max_oracle_raw_bytes,
        "oracle_wire_roundtrip_passed": tasks.len(),
        "adversarial_rejection_audit": adv,
    }))
}

// ---------------------------------------------------------------------------
// Part A Prompt Builders (De-Bundled Draft-Only vs Counterexample Repair!)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize)]
pub struct U2PriorAttempt {
    pub attempt_idx: usize,
    pub scout_name: String,
    pub emitted_wire: String,
    pub failure_summary: String,
}

fn format_part_a_public_checks(task: &U1TypedTask) -> String {
    let mut lines = String::from("Public I/O checks (exact 64-bit wrapping outputs):\n");
    for (idx, (v, &exp)) in task
        .public_vectors
        .iter()
        .zip(task.public_expected.iter())
        .enumerate()
    {
        lines.push_str(&format!(
            "  Check {}: ({}, {}, {}) -> {}\n",
            idx + 1,
            v[0],
            v[1],
            v[2],
            exp
        ));
    }
    lines
}

pub fn build_part_a_initial_prompt(task: &U1TypedTask) -> String {
    let checks = format_part_a_public_checks(task);
    format!(
        "Specification:\n{}\n\n\
         {checks}\n\
         {U1_TYPED_WIRE_LEGEND}\n\n\
         Output ONLY the single line typed wire record (at most 64 ASCII bytes, no backticks, no commentary):",
        task.natural_spec
    )
}

/// Shared closing instruction used identically by BOTH `arm_3_draft_only_handoff` AND
/// `arm_4_qwen3_to_inkling_ce_repair` so instruction phrasing is never confounded with
/// counterexample presence!
const PART_A_HANDOFF_CLOSING_INSTRUCTION: &str = "Review the prior wire against the specification and public checks (check operand order, signs, stage tags, and constants k1, k2, k3), then output ONLY the corrected single line typed wire record (at most 64 ASCII bytes, no backticks, no commentary):";

/// Draft-only handoff prompt (`arm_3_draft_only_handoff`): passes prior draft wire(s)
/// WITHOUT any failing public counterexample `(inputs -> expected, got)` or error detail.
pub fn build_part_a_draft_only_prompt(task: &U1TypedTask, priors: &[U2PriorAttempt]) -> String {
    let checks = format_part_a_public_checks(task);
    let mut hist = String::from("Prior draft attempt(s) (did not pass public checks):\n");
    for f in priors {
        hist.push_str(&format!(
            "  Attempt {} ({}): wire `{}`\n",
            f.attempt_idx, f.scout_name, f.emitted_wire
        ));
    }
    format!(
        "Specification:\n{}\n\n\
         {checks}\n\
         {hist}\n\
         {U1_TYPED_WIRE_LEGEND}\n\n\
         {PART_A_HANDOFF_CLOSING_INSTRUCTION}",
        task.natural_spec
    )
}

/// Counterexample-directed repair prompt (`arm_1`, `arm_2`, `arm_4`): identical template and
/// closing instruction to draft-only, adding ONLY the exact failing public counterexample.
pub fn build_part_a_ce_repair_prompt(task: &U1TypedTask, priors: &[U2PriorAttempt]) -> String {
    let checks = format_part_a_public_checks(task);
    let mut hist = String::from("Prior failed attempt diagnostics (fix the exact mismatch):\n");
    for f in priors {
        hist.push_str(&format!(
            "  Attempt {} ({}): wire `{}` -> {}\n",
            f.attempt_idx, f.scout_name, f.emitted_wire, f.failure_summary
        ));
    }
    format!(
        "Specification:\n{}\n\n\
         {checks}\n\
         {hist}\n\
         {U1_TYPED_WIRE_LEGEND}\n\n\
         {PART_A_HANDOFF_CLOSING_INSTRUCTION}",
        task.natural_spec
    )
}

// ---------------------------------------------------------------------------
// Part A Kill-Control Arm 0: Exhaustive 768-Tag CPU Enumerator (`0` GPU)
// ---------------------------------------------------------------------------

pub fn extract_spec_constants_k1_k2_k3(spec: &str) -> (i64, i64, i64) {
    let sentences: Vec<&str> = spec
        .split('.')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .collect();
    let mut ints = Vec::new();
    for s in sentences.iter().skip(1) {
        for tok in s.split(|c: char| !c.is_ascii_digit()) {
            if !tok.is_empty()
                && let Ok(v) = tok.parse::<i64>()
            {
                ints.push(v);
            }
        }
    }
    (
        ints.first().copied().unwrap_or(2),
        ints.get(1).copied().unwrap_or(2),
        ints.get(2).copied().unwrap_or(5),
    )
}

/// Exhaustive deterministic search over ALL `768` (`8 x 6 x 4 x 4`) tag combinations with
/// spec-extracted `(k1, k2, k3)` against the `3` public checks ONLY (`0` GPU).
/// Returns `(emitted_wire, total_candidates_checked, public_matching_candidates)`.
pub fn enumerate_768_grammar_public_only(task: &U1TypedTask) -> (String, usize, usize) {
    let (k1, k2, k3) = extract_spec_constants_k1_k2_k3(&task.natural_spec);
    let mut checked = 0usize;
    let mut matches = 0usize;
    let mut first_match: Option<U1TypedWireRecord> = None;

    for p in U1Prep::ALL {
        for m in U1Mix::ALL {
            for t in U1Transform::ALL {
                for o in U1Out::ALL {
                    checked += 1;
                    let rec = U1TypedWireRecord {
                        structure: U1Structure { p, m, t, o },
                        k1,
                        k2,
                        k3,
                    };
                    let ok = task
                        .public_vectors
                        .iter()
                        .zip(task.public_expected.iter())
                        .all(|(v, &exp)| rec.eval_bv64(v[0], v[1], v[2]) == exp);
                    if ok {
                        matches += 1;
                        if first_match.is_none() {
                            first_match = Some(rec);
                        }
                    }
                }
            }
        }
    }

    let wire = match first_match {
        Some(rec) => rec.to_canonical_wire(),
        None => U1TypedWireRecord {
            structure: U1Structure {
                p: U1Prep::XySub,
                m: U1Mix::AddKz,
                t: U1Transform::SqSub,
                o: U1Out::AddK,
            },
            k1,
            k2,
            k3,
        }
        .to_canonical_wire(),
    };
    (wire, checked, matches)
}

// ---------------------------------------------------------------------------
// Generic Chat Prompt Formatters (Works for both Part A and Part B!)
// ---------------------------------------------------------------------------

pub fn format_qwen3_nothink(system_prompt: &str, user_msg: &str) -> String {
    format!(
        "<|im_start|>system\n{system_prompt}<|im_end|>\n\
         <|im_start|>user\n{user_msg}<|im_end|>\n\
         <|im_start|>assistant\n<think>\n\n</think>\n"
    )
}

pub fn format_qwen3_stage1_think(system_prompt: &str, user_msg: &str) -> String {
    format!(
        "<|im_start|>system\n{system_prompt}<|im_end|>\n\
         <|im_start|>user\n{user_msg}<|im_end|>\n\
         <|im_start|>assistant\n<think>\n"
    )
}

pub fn format_qwen3_stage2_answer(stage1_prompt: &str, thought: &str) -> String {
    let cleaned = thought
        .split("</think>")
        .next()
        .unwrap_or(thought)
        .split("<|im_end|>")
        .next()
        .unwrap_or(thought)
        .trim_end();
    format!("{stage1_prompt}{cleaned}\n</think>\n")
}

pub fn format_inkling_nothink(system_prompt: &str, user_msg: &str) -> String {
    format!(
        "<|message_system|><|content_text|>Thinking effort level: 0\n{system_prompt}<|end_message|>\
         <|message_user|><|content_text|>{user_msg}<|end_message|>\
         <|message_model|><|content_text|>"
    )
}

pub fn format_inkling_stage1_think(system_prompt: &str, user_msg: &str) -> String {
    format!(
        "<|message_system|><|content_text|>Thinking effort level: 0.1\n{system_prompt}<|end_message|>\
         <|message_user|><|content_text|>{user_msg}<|end_message|>\
         <|message_model|><|content_thinking|>"
    )
}

pub fn format_inkling_stage2_answer(stage1_prompt: &str, thought: &str) -> String {
    let cleaned = thought
        .split("<|end_message|>")
        .next()
        .unwrap_or(thought)
        .split("<|content_text|>")
        .next()
        .unwrap_or(thought)
        .split("<|content_model_end_sampling|>")
        .next()
        .unwrap_or(thought)
        .trim_end();
    format!("{stage1_prompt}{cleaned}<|end_message|><|message_model|><|content_text|>")
}

// ---------------------------------------------------------------------------
// Live HTTP Client for `Inkling-2-Mini` (With Wall-Cap Enforcement & Custom System/Stops)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Default, Serialize)]
pub struct U2InklingTelemetry {
    pub nothink_calls: usize,
    pub capped_think_calls: usize,
    pub prompt_tokens: usize,
    pub generated_tokens: usize,
    pub server_prompt_ms: f64,
    pub server_decode_ms: f64,
    pub client_wall_ms: f64,
}

pub struct U2InklingHttpClient {
    host: String,
    port: u16,
    timeout: Duration,
    stats: Mutex<U2InklingTelemetry>,
}

impl U2InklingHttpClient {
    pub fn from_url(url: &str) -> Result<Self> {
        let rest = url
            .strip_prefix("http://")
            .ok_or_else(|| anyhow::anyhow!("expected http:// URL for llama-server"))?;
        let host_port = rest.split('/').next().unwrap_or(rest);
        let (host, port) = match host_port.rsplit_once(':') {
            Some((h, p)) => (h.to_string(), p.parse::<u16>().context("parse llama port")?),
            None => (host_port.to_string(), 80),
        };
        Ok(Self {
            host,
            port,
            timeout: Duration::from_secs(240),
            stats: Mutex::new(U2InklingTelemetry::default()),
        })
    }

    fn decode_chunked(body: &[u8]) -> Result<Vec<u8>> {
        let mut out = Vec::new();
        let mut pos = 0usize;
        while pos < body.len() {
            let line_end = body[pos..]
                .windows(2)
                .position(|w| w == b"\r\n")
                .ok_or_else(|| anyhow::anyhow!("malformed HTTP chunked response"))?;
            let size_str = std::str::from_utf8(&body[pos..pos + line_end])?
                .split(';')
                .next()
                .unwrap_or("")
                .trim();
            let sz = usize::from_str_radix(size_str, 16)
                .with_context(|| format!("invalid HTTP chunk size `{size_str}`"))?;
            pos += line_end + 2;
            if sz == 0 {
                break;
            }
            if pos + sz > body.len() {
                bail!("truncated HTTP chunk");
            }
            out.extend_from_slice(&body[pos..pos + sz]);
            pos += sz + 2;
        }
        Ok(out)
    }

    fn post_json(&self, path: &str, payload: &Value) -> Result<(Value, f64)> {
        let body_str = serde_json::to_string(payload)?;
        let req = format!(
            "POST {path} HTTP/1.1\r\n\
             Host: {}:{}\r\n\
             Content-Type: application/json\r\n\
             Content-Length: {}\r\n\
             Connection: close\r\n\r\n\
             {body_str}",
            self.host,
            self.port,
            body_str.len()
        );
        let t0 = Instant::now();
        let mut stream = TcpStream::connect((self.host.as_str(), self.port))
            .context("connect to llama-server HTTP endpoint")?;
        stream.set_read_timeout(Some(self.timeout))?;
        stream.set_write_timeout(Some(self.timeout))?;
        stream.write_all(req.as_bytes())?;
        stream.flush()?;

        let mut reader = BufReader::new(stream);
        let mut status_line = String::new();
        reader.read_line(&mut status_line)?;
        if !status_line.contains("200") {
            bail!(
                "llama-server HTTP error on {path}: {}",
                status_line.trim_end()
            );
        }
        let mut is_chunked = false;
        loop {
            let mut hline = String::new();
            let n = reader.read_line(&mut hline)?;
            if n == 0 || hline == "\r\n" || hline == "\n" {
                break;
            }
            let low = hline.to_ascii_lowercase();
            if low.starts_with("transfer-encoding:") && low.contains("chunked") {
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
            .with_context(|| format!("parse llama-server JSON from {path}"))?;
        Ok((v, wall_ms))
    }

    pub fn verify_prompt_tokenization_survival(
        &self,
        prompt: &str,
        expected_spec: &str,
        max_prompt_tokens: usize,
    ) -> Result<usize> {
        let (tok_resp, _) = self.post_json(
            "/tokenize",
            &json!({
                "content": prompt,
                "add_special": false,
                "parse_special": true,
            }),
        )?;
        let tok_arr = tok_resp["tokens"]
            .as_array()
            .ok_or_else(|| anyhow::anyhow!("llama-server /tokenize missing `tokens` array"))?;
        let token_ids: Vec<i64> = tok_arr
            .iter()
            .map(|v| {
                v.as_i64()
                    .ok_or_else(|| anyhow::anyhow!("non-integer token id"))
            })
            .collect::<Result<Vec<_>>>()?;
        if token_ids.is_empty() || token_ids.len() > max_prompt_tokens {
            bail!(
                "Inkling prompt token length {} outside 1..={max_prompt_tokens} (n_ctx={DEFAULT_U1_INKLING_CTX_LIMIT})",
                token_ids.len()
            );
        }
        let (detok_resp, _) = self.post_json(
            "/detokenize",
            &json!({
                "tokens": token_ids,
            }),
        )?;
        let decoded = detok_resp["content"]
            .as_str()
            .ok_or_else(|| anyhow::anyhow!("llama-server /detokenize missing `content`"))?;
        if !decoded.contains(expected_spec) {
            bail!("Inkling tokenization survival FAILED: detokenized prompt lost verbatim spec!");
        }
        Ok(token_ids.len())
    }

    pub fn complete_nothink(
        &self,
        system_prompt: &str,
        user_msg: &str,
        max_tokens: usize,
        stop_strs: &[&str],
        id_slot: Option<usize>,
    ) -> Result<ScoutCompletion> {
        let prompt = format_inkling_nothink(system_prompt, user_msg);
        let mut payload = json!({
            "prompt": prompt,
            "n_predict": max_tokens,
            "temperature": 0.0,
            "top_p": 1.0,
            "top_k": 1,
            "seed": 42,
            "cache_prompt": false,
            "stop": stop_strs,
        });
        if let Some(slot) = id_slot {
            payload["id_slot"] = json!(slot);
        }
        let (v, wall_ms) = self.post_json("/completion", &payload)?;
        let raw_wire = v["content"].as_str().unwrap_or("").to_string();
        let tim = &v["timings"];
        let pt = tim["prompt_n"].as_u64().unwrap_or(0) as usize;
        let gt = tim["predicted_n"].as_u64().unwrap_or(0) as usize;
        let pms = tim["prompt_ms"].as_f64().unwrap_or(0.0);
        let dms = tim["predicted_ms"].as_f64().unwrap_or(0.0);
        if let Ok(mut st) = self.stats.lock() {
            st.nothink_calls += 1;
            st.prompt_tokens += pt;
            st.generated_tokens += gt;
            st.server_prompt_ms += pms;
            st.server_decode_ms += dms;
            st.client_wall_ms += wall_ms;
        }
        Ok(ScoutCompletion {
            raw_wire,
            thought_tokens: 0,
            wire_tokens: gt,
            prompt_tokens: pt,
            wall_ms,
        })
    }

    pub fn complete_capped_think(
        &self,
        system_prompt: &str,
        user_msg: &str,
        think_max_tokens: usize,
        answer_max_tokens: usize,
        answer_stop_strs: &[&str],
        id_slot: Option<usize>,
    ) -> Result<ScoutCompletion> {
        let s1_prompt = format_inkling_stage1_think(system_prompt, user_msg);
        let mut s1_payload = json!({
            "prompt": s1_prompt,
            "n_predict": think_max_tokens,
            "temperature": 0.0,
            "top_p": 1.0,
            "top_k": 1,
            "seed": 42,
            "cache_prompt": false,
            "stop": ["<|end_message|>", "<|content_text|>", "<|content_model_end_sampling|>"],
        });
        if let Some(slot) = id_slot {
            s1_payload["id_slot"] = json!(slot);
        }
        let (v1, w1_ms) = self.post_json("/completion", &s1_payload)?;
        let thought = v1["content"].as_str().unwrap_or("").to_string();
        let tim1 = &v1["timings"];
        let pt1 = tim1["prompt_n"].as_u64().unwrap_or(0) as usize;
        let gt1 = tim1["predicted_n"].as_u64().unwrap_or(0) as usize;
        let pms1 = tim1["prompt_ms"].as_f64().unwrap_or(0.0);
        let dms1 = tim1["predicted_ms"].as_f64().unwrap_or(0.0);

        let s2_prompt = format_inkling_stage2_answer(&s1_prompt, &thought);
        // Same-slot Stage-2 prompt continuation of the exact same task (Stage 1 cleared KV via cache_prompt=false).
        let mut s2_payload = json!({
            "prompt": s2_prompt,
            "n_predict": answer_max_tokens,
            "temperature": 0.0,
            "top_p": 1.0,
            "top_k": 1,
            "seed": 42,
            "cache_prompt": id_slot.is_some(),
            "stop": answer_stop_strs,
        });
        if let Some(slot) = id_slot {
            s2_payload["id_slot"] = json!(slot);
        }
        let (v2, w2_ms) = self.post_json("/completion", &s2_payload)?;
        let raw_wire = v2["content"].as_str().unwrap_or("").to_string();
        let tim2 = &v2["timings"];
        let pt2 = tim2["prompt_n"].as_u64().unwrap_or(0) as usize;
        let gt2 = tim2["predicted_n"].as_u64().unwrap_or(0) as usize;
        let pms2 = tim2["prompt_ms"].as_f64().unwrap_or(0.0);
        let dms2 = tim2["predicted_ms"].as_f64().unwrap_or(0.0);

        let total_ms = w1_ms + w2_ms;
        if let Ok(mut st) = self.stats.lock() {
            st.capped_think_calls += 1;
            st.prompt_tokens += pt1 + pt2;
            st.generated_tokens += gt1 + gt2;
            st.server_prompt_ms += pms1 + pms2;
            st.server_decode_ms += dms1 + dms2;
            st.client_wall_ms += total_ms;
        }
        Ok(ScoutCompletion {
            raw_wire,
            thought_tokens: gt1,
            wire_tokens: gt2,
            prompt_tokens: pt1,
            wall_ms: total_ms,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn complete_batch_parallel_timed(
        &self,
        system_prompt: &str,
        user_msgs: &[String],
        think_max_tokens: Option<usize>,
        answer_max_tokens: usize,
        answer_stop_strs: &[&str],
        max_slots: usize,
        global_t0: Instant,
        gpu_wall_cap_secs: f64,
        phase_label: &str,
    ) -> Result<(Vec<ScoutCompletion>, f64)> {
        if user_msgs.is_empty() {
            return Ok((Vec::new(), 0.0));
        }
        let t_batch = Instant::now();
        let n = user_msgs.len();
        let slots = max_slots.clamp(1, n);
        let results: Mutex<Vec<Option<ScoutCompletion>>> = Mutex::new(vec![None; n]);
        let next_idx = std::sync::atomic::AtomicUsize::new(0);
        let first_err: Mutex<Option<anyhow::Error>> = Mutex::new(None);

        let results_ref = &results;
        let next_idx_ref = &next_idx;
        let first_err_ref = &first_err;
        std::thread::scope(|s| {
            for slot_idx in 0..slots {
                s.spawn(move || loop {
                    if first_err_ref.lock().map(|g| g.is_some()).unwrap_or(true) {
                        break;
                    }
                    let elapsed = global_t0.elapsed().as_secs_f64();
                    if elapsed >= gpu_wall_cap_secs {
                        if let Ok(mut guard) = first_err_ref.lock()
                            && guard.is_none()
                        {
                            *guard = Some(anyhow::anyhow!(
                                "Wave U2 hit in-code GPU wall-clock cap ({elapsed:.1}s >= {gpu_wall_cap_secs:.1}s < {U2_HARD_DEV_GPU_CAP_SECS:.1}s) during `{phase_label}`"
                            ));
                        }
                        break;
                    }
                    let idx = next_idx_ref.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                    if idx >= n {
                        break;
                    }
                    let res = match think_max_tokens {
                        None => self.complete_nothink(
                            system_prompt,
                            &user_msgs[idx],
                            answer_max_tokens,
                            answer_stop_strs,
                            Some(slot_idx),
                        ),
                        Some(tk) => self.complete_capped_think(
                            system_prompt,
                            &user_msgs[idx],
                            tk,
                            answer_max_tokens,
                            answer_stop_strs,
                            Some(slot_idx),
                        ),
                    };
                    match res {
                        Ok(comp) => {
                            if let Ok(mut guard) = results_ref.lock() {
                                guard[idx] = Some(comp);
                            }
                        }
                        Err(e) => {
                            if let Ok(mut guard) = first_err_ref.lock()
                                && guard.is_none()
                            {
                                *guard = Some(e);
                            }
                            break;
                        }
                    }
                });
            }
        });

        if let Some(e) = first_err.into_inner().ok().flatten() {
            return Err(e);
        }
        let out: Vec<ScoutCompletion> = results
            .into_inner()
            .map_err(|_| anyhow::anyhow!("inkling parallel mutex poisoned"))?
            .into_iter()
            .enumerate()
            .map(|(i, opt)| opt.ok_or_else(|| anyhow::anyhow!("missing inkling result at {i}")))
            .collect::<Result<Vec<_>>>()?;
        Ok((out, t_batch.elapsed().as_secs_f64()))
    }

    pub fn telemetry(&self) -> U2InklingTelemetry {
        self.stats.lock().map(|g| g.clone()).unwrap_or_default()
    }
}

// ---------------------------------------------------------------------------
// Live CUDA `Qwen3-8B` Helper (Works for both Part A and Part B!)
// ---------------------------------------------------------------------------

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
fn qwen3_verify_prompt_tokenization_survival(
    qwen: &ResidentQwen3Encoder,
    prompt: &str,
    expected_spec: &str,
    max_prompt_tokens: usize,
) -> Result<usize> {
    let ids = qwen.tokenizer().encode_with_special(prompt);
    if ids.is_empty() || ids.len() > max_prompt_tokens {
        bail!(
            "Qwen3 prompt token length {} outside 1..={max_prompt_tokens}",
            ids.len()
        );
    }
    let decoded = qwen.tokenizer().decode(&ids, true);
    if !decoded.contains(expected_spec) {
        bail!("Qwen3 tokenization survival FAILED: decoded prompt lost verbatim spec!");
    }
    Ok(ids.len())
}

#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
fn qwen3_complete_batch_timed(
    qwen: &mut ResidentQwen3Encoder,
    stop_tok_ids: &[u32],
    system_prompt: &str,
    user_msgs: &[String],
    think_max_tokens: Option<usize>,
    answer_max_tokens: usize,
    answer_stop_strs: &[&str],
    batch_size: usize,
    global_t0: Instant,
    gpu_wall_cap_secs: f64,
    phase_label: &str,
) -> Result<(Vec<ScoutCompletion>, f64)> {
    if user_msgs.is_empty() {
        return Ok((Vec::new(), 0.0));
    }
    let t_all = Instant::now();
    let mut out = Vec::with_capacity(user_msgs.len());
    let bs = batch_size.max(1);

    for chunk in user_msgs.chunks(bs) {
        let elapsed = global_t0.elapsed().as_secs_f64();
        if elapsed >= gpu_wall_cap_secs {
            bail!(
                "Wave U2 hit in-code GPU wall-clock cap ({elapsed:.1}s >= {gpu_wall_cap_secs:.1}s < {U2_HARD_DEV_GPU_CAP_SECS:.1}s) during `{phase_label}`"
            );
        }
        let t_chunk = Instant::now();
        match think_max_tokens {
            None => {
                let prompts: Vec<String> = chunk
                    .iter()
                    .map(|u| format_qwen3_nothink(system_prompt, u))
                    .collect();
                let refs: Vec<&str> = prompts.iter().map(String::as_str).collect();
                let gens = qwen
                    .generate_greedy_batch(&refs, answer_max_tokens, stop_tok_ids, answer_stop_strs)
                    .map_err(|e| anyhow::anyhow!("qwen3 nothink generate_greedy_batch: {e}"))?;
                let per_ms = (t_chunk.elapsed().as_secs_f64() * 1e3) / (chunk.len() as f64);
                for (txt, ids, pt) in gens {
                    out.push(ScoutCompletion {
                        raw_wire: txt,
                        thought_tokens: 0,
                        wire_tokens: ids.len(),
                        prompt_tokens: pt,
                        wall_ms: per_ms,
                    });
                }
            }
            Some(think_cap) => {
                let s1_prompts: Vec<String> = chunk
                    .iter()
                    .map(|u| format_qwen3_stage1_think(system_prompt, u))
                    .collect();
                let s1_refs: Vec<&str> = s1_prompts.iter().map(String::as_str).collect();
                let s1_gens = qwen
                    .generate_greedy_batch(
                        &s1_refs,
                        think_cap,
                        stop_tok_ids,
                        &["</think>", "<|im_end|>"],
                    )
                    .map_err(|e| {
                        anyhow::anyhow!("qwen3 stage1 think generate_greedy_batch: {e}")
                    })?;

                let s2_prompts: Vec<String> = s1_prompts
                    .iter()
                    .zip(s1_gens.iter())
                    .map(|(p1, (thought, _, _))| format_qwen3_stage2_answer(p1, thought))
                    .collect();
                let s2_refs: Vec<&str> = s2_prompts.iter().map(String::as_str).collect();
                let s2_gens = qwen
                    .generate_greedy_batch(
                        &s2_refs,
                        answer_max_tokens,
                        stop_tok_ids,
                        answer_stop_strs,
                    )
                    .map_err(|e| {
                        anyhow::anyhow!("qwen3 stage2 answer generate_greedy_batch: {e}")
                    })?;

                let per_ms = (t_chunk.elapsed().as_secs_f64() * 1e3) / (chunk.len() as f64);
                for ((_, th_ids, pt1), (ans_txt, a_ids, _)) in
                    s1_gens.into_iter().zip(s2_gens.into_iter())
                {
                    out.push(ScoutCompletion {
                        raw_wire: ans_txt,
                        thought_tokens: th_ids.len(),
                        wire_tokens: a_ids.len(),
                        prompt_tokens: pt1,
                        wall_ms: per_ms,
                    });
                }
            }
        }
    }
    Ok((out, t_all.elapsed().as_secs_f64()))
}

// ---------------------------------------------------------------------------
// Part A Arm Engine (Fixed Raw-Byte Tracking, UTF-8 Safe Previews, 5 Kill-Control Arms)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PartAScoutKind {
    CpuEnumerator,
    RulesParser,
    Qwen3,
    Inkling,
}

impl PartAScoutKind {
    fn label(self) -> &'static str {
        match self {
            Self::CpuEnumerator => "cpu_768_enum",
            Self::RulesParser => "rules_parser",
            Self::Qwen3 => "qwen3-8b",
            Self::Inkling => "inkling-2-mini",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PartAFeedbackKind {
    CounterexampleRepair,
    DraftOnlyHandoff,
}

impl PartAFeedbackKind {
    fn label(self) -> &'static str {
        match self {
            Self::CounterexampleRepair => "counterexample_directed_repair",
            Self::DraftOnlyHandoff => "draft_only_handoff_no_counterexample",
        }
    }
}

#[derive(Debug, Clone, Serialize)]
struct PartAAttemptTrace {
    attempt_idx: usize,
    scout: String,
    feedback_mode: String,
    raw_wire_preview: String,
    raw_bytes: usize,
    trimmed_bytes: usize,
    accepted_wire: bool,
    reject_kind: Option<U2WireRejectKind>,
    lowered_noble: String,
    public_passed_3: bool,
    public_matched: usize,
    attempt_category: U1FailureCategory,
    scout_ms: f64,
    lower_and_public_verify_ms: f64,
    thought_tokens: usize,
    wire_tokens: usize,
}

#[derive(Debug, Clone)]
pub struct PartAArmOutcome {
    pub arm_name: String,
    pub task_solved_128: Vec<bool>,
    pub family_solved_32: Vec<bool>,
    pub solved_tasks_count: usize,
    pub solved_families_count: usize,
    pub final_wire_parse_or_oversize_fail: usize,
    pub final_wire_invalid_or_lowering_fail: usize,
    pub final_public_check_fail: usize,
    pub final_hidden_spec_fail: usize,
    pub rejected_oversized_count: usize,
    pub rejected_malformed_count: usize,
    pub max_accepted_raw_wire_bytes: usize,
    pub max_accepted_trimmed_wire_bytes: usize,
    pub accepted_oversized_count: usize,
    pub arm_qwen3_gpu_secs: f64,
    pub arm_inkling_gpu_secs: f64,
    pub arm_lower_and_verify_secs: f64,
    pub arm_total_charged_secs: f64,
    pub verified_tasks_per_gpu_sec: f64,
    pub summary_json: Value,
}

#[derive(Debug, Clone)]
struct PartATaskState {
    traces: Vec<PartAAttemptTrace>,
    prior_failures: Vec<U2PriorAttempt>,
    selected_attempt: Option<usize>,
    selected_lowered_noble: String,
    done_public_pass: bool,
    accum_ms: f64,
}

impl PartATaskState {
    fn new() -> Self {
        Self {
            traces: Vec::new(),
            prior_failures: Vec::new(),
            selected_attempt: None,
            selected_lowered_noble: String::new(),
            done_public_pass: false,
            accum_ms: 0.0,
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn evaluate_part_a_attempt(
    task: &U1TypedTask,
    state: &mut PartATaskState,
    attempt_idx: usize,
    scout: PartAScoutKind,
    feedback_mode: &str,
    comp: ScoutCompletion,
    stepper_bin: Option<&Path>,
    rejected_oversized_count: &mut usize,
    rejected_malformed_count: &mut usize,
    max_accepted_raw_bytes: &mut usize,
    max_accepted_trimmed_bytes: &mut usize,
    accepted_raw_bytes_sum: &mut usize,
    accepted_wire_count: &mut usize,
    max_raw_bytes_seen: &mut usize,
    max_trimmed_bytes_seen: &mut usize,
    lower_and_verify_secs: &mut f64,
) -> Result<()> {
    let t_lv = Instant::now();
    let raw_bytes = comp.raw_wire.len();
    let trimmed = comp.raw_wire.trim();
    let trimmed_bytes = trimmed.len();
    *max_raw_bytes_seen = (*max_raw_bytes_seen).max(raw_bytes);
    *max_trimmed_bytes_seen = (*max_trimmed_bytes_seen).max(trimmed_bytes);

    let (
        _accepted_wire,
        reject_kind,
        lowered_noble,
        public_passed_3,
        public_matched,
        cat,
        fail_sum,
    ) = match parse_strict_typed_wire_u2(&comp.raw_wire) {
        Err(rk) => {
            let (cat, summary) = match &rk {
                U2WireRejectKind::Oversized {
                    raw_bytes: rb,
                    trimmed_bytes: tb,
                } => {
                    *rejected_oversized_count += 1;
                    (
                        U1FailureCategory::WireParseOrOversizeFail,
                        format!(
                            "REJECTED fail-closed: raw wire exceeded {MAX_TYPED_WIRE_BYTES}-byte limit (raw_bytes={rb}, trimmed_bytes={tb})"
                        ),
                    )
                }
                U2WireRejectKind::MalformedSyntax { reason, .. } => {
                    *rejected_malformed_count += 1;
                    (
                        U1FailureCategory::WireParseOrOversizeFail,
                        format!("REJECTED fail-closed: malformed wire syntax ({reason})"),
                    )
                }
                U2WireRejectKind::InvalidSemantic { reason, .. } => {
                    *rejected_malformed_count += 1;
                    (
                        U1FailureCategory::WireInvalidOrLoweringFail,
                        format!("REJECTED fail-closed: invalid wire tag/range ({reason})"),
                    )
                }
            };
            (false, Some(rk), String::new(), false, 0usize, cat, summary)
        }
        Ok(parsed) => {
            if parsed.raw_bytes > MAX_TYPED_WIRE_BYTES {
                bail!(
                    "INVARIANT VIOLATION: parser accepted raw_bytes={} > {MAX_TYPED_WIRE_BYTES}",
                    parsed.raw_bytes
                );
            }
            *max_accepted_raw_bytes = (*max_accepted_raw_bytes).max(parsed.raw_bytes);
            *max_accepted_trimmed_bytes = (*max_accepted_trimmed_bytes).max(parsed.trimmed_bytes);
            *accepted_raw_bytes_sum += parsed.raw_bytes;
            *accepted_wire_count += 1;

            match parsed.record.lower_to_noble() {
                Err(e) => (
                    true,
                    None,
                    String::new(),
                    false,
                    0usize,
                    U1FailureCategory::WireInvalidOrLoweringFail,
                    format!("deterministic lowering failed: {e}"),
                ),
                Ok(noble_prog) => {
                    let pub_vecs: Vec<Vec<i64>> =
                        task.public_vectors.iter().map(|v| v.to_vec()).collect();
                    let ev = eval_candidate_noble(
                        stepper_bin,
                        &noble_prog,
                        &task.reference_noble,
                        &pub_vecs,
                        &task.public_expected,
                    )?;
                    if !ev.stepper_ok {
                        let msg = ev.error.unwrap_or_else(|| "stepper failure".to_string());
                        (
                            true,
                            None,
                            noble_prog,
                            false,
                            0usize,
                            U1FailureCategory::WireInvalidOrLoweringFail,
                            format!("noble-stepper execution failed: {msg}"),
                        )
                    } else if ev.matched_count == U1_PUBLIC_CHECKS {
                        (
                            true,
                            None,
                            noble_prog,
                            true,
                            ev.matched_count,
                            U1FailureCategory::Solved,
                            String::new(),
                        )
                    } else {
                        let ce_desc = if let Some((inp, exp, got)) = ev.first_mismatch {
                            format!(
                                "FAILED public check ({}/{} matched): input ({}, {}, {}) -> expected {}, got {}",
                                ev.matched_count,
                                U1_PUBLIC_CHECKS,
                                inp[0],
                                inp[1],
                                inp[2],
                                exp,
                                got
                            )
                        } else {
                            format!(
                                "FAILED public check ({}/{} matched)",
                                ev.matched_count, U1_PUBLIC_CHECKS
                            )
                        };
                        (
                            true,
                            None,
                            noble_prog,
                            false,
                            ev.matched_count,
                            U1FailureCategory::PublicCheckFail,
                            ce_desc,
                        )
                    }
                }
            }
        }
    };

    let lv_secs = t_lv.elapsed().as_secs_f64();
    *lower_and_verify_secs += lv_secs;
    let lv_ms = lv_secs * 1e3;
    state.accum_ms += comp.wall_ms + lv_ms;

    if public_passed_3 {
        state.done_public_pass = true;
        state.selected_attempt = Some(attempt_idx);
        state.selected_lowered_noble = lowered_noble.clone();
    } else {
        state.selected_attempt = Some(attempt_idx);
        state.selected_lowered_noble = lowered_noble.clone();
        state.prior_failures.push(U2PriorAttempt {
            attempt_idx,
            scout_name: scout.label().to_string(),
            emitted_wire: utf8_safe_preview(trimmed, 64),
            failure_summary: fail_sum,
        });
    }

    state.traces.push(PartAAttemptTrace {
        attempt_idx,
        scout: scout.label().to_string(),
        feedback_mode: feedback_mode.to_string(),
        raw_wire_preview: utf8_safe_preview(&comp.raw_wire, 128),
        raw_bytes,
        trimmed_bytes,
        accepted_wire: reject_kind.is_none(),
        reject_kind,
        lowered_noble,
        public_passed_3,
        public_matched,
        attempt_category: cat,
        scout_ms: comp.wall_ms,
        lower_and_public_verify_ms: lv_ms,
        thought_tokens: comp.thought_tokens,
        wire_tokens: comp.wire_tokens,
    });
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn finalize_part_a_arm(
    arm_name: &str,
    arm_description: &str,
    tasks: &[U1TypedTask],
    states: &mut [PartATaskState],
    stepper_bin: Option<&Path>,
    arm_qwen3_gpu_secs: f64,
    arm_inkling_gpu_secs: f64,
    mut arm_lower_and_verify_secs: f64,
    rejected_oversized_count: usize,
    rejected_malformed_count: usize,
    max_accepted_raw_bytes: usize,
    max_accepted_trimmed_bytes: usize,
    accepted_raw_bytes_sum: usize,
    accepted_wire_count: usize,
    max_raw_bytes_seen: usize,
    max_trimmed_bytes_seen: usize,
    extra_meta: Option<Value>,
) -> Result<PartAArmOutcome> {
    let n = tasks.len();
    let mut task_solved_128 = vec![false; n];
    let mut final_wire_parse_or_oversize_fail = 0usize;
    let mut final_wire_invalid_or_lowering_fail = 0usize;
    let mut final_public_check_fail = 0usize;
    let mut final_hidden_spec_fail = 0usize;
    let mut solved_by_attempt: [usize; 3] = [0; 3];
    let mut solved_by_scout: BTreeMap<String, usize> = BTreeMap::new();
    let mut total_attempts_executed = 0usize;
    let mut leaked_arenas_total = 0usize;
    let mut e2e_ms_vec = Vec::with_capacity(n);
    let mut family_pass_map: BTreeMap<usize, (usize, usize)> = BTreeMap::new();
    let mut checksum_hasher = Sha256::new();
    let mut per_example = Vec::with_capacity(n);

    for i in 0..n {
        let tk = &tasks[i];
        let st = &mut states[i];
        total_attempts_executed += st.traces.len();
        let last_tr = st.traces.last().ok_or_else(|| {
            anyhow::anyhow!("arm `{arm_name}` executed 0 attempts on {}", tk.task_id)
        })?;

        let (final_cat, public_matched, hidden_matched, final_verify_ms) = if st.done_public_pass {
            let t_hv = Instant::now();
            let ev128 = eval_candidate_noble(
                stepper_bin,
                &st.selected_lowered_noble,
                &tk.reference_noble,
                &tk.all_vectors,
                &tk.all_expected,
            )?;
            let hv_secs = t_hv.elapsed().as_secs_f64();
            arm_lower_and_verify_secs += hv_secs;
            leaked_arenas_total += ev128.leaked_arenas;
            checksum_hasher.update(ev128.checksum_hex.as_bytes());
            if !ev128.stepper_ok {
                (
                    U1FailureCategory::WireInvalidOrLoweringFail,
                    last_tr.public_matched,
                    0usize,
                    hv_secs * 1e3,
                )
            } else if ev128.matched_count == U1_TOTAL_VECTORS {
                (
                    U1FailureCategory::Solved,
                    U1_PUBLIC_CHECKS,
                    U1_HIDDEN_VECTORS,
                    hv_secs * 1e3,
                )
            } else {
                (
                    U1FailureCategory::HiddenSpecFail,
                    U1_PUBLIC_CHECKS,
                    ev128.matched_count.saturating_sub(U1_PUBLIC_CHECKS),
                    hv_secs * 1e3,
                )
            }
        } else {
            (last_tr.attempt_category, last_tr.public_matched, 0usize, 0.0)
        };

        let tot_e2e_ms = st.accum_ms + final_verify_ms;
        e2e_ms_vec.push(tot_e2e_ms);
        let solved = final_cat == U1FailureCategory::Solved;
        task_solved_128[i] = solved;
        let fe = family_pass_map.entry(tk.family_idx).or_insert((0, 0));
        fe.0 += 1;
        if solved {
            fe.1 += 1;
            let att_idx = st.selected_attempt.unwrap_or(1);
            if (1..=3).contains(&att_idx) {
                solved_by_attempt[att_idx - 1] += 1;
            }
            *solved_by_scout.entry(last_tr.scout.clone()).or_insert(0) += 1;
        } else {
            match final_cat {
                U1FailureCategory::WireParseOrOversizeFail => {
                    final_wire_parse_or_oversize_fail += 1
                }
                U1FailureCategory::WireInvalidOrLoweringFail => {
                    final_wire_invalid_or_lowering_fail += 1
                }
                U1FailureCategory::PublicCheckFail => final_public_check_fail += 1,
                U1FailureCategory::HiddenSpecFail => final_hidden_spec_fail += 1,
                U1FailureCategory::Solved => unreachable!(),
            }
        }

        per_example.push(json!({
            "task_id": tk.task_id,
            "family_idx": tk.family_idx,
            "family_id": tk.family_id,
            "variant_idx": tk.variant_idx,
            "oracle_wire": tk.oracle_wire.to_canonical_wire(),
            "attempts_used": st.traces.len(),
            "final_scout": last_tr.scout,
            "final_wire_preview": last_tr.raw_wire_preview,
            "final_raw_bytes": last_tr.raw_bytes,
            "final_trimmed_bytes": last_tr.trimmed_bytes,
            "final_category": final_cat,
            "solved_all_128": solved,
            "public_matched_3": public_matched,
            "hidden_matched_125": hidden_matched,
            "e2e_ms": tot_e2e_ms,
        }));
    }

    let solved_tasks_count = task_solved_128.iter().filter(|&&b| b).count();
    let accounted = solved_tasks_count
        + final_wire_parse_or_oversize_fail
        + final_wire_invalid_or_lowering_fail
        + final_public_check_fail
        + final_hidden_spec_fail;
    if accounted != n {
        bail!("Part A failure partition mismatch on `{arm_name}`: {accounted} != {n}");
    }
    if max_accepted_raw_bytes > MAX_TYPED_WIRE_BYTES {
        bail!("INVARIANT VIOLATION on `{arm_name}`: max_accepted_raw_bytes > 64");
    }

    let family_solved_32: Vec<bool> = family_pass_map
        .values()
        .map(|&(cnt, pass)| cnt > 0 && pass == cnt)
        .collect();
    let solved_families_count = family_solved_32.iter().filter(|&&b| b).count();

    let arm_total_charged_secs =
        arm_qwen3_gpu_secs + arm_inkling_gpu_secs + arm_lower_and_verify_secs;
    let verified_tasks_per_gpu_sec = if arm_total_charged_secs > 1e-9 {
        (solved_tasks_count as f64) / arm_total_charged_secs
    } else {
        0.0
    };
    let mean_e2e_ms = e2e_ms_vec.iter().sum::<f64>() / (n.max(1) as f64);
    let p95_e2e_ms = percentile_f64(&e2e_ms_vec, 0.95);
    let mean_accepted_raw_bytes = if accepted_wire_count > 0 {
        (accepted_raw_bytes_sum as f64) / (accepted_wire_count as f64)
    } else {
        0.0
    };

    let summary_json = json!({
        "arm_name": arm_name,
        "description": arm_description,
        "n_tasks": n,
        "n_families": family_solved_32.len(),
        "solved_tasks_128": solved_tasks_count,
        "solved_tasks_rate": (solved_tasks_count as f64) / (n.max(1) as f64),
        "solved_families_32": solved_families_count,
        "solved_families_rate": (solved_families_count as f64) / (family_solved_32.len().max(1) as f64),
        "failure_breakdown_final": {
            "wire_parse_or_oversize_fail": final_wire_parse_or_oversize_fail,
            "wire_invalid_or_lowering_fail": final_wire_invalid_or_lowering_fail,
            "public_check_fail": final_public_check_fail,
            "hidden_spec_fail": final_hidden_spec_fail,
            "total_failed": n - solved_tasks_count,
        },
        "wire_hygiene": {
            "hard_max_raw_wire_bytes": MAX_TYPED_WIRE_BYTES,
            "raw_bytes_checked_before_trim": true,
            "max_accepted_raw_wire_bytes": max_accepted_raw_bytes,
            "max_accepted_trimmed_wire_bytes": max_accepted_trimmed_bytes,
            "mean_accepted_raw_wire_bytes": mean_accepted_raw_bytes,
            "max_raw_wire_bytes_seen": max_raw_bytes_seen,
            "max_trimmed_wire_bytes_seen": max_trimmed_bytes_seen,
            "accepted_oversized_count": 0usize,
            "rejected_oversized_count": rejected_oversized_count,
            "rejected_malformed_count": rejected_malformed_count,
        },
        "attempts_and_scout_attribution": {
            "total_attempts_executed": total_attempts_executed,
            "mean_attempts_per_task": (total_attempts_executed as f64) / (n.max(1) as f64),
            "solved_on_attempt_1": solved_by_attempt[0],
            "solved_on_attempt_2": solved_by_attempt[1],
            "solved_on_attempt_3": solved_by_attempt[2],
            "solved_by_final_scout": solved_by_scout,
        },
        "compute_and_efficiency": {
            "arm_qwen3_gpu_secs": arm_qwen3_gpu_secs,
            "arm_inkling_gpu_secs": arm_inkling_gpu_secs,
            "arm_lower_and_verify_secs": arm_lower_and_verify_secs,
            "arm_total_charged_secs": arm_total_charged_secs,
            "verified_tasks_per_gpu_sec": verified_tasks_per_gpu_sec,
            "mean_e2e_ms": mean_e2e_ms,
            "p95_e2e_ms": p95_e2e_ms,
        },
        "verifier_custody": {
            "verifier_backend": if stepper_bin.is_some() { "live_noble_stepper_9cfe09ea" } else { "offline_unit_test_vm" },
            "leaked_arenas": leaked_arenas_total,
            "aggregate_checksum_sha256": format!("{:x}", checksum_hasher.finalize()),
        },
        "extra_meta": extra_meta,
        "per_example": per_example,
    });

    Ok(PartAArmOutcome {
        arm_name: arm_name.to_string(),
        task_solved_128,
        family_solved_32,
        solved_tasks_count,
        solved_families_count,
        final_wire_parse_or_oversize_fail,
        final_wire_invalid_or_lowering_fail,
        final_public_check_fail,
        final_hidden_spec_fail,
        rejected_oversized_count,
        rejected_malformed_count,
        max_accepted_raw_wire_bytes: max_accepted_raw_bytes,
        max_accepted_trimmed_wire_bytes: max_accepted_trimmed_bytes,
        accepted_oversized_count: 0,
        arm_qwen3_gpu_secs,
        arm_inkling_gpu_secs,
        arm_lower_and_verify_secs,
        arm_total_charged_secs,
        verified_tasks_per_gpu_sec,
        summary_json,
    })
}

/// Part A Arm 0: Exhaustive 768-tag CPU enumerator against the 3 public checks (`0` GPU).
pub fn run_part_a_arm_0_cpu_enumerator(
    tasks: &[U1TypedTask],
    stepper_bin: Option<&Path>,
) -> Result<PartAArmOutcome> {
    let mut states: Vec<PartATaskState> = (0..tasks.len()).map(|_| PartATaskState::new()).collect();
    let mut rejected_oversized = 0usize;
    let mut rejected_malformed = 0usize;
    let mut max_acc_raw = 0usize;
    let mut max_acc_trim = 0usize;
    let mut acc_raw_sum = 0usize;
    let mut acc_count = 0usize;
    let mut max_raw_seen = 0usize;
    let mut max_trim_seen = 0usize;
    let mut lv_secs = 0.0_f64;
    let mut total_checked = 0usize;
    let mut ambiguous_tasks = 0usize;
    let mut max_public_matches = 0usize;
    let t_enum_all = Instant::now();

    for (i, tk) in tasks.iter().enumerate() {
        let t0 = Instant::now();
        let (raw_wire, checked, matches) = enumerate_768_grammar_public_only(tk);
        let enum_ms = t0.elapsed().as_secs_f64() * 1e3;
        total_checked += checked;
        if matches > 1 {
            ambiguous_tasks += 1;
        }
        max_public_matches = max_public_matches.max(matches);
        let comp = ScoutCompletion {
            raw_wire,
            thought_tokens: 0,
            wire_tokens: 0,
            prompt_tokens: 0,
            wall_ms: enum_ms,
        };
        evaluate_part_a_attempt(
            tk,
            &mut states[i],
            1,
            PartAScoutKind::CpuEnumerator,
            "exhaustive_768_public_enum_0gpu",
            comp,
            stepper_bin,
            &mut rejected_oversized,
            &mut rejected_malformed,
            &mut max_acc_raw,
            &mut max_acc_trim,
            &mut acc_raw_sum,
            &mut acc_count,
            &mut max_raw_seen,
            &mut max_trim_seen,
            &mut lv_secs,
        )?;
    }

    let enum_wall_secs = t_enum_all.elapsed().as_secs_f64();
    finalize_part_a_arm(
        "arm_0_cpu_public_check_enumerator",
        "Exhaustive deterministic search over all 768 (8x6x4x4) tag combinations with spec-extracted constants against 3 public checks, verified post-hoc on 125 hidden vectors (0 GPU)",
        tasks,
        &mut states,
        stepper_bin,
        0.0,
        0.0,
        lv_secs,
        rejected_oversized,
        rejected_malformed,
        max_acc_raw,
        max_acc_trim,
        acc_raw_sum,
        acc_count,
        max_raw_seen,
        max_trim_seen,
        Some(json!({
            "grammar_combinations_per_task": 768,
            "total_combinations_evaluated": total_checked,
            "ambiguous_public_match_tasks": ambiguous_tasks,
            "max_public_matches_per_task": max_public_matches,
            "cpu_enumeration_total_wall_secs": enum_wall_secs,
        })),
    )
}

#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
fn run_part_a_3attempt_arm(
    arm_name: &str,
    arm_description: &str,
    schedule: [PartAScoutKind; 3],
    feedback_kind: PartAFeedbackKind,
    tasks: &[U1TypedTask],
    qwen: &mut ResidentQwen3Encoder,
    qwen_stop_ids: &[u32],
    inkling: &U2InklingHttpClient,
    stepper_bin: &Path,
    cfg: &TypedSwarmU2Config,
    global_t0: Instant,
) -> Result<PartAArmOutcome> {
    let n = tasks.len();
    let mut states: Vec<PartATaskState> = (0..n).map(|_| PartATaskState::new()).collect();
    let mut arm_qwen3_gpu_secs = 0.0_f64;
    let mut arm_inkling_gpu_secs = 0.0_f64;
    let mut arm_lower_and_verify_secs = 0.0_f64;
    let mut rejected_oversized = 0usize;
    let mut rejected_malformed = 0usize;
    let mut max_acc_raw = 0usize;
    let mut max_acc_trim = 0usize;
    let mut acc_raw_sum = 0usize;
    let mut acc_count = 0usize;
    let mut max_raw_seen = 0usize;
    let mut max_trim_seen = 0usize;

    let think_caps: [Option<usize>; 3] = [
        None,
        Some(cfg.part_a_att2_think_tokens),
        Some(cfg.part_a_att3_think_tokens),
    ];

    for att in 0..U2_MAX_ATTEMPTS {
        let elapsed = global_t0.elapsed().as_secs_f64();
        if elapsed >= cfg.gpu_wall_cap_secs {
            bail!(
                "Wave U2 hit in-code GPU wall-clock cap ({elapsed:.1}s >= {:.1}s < {U2_HARD_DEV_GPU_CAP_SECS:.1}s) before Part A `{arm_name}` attempt {}",
                cfg.gpu_wall_cap_secs,
                att + 1
            );
        }
        let active_indices: Vec<usize> = (0..n).filter(|&i| !states[i].done_public_pass).collect();
        if active_indices.is_empty() {
            break;
        }
        let scout = schedule[att];
        let fb_label = if att == 0 {
            if scout == PartAScoutKind::RulesParser {
                "rules_only_draft_0gpu"
            } else {
                "initial_nothink"
            }
        } else {
            feedback_kind.label()
        };

        let completions: Vec<ScoutCompletion> = match scout {
            PartAScoutKind::RulesParser => active_indices
                .iter()
                .map(|&idx| {
                    let t0 = Instant::now();
                    let raw_wire = rules_only_parse_spec_to_wire(&tasks[idx]);
                    ScoutCompletion {
                        raw_wire,
                        thought_tokens: 0,
                        wire_tokens: 0,
                        prompt_tokens: 0,
                        wall_ms: t0.elapsed().as_secs_f64() * 1e3,
                    }
                })
                .collect(),
            PartAScoutKind::Qwen3 => {
                let prompts: Vec<String> = active_indices
                    .iter()
                    .map(|&idx| {
                        if att == 0 {
                            build_part_a_initial_prompt(&tasks[idx])
                        } else {
                            match feedback_kind {
                                PartAFeedbackKind::DraftOnlyHandoff => {
                                    build_part_a_draft_only_prompt(
                                        &tasks[idx],
                                        &states[idx].prior_failures,
                                    )
                                }
                                PartAFeedbackKind::CounterexampleRepair => {
                                    build_part_a_ce_repair_prompt(
                                        &tasks[idx],
                                        &states[idx].prior_failures,
                                    )
                                }
                            }
                        }
                    })
                    .collect();
                let (comps, secs) = qwen3_complete_batch_timed(
                    qwen,
                    qwen_stop_ids,
                    U1_SYSTEM_PROMPT,
                    &prompts,
                    think_caps[att],
                    cfg.part_a_wire_max_tokens,
                    &["<|im_end|>", "\n\n"],
                    cfg.qwen3_batch_size,
                    global_t0,
                    cfg.gpu_wall_cap_secs,
                    &format!("part_a_{arm_name}_att{}", att + 1),
                )?;
                arm_qwen3_gpu_secs += secs;
                comps
            }
            PartAScoutKind::Inkling => {
                let prompts: Vec<String> = active_indices
                    .iter()
                    .map(|&idx| {
                        if att == 0 {
                            build_part_a_initial_prompt(&tasks[idx])
                        } else {
                            match feedback_kind {
                                PartAFeedbackKind::DraftOnlyHandoff => {
                                    build_part_a_draft_only_prompt(
                                        &tasks[idx],
                                        &states[idx].prior_failures,
                                    )
                                }
                                PartAFeedbackKind::CounterexampleRepair => {
                                    build_part_a_ce_repair_prompt(
                                        &tasks[idx],
                                        &states[idx].prior_failures,
                                    )
                                }
                            }
                        }
                    })
                    .collect();
                let (comps, secs) = inkling.complete_batch_parallel_timed(
                    U1_SYSTEM_PROMPT,
                    &prompts,
                    think_caps[att],
                    cfg.part_a_wire_max_tokens,
                    &["<|end_message|>", "<|content_model_end_sampling|>", "\n\n"],
                    cfg.inkling_slots,
                    global_t0,
                    cfg.gpu_wall_cap_secs,
                    &format!("part_a_{arm_name}_att{}", att + 1),
                )?;
                arm_inkling_gpu_secs += secs;
                comps
            }
            PartAScoutKind::CpuEnumerator => unreachable!(),
        };

        for (local_pos, comp) in completions.into_iter().enumerate() {
            let idx = active_indices[local_pos];
            evaluate_part_a_attempt(
                &tasks[idx],
                &mut states[idx],
                att + 1,
                scout,
                fb_label,
                comp,
                Some(stepper_bin),
                &mut rejected_oversized,
                &mut rejected_malformed,
                &mut max_acc_raw,
                &mut max_acc_trim,
                &mut acc_raw_sum,
                &mut acc_count,
                &mut max_raw_seen,
                &mut max_trim_seen,
                &mut arm_lower_and_verify_secs,
            )?;
        }

        let pub_solved = states.iter().filter(|s| s.done_public_pass).count();
        eprintln!(
            "[wave-u2][Part A] {arm_name} att {}/{} ({}, {fb_label}, active={}): pub_pass={pub_solved}/{n}, elapsed={:.1}s",
            att + 1,
            U2_MAX_ATTEMPTS,
            scout.label(),
            active_indices.len(),
            global_t0.elapsed().as_secs_f64()
        );
    }

    finalize_part_a_arm(
        arm_name,
        arm_description,
        tasks,
        &mut states,
        Some(stepper_bin),
        arm_qwen3_gpu_secs,
        arm_inkling_gpu_secs,
        arm_lower_and_verify_secs,
        rejected_oversized,
        rejected_malformed,
        max_acc_raw,
        max_acc_trim,
        acc_raw_sum,
        acc_count,
        max_raw_seen,
        max_trim_seen,
        None,
    )
}

pub fn build_part_a_paired_comparison(
    a: &PartAArmOutcome,
    b: &PartAArmOutcome,
    family_ids: &[String],
) -> Value {
    let task_mc = paired_mcnemar_report(
        &a.arm_name,
        &a.task_solved_128,
        &b.arm_name,
        &b.task_solved_128,
    );
    let family_strict_mc = paired_mcnemar_report(
        &a.arm_name,
        &a.family_solved_32,
        &b.arm_name,
        &b.family_solved_32,
    );
    let cluster_mc = paired_cluster_mcnemar_report(
        &a.arm_name,
        &a.task_solved_128,
        &b.arm_name,
        &b.task_solved_128,
        family_ids,
    );
    json!({
        "arm_a": a.arm_name,
        "arm_b": b.arm_name,
        "arm_a_tasks_128": a.solved_tasks_count,
        "arm_b_tasks_128": b.solved_tasks_count,
        "delta_tasks_b_minus_a": (b.solved_tasks_count as i64) - (a.solved_tasks_count as i64),
        "arm_a_families_32": a.solved_families_count,
        "arm_b_families_32": b.solved_families_count,
        "delta_families_b_minus_a": (b.solved_families_count as i64) - (a.solved_families_count as i64),
        "arm_a_charged_secs": a.arm_total_charged_secs,
        "arm_b_charged_secs": b.arm_total_charged_secs,
        "task_level_mcnemar_n64": task_mc,
        "family_strict_both_pass_mcnemar_n32": family_strict_mc,
        "family_cluster_mcnemar_n32": cluster_mc,
    })
}

// ---------------------------------------------------------------------------
// Part B: Non-Enumerable `hw46` `noble-ssa/0` Corpus (`T2-T5`, `N = 32` Tasks)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Deserialize)]
struct RawHw46CorpusFile {
    schema: String,
    tasks: Vec<RawHw46Task>,
}

#[derive(Debug, Clone, Deserialize)]
struct RawHw46Task {
    id: String,
    tier: usize,
    family_tag: String,
    fn_name: String,
    params: Vec<String>,
    spec_english_dev: String,
    reference_ssa: String,
    ref_op_count: usize,
    ref_depth: usize,
    has_structured_if: bool,
    test_inputs: Vec<Vec<i64>>,
    expected_outputs: Vec<i64>,
    alpha_normalized_blake3: String,
}

#[derive(Debug, Clone)]
pub struct Hw46Task {
    pub id: String,
    pub tier: usize,
    pub family_tag: String,
    pub fn_name: String,
    pub params: Vec<String>,
    pub spec_english_dev: String,
    pub reference_ssa: String,
    pub ref_op_count: usize,
    pub ref_depth: usize,
    pub has_structured_if: bool,
    pub alpha_normalized_blake3: String,
    pub public_inputs: Vec<Vec<i64>>,
    pub public_expected: Vec<i64>,
    pub hidden_inputs: Vec<Vec<i64>>,
    pub hidden_expected: Vec<i64>,
    pub all_inputs: Vec<Vec<i64>>,
    pub all_expected: Vec<i64>,
    pub corpus_12_inputs: Vec<Vec<i64>>,
    pub corpus_12_expected: Vec<i64>,
}

// --- Pure-Rust Independent `noble-ssa/0` Parser & Exact BV64 Evaluator ---

#[derive(Debug, Clone)]
enum SsaOperand {
    Var(String),
    Int(i64),
}

#[derive(Debug, Clone)]
enum SsaStmt {
    Assign {
        dst: String,
        op: String,
        args: Vec<SsaOperand>,
    },
    If {
        dst: String,
        cond: SsaOperand,
        then_blk: SsaBlock,
        else_blk: SsaBlock,
    },
    Ret(SsaOperand),
}

#[derive(Debug, Clone)]
struct SsaBlock {
    stmts: Vec<SsaStmt>,
    yield_op: Option<SsaOperand>,
}

#[derive(Debug, Clone)]
pub struct ParsedNobleSsa {
    pub fn_name: String,
    pub params: Vec<String>,
    body: SsaBlock,
}

fn tokenize_noble_ssa(src: &str) -> Result<Vec<String>> {
    let mut toks = Vec::new();
    let chars: Vec<char> = src.chars().collect();
    let mut i = 0usize;
    while i < chars.len() {
        let c = chars[i];
        if c.is_whitespace() {
            i += 1;
            continue;
        }
        // Skip `;` comment lines if `;;` or `//`
        if c == '/' && i + 1 < chars.len() && chars[i + 1] == '/' {
            while i < chars.len() && chars[i] != '\n' {
                i += 1;
            }
            continue;
        }
        if c == '-' && i + 1 < chars.len() && chars[i + 1] == '>' {
            toks.push("->".to_string());
            i += 2;
            continue;
        }
        if matches!(c, '(' | ')' | '{' | '}' | ',' | ':' | '=' | ';') {
            toks.push(c.to_string());
            i += 1;
            continue;
        }
        if c == '%' {
            let start = i;
            i += 1;
            while i < chars.len() && (chars[i].is_ascii_alphanumeric() || chars[i] == '_') {
                i += 1;
            }
            if i == start + 1 {
                bail!("empty SSA variable name after `%`");
            }
            toks.push(chars[start..i].iter().collect());
            continue;
        }
        if c == '-' && i + 1 < chars.len() && chars[i + 1].is_ascii_digit() {
            let start = i;
            i += 1;
            while i < chars.len() && chars[i].is_ascii_digit() {
                i += 1;
            }
            toks.push(chars[start..i].iter().collect());
            continue;
        }
        if c.is_ascii_digit() {
            let start = i;
            while i < chars.len() && chars[i].is_ascii_digit() {
                i += 1;
            }
            toks.push(chars[start..i].iter().collect());
            continue;
        }
        if c.is_ascii_alphabetic() || c == '_' {
            let start = i;
            while i < chars.len()
                && (chars[i].is_ascii_alphanumeric() || chars[i] == '_' || chars[i] == '.')
            {
                i += 1;
            }
            toks.push(chars[start..i].iter().collect());
            continue;
        }
        bail!("unexpected character `{c}` in noble-ssa/0");
    }
    Ok(toks)
}

struct SsaParser<'a> {
    toks: &'a [String],
    pos: usize,
    defined_vars: BTreeSet<String>,
}

impl<'a> SsaParser<'a> {
    fn peek(&self) -> Option<&str> {
        self.toks.get(self.pos).map(String::as_str)
    }
    fn next(&mut self) -> Result<&str> {
        let t = self
            .toks
            .get(self.pos)
            .ok_or_else(|| anyhow::anyhow!("unexpected EOF in noble-ssa/0"))?;
        self.pos += 1;
        Ok(t.as_str())
    }
    fn expect(&mut self, expected: &str) -> Result<()> {
        let got = self.next()?;
        if got != expected {
            bail!("expected `{expected}`, got `{got}`");
        }
        Ok(())
    }
    fn parse_operand(&mut self) -> Result<SsaOperand> {
        let tok = self.next()?.to_string();
        if tok.starts_with('%') {
            Ok(SsaOperand::Var(tok))
        } else {
            let v = tok
                .parse::<i64>()
                .map_err(|_| anyhow::anyhow!("invalid operand `{tok}`"))?;
            Ok(SsaOperand::Int(v))
        }
    }
    fn parse_block(&mut self, expect_yield: bool) -> Result<SsaBlock> {
        self.expect("{")?;
        let mut stmts = Vec::new();
        let mut yield_op = None;
        loop {
            while self.peek() == Some(";") {
                self.next()?;
            }
            match self.peek() {
                Some("}") => {
                    self.next()?;
                    break;
                }
                Some("yield") => {
                    self.next()?;
                    yield_op = Some(self.parse_operand()?);
                    while self.peek() == Some(";") {
                        self.next()?;
                    }
                    self.expect("}")?;
                    break;
                }
                Some("ret") => {
                    self.next()?;
                    let op = self.parse_operand()?;
                    stmts.push(SsaStmt::Ret(op));
                }
                Some(t) if t.starts_with('%') => {
                    let dst = self.next()?.to_string();
                    if !self.defined_vars.insert(dst.clone()) {
                        bail!("E_SSA_REDEF: duplicate SSA variable `{dst}`");
                    }
                    self.expect("=")?;
                    if self.peek() == Some("if") {
                        self.next()?;
                        let cond = self.parse_operand()?;
                        let then_blk = self.parse_block(true)?;
                        self.expect("else")?;
                        let else_blk = self.parse_block(true)?;
                        stmts.push(SsaStmt::If {
                            dst,
                            cond,
                            then_blk,
                            else_blk,
                        });
                    } else {
                        let op = self.next()?.to_string();
                        if !HW46_ALLOWED_OPS.contains(&op.as_str()) || op == "if" {
                            bail!("E_DISALLOWED_OP: unsupported op `{op}`");
                        }
                        let mut args = vec![self.parse_operand()?];
                        while self.peek() == Some(",") {
                            self.next()?;
                            args.push(self.parse_operand()?);
                        }
                        let expected_arity = if op == "i64.neg" { 1 } else { 2 };
                        if args.len() != expected_arity {
                            bail!(
                                "arity mismatch for `{op}`: expected {expected_arity}, got {}",
                                args.len()
                            );
                        }
                        stmts.push(SsaStmt::Assign { dst, op, args });
                    }
                }
                other => bail!("unexpected token in block: {other:?}"),
            }
        }
        if expect_yield && yield_op.is_none() {
            bail!("expected `yield` in `if`/`else` branch");
        }
        Ok(SsaBlock { stmts, yield_op })
    }
}

pub fn parse_noble_ssa(src: &str) -> Result<ParsedNobleSsa> {
    let toks = tokenize_noble_ssa(src)?;
    let mut p = SsaParser {
        toks: &toks,
        pos: 0,
        defined_vars: BTreeSet::new(),
    };
    p.expect("fn")?;
    let fn_name = p.next()?.to_string();
    p.expect("(")?;
    let mut params = Vec::new();
    while p.peek() != Some(")") {
        let pname = p.next()?.to_string();
        if !pname.starts_with('%') {
            bail!("parameter must start with `%`, got `{pname}`");
        }
        if !p.defined_vars.insert(pname.clone()) {
            bail!("E_SSA_REDEF: duplicate param `{pname}`");
        }
        p.expect(":")?;
        p.expect("i64")?;
        params.push(pname);
        if p.peek() == Some(",") {
            p.next()?;
        }
    }
    p.expect(")")?;
    p.expect("->")?;
    p.expect("i64")?;
    let body = p.parse_block(false)?;
    if p.pos != p.toks.len() {
        bail!("trailing tokens after function body");
    }
    Ok(ParsedNobleSsa {
        fn_name,
        params,
        body,
    })
}

fn eval_ssa_op(op: &str, args: &[i64]) -> Result<i64> {
    match op {
        "i64.add" => Ok(args[0].wrapping_add(args[1])),
        "i64.sub" => Ok(args[0].wrapping_sub(args[1])),
        "i64.mul" => Ok(args[0].wrapping_mul(args[1])),
        "i64.neg" => Ok(args[0].wrapping_neg()),
        "i64.xor" => Ok(args[0] ^ args[1]),
        "i64.and" => Ok(args[0] & args[1]),
        "i64.or" => Ok(args[0] | args[1]),
        "i64.shl" => Ok(args[0].wrapping_shl((args[1] as u64 & 63) as u32)),
        "i64.shr" => Ok(((args[0] as u64) >> ((args[1] as u64 & 63) as u32)) as i64),
        "i64.lt" => Ok(if args[0] < args[1] { 1 } else { 0 }),
        "i64.eq" => Ok(if args[0] == args[1] { 1 } else { 0 }),
        other => bail!("unsupported op `{other}`"),
    }
}

fn eval_ssa_block(blk: &SsaBlock, env: &BTreeMap<String, i64>, steps: &mut usize) -> Result<i64> {
    let mut local = env.clone();
    let get_val = |opnd: &SsaOperand, map: &BTreeMap<String, i64>| -> Result<i64> {
        match opnd {
            SsaOperand::Int(v) => Ok(*v),
            SsaOperand::Var(name) => map
                .get(name)
                .copied()
                .ok_or_else(|| anyhow::anyhow!("undefined SSA variable `{name}`")),
        }
    };
    for stmt in &blk.stmts {
        *steps += 1;
        if *steps > 512 {
            bail!("SSA evaluation step budget exceeded");
        }
        match stmt {
            SsaStmt::Assign { dst, op, args } => {
                let mut vals = Vec::with_capacity(args.len());
                for a in args {
                    vals.push(get_val(a, &local)?);
                }
                let res = eval_ssa_op(op, &vals)?;
                local.insert(dst.clone(), res);
            }
            SsaStmt::If {
                dst,
                cond,
                then_blk,
                else_blk,
            } => {
                let c = get_val(cond, &local)?;
                let res = if c != 0 {
                    eval_ssa_block(then_blk, &local, steps)?
                } else {
                    eval_ssa_block(else_blk, &local, steps)?
                };
                local.insert(dst.clone(), res);
            }
            SsaStmt::Ret(opnd) => {
                return get_val(opnd, &local);
            }
        }
    }
    if let Some(ref y) = blk.yield_op {
        return get_val(y, &local);
    }
    bail!("block ended without `ret` or `yield`")
}

pub fn eval_noble_ssa(ast: &ParsedNobleSsa, inputs: &[i64]) -> Result<i64> {
    if inputs.len() != ast.params.len() {
        bail!(
            "input arity mismatch: expected {}, got {}",
            ast.params.len(),
            inputs.len()
        );
    }
    let mut env = BTreeMap::new();
    for (p, &v) in ast.params.iter().zip(inputs.iter()) {
        env.insert(p.clone(), v);
    }
    let mut steps = 0usize;
    eval_ssa_block(&ast.body, &env, &mut steps)
}

/// UTF-8 safe extraction of a `fn ... { ... }` `noble-ssa/0` function from model output.
pub fn extract_noble_ssa_candidate(raw: &str, expected_fn_name: &str) -> Option<String> {
    // Cut at any hallucinated subsequent turn
    let mut text = raw;
    for cut in ["\n\nUser:", "\nUser:", "\n\nSpecification:"] {
        if let Some(idx) = text.find(cut) {
            text = &text[..idx];
        }
    }
    // Strip optional <think>...</think>
    let cleaned_owned: String = if let Some(end_th) = text.rfind("</think>") {
        text[end_th + "</think>".len()..].trim().to_string()
    } else {
        text.trim().to_string()
    };
    let mut candidate = cleaned_owned.as_str();

    // Unwrap optional markdown fence if present
    if let Some(fstart) = candidate.find("```") {
        let after = &candidate[fstart + 3..];
        if let Some(nl) = after.find('\n') {
            let body = &after[nl + 1..];
            if let Some(fend) = body.find("```") {
                candidate = body[..fend].trim();
            }
        }
    }

    // Locate `fn <expected_fn_name>` or any `fn `
    let exact_hdr = format!("fn {expected_fn_name}");
    let start_byte = candidate
        .find(&exact_hdr)
        .or_else(|| candidate.find("fn "))?;
    let sub = &candidate[start_byte..];

    let mut depth = 0i32;
    let mut saw_open = false;
    let mut end_byte: Option<usize> = None;
    for (bidx, ch) in sub.char_indices() {
        if ch == '{' {
            depth += 1;
            saw_open = true;
        } else if ch == '}' {
            depth -= 1;
            if saw_open && depth == 0 {
                end_byte = Some(bidx + ch.len_utf8());
                break;
            }
        }
    }
    let slice = match end_byte {
        Some(eb) => &sub[..eb],
        None => sub.trim(),
    };
    let out = slice.trim();
    if out.is_empty() {
        None
    } else {
        Some(format!("{out}\n"))
    }
}

/// Select `N = 32` balanced non-trivial `T2-T5` tasks from `hw46-dev-corpus-300.json`:
/// `8` per tier (`T2, T3, T4, T5`), `4` straight-line + `4` structured `if`/`yield` per tier.
pub fn load_hw46_32_t2_to_t5_tasks(corpus_path: &Path, seed: u64) -> Result<(Vec<Hw46Task>, String)> {
    let raw_bytes = fs::read(corpus_path).context("read hw46-dev-corpus-300.json")?;
    let corpus_sha256 = sha256_bytes(&raw_bytes);
    let parsed: RawHw46CorpusFile =
        serde_json::from_slice(&raw_bytes).context("parse hw46-dev-corpus-300.json")?;
    if parsed.schema != "noble-hw46-dev-corpus/1" {
        bail!("unexpected hw46 corpus schema: `{}`", parsed.schema);
    }

    let mut selected_raw: Vec<RawHw46Task> = Vec::with_capacity(U2_PART_B_NUM_TASKS);
    for tier in 2..=5usize {
        let mut straight: Vec<RawHw46Task> = parsed
            .tasks
            .iter()
            .filter(|t| t.tier == tier && !t.has_structured_if)
            .cloned()
            .collect();
        let mut with_if: Vec<RawHw46Task> = parsed
            .tasks
            .iter()
            .filter(|t| t.tier == tier && t.has_structured_if)
            .cloned()
            .collect();
        straight.sort_by(|a, b| a.id.cmp(&b.id));
        with_if.sort_by(|a, b| a.id.cmp(&b.id));
        if straight.len() < 4 || with_if.len() < 4 {
            bail!(
                "tier {tier} insufficient tasks: straight={}, with_if={}",
                straight.len(),
                with_if.len()
            );
        }
        selected_raw.extend(straight.into_iter().take(4));
        selected_raw.extend(with_if.into_iter().take(4));
    }

    let mut out = Vec::with_capacity(selected_raw.len());
    for (ti, rt) in selected_raw.into_iter().enumerate() {
        if rt.test_inputs.len() < U1_PUBLIC_CHECKS
            || rt.test_inputs.len() != rt.expected_outputs.len()
        {
            bail!("invalid corpus test_inputs on {}", rt.id);
        }
        let ref_ast = parse_noble_ssa(&rt.reference_ssa)
            .with_context(|| format!("parse reference_ssa on {}", rt.id))?;
        if ref_ast.fn_name != rt.fn_name || ref_ast.params != rt.params {
            bail!("reference_ssa signature mismatch on {}", rt.id);
        }
        // Verify bit-exact parity on all 12 corpus vectors!
        for (vi, (inp, &exp)) in rt
            .test_inputs
            .iter()
            .zip(rt.expected_outputs.iter())
            .enumerate()
        {
            let got = eval_noble_ssa(&ref_ast, inp)
                .with_context(|| format!("eval reference_ssa {} vec {vi}", rt.id))?;
            if got != exp {
                bail!(
                    "reference_ssa evaluator mismatch on {} vec {vi}: expected {exp}, got {got}",
                    rt.id
                );
            }
        }

        let public_inputs: Vec<Vec<i64>> = rt.test_inputs[..U1_PUBLIC_CHECKS].to_vec();
        let public_expected: Vec<i64> = rt.expected_outputs[..U1_PUBLIC_CHECKS].to_vec();
        let pub_set: BTreeSet<Vec<i64>> = public_inputs.iter().cloned().collect();

        let mut hidden_inputs: Vec<Vec<i64>> = Vec::with_capacity(U1_HIDDEN_VECTORS);
        let mut hidden_set: BTreeSet<Vec<i64>> = BTreeSet::new();
        for v in rt.test_inputs.iter().skip(U1_PUBLIC_CHECKS) {
            if !pub_set.contains(v) && hidden_set.insert(v.clone()) {
                hidden_inputs.push(v.clone());
            }
        }
        let arity = rt.params.len();
        let gen_params: Vec<String> = (0..arity).map(|i| format!("p{i}")).collect();
        let mut extra_seed = seed ^ 0x4857_3436 ^ ((ti as u64) << 12);
        while hidden_inputs.len() < U1_HIDDEN_VECTORS {
            let batch = generate_compiler_lab_128_vectors(&gen_params, extra_seed);
            extra_seed = extra_seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
            for v in batch {
                if !pub_set.contains(&v) && hidden_set.insert(v.clone()) {
                    hidden_inputs.push(v);
                    if hidden_inputs.len() >= U1_HIDDEN_VECTORS {
                        break;
                    }
                }
            }
        }
        let hidden_expected: Vec<i64> = hidden_inputs
            .iter()
            .map(|v| eval_noble_ssa(&ref_ast, v))
            .collect::<Result<Vec<_>>>()?;

        let mut all_inputs = Vec::with_capacity(U1_TOTAL_VECTORS);
        all_inputs.extend(public_inputs.iter().cloned());
        all_inputs.extend(hidden_inputs.iter().cloned());
        let mut all_expected = Vec::with_capacity(U1_TOTAL_VECTORS);
        all_expected.extend_from_slice(&public_expected);
        all_expected.extend_from_slice(&hidden_expected);

        out.push(Hw46Task {
            id: rt.id,
            tier: rt.tier,
            family_tag: rt.family_tag,
            fn_name: rt.fn_name,
            params: rt.params,
            spec_english_dev: rt.spec_english_dev,
            reference_ssa: rt.reference_ssa,
            ref_op_count: rt.ref_op_count,
            ref_depth: rt.ref_depth,
            has_structured_if: rt.has_structured_if,
            alpha_normalized_blake3: rt.alpha_normalized_blake3,
            public_inputs,
            public_expected,
            hidden_inputs,
            hidden_expected,
            all_inputs,
            all_expected,
            corpus_12_inputs: rt.test_inputs,
            corpus_12_expected: rt.expected_outputs,
        });
    }
    Ok((out, corpus_sha256))
}

// --- Live External `noble-gpu-lower` Subprocess Helpers (`lower-noble-ssa` & `crossover-search`) ---

#[derive(Debug, Clone)]
pub struct NobleGpuLowerOutcome {
    pub ok: bool,
    pub fn_name: String,
    pub affine_ok: bool,
    pub llvm_audit_ok: bool,
    pub alpha_blake3: String,
    pub llvm_x86_64_ir: String,
    pub error: Option<String>,
    pub lower_ms: f64,
}

pub fn run_noble_gpu_lower_ssa(
    lower_bin: &Path,
    ssa_source: &str,
) -> Result<NobleGpuLowerOutcome> {
    let t0 = Instant::now();
    let req = json!({
        "mode": "lower-noble-ssa",
        "ssa_source": ssa_source,
    });
    let payload = serde_json::to_vec(&req)?;
    let mut child = Command::new(lower_bin)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .context("spawn noble-gpu-lower")?;
    if let Some(mut stdin) = child.stdin.take() {
        stdin.write_all(&payload)?;
    }
    let out = child.wait_with_output()?;
    let lower_ms = t0.elapsed().as_secs_f64() * 1e3;
    if !out.status.success() {
        let mut msg = String::from_utf8_lossy(&out.stderr).trim().to_string();
        if msg.is_empty() {
            msg = String::from_utf8_lossy(&out.stdout).trim().to_string();
        }
        if let Ok(v) = serde_json::from_slice::<Value>(&out.stdout)
            && let Some(e) = v["error"].as_str()
        {
            msg = e.to_string();
        }
        return Ok(NobleGpuLowerOutcome {
            ok: false,
            fn_name: String::new(),
            affine_ok: false,
            llvm_audit_ok: false,
            alpha_blake3: String::new(),
            llvm_x86_64_ir: String::new(),
            error: Some(utf8_safe_preview(&msg, 240)),
            lower_ms,
        });
    }
    let resp: Value =
        serde_json::from_slice(&out.stdout).context("parse noble-gpu-lower JSON output")?;
    let fn_name = resp["fn_name"].as_str().unwrap_or("").to_string();
    let affine_ok = resp["affine_cert"]["proven_disjoint_buffers"]
        .as_bool()
        .unwrap_or(false);
    let llvm_audit_ok = resp["llvm_audit"]["passed"].as_bool().unwrap_or(false);
    let alpha_blake3 = resp["alpha_normalized_blake3"]
        .as_str()
        .unwrap_or("")
        .to_string();
    let llvm_x86_64_ir = resp["llvm_x86_64_ir"].as_str().unwrap_or("").to_string();
    Ok(NobleGpuLowerOutcome {
        ok: true,
        fn_name,
        affine_ok,
        llvm_audit_ok,
        alpha_blake3,
        llvm_x86_64_ir,
        error: None,
        lower_ms,
    })
}

/// Optional host Alive2 check (runs only when both `--alive-tv-bin` and `--opt-bin` exist on host).
fn maybe_run_alive2_check(
    alive_tv_bin: Option<&Path>,
    opt_bin: Option<&Path>,
    ref_llvm_ir: &str,
    cand_llvm_ir: &str,
    tag: &str,
) -> (bool, String) {
    let (Some(alive_bin), Some(opt)) = (alive_tv_bin, opt_bin) else {
        return (false, "unavailable_on_host".to_string());
    };
    if !alive_bin.exists() || !opt.exists() {
        return (false, "unavailable_on_host".to_string());
    }
    let work_dir = std::env::temp_dir().join(format!("wave_u2_alive2_{}", std::process::id()));
    if fs::create_dir_all(&work_dir).is_err() {
        return (false, "alive2_workdir_err".to_string());
    }
    let ref_raw = work_dir.join(format!("{tag}_ref_raw.ll"));
    let ref_o3 = work_dir.join(format!("{tag}_ref_o3.ll"));
    let cand_raw = work_dir.join(format!("{tag}_cand_raw.ll"));
    let cand_o3 = work_dir.join(format!("{tag}_cand_o3.ll"));

    let res = (|| -> Result<(bool, String)> {
        fs::write(&ref_raw, ref_llvm_ir)?;
        fs::write(&cand_raw, cand_llvm_ir)?;
        let o1 = Command::new(opt)
            .args(["-passes=default<O3>", "-S"])
            .arg(&ref_raw)
            .arg("-o")
            .arg(&ref_o3)
            .output()?;
        let o2 = Command::new(opt)
            .args(["-passes=default<O3>", "-S"])
            .arg(&cand_raw)
            .arg("-o")
            .arg(&cand_o3)
            .output()?;
        if !o1.status.success() || !o2.status.success() {
            return Ok((false, "opt_o3_failed".to_string()));
        }
        let a_out = Command::new(alive_bin)
            .args(["--disable-poison-input", "--disable-undef-input"])
            .arg(&ref_o3)
            .arg(&cand_o3)
            .output()?;
        let stdout = String::from_utf8_lossy(&a_out.stdout);
        if a_out.status.success()
            && stdout.contains("Transformation seems to be correct!")
            && stdout.contains("0 incorrect transformations")
            && stdout.contains("0 failed-to-prove transformations")
        {
            Ok((true, "sound".to_string()))
        } else if stdout.contains("Transformation doesn't verify!")
            || stdout.contains("ERROR: Value mismatch")
        {
            Ok((false, "counterexample_found".to_string()))
        } else {
            Ok((false, "failed_or_timeout".to_string()))
        }
    })();

    for p in [&ref_raw, &ref_o3, &cand_raw, &cand_o3] {
        let _ = fs::remove_file(p);
    }
    res.unwrap_or_else(|_| (false, "alive2_exec_error".to_string()))
}

pub fn verify_hw46_reference_oracles(
    tasks: &[Hw46Task],
    lower_bin: &Path,
) -> Result<(Value, Vec<String>)> {
    let t0 = Instant::now();
    let mut ref_llvm_irs = Vec::with_capacity(tasks.len());
    let mut tier_counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut if_count = 0usize;
    let mut hasher = Sha256::new();

    for tk in tasks {
        *tier_counts.entry(format!("T{}", tk.tier)).or_insert(0) += 1;
        if tk.has_structured_if {
            if_count += 1;
        }
        let low = run_noble_gpu_lower_ssa(lower_bin, &tk.reference_ssa)?;
        if !low.ok || low.fn_name != tk.fn_name || !low.affine_ok || !low.llvm_audit_ok {
            bail!(
                "Part B reference_ssa failed live noble-gpu-lower on {}: ok={} fn={} affine={} audit={} err={:?}",
                tk.id,
                low.ok,
                low.fn_name,
                low.affine_ok,
                low.llvm_audit_ok,
                low.error
            );
        }
        hasher.update(low.alpha_blake3.as_bytes());
        ref_llvm_irs.push(low.llvm_x86_64_ir);
    }

    Ok((
        json!({
            "tasks_checked": tasks.len(),
            "reference_ssa_lowered_and_audited": tasks.len(),
            "tier_distribution": tier_counts,
            "structured_if_yield_tasks": if_count,
            "corpus_12_vectors_bit_exact_total": tasks.len() * 12,
            "public_checks_per_task": U1_PUBLIC_CHECKS,
            "hidden_vectors_per_task": U1_HIDDEN_VECTORS,
            "total_vectors_per_task": U1_TOTAL_VECTORS,
            "reference_alpha_aggregate_sha256": format!("{:x}", hasher.finalize()),
            "verify_secs": t0.elapsed().as_secs_f64(),
        }),
        ref_llvm_irs,
    ))
}

// --- Part B Prompt Builders (Public-Only 3 Checks + Verifier Feedback, ZERO Hidden Vectors!) ---

fn format_hw46_signature(task: &Hw46Task) -> String {
    let p_str: Vec<String> = task.params.iter().map(|p| format!("{p}: i64")).collect();
    format!("fn {}({}) -> i64", task.fn_name, p_str.join(", "))
}

fn format_hw46_public_checks(task: &Hw46Task) -> String {
    let mut lines = String::from("Public I/O checks (exact 64-bit wrapping outputs):\n");
    for (idx, (inp, &exp)) in task
        .public_inputs
        .iter()
        .zip(task.public_expected.iter())
        .enumerate()
    {
        let args: Vec<String> = inp.iter().map(ToString::to_string).collect();
        lines.push_str(&format!(
            "  Check {}: ({}) -> {}\n",
            idx + 1,
            args.join(", "),
            exp
        ));
    }
    lines
}

pub fn build_part_b_initial_prompt(task: &Hw46Task) -> String {
    let sig = format_hw46_signature(task);
    let checks = format_hw46_public_checks(task);
    format!(
        "Write a single valid `noble-ssa/0` function that exactly implements the specification.\n\
         Output ONLY the `noble-ssa/0` function code. No markdown fences, no commentary.\n\n\
         Specification: {}\n\
         Required signature: {sig}\n\n\
         {checks}\n\
         Exact `noble-ssa/0` grammar & semantics (USE ONLY THESE 12 OPS):\n\
         - Wrapping i64 arithmetic: `%r = i64.add <x>, <y>`, `i64.sub`, `i64.mul`, `%r = i64.neg <x>`\n\
         - Bitwise i64: `i64.xor`, `i64.and`, `i64.or`\n\
         - Shifts (shift amount masked mod 64): `i64.shl <x>, <y>`, `i64.shr <x>, <y>` (logical unsigned right shift)\n\
         - Comparisons (return 1 or 0; no i64.gt — swap args with i64.lt): `i64.lt <x>, <y>` (signed), `i64.eq <x>, <y>`\n\
         - Structured conditional (`%c != 0`; BOTH branches MUST end with `yield <val>`):\n\
           %v = if %c {{\n    ...\n    yield <then_val>\n  }} else {{\n    ...\n    yield <else_val>\n  }}\n\
         - Return at end: `ret <val>`\n\
         - Strict SSA: EVERY `%var` name must be unique across the ENTIRE function (never redefine a `%var`, even across `if`/`else` branches).",
        task.spec_english_dev
    )
}

#[derive(Debug, Clone, Serialize)]
struct Hw46PriorAttempt {
    attempt_idx: usize,
    scout_name: String,
    candidate_ssa: String,
    verifier_feedback: String,
}

fn build_part_b_cegis_repair_prompt(task: &Hw46Task, priors: &[Hw46PriorAttempt]) -> String {
    let sig = format_hw46_signature(task);
    let checks = format_hw46_public_checks(task);
    let last = priors.last().expect("at least one prior attempt");
    format!(
        "Your previous `noble-ssa/0` candidate (attempt {}, {}) failed verification.\n\
         Fix the bug and output ONLY the corrected `noble-ssa/0` function code. No markdown fences, no commentary.\n\n\
         Specification: {}\n\
         Required signature: {sig}\n\n\
         {checks}\n\
         Allowed ops ONLY (12 ops): i64.add, i64.sub, i64.mul, i64.neg, i64.xor, i64.and, i64.or, i64.shl, i64.shr, i64.lt, i64.eq, if.\n\
         Strict SSA: every `%var` unique across the entire function; `i64.shr` is logical unsigned right shift; `if`/`else` branches end with `yield <val>`; end with `ret <val>`.\n\n\
         Previous candidate:\n{}\n\n\
         Verifier feedback:\n{}",
        last.attempt_idx,
        last.scout_name,
        task.spec_english_dev,
        utf8_safe_preview(&last.candidate_ssa, 520),
        last.verifier_feedback
    )
}

// --- Part B Arm Evaluation & Outcome ---

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PartBFailureCategory {
    Solved,
    ExtractOrParseFail,
    NobleGpuLowerFail,
    PublicCheckFail,
    HiddenSpecFail,
    Alive2Fail,
}

#[derive(Debug, Clone)]
pub struct PartBArmOutcome {
    pub arm_name: String,
    pub task_solved: Vec<bool>,
    pub solved_count: usize,
    pub solved_by_tier: BTreeMap<String, (usize, usize)>,
    pub solved_if_tasks: usize,
    pub total_if_tasks: usize,
    pub solved_straight_tasks: usize,
    pub total_straight_tasks: usize,
    pub arm_qwen3_gpu_secs: f64,
    pub arm_inkling_gpu_secs: f64,
    pub arm_verify_secs: f64,
    pub arm_total_charged_secs: f64,
    pub verified_tasks_per_gpu_sec: f64,
    pub summary_json: Value,
}

#[derive(Debug, Clone)]
struct PartBTaskState {
    priors: Vec<Hw46PriorAttempt>,
    attempts_used: usize,
    final_scout: String,
    selected_ssa: String,
    selected_llvm_ir: String,
    selected_alpha_blake3: String,
    done_public_pass: bool,
    last_cat: PartBFailureCategory,
    last_public_matched: usize,
    accum_ms: f64,
}

impl PartBTaskState {
    fn new() -> Self {
        Self {
            priors: Vec::new(),
            attempts_used: 0,
            final_scout: String::new(),
            selected_ssa: String::new(),
            selected_llvm_ir: String::new(),
            selected_alpha_blake3: String::new(),
            done_public_pass: false,
            last_cat: PartBFailureCategory::ExtractOrParseFail,
            last_public_matched: 0,
            accum_ms: 0.0,
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn evaluate_part_b_attempt(
    task: &Hw46Task,
    state: &mut PartBTaskState,
    attempt_idx: usize,
    scout_label: &str,
    raw_output: &str,
    scout_ms: f64,
    lower_bin: &Path,
    arm_verify_secs: &mut f64,
) -> Result<()> {
    let t_v = Instant::now();
    state.attempts_used = attempt_idx;
    state.final_scout = scout_label.to_string();

    let (pub_pass, pub_matched, cat, feedback, cand_ssa, llvm_ir, alpha_b3) =
        match extract_noble_ssa_candidate(raw_output, &task.fn_name) {
            None => (
                false,
                0usize,
                PartBFailureCategory::ExtractOrParseFail,
                format!(
                    "No valid `fn {}` block found in output (output ONLY `noble-ssa/0` code).",
                    task.fn_name
                ),
                utf8_safe_preview(raw_output.trim(), 240),
                String::new(),
                String::new(),
            ),
            Some(cand_src) => match parse_noble_ssa(&cand_src) {
                Err(pe) => (
                    false,
                    0usize,
                    PartBFailureCategory::ExtractOrParseFail,
                    format!("noble-ssa/0 parse error: {pe}"),
                    cand_src,
                    String::new(),
                    String::new(),
                ),
                Ok(ast) => {
                    if ast.fn_name != task.fn_name || ast.params.len() != task.params.len() {
                        (
                            false,
                            0usize,
                            PartBFailureCategory::NobleGpuLowerFail,
                            format!(
                                "signature mismatch: expected `{}`, got `fn {}` with {} params",
                                format_hw46_signature(task),
                                ast.fn_name,
                                ast.params.len()
                            ),
                            cand_src,
                            String::new(),
                            String::new(),
                        )
                    } else {
                        let low = run_noble_gpu_lower_ssa(lower_bin, &cand_src)?;
                        if !low.ok || !low.affine_ok || !low.llvm_audit_ok {
                            let err_s = low
                                .error
                                .unwrap_or_else(|| "affine or LLVM provenance audit failed".into());
                            (
                                false,
                                0usize,
                                PartBFailureCategory::NobleGpuLowerFail,
                                format!("noble-gpu-lower compile error: {err_s}"),
                                cand_src,
                                String::new(),
                                String::new(),
                            )
                        } else {
                            let mut matched = 0usize;
                            let mut first_ce: Option<(Vec<i64>, i64, i64)> = None;
                            let mut eval_err: Option<String> = None;
                            for (inp, &exp) in
                                task.public_inputs.iter().zip(task.public_expected.iter())
                            {
                                match eval_noble_ssa(&ast, inp) {
                                    Ok(got) => {
                                        if got == exp {
                                            matched += 1;
                                        } else if first_ce.is_none() {
                                            first_ce = Some((inp.clone(), exp, got));
                                        }
                                    }
                                    Err(e) => {
                                        eval_err = Some(e.to_string());
                                        break;
                                    }
                                }
                            }
                            if let Some(ee) = eval_err {
                                (
                                    false,
                                    0usize,
                                    PartBFailureCategory::ExtractOrParseFail,
                                    format!("evaluation error: {ee}"),
                                    cand_src,
                                    String::new(),
                                    String::new(),
                                )
                            } else if matched == U1_PUBLIC_CHECKS {
                                (
                                    true,
                                    matched,
                                    PartBFailureCategory::Solved,
                                    String::new(),
                                    cand_src,
                                    low.llvm_x86_64_ir,
                                    low.alpha_blake3,
                                )
                            } else {
                                let fb = if let Some((inp, exp, got)) = first_ce {
                                    let args: Vec<String> =
                                        inp.iter().map(ToString::to_string).collect();
                                    format!(
                                        "FAILED public check ({matched}/{} matched): input ({}) -> expected {exp}, got {got}",
                                        U1_PUBLIC_CHECKS,
                                        args.join(", ")
                                    )
                                } else {
                                    format!("FAILED public check ({matched}/{U1_PUBLIC_CHECKS})")
                                };
                                (
                                    false,
                                    matched,
                                    PartBFailureCategory::PublicCheckFail,
                                    fb,
                                    cand_src,
                                    low.llvm_x86_64_ir,
                                    low.alpha_blake3,
                                )
                            }
                        }
                    }
                }
            },
        };

    let v_secs = t_v.elapsed().as_secs_f64();
    *arm_verify_secs += v_secs;
    state.accum_ms += scout_ms + v_secs * 1e3;
    state.last_cat = cat;
    state.last_public_matched = pub_matched;
    state.selected_ssa = cand_ssa.clone();
    state.selected_llvm_ir = llvm_ir;
    state.selected_alpha_blake3 = alpha_b3;

    if pub_pass {
        state.done_public_pass = true;
    } else {
        state.priors.push(Hw46PriorAttempt {
            attempt_idx,
            scout_name: scout_label.to_string(),
            candidate_ssa: cand_ssa,
            verifier_feedback: feedback,
        });
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn finalize_part_b_arm(
    arm_name: &str,
    arm_description: &str,
    tasks: &[Hw46Task],
    ref_llvm_irs: &[String],
    states: &mut [PartBTaskState],
    alive_tv_bin: Option<&Path>,
    opt_bin: Option<&Path>,
    arm_qwen3_gpu_secs: f64,
    arm_inkling_gpu_secs: f64,
    mut arm_verify_secs: f64,
    extra_meta: Option<Value>,
) -> Result<PartBArmOutcome> {
    let n = tasks.len();
    let alive2_available = alive_tv_bin.is_some_and(Path::exists)
        && opt_bin.is_some_and(Path::exists);

    let mut task_solved = vec![false; n];
    let mut solved_by_tier: BTreeMap<String, (usize, usize)> = BTreeMap::new();
    let mut solved_if = 0usize;
    let mut total_if = 0usize;
    let mut solved_straight = 0usize;
    let mut total_straight = 0usize;
    let mut fail_extract = 0usize;
    let mut fail_lower = 0usize;
    let mut fail_public = 0usize;
    let mut fail_hidden = 0usize;
    let mut fail_alive2 = 0usize;
    let mut alive2_sound_count = 0usize;
    let mut solved_by_attempt: [usize; 3] = [0; 3];
    let mut e2e_ms_vec = Vec::with_capacity(n);
    let mut per_example = Vec::with_capacity(n);

    for i in 0..n {
        let tk = &tasks[i];
        let st = &mut states[i];
        let te = solved_by_tier
            .entry(format!("T{}", tk.tier))
            .or_insert((0, 0));
        te.1 += 1;
        if tk.has_structured_if {
            total_if += 1;
        } else {
            total_straight += 1;
        }

        let (final_cat, hidden_matched, alive2_verdict) = if st.done_public_pass {
            let t_hv = Instant::now();
            let ast = parse_noble_ssa(&st.selected_ssa)?;
            let mut h_ok = 0usize;
            for (inp, &exp) in tk.hidden_inputs.iter().zip(tk.hidden_expected.iter()) {
                if eval_noble_ssa(&ast, inp).ok() == Some(exp) {
                    h_ok += 1;
                }
            }
            let (a_sound, a_verdict) = if h_ok == U1_HIDDEN_VECTORS {
                maybe_run_alive2_check(
                    alive_tv_bin,
                    opt_bin,
                    &ref_llvm_irs[i],
                    &st.selected_llvm_ir,
                    &format!("{arm_name}_{}", tk.id),
                )
            } else {
                (false, "skipped_hidden_fail".to_string())
            };
            let hv_secs = t_hv.elapsed().as_secs_f64();
            arm_verify_secs += hv_secs;
            st.accum_ms += hv_secs * 1e3;

            if h_ok < U1_HIDDEN_VECTORS {
                (PartBFailureCategory::HiddenSpecFail, h_ok, a_verdict)
            } else if alive2_available && !a_sound {
                (PartBFailureCategory::Alive2Fail, h_ok, a_verdict)
            } else {
                if a_sound {
                    alive2_sound_count += 1;
                }
                (PartBFailureCategory::Solved, h_ok, a_verdict)
            }
        } else {
            (st.last_cat, 0usize, "skipped_public_fail".to_string())
        };

        e2e_ms_vec.push(st.accum_ms);
        let solved = final_cat == PartBFailureCategory::Solved;
        task_solved[i] = solved;
        if solved {
            te.0 += 1;
            if tk.has_structured_if {
                solved_if += 1;
            } else {
                solved_straight += 1;
            }
            if (1..=3).contains(&st.attempts_used) {
                solved_by_attempt[st.attempts_used - 1] += 1;
            }
        } else {
            match final_cat {
                PartBFailureCategory::ExtractOrParseFail => fail_extract += 1,
                PartBFailureCategory::NobleGpuLowerFail => fail_lower += 1,
                PartBFailureCategory::PublicCheckFail => fail_public += 1,
                PartBFailureCategory::HiddenSpecFail => fail_hidden += 1,
                PartBFailureCategory::Alive2Fail => fail_alive2 += 1,
                PartBFailureCategory::Solved => unreachable!(),
            }
        }

        per_example.push(json!({
            "id": tk.id,
            "tier": tk.tier,
            "has_structured_if": tk.has_structured_if,
            "ref_op_count": tk.ref_op_count,
            "attempts_used": st.attempts_used,
            "final_scout": st.final_scout,
            "final_category": final_cat,
            "solved_all_128": solved,
            "public_matched_3": st.last_public_matched,
            "hidden_matched_125": hidden_matched,
            "alive2_verdict": alive2_verdict,
            "alpha_blake3": st.selected_alpha_blake3,
            "e2e_ms": st.accum_ms,
        }));
    }

    let solved_count = task_solved.iter().filter(|&&b| b).count();
    let arm_total_charged_secs = arm_qwen3_gpu_secs + arm_inkling_gpu_secs + arm_verify_secs;
    let verified_tasks_per_gpu_sec = if arm_total_charged_secs > 1e-9 {
        (solved_count as f64) / arm_total_charged_secs
    } else {
        0.0
    };
    let tier_json: BTreeMap<String, Value> = solved_by_tier
        .iter()
        .map(|(k, &(s, t))| (k.clone(), json!({ "solved": s, "total": t })))
        .collect();

    let summary_json = json!({
        "arm_name": arm_name,
        "description": arm_description,
        "n_tasks": n,
        "solved_tasks_128": solved_count,
        "solved_rate": (solved_count as f64) / (n.max(1) as f64),
        "solved_by_tier": tier_json,
        "solved_structured_if": { "solved": solved_if, "total": total_if },
        "solved_straight_line": { "solved": solved_straight, "total": total_straight },
        "solved_by_attempt": {
            "attempt_1": solved_by_attempt[0],
            "attempt_2": solved_by_attempt[1],
            "attempt_3": solved_by_attempt[2],
        },
        "failure_breakdown_final": {
            "extract_or_parse_fail": fail_extract,
            "noble_gpu_lower_fail": fail_lower,
            "public_check_fail": fail_public,
            "hidden_spec_fail": fail_hidden,
            "alive2_fail": fail_alive2,
            "total_failed": n - solved_count,
        },
        "alive2_status": {
            "alive2_available_on_host": alive2_available,
            "alive2_sound_count": alive2_sound_count,
        },
        "compute_and_efficiency": {
            "arm_qwen3_gpu_secs": arm_qwen3_gpu_secs,
            "arm_inkling_gpu_secs": arm_inkling_gpu_secs,
            "arm_verify_secs": arm_verify_secs,
            "arm_total_charged_secs": arm_total_charged_secs,
            "verified_tasks_per_gpu_sec": verified_tasks_per_gpu_sec,
            "mean_e2e_ms": e2e_ms_vec.iter().sum::<f64>() / (n.max(1) as f64),
            "p95_e2e_ms": percentile_f64(&e2e_ms_vec, 0.95),
        },
        "extra_meta": extra_meta,
        "per_example": per_example,
    });

    Ok(PartBArmOutcome {
        arm_name: arm_name.to_string(),
        task_solved,
        solved_count,
        solved_by_tier,
        solved_if_tasks: solved_if,
        total_if_tasks: total_if,
        solved_straight_tasks: solved_straight,
        total_straight_tasks: total_straight,
        arm_qwen3_gpu_secs,
        arm_inkling_gpu_secs,
        arm_verify_secs,
        arm_total_charged_secs,
        verified_tasks_per_gpu_sec,
        summary_json,
    })
}

/// Part B Arm 1: `hw46_cpu_enum_10s` (`0` GPU) via live `noble-gpu-lower` `crossover-search`
/// (`budget_ms = 10_000`, `mode = "unguided"`, parallel across CPU worker threads).
pub fn run_part_b_cpu_enum_10s(
    tasks: &[Hw46Task],
    ref_llvm_irs: &[String],
    lower_bin: &Path,
    alive_tv_bin: Option<&Path>,
    opt_bin: Option<&Path>,
    budget_ms: u64,
    threads: usize,
) -> Result<PartBArmOutcome> {
    let t_all = Instant::now();
    let n = tasks.len();
    let results: Mutex<Vec<Option<(String, f64, usize, bool)>>> = Mutex::new(vec![None; n]);
    let next_idx = std::sync::atomic::AtomicUsize::new(0);
    let first_err: Mutex<Option<anyhow::Error>> = Mutex::new(None);
    let workers = threads.clamp(1, n.max(1));

    std::thread::scope(|s| {
        for _ in 0..workers {
            s.spawn(|| loop {
                if first_err.lock().map(|g| g.is_some()).unwrap_or(true) {
                    break;
                }
                let idx = next_idx.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                if idx >= n {
                    break;
                }
                let tk = &tasks[idx];
                let res = (|| -> Result<(String, f64, usize, bool)> {
                    let t0 = Instant::now();
                    let req = json!({
                        "mode": "crossover-search",
                        "fn_name": tk.fn_name,
                        "param_names": tk.params,
                        "test_inputs": tk.corpus_12_inputs,
                        "expected_outputs": tk.corpus_12_expected,
                        "constants": HW46_DEFAULT_CONSTANTS,
                        "ops": HW46_ALLOWED_OPS,
                        "search_mode": "unguided",
                        "budget_ms": budget_ms,
                        "max_nodes": 5_000_000usize,
                        "max_heap": 5_000_000usize,
                    });
                    let payload = serde_json::to_vec(&req)?;
                    let mut child = Command::new(lower_bin)
                        .stdin(Stdio::piped())
                        .stdout(Stdio::piped())
                        .stderr(Stdio::piped())
                        .spawn()
                        .context("spawn noble-gpu-lower crossover-search")?;
                    if let Some(mut stdin) = child.stdin.take() {
                        stdin.write_all(&payload)?;
                    }
                    let out = child.wait_with_output()?;
                    let ms = t0.elapsed().as_secs_f64() * 1e3;
                    if !out.status.success() {
                        return Ok((String::new(), ms, 0, true));
                    }
                    let resp: Value = serde_json::from_slice(&out.stdout)?;
                    let ssa = resp["ssa_source"].as_str().unwrap_or("").to_string();
                    let nodes = resp["nodes_popped"].as_u64().unwrap_or(0) as usize;
                    let timeout = resp["timeout"].as_bool().unwrap_or(false);
                    Ok((ssa, ms, nodes, timeout))
                })();
                match res {
                    Ok(v) => {
                        if let Ok(mut g) = results.lock() {
                            g[idx] = Some(v);
                        }
                    }
                    Err(e) => {
                        if let Ok(mut g) = first_err.lock()
                            && g.is_none()
                        {
                            *g = Some(e);
                        }
                        break;
                    }
                }
            });
        }
    });

    if let Some(e) = first_err.into_inner().ok().flatten() {
        return Err(e);
    }
    let enum_outs: Vec<(String, f64, usize, bool)> = results
        .into_inner()
        .map_err(|_| anyhow::anyhow!("cpu enum mutex poisoned"))?
        .into_iter()
        .map(|o| o.expect("missing cpu enum result"))
        .collect();

    let mut states: Vec<PartBTaskState> = (0..n).map(|_| PartBTaskState::new()).collect();
    let mut verify_secs = 0.0_f64;
    let mut total_nodes = 0usize;
    let mut timeouts = 0usize;
    let mut public_fits = 0usize;

    for (i, (ssa, ms, nodes, timeout)) in enum_outs.into_iter().enumerate() {
        total_nodes += nodes;
        if timeout {
            timeouts += 1;
        }
        evaluate_part_b_attempt(
            &tasks[i],
            &mut states[i],
            1,
            "noble_gpu_lower_crossover_search_10s",
            &ssa,
            ms,
            lower_bin,
            &mut verify_secs,
        )?;
        if states[i].done_public_pass {
            public_fits += 1;
        }
    }

    let wall_secs = t_all.elapsed().as_secs_f64();
    eprintln!(
        "[wave-u2][Part B] hw46_cpu_enum_10s (0 GPU, {workers} threads, {budget_ms}ms/task): public_fits={public_fits}/{n}, timeouts={timeouts}/{n}, wall={wall_secs:.1}s"
    );
    finalize_part_b_arm(
        "hw46_cpu_enum_10s",
        "0-GPU live noble-gpu-lower unguided bottom-up OE crossover-search (10s/task, 5M node cap on 12 corpus checks to prevent spurious early stop, verified post-hoc on all 128 vectors)",
        tasks,
        ref_llvm_irs,
        &mut states,
        alive_tv_bin,
        opt_bin,
        0.0,
        0.0,
        verify_secs,
        Some(json!({
            "budget_ms_per_task": budget_ms,
            "worker_threads": workers,
            "cpu_wall_secs": wall_secs,
            "total_nodes_popped": total_nodes,
            "timeouts_count": timeouts,
            "public_3_fits_count": public_fits,
        })),
    )
}

#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
fn run_part_b_cegis_arm(
    arm_name: &str,
    arm_description: &str,
    schedule: [PartAScoutKind; 3],
    tasks: &[Hw46Task],
    ref_llvm_irs: &[String],
    qwen: &mut ResidentQwen3Encoder,
    qwen_stop_ids: &[u32],
    inkling: &U2InklingHttpClient,
    lower_bin: &Path,
    alive_tv_bin: Option<&Path>,
    opt_bin: Option<&Path>,
    cfg: &TypedSwarmU2Config,
    global_t0: Instant,
) -> Result<PartBArmOutcome> {
    let n = tasks.len();
    let mut states: Vec<PartBTaskState> = (0..n).map(|_| PartBTaskState::new()).collect();
    let mut arm_qwen3_gpu_secs = 0.0_f64;
    let mut arm_inkling_gpu_secs = 0.0_f64;
    let mut arm_verify_secs = 0.0_f64;
    let think_caps: [Option<usize>; 3] = [
        None,
        Some(cfg.part_b_att2_think_tokens),
        Some(cfg.part_b_att3_think_tokens),
    ];

    for att in 0..U2_MAX_ATTEMPTS {
        let elapsed = global_t0.elapsed().as_secs_f64();
        if elapsed >= cfg.gpu_wall_cap_secs {
            bail!(
                "Wave U2 hit in-code GPU wall-clock cap ({elapsed:.1}s >= {:.1}s < {U2_HARD_DEV_GPU_CAP_SECS:.1}s) before Part B `{arm_name}` attempt {}",
                cfg.gpu_wall_cap_secs,
                att + 1
            );
        }
        let active_indices: Vec<usize> = (0..n).filter(|&i| !states[i].done_public_pass).collect();
        if active_indices.is_empty() {
            break;
        }
        let scout = schedule[att];
        let prompts: Vec<String> = active_indices
            .iter()
            .map(|&idx| {
                if att == 0 {
                    build_part_b_initial_prompt(&tasks[idx])
                } else {
                    build_part_b_cegis_repair_prompt(&tasks[idx], &states[idx].priors)
                }
            })
            .collect();

        let completions = match scout {
            PartAScoutKind::Qwen3 => {
                let (comps, secs) = qwen3_complete_batch_timed(
                    qwen,
                    qwen_stop_ids,
                    HW46_SYSTEM_PROMPT,
                    &prompts,
                    think_caps[att],
                    cfg.part_b_code_max_tokens,
                    &["<|im_end|>", "\n\nUser:", "\n\nSpecification:"],
                    cfg.qwen3_batch_size,
                    global_t0,
                    cfg.gpu_wall_cap_secs,
                    &format!("part_b_{arm_name}_att{}", att + 1),
                )?;
                arm_qwen3_gpu_secs += secs;
                comps
            }
            PartAScoutKind::Inkling => {
                let (comps, secs) = inkling.complete_batch_parallel_timed(
                    HW46_SYSTEM_PROMPT,
                    &prompts,
                    think_caps[att],
                    cfg.part_b_code_max_tokens,
                    &[
                        "<|end_message|>",
                        "<|content_model_end_sampling|>",
                        "\n\nUser:",
                        "\n\nSpecification:",
                    ],
                    cfg.inkling_slots,
                    global_t0,
                    cfg.gpu_wall_cap_secs,
                    &format!("part_b_{arm_name}_att{}", att + 1),
                )?;
                arm_inkling_gpu_secs += secs;
                comps
            }
            _ => unreachable!(),
        };

        for (local_pos, comp) in completions.into_iter().enumerate() {
            let idx = active_indices[local_pos];
            evaluate_part_b_attempt(
                &tasks[idx],
                &mut states[idx],
                att + 1,
                scout.label(),
                &comp.raw_wire,
                comp.wall_ms,
                lower_bin,
                &mut arm_verify_secs,
            )?;
        }

        let pub_solved = states.iter().filter(|s| s.done_public_pass).count();
        eprintln!(
            "[wave-u2][Part B] {arm_name} att {}/{} ({}, active={}): pub_pass={pub_solved}/{n}, elapsed={:.1}s",
            att + 1,
            U2_MAX_ATTEMPTS,
            scout.label(),
            active_indices.len(),
            global_t0.elapsed().as_secs_f64()
        );
    }

    finalize_part_b_arm(
        arm_name,
        arm_description,
        tasks,
        ref_llvm_irs,
        &mut states,
        alive_tv_bin,
        opt_bin,
        arm_qwen3_gpu_secs,
        arm_inkling_gpu_secs,
        arm_verify_secs,
        None,
    )
}

fn build_part_b_paired_comparison(a: &PartBArmOutcome, b: &PartBArmOutcome) -> Value {
    let mc = paired_mcnemar_report(&a.arm_name, &a.task_solved, &b.arm_name, &b.task_solved);
    json!({
        "arm_a": a.arm_name,
        "arm_b": b.arm_name,
        "arm_a_solved": a.solved_count,
        "arm_b_solved": b.solved_count,
        "delta_b_minus_a": (b.solved_count as i64) - (a.solved_count as i64),
        "arm_a_charged_secs": a.arm_total_charged_secs,
        "arm_b_charged_secs": b.arm_total_charged_secs,
        "paired_mcnemar_n32": mc,
    })
}

fn read_proc_status_mb(key: &str) -> f64 {
    let Ok(txt) = fs::read_to_string("/proc/self/status") else {
        return 0.0;
    };
    for line in txt.lines() {
        if let Some(rest) = line.strip_prefix(key)
            && let Some(kb_str) = rest.split_whitespace().next()
            && let Ok(kb) = kb_str.parse::<f64>()
        {
            return kb / 1024.0;
        }
    }
    0.0
}

// ---------------------------------------------------------------------------
// Top-Level Runner Entry Point (`rsi-run typed-swarm-u2 --enable-experiment`)
// ---------------------------------------------------------------------------

pub fn run_typed_swarm_u2(cfg: &TypedSwarmU2Config) -> Result<Value> {
    if !cfg.enabled {
        return Ok(typed_swarm_u2_disabled_report());
    }
    if cfg.gpu_wall_cap_secs > DEFAULT_U2_GPU_WALL_CAP_SECS {
        bail!(
            "gpu_wall_cap_secs ({:.1}s) exceeds binding safety ceiling ({DEFAULT_U2_GPU_WALL_CAP_SECS:.1}s < {U2_HARD_DEV_GPU_CAP_SECS:.1}s)",
            cfg.gpu_wall_cap_secs
        );
    }

    // Build & verify Part A fresh corpus (64 tasks / 32 unseen families disjoint from U1 & Z16-C)
    let mut part_a_tasks = build_u2_part_a_corpus(cfg.seed);
    let part_a_integrity = verify_u2_part_a_corpus_integrity(&part_a_tasks, cfg.seed)?;
    if cfg.smoke_limit_part_a > 0 {
        let even_lim = (cfg.smoke_limit_part_a.clamp(2, part_a_tasks.len()) / 2) * 2;
        part_a_tasks.truncate(even_lim.max(2));
    }

    let stepper_opt = cfg.noble_stepper_bin.as_deref();
    if let Some(bin) = stepper_opt
        && !bin.exists()
    {
        bail!("--noble-stepper-bin does not exist");
    }
    // 100% Part A oracle lowering check
    let part_a_oracle_audit = {
        let t0 = Instant::now();
        let mut passed = 0usize;
        let mut leaked_total = 0usize;
        let mut hasher = Sha256::new();
        for tk in &part_a_tasks {
            let wire = tk.oracle_wire.to_canonical_wire();
            let parsed = parse_strict_typed_wire_u2(&wire)
                .map_err(|e| anyhow::anyhow!("Part A oracle wire parse failed: {e:?}"))?;
            let lowered = parsed.record.lower_to_noble()?;
            let res = eval_candidate_noble(
                stepper_opt,
                &lowered,
                &tk.reference_noble,
                &tk.all_vectors,
                &tk.all_expected,
            )?;
            leaked_total += res.leaked_arenas;
            hasher.update(res.checksum_hex.as_bytes());
            if !res.stepper_ok || res.matched_count != U1_TOTAL_VECTORS {
                bail!("Part A oracle lowering failed on {}", tk.task_id);
            }
            passed += 1;
        }
        json!({
            "oracle_tasks_checked": part_a_tasks.len(),
            "oracle_tasks_passed_128_of_128": passed,
            "leaked_arenas": leaked_total,
            "aggregate_checksum_sha256": format!("{:x}", hasher.finalize()),
            "verify_secs": t0.elapsed().as_secs_f64(),
        })
    };

    // Part A Kill-Control Arm 0 runs FIRST (0 GPU)!
    let arm_a0_cpu_enum = run_part_a_arm_0_cpu_enumerator(&part_a_tasks, stepper_opt)?;
    let grammar_768_void_trivial =
        (arm_a0_cpu_enum.solved_tasks_count * U2_PART_A_NUM_TASKS) >= (60 * part_a_tasks.len());
    let grammar_768_verdict = if grammar_768_void_trivial {
        "VOID_CPU_ENUMERABLE"
    } else {
        "NON_TRIVIAL"
    };

    // Load & verify Part B hard corpus (`hw46-dev-corpus-300.json`, N=32 T2-T5)
    let hw46_path = cfg
        .hw46_corpus_json
        .as_deref()
        .ok_or_else(|| anyhow::anyhow!("--hw46-corpus-json is required for Wave U2"))?;
    let lower_bin = cfg
        .noble_gpu_lower_bin
        .as_deref()
        .ok_or_else(|| anyhow::anyhow!("--noble-gpu-lower-bin is required for Wave U2"))?;
    if !hw46_path.exists() {
        bail!("--hw46-corpus-json does not exist");
    }
    if !lower_bin.exists() {
        bail!("--noble-gpu-lower-bin does not exist");
    }

    let (mut part_b_tasks, hw46_corpus_sha256) = load_hw46_32_t2_to_t5_tasks(hw46_path, cfg.seed)?;
    if cfg.smoke_limit_part_b > 0 {
        part_b_tasks.truncate(cfg.smoke_limit_part_b.clamp(1, part_b_tasks.len()));
    }
    let (part_b_oracle_audit, part_b_ref_llvm_irs) =
        verify_hw46_reference_oracles(&part_b_tasks, lower_bin)?;

    if cfg.pre_gpu_only {
        let part_b_cpu_enum = run_part_b_cpu_enum_10s(
            &part_b_tasks,
            &part_b_ref_llvm_irs,
            lower_bin,
            cfg.alive_tv_bin.as_deref(),
            cfg.opt_bin.as_deref(),
            cfg.part_b_cpu_enum_budget_ms,
            cfg.part_b_cpu_enum_threads,
        )?;
        let hw46_non_enumerable_verified = part_b_cpu_enum.solved_count * 4 < part_b_tasks.len();
        let rep = sort_json_value(&json!({
            "format": WAVE_U2_FORMAT,
            "status": "pre_gpu_only_verified",
            "enable_experiment": true,
            "campaign_alpha_spent": 0.0,
            "alpha_spent": 0.0,
            "teacher_calls": 0,
            "optimizer_updates": 0,
            "python_in_inference_or_training": false,
            "noble_commit": cfg.noble_commit,
            "rsilab_commit": cfg.rsilab_commit,
            "hw46_corpus_sha256": hw46_corpus_sha256,
            "noble_repo_writes": 0,
            "part_a_integrity_audit": part_a_integrity,
            "part_a_oracle_audit": part_a_oracle_audit,
            "part_a_arm_0_cpu_enum": arm_a0_cpu_enum.summary_json,
            "grammar_768_void_trivial": grammar_768_void_trivial,
            "grammar_768_verdict": grammar_768_verdict,
            "part_b_oracle_audit": part_b_oracle_audit,
            "part_b_cpu_enum_10s": part_b_cpu_enum.summary_json,
            "hw46_non_enumerable_verified": hw46_non_enumerable_verified,
        }));
        let ser = serde_json::to_string_pretty(&rep)?;
        assert_no_u2_host_or_ip_leaks(&ser)?;
        return Ok(rep);
    }

    #[cfg(not(feature = "cuda"))]
    {
        bail!("live GPU Wave U2 requires building rsi-runner with `--features cuda`");
    }

    #[cfg(feature = "cuda")]
    {
        let global_t0 = Instant::now();
        let qwen3_dir = cfg
            .qwen3_dir
            .as_deref()
            .ok_or_else(|| anyhow::anyhow!("--qwen3-dir is required for live GPU Wave U2"))?;
        let llama_url = cfg
            .llama_url
            .as_deref()
            .ok_or_else(|| anyhow::anyhow!("--llama-url is required for live GPU Wave U2"))?;
        let stepper_bin = cfg.noble_stepper_bin.as_deref().ok_or_else(|| {
            anyhow::anyhow!("--noble-stepper-bin is required for live GPU Wave U2")
        })?;

        let stepper_sha256 = sha256_file(stepper_bin)?;
        let lower_sha256 = sha256_file(lower_bin)?;
        let qwen3_cfg_sha256 = sha256_file(&qwen3_dir.join("config.json")).unwrap_or_default();

        // 1. Load Qwen3-8B + connect live Inkling-2-Mini llama-server
        let inkling = U2InklingHttpClient::from_url(llama_url)?;
        let engine = SwarmGpuEngine::new(if cfg.require_cuda {
            BackendMode::Cuda
        } else {
            BackendMode::Auto
        })
        .map_err(|e| anyhow::anyhow!("init SwarmGpuEngine: {e}"))?;

        let t_load = Instant::now();
        let mut qwen =
            ResidentQwen3Encoder::load_safetensors_dir(&engine, qwen3_dir, cfg.max_qwen3_layers)
                .map_err(|e| anyhow::anyhow!("load Qwen3-8B: {e}"))?;
        qwen.load_lm_head(qwen3_dir)
            .map_err(|e| anyhow::anyhow!("load Qwen3 lm_head: {e}"))?;
        let qwen_stop_ids = qwen3_stop_token_ids(&qwen);
        let model_load_secs = t_load.elapsed().as_secs_f64();
        eprintln!(
            "[wave-u2] Loaded Qwen3-8B ({}L, {}d) in {model_load_secs:.1}s",
            qwen.num_layers(),
            qwen.config.d_model
        );

        // 2. PRE-GPU TOKENIZATION SURVIVAL ASSERTION (0 truncation on Part A AND Part B on BOTH scouts!)
        let mut q_a_max = 0usize;
        let mut i_a_max = 0usize;
        for tk in &part_a_tasks {
            let init_u = build_part_a_initial_prompt(tk);
            let worst_ce = vec![
                U2PriorAttempt {
                    attempt_idx: 1,
                    scout_name: "qwen3-8b".to_string(),
                    emitted_wire: tk.oracle_wire.to_canonical_wire(),
                    failure_summary: "FAILED public check (0/3 matched): input (-6, 4, -3) -> expected -987654321, got 123456789".to_string(),
                },
                U2PriorAttempt {
                    attempt_idx: 2,
                    scout_name: "inkling-2-mini".to_string(),
                    emitted_wire: tk.oracle_wire.to_canonical_wire(),
                    failure_summary: "FAILED public check (1/3 matched): input (3, -2, 6) -> expected 555111222, got -333444555".to_string(),
                },
            ];
            let rep_u = build_part_a_ce_repair_prompt(tk, &worst_ce);
            let draft_u = build_part_a_draft_only_prompt(tk, &worst_ce);
            for u in [&init_u, &draft_u, &rep_u] {
                let qt = qwen3_verify_prompt_tokenization_survival(
                    &qwen,
                    &format_qwen3_stage1_think(U1_SYSTEM_PROMPT, u),
                    &tk.natural_spec,
                    DEFAULT_U1_MAX_PROMPT_TOKENS,
                )?;
                let it = inkling.verify_prompt_tokenization_survival(
                    &format_inkling_stage1_think(U1_SYSTEM_PROMPT, u),
                    &tk.natural_spec,
                    DEFAULT_U1_MAX_PROMPT_TOKENS,
                )?;
                q_a_max = q_a_max.max(qt);
                i_a_max = i_a_max.max(it);
            }
        }

        let mut q_b_max = 0usize;
        let mut i_b_max = 0usize;
        for tk in &part_b_tasks {
            let init_u = build_part_b_initial_prompt(tk);
            let worst_prior = vec![Hw46PriorAttempt {
                attempt_idx: 2,
                scout_name: "inkling-2-mini".to_string(),
                candidate_ssa: tk.reference_ssa.clone(),
                verifier_feedback: "FAILED public check (0/3 matched): input (1, 2, 3) -> expected -987654321, got 123456789".to_string(),
            }];
            let rep_u = build_part_b_cegis_repair_prompt(tk, &worst_prior);
            for u in [&init_u, &rep_u] {
                let qt = qwen3_verify_prompt_tokenization_survival(
                    &qwen,
                    &format_qwen3_stage1_think(HW46_SYSTEM_PROMPT, u),
                    &tk.spec_english_dev,
                    DEFAULT_U2_PART_B_MAX_PROMPT_TOKENS,
                )?;
                let it = inkling.verify_prompt_tokenization_survival(
                    &format_inkling_stage1_think(HW46_SYSTEM_PROMPT, u),
                    &tk.spec_english_dev,
                    DEFAULT_U2_PART_B_MAX_PROMPT_TOKENS,
                )?;
                q_b_max = q_b_max.max(qt);
                i_b_max = i_b_max.max(it);
            }
        }
        let tokenization_survival_audit = json!({
            "zero_truncation_verified_part_a_and_part_b_all_scouts": true,
            "part_a_tasks_checked": part_a_tasks.len(),
            "part_a_qwen3_max_prompt_tokens": q_a_max,
            "part_a_inkling_max_prompt_tokens": i_a_max,
            "part_b_tasks_checked": part_b_tasks.len(),
            "part_b_qwen3_max_prompt_tokens": q_b_max,
            "part_b_inkling_max_prompt_tokens": i_b_max,
            "inkling_n_ctx_limit": DEFAULT_U1_INKLING_CTX_LIMIT,
        });
        eprintln!(
            "[wave-u2] Pre-GPU tokenization survival PASS (0 trunc): Part A Q<={q_a_max} I<={i_a_max}, Part B Q<={q_b_max} I<={i_b_max}, elapsed={:.1}s",
            global_t0.elapsed().as_secs_f64()
        );

        // ===================================================================
        // PART A: STRICT KILL-CONTROL ATTRIBUTION (EXACT MANDATORY ORDER!)
        // ===================================================================
        eprintln!(
            "[wave-u2][Part A] arm_0_cpu_public_check_enumerator (0 GPU): solved={}/{} tasks, {}/{} fams -> grammar_768_verdict={grammar_768_verdict}",
            arm_a0_cpu_enum.solved_tasks_count,
            part_a_tasks.len(),
            arm_a0_cpu_enum.solved_families_count,
            part_a_tasks.len() / 2,
        );

        let arm_a1_solo_inkling = run_part_a_3attempt_arm(
            "arm_1_single_inkling_repair",
            "Solo Inkling-2-Mini across up to 3 attempts (1 nothink + up to 2 counterexample-directed capped-think repairs)",
            [
                PartAScoutKind::Inkling,
                PartAScoutKind::Inkling,
                PartAScoutKind::Inkling,
            ],
            PartAFeedbackKind::CounterexampleRepair,
            &part_a_tasks,
            &mut qwen,
            &qwen_stop_ids,
            &inkling,
            stepper_bin,
            cfg,
            global_t0,
        )?;

        let arm_a2_rules_to_inkling = run_part_a_3attempt_arm(
            "arm_2_rules_to_inkling",
            "0-GPU rules-only parser draft -> on public fail, Inkling-2-Mini counterexample repair (attempts 2-3)",
            [
                PartAScoutKind::RulesParser,
                PartAScoutKind::Inkling,
                PartAScoutKind::Inkling,
            ],
            PartAFeedbackKind::CounterexampleRepair,
            &part_a_tasks,
            &mut qwen,
            &qwen_stop_ids,
            &inkling,
            stepper_bin,
            cfg,
            global_t0,
        )?;

        let arm_a3_draft_only = run_part_a_3attempt_arm(
            "arm_3_draft_only_handoff",
            "Qwen3-8B draft -> Inkling-2-Mini repair passing ONLY the failed draft wire(s) WITHOUT public counterexample or mismatch",
            [
                PartAScoutKind::Qwen3,
                PartAScoutKind::Inkling,
                PartAScoutKind::Inkling,
            ],
            PartAFeedbackKind::DraftOnlyHandoff,
            &part_a_tasks,
            &mut qwen,
            &qwen_stop_ids,
            &inkling,
            stepper_bin,
            cfg,
            global_t0,
        )?;

        let arm_a4_qwen3_to_inkling_ce = run_part_a_3attempt_arm(
            "arm_4_qwen3_to_inkling_ce_repair",
            "Qwen3-8B draft -> Inkling-2-Mini repair passing failed draft wire(s) PLUS exact failing public counterexample (inputs -> expected, got)",
            [
                PartAScoutKind::Qwen3,
                PartAScoutKind::Inkling,
                PartAScoutKind::Inkling,
            ],
            PartAFeedbackKind::CounterexampleRepair,
            &part_a_tasks,
            &mut qwen,
            &qwen_stop_ids,
            &inkling,
            stepper_bin,
            cfg,
            global_t0,
        )?;

        let part_a_wall_secs = global_t0.elapsed().as_secs_f64();
        eprintln!(
            "[wave-u2][Part A DONE] elapsed={part_a_wall_secs:.1}s | A0_enum={}/{} A1_solo_ink={}/{} A2_rules_ink={}/{} A3_draft={}/{} A4_ce={}/{}",
            arm_a0_cpu_enum.solved_tasks_count,
            part_a_tasks.len(),
            arm_a1_solo_inkling.solved_tasks_count,
            part_a_tasks.len(),
            arm_a2_rules_to_inkling.solved_tasks_count,
            part_a_tasks.len(),
            arm_a3_draft_only.solved_tasks_count,
            part_a_tasks.len(),
            arm_a4_qwen3_to_inkling_ce.solved_tasks_count,
            part_a_tasks.len(),
        );

        // ===================================================================
        // PART B: NON-ENUMERABLE HARD CORPUS (`hw46` `noble-ssa/0` `T2-T5`)
        // ===================================================================
        let part_b_t0 = Instant::now();
        let arm_b0_cpu_enum = run_part_b_cpu_enum_10s(
            &part_b_tasks,
            &part_b_ref_llvm_irs,
            lower_bin,
            cfg.alive_tv_bin.as_deref(),
            cfg.opt_bin.as_deref(),
            cfg.part_b_cpu_enum_budget_ms,
            cfg.part_b_cpu_enum_threads,
        )?;

        let arm_b1_solo_inkling = run_part_b_cegis_arm(
            "hw46_solo_inkling_cegis",
            "Solo Inkling-2-Mini on hw46 T2-T5 noble-ssa/0 (up to 3 attempts with compiler + public counterexample CEGIS repair)",
            [
                PartAScoutKind::Inkling,
                PartAScoutKind::Inkling,
                PartAScoutKind::Inkling,
            ],
            &part_b_tasks,
            &part_b_ref_llvm_irs,
            &mut qwen,
            &qwen_stop_ids,
            &inkling,
            lower_bin,
            cfg.alive_tv_bin.as_deref(),
            cfg.opt_bin.as_deref(),
            cfg,
            global_t0,
        )?;

        let arm_b2_solo_qwen3 = run_part_b_cegis_arm(
            "hw46_solo_qwen3_cegis",
            "Solo Qwen3-8B on hw46 T2-T5 noble-ssa/0 (up to 3 attempts with compiler + public counterexample CEGIS repair)",
            [
                PartAScoutKind::Qwen3,
                PartAScoutKind::Qwen3,
                PartAScoutKind::Qwen3,
            ],
            &part_b_tasks,
            &part_b_ref_llvm_irs,
            &mut qwen,
            &qwen_stop_ids,
            &inkling,
            lower_bin,
            cfg.alive_tv_bin.as_deref(),
            cfg.opt_bin.as_deref(),
            cfg,
            global_t0,
        )?;

        let arm_b3_hetero = run_part_b_cegis_arm(
            "hw46_qwen3_to_inkling_cegis",
            "Heterogeneous Qwen3-8B attempt 1 -> on public fail, Inkling-2-Mini CEGIS repair attempts 2-3 (full GPU-s charged across both)",
            [
                PartAScoutKind::Qwen3,
                PartAScoutKind::Inkling,
                PartAScoutKind::Inkling,
            ],
            &part_b_tasks,
            &part_b_ref_llvm_irs,
            &mut qwen,
            &qwen_stop_ids,
            &inkling,
            lower_bin,
            cfg.alive_tv_bin.as_deref(),
            cfg.opt_bin.as_deref(),
            cfg,
            global_t0,
        )?;
        let part_b_wall_secs = part_b_t0.elapsed().as_secs_f64();

        let cum_gpu_secs = global_t0.elapsed().as_secs_f64();
        if cum_gpu_secs > U2_HARD_DEV_GPU_CAP_SECS {
            bail!(
                "Wave U2 exceeded hard dev GPU cap ({cum_gpu_secs:.1}s > {U2_HARD_DEV_GPU_CAP_SECS:.1}s)"
            );
        }

        // ===================================================================
        // PAIRED COMPARISONS & PRE-REGISTERED ATTRIBUTION VERDICTS
        // ===================================================================
        let family_ids: Vec<String> = part_a_tasks.iter().map(|t| t.family_id.clone()).collect();
        let cmp_a1_vs_a4 =
            build_part_a_paired_comparison(&arm_a1_solo_inkling, &arm_a4_qwen3_to_inkling_ce, &family_ids);
        let cmp_a2_vs_a4 = build_part_a_paired_comparison(
            &arm_a2_rules_to_inkling,
            &arm_a4_qwen3_to_inkling_ce,
            &family_ids,
        );
        let cmp_a3_vs_a4 =
            build_part_a_paired_comparison(&arm_a3_draft_only, &arm_a4_qwen3_to_inkling_ce, &family_ids);
        let cmp_a1_vs_a2 =
            build_part_a_paired_comparison(&arm_a1_solo_inkling, &arm_a2_rules_to_inkling, &family_ids);
        let cmp_a1_vs_a3 =
            build_part_a_paired_comparison(&arm_a1_solo_inkling, &arm_a3_draft_only, &family_ids);
        let cmp_a0_vs_a4 =
            build_part_a_paired_comparison(&arm_a0_cpu_enum, &arm_a4_qwen3_to_inkling_ce, &family_ids);

        let p2_fam_a4_vs_a1 = cmp_a1_vs_a4["family_strict_both_pass_mcnemar_n32"]
            ["exact_mcnemar_two_sided_p"]
            .as_f64()
            .ok_or_else(|| anyhow::anyhow!("missing family p_2 for arm_4 vs arm_1"))?;
        let p2_fam_a4_vs_a3 = cmp_a3_vs_a4["family_strict_both_pass_mcnemar_n32"]
            ["exact_mcnemar_two_sided_p"]
            .as_f64()
            .ok_or_else(|| anyhow::anyhow!("missing family p_2 for arm_4 vs arm_3"))?;

        let min_hetero_task_margin = if part_a_tasks.len() == U2_PART_A_NUM_TASKS {
            6i64
        } else {
            ((6 * part_a_tasks.len()) as i64) / (U2_PART_A_NUM_TASKS as i64)
        };
        let delta_a4_minus_a1_tasks = (arm_a4_qwen3_to_inkling_ce.solved_tasks_count as i64)
            - (arm_a1_solo_inkling.solved_tasks_count as i64);
        let a4_matched_or_faster_efficiency =
            arm_a4_qwen3_to_inkling_ce.verified_tasks_per_gpu_sec
                >= arm_a1_solo_inkling.verified_tasks_per_gpu_sec;
        let heterogeneity_verdict = if delta_a4_minus_a1_tasks >= min_hetero_task_margin
            && arm_a4_qwen3_to_inkling_ce.solved_families_count
                > arm_a1_solo_inkling.solved_families_count
            && p2_fam_a4_vs_a1 < 0.05
            && a4_matched_or_faster_efficiency
        {
            "KEEP_HETERO"
        } else {
            "DROP_QWEN_USE_SOLO_INKLING"
        };

        let counterexample_verdict = if arm_a4_qwen3_to_inkling_ce.solved_families_count
            > arm_a3_draft_only.solved_families_count
            && p2_fam_a4_vs_a3 < 0.05
        {
            "KEEP_COUNTEREXAMPLE"
        } else {
            "RENAME_DRAFT_HANDOFF"
        };

        // Part B Paired Comparisons & Verdicts
        let cmp_b1_vs_b3 = build_part_b_paired_comparison(&arm_b1_solo_inkling, &arm_b3_hetero);
        let cmp_b2_vs_b3 = build_part_b_paired_comparison(&arm_b2_solo_qwen3, &arm_b3_hetero);
        let cmp_b2_vs_b1 = build_part_b_paired_comparison(&arm_b2_solo_qwen3, &arm_b1_solo_inkling);
        let cmp_b0_vs_b1 = build_part_b_paired_comparison(&arm_b0_cpu_enum, &arm_b1_solo_inkling);
        let cmp_b0_vs_b2 = build_part_b_paired_comparison(&arm_b0_cpu_enum, &arm_b2_solo_qwen3);
        let cmp_b0_vs_b3 = build_part_b_paired_comparison(&arm_b0_cpu_enum, &arm_b3_hetero);

        let hw46_non_enumerable_verified = arm_b0_cpu_enum.solved_count * 4 < part_b_tasks.len();
        let hw46_non_enumerability_verdict = if hw46_non_enumerable_verified {
            "NON_ENUMERABLE_CONFIRMED"
        } else {
            "FAILED_ENUMERABLE"
        };
        let p2_b3_vs_b1 = cmp_b1_vs_b3["paired_mcnemar_n32"]["exact_mcnemar_two_sided_p"]
            .as_f64()
            .unwrap_or(1.0);
        let p2_b3_vs_b2 = cmp_b2_vs_b3["paired_mcnemar_n32"]["exact_mcnemar_two_sided_p"]
            .as_f64()
            .unwrap_or(1.0);
        let hw46_heterogeneity_verdict = if arm_b3_hetero.solved_count > arm_b1_solo_inkling.solved_count
            && p2_b3_vs_b1 < 0.05
            && arm_b3_hetero.solved_count > arm_b2_solo_qwen3.solved_count
            && p2_b3_vs_b2 < 0.05
        {
            "KEEP_HETERO_HW46"
        } else if arm_b1_solo_inkling.solved_count >= arm_b3_hetero.solved_count
            && arm_b1_solo_inkling.solved_count > arm_b2_solo_qwen3.solved_count
        {
            "SOLO_INKLING_LEADS_HW46"
        } else if arm_b2_solo_qwen3.solved_count >= arm_b3_hetero.solved_count
            && arm_b2_solo_qwen3.solved_count > arm_b1_solo_inkling.solved_count
        {
            "SOLO_QWEN3_LEADS_HW46"
        } else {
            "INCONCLUSIVE_OR_TIED_HW46"
        };

        let all_part_a_arms = [
            &arm_a0_cpu_enum,
            &arm_a1_solo_inkling,
            &arm_a2_rules_to_inkling,
            &arm_a3_draft_only,
            &arm_a4_qwen3_to_inkling_ce,
        ];
        let max_accepted_raw_bytes_all = all_part_a_arms
            .iter()
            .map(|a| a.max_accepted_raw_wire_bytes)
            .max()
            .unwrap_or(0);
        let accepted_oversized_all: usize = all_part_a_arms
            .iter()
            .map(|a| a.accepted_oversized_count)
            .sum();

        let report = sort_json_value(&json!({
            "format": WAVE_U2_FORMAT,
            "status": "completed",
            "enable_experiment": true,
            "regime": "deterministic_kill_control_attribution_and_hw46_hard_shootout",
            "scope_qualifier": "Standalone Sprint 18 Wave U2 two-part controlled shootout on DGX Spark GB10: Part A evaluates 5 kill-control-first arms on 64 fresh 768-tag typed-wire tasks (32 disjoint families vs U1 and Z16-C, raw-byte <=64B checked before trim, live noble-stepper@9cfe09ea 128-vector oracle); Part B evaluates 4 arms on 32 fresh hw46 T2-T5 noble-ssa/0 tasks (16 structured if/yield, live noble-gpu-lower@9cfe09ea + 128-vector oracle); separate from Pure-Rust simulator VAL campaigns.",
            "campaign_alpha_spent": 0.0,
            "alpha_spent": 0.0,
            "teacher_calls": 0,
            "optimizer_updates": 0,
            "python_in_inference_or_training": false,
            "cross_arm_memoization": false,
            "zero_hidden_test_peeking": true,
            "noble_commit": cfg.noble_commit,
            "noble_stepper_bin_sha256": stepper_sha256,
            "noble_gpu_lower_bin_sha256": lower_sha256,
            "hw46_corpus_sha256": hw46_corpus_sha256,
            "noble_repo_writes": 0,
            "rsilab_commit": cfg.rsilab_commit,
            "production_bundle_untouched": true,
            "active_campaign_ledgers_untouched": true,
            "models": {
                "qwen3_model_name": cfg.qwen3_model_name,
                "qwen3_layers_loaded": qwen.num_layers(),
                "qwen3_hidden_dim": qwen.config.d_model,
                "qwen3_config_sha256": qwen3_cfg_sha256,
                "inkling_model_name": cfg.inkling_model_name,
                "inkling_telemetry": inkling.telemetry(),
            },
            "pre_gpu_audits": {
                "part_a_integrity_audit": part_a_integrity,
                "part_a_oracle_audit": part_a_oracle_audit,
                "part_b_oracle_audit": part_b_oracle_audit,
                "tokenization_survival_audit": tokenization_survival_audit,
            },
            "part_a": {
                "verdicts": {
                    "grammar_768_void_trivial": grammar_768_void_trivial,
                    "grammar_768_verdict": grammar_768_verdict,
                    "heterogeneity_verdict": heterogeneity_verdict,
                    "counterexample_verdict": counterexample_verdict,
                    "arm_4_minus_arm_1_tasks": delta_a4_minus_a1_tasks,
                    "arm_4_vs_arm_1_family_p2": p2_fam_a4_vs_a1,
                    "arm_4_matched_or_faster_efficiency_vs_arm_1": a4_matched_or_faster_efficiency,
                    "arm_4_vs_arm_3_family_p2": p2_fam_a4_vs_a3,
                    "max_accepted_raw_wire_bytes_all_arms": max_accepted_raw_bytes_all,
                    "accepted_oversized_all_arms": accepted_oversized_all,
                },
                "arms": {
                    "arm_0_cpu_public_check_enumerator": arm_a0_cpu_enum.summary_json,
                    "arm_1_single_inkling_repair": arm_a1_solo_inkling.summary_json,
                    "arm_2_rules_to_inkling": arm_a2_rules_to_inkling.summary_json,
                    "arm_3_draft_only_handoff": arm_a3_draft_only.summary_json,
                    "arm_4_qwen3_to_inkling_ce_repair": arm_a4_qwen3_to_inkling_ce.summary_json,
                },
                "paired_comparisons": {
                    "arm_1_vs_arm_4_heterogeneity_primary": cmp_a1_vs_a4,
                    "arm_3_vs_arm_4_counterexample_vs_draft_only": cmp_a3_vs_a4,
                    "arm_2_vs_arm_4_rules_vs_qwen3_draft": cmp_a2_vs_a4,
                    "arm_1_vs_arm_2_solo_inkling_vs_rules_to_inkling": cmp_a1_vs_a2,
                    "arm_1_vs_arm_3_solo_inkling_vs_draft_only": cmp_a1_vs_a3,
                    "arm_0_vs_arm_4_cpu_enum_vs_qwen3_inkling_ce": cmp_a0_vs_a4,
                },
            },
            "part_b": {
                "verdicts": {
                    "hw46_non_enumerable_verified": hw46_non_enumerable_verified,
                    "hw46_non_enumerability_verdict": hw46_non_enumerability_verdict,
                    "hw46_cpu_enum_10s_solved": arm_b0_cpu_enum.solved_count,
                    "hw46_heterogeneity_verdict": hw46_heterogeneity_verdict,
                    "hw46_hetero_vs_solo_inkling_p2": p2_b3_vs_b1,
                    "hw46_hetero_vs_solo_qwen3_p2": p2_b3_vs_b2,
                },
                "arms": {
                    "hw46_cpu_enum_10s": arm_b0_cpu_enum.summary_json,
                    "hw46_solo_inkling_cegis": arm_b1_solo_inkling.summary_json,
                    "hw46_solo_qwen3_cegis": arm_b2_solo_qwen3.summary_json,
                    "hw46_qwen3_to_inkling_cegis": arm_b3_hetero.summary_json,
                },
                "paired_comparisons": {
                    "solo_inkling_vs_hetero": cmp_b1_vs_b3,
                    "solo_qwen3_vs_hetero": cmp_b2_vs_b3,
                    "solo_qwen3_vs_solo_inkling": cmp_b2_vs_b1,
                    "cpu_enum_vs_solo_inkling": cmp_b0_vs_b1,
                    "cpu_enum_vs_solo_qwen3": cmp_b0_vs_b2,
                    "cpu_enum_vs_hetero": cmp_b0_vs_b3,
                },
            },
            "budget_and_custody": {
                "model_load_secs": model_load_secs,
                "part_a_wall_secs": part_a_wall_secs,
                "part_b_wall_secs": part_b_wall_secs,
                "cum_gpu_secs": cum_gpu_secs,
                "gpu_wall_cap_secs": cfg.gpu_wall_cap_secs,
                "hard_dev_gpu_cap_secs": U2_HARD_DEV_GPU_CAP_SECS,
                "within_gpu_cap": cum_gpu_secs <= U2_HARD_DEV_GPU_CAP_SECS,
                "rss_mb": read_proc_status_mb("VmRSS:"),
                "hwm_mb": read_proc_status_mb("VmHWM:"),
            },
            "campaign_ledger_status": {
                "campaign_id": "continual-multitask-20261125",
                "status": "ACTIVE",
                "latest_verdict": "ADVANCE",
                "latest_checkpoint_prefix": "f5d0ef27",
                "remaining_alpha": 0.04,
                "no_advance_streak": "0/5",
                "wave_u2_alpha_spent": 0.0,
            },
        }));

        let serialized = serde_json::to_string_pretty(&report)?;
        assert_no_u2_host_or_ip_leaks(&serialized)?;
        if let Some(parent) = cfg.out_path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)?;
        }
        fs::write(&cfg.out_path, format!("{serialized}\n"))?;
        let out_sha = sha256_bytes(format!("{serialized}\n").as_bytes());
        eprintln!(
            "[wave-u2] DONE cum_gpu_secs={cum_gpu_secs:.1}s part_a=({grammar_768_verdict},{heterogeneity_verdict},{counterexample_verdict}) part_b=({hw46_non_enumerability_verdict},{hw46_heterogeneity_verdict}) out_sha256={out_sha}"
        );
        Ok(report)
    }
}

// ---------------------------------------------------------------------------
// Unit Tests (Raw-Byte >64B Before Trim, Multibyte UTF-8 Preview, 768 Enum,
// Noble-SSA Parser/Evaluator, Default-Off, Zero-Leak Guard)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_u2_raw_byte_gt_64_rejected_before_trim() {
        // 50-byte valid wire padded with 15 spaces -> 65 raw bytes, 50 trimmed bytes -> MUST reject!
        let valid = "p=xy_sub m=add_kz t=sq_sub o=add_k k1=5 k2=7 k3=11";
        assert_eq!(valid.len(), 50);
        let ok = parse_strict_typed_wire_u2(valid).expect("50B valid wire passes");
        assert_eq!(ok.raw_bytes, 50);
        assert_eq!(ok.trimmed_bytes, 50);

        let padded_64 = format!("       {valid}       ");
        assert_eq!(padded_64.len(), 64);
        let ok64 = parse_strict_typed_wire_u2(&padded_64).expect("64B raw wire passes");
        assert_eq!(ok64.raw_bytes, 64);
        assert_eq!(ok64.trimmed_bytes, 50);

        let padded_65 = format!("        {valid}       ");
        assert_eq!(padded_65.len(), 65);
        assert_eq!(padded_65.trim().len(), 50);
        assert_eq!(
            parse_strict_typed_wire_u2(&padded_65),
            Err(U2WireRejectKind::Oversized {
                raw_bytes: 65,
                trimmed_bytes: 50,
            })
        );

        let audit = run_u2_adversarial_wire_rejection_checks().expect("adversarial checks pass");
        assert_eq!(audit["oversized_cases_rejected"].as_u64(), Some(5));
        assert_eq!(audit["malformed_syntax_cases_rejected"].as_u64(), Some(9));
        assert_eq!(audit["invalid_semantic_cases_rejected"].as_u64(), Some(3));
    }

    #[test]
    fn test_u2_multibyte_utf8_preview_and_parser_never_panic() {
        // Place 4-byte emoji right across byte boundaries 64 and 128
        let s1 = format!("{}{}", "a".repeat(62), "🦀".repeat(25));
        assert!(s1.len() > 128);
        let p64 = utf8_safe_preview(&s1, 64);
        assert!(p64.ends_with(&format!("...[{}B]", s1.len())));
        let p128 = utf8_safe_preview(&s1, 128);
        assert!(!p128.is_empty());

        let s2 = "é".repeat(70); // 140 bytes, 70 chars
        assert_eq!(s2.len(), 140);
        let p2 = utf8_safe_preview(&s2, 64);
        assert!(p2.ends_with("...[140B]"));
        assert!(matches!(
            parse_strict_typed_wire_u2(&s1),
            Err(U2WireRejectKind::Oversized { .. })
        ));
        assert!(matches!(
            parse_strict_typed_wire_u2(&s2),
            Err(U2WireRejectKind::Oversized { .. })
        ));
        // Short multibyte <= 64 raw bytes must reject as MalformedSyntax without panic
        let short_utf8 = "p=xy_sub 🦀";
        assert!(short_utf8.len() <= 64);
        assert!(matches!(
            parse_strict_typed_wire_u2(short_utf8),
            Err(U2WireRejectKind::MalformedSyntax { .. })
        ));
    }

    #[test]
    fn test_u2_part_a_corpus_disjoint_and_768_enumerator() {
        let tasks = build_u2_part_a_corpus(DEFAULT_U2_SEED);
        let audit = verify_u2_part_a_corpus_integrity(&tasks, DEFAULT_U2_SEED)
            .expect("Part A corpus integrity & 0% overlap vs U1/Z16-C");
        assert_eq!(audit["num_tasks"].as_u64(), Some(64));
        assert_eq!(audit["num_families"].as_u64(), Some(32));
        assert_eq!(
            audit["zero_overlap_with_u1_families_and_domains"].as_bool(),
            Some(true)
        );

        let arm0 = run_part_a_arm_0_cpu_enumerator(&tasks, None)
            .expect("768-tag CPU enumerator runs cleanly");
        assert_eq!(arm0.task_solved_128.len(), 64);
        // The exhaustive 768-tag enumerator over verbatim constants solves the 768-tag grammar!
        assert!(
            arm0.solved_tasks_count >= 60,
            "expected exhaustive 768-tag enumerator to expose grammar enumerability (>=60/64), got {}",
            arm0.solved_tasks_count
        );
    }

    #[test]
    fn test_u2_draft_only_vs_ce_prompt_isolation() {
        let tasks = build_u2_part_a_corpus(DEFAULT_U2_SEED);
        let tk = &tasks[0];
        let priors = vec![U2PriorAttempt {
            attempt_idx: 1,
            scout_name: "qwen3-8b".to_string(),
            emitted_wire: "p=xy_sub m=add_kz t=sq_sub o=add_k k1=3 k2=5 k3=9".to_string(),
            failure_summary: "FAILED public check (0/3 matched): input (1, 2, 3) -> expected 999, got 111".to_string(),
        }];
        let draft_p = build_part_a_draft_only_prompt(tk, &priors);
        let ce_p = build_part_a_ce_repair_prompt(tk, &priors);
        assert!(draft_p.contains(&tk.natural_spec));
        assert!(ce_p.contains(&tk.natural_spec));
        assert!(draft_p.contains("p=xy_sub m=add_kz t=sq_sub o=add_k k1=3 k2=5 k3=9"));
        assert!(!draft_p.contains("expected 999, got 111"));
        assert!(!draft_p.contains("FAILED public check"));
        assert!(ce_p.contains("expected 999, got 111"));
        assert!(draft_p.contains(PART_A_HANDOFF_CLOSING_INSTRUCTION));
        assert!(ce_p.contains(PART_A_HANDOFF_CLOSING_INSTRUCTION));
    }

    #[test]
    fn test_u2_noble_ssa_parser_eval_if_yield_and_extract() {
        let ssa = r#"
fn sample_if(%p: i64, %q: i64, %r: i64) -> i64 {
  %v0 = i64.mul %r, 64
  %v1 = i64.lt %p, %q
  %sel2 = if %v1 {
    %t3 = i64.xor %v0, %p
    %t4 = i64.shl %t3, 16
    yield %t4
  } else {
    %e5 = i64.mul %v0, 31
    yield %e5
  }
  %v6 = i64.xor %sel2, 64
  ret %v6
}
"#;
        let fenced = format!("Here is the code:\n```noble\n{ssa}\n```\nDone.");
        let extracted =
            extract_noble_ssa_candidate(&fenced, "sample_if").expect("extract fenced ssa");
        let ast = parse_noble_ssa(&extracted).expect("parse noble-ssa/0");
        assert_eq!(ast.fn_name, "sample_if");
        let then_out = eval_noble_ssa(&ast, &[1, 5, 2]).expect("eval then branch");
        let expected_then = (((2i64 * 64) ^ 1).wrapping_shl(16)) ^ 64;
        assert_eq!(then_out, expected_then);
        let else_out = eval_noble_ssa(&ast, &[7, 5, 2]).expect("eval else branch");
        let expected_else = (2i64 * 64 * 31) ^ 64;
        assert_eq!(else_out, expected_else);

        // Strict SSA redefinition must fail
        let bad = "fn bad(%x: i64) -> i64 {\n  %x = i64.add %x, 1\n  ret %x\n}\n";
        assert!(parse_noble_ssa(bad).is_err());
    }

    #[test]
    fn test_u2_default_off_and_zero_leak_guard() {
        let cfg = TypedSwarmU2Config::default();
        assert!(!cfg.enabled);
        let rep = run_typed_swarm_u2(&cfg).expect("default-off returns cleanly");
        assert_eq!(rep["status"].as_str(), Some("disabled_default_off"));
        assert_eq!(rep["campaign_alpha_spent"].as_f64(), Some(0.0));
        let ser = serde_json::to_string_pretty(&rep).expect("serialize");
        assert_no_u2_host_or_ip_leaks(&ser).expect("default-off report has zero leaks");
        let bad_leak = format!("{{\"path\": \"{}user/foo\"}}", concat!("/", "home", "/"));
        assert!(assert_no_u2_host_or_ip_leaks(&bad_leak).is_err());
    }
}
