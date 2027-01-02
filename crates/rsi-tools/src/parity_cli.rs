#![forbid(unsafe_code)]
//! Imperative-shell CLI handlers and atomic on-disk lockbox custody for Parity Arena tooling.
//!
//! Wires four pure-Rust `rsi-tools` subcommand families:
//! - [`NobleGateCmd`] (`noble-gate <discover|smoke|verify-nssa|verify-nsrc>`)
//! - [`DomainRouterCmd`] (`domain-router <fit|route|verify>`)
//! - [`LoraSurgeryCmd`] (`lora-surgery sinkhorn-merge`)
//! - [`ParityGateCmd`] (`parity-gate <dev-hold-split|dev-hold-eval|wave-eval>`)
//!
//! Also provides [`FileLockboxStore`], an atomic temp-file + POSIX `hard_link` implementation
//! of [`rsi_governance::parity_arena_gate::LockboxStore`] for single-use `LOCKBOX_ARENA` custody.

use std::collections::BTreeMap;
use std::fs::{self, OpenOptions};
use std::io::{self, Write as _};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result, bail};
use clap::{Subcommand, ValueEnum};
use rsi_governance::parity_arena_gate::{
    DEFAULT_HOLD_PER_DOMAIN, DEFAULT_MAX_TRUNC_RATE, DEFAULT_MCNEMAR_ALPHA,
    DEFAULT_MIN_HARD_DOMAIN_PASSES, DEFAULT_MIN_NET_GAIN, DEFAULT_SPLIT_SEED,
    DEFAULT_TARGET_PARITY, DevHoldGateConfig, DevHoldGateReceipt, DevHoldSplitManifest,
    DevTaskRecord, LockboxState, LockboxStore, NeonReceipt, ParityGateError, PoolId,
    Retention24Receipt, TaskEvalResult, V58Anchors16Receipt, WaveParityGateInput,
    WaveParityScoreboard, evaluate_dev_hold_gate, evaluate_wave_parity_gate,
    split_dev_pool_stratified,
};
use rsi_noble_core::nssa_gate::{LowerMode, NsrcPlaygroundOptions, NssaGateOptions, PreDirective};
use serde::{Deserialize, Serialize};

use crate::domain_router::{
    DEFAULT_CV_FOLDS, DEFAULT_FROZEN_ADAPTER, DEFAULT_MAX_VOCAB, DEFAULT_MIN_CV_ACCURACY,
    RouterFitConfig, RouterRole, SpecialistAdapters, TrainingRow, fit_domain_specialist_router,
    load_router_state, route_prompt, save_router_state,
};
use crate::lora_surgery::{Mat64, SinkhornMergeDiagnostics, sinkhorn_svd_merge_adapters};
use crate::noble_gate_shell::{
    discover_noble_toolchain, run_noble_gate_smoke, verify_nsrc_via_playground,
    verify_nssa_end_to_end,
};
use crate::safetensors::{SafeTensorsFile, TensorData};

static LOCKBOX_TMP_SEQ: AtomicU64 = AtomicU64::new(0);

// ---------------------------------------------------------------------------
// Atomic On-Disk Single-Use Lockbox Store (Temp-File + `hard_link`)
// ---------------------------------------------------------------------------

struct TempFileGuard {
    path: PathBuf,
}

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.path);
    }
}

/// Atomic single-use on-disk [`LockboxStore`] using `create_new` temp file + POSIX `hard_link`.
///
/// `fs::hard_link` is atomic on POSIX filesystems and fails with `ErrorKind::AlreadyExists`
/// when `state_path` already exists, guaranteeing single-use lockbox custody even under races.
#[derive(Debug, Clone)]
pub struct FileLockboxStore {
    state_path: PathBuf,
}

impl FileLockboxStore {
    /// Construct a file-backed lockbox store bound to `state_path`.
    #[must_use]
    pub fn new(state_path: impl Into<PathBuf>) -> Self {
        Self {
            state_path: state_path.into(),
        }
    }

    /// Underlying filesystem path storing the single-use lockbox consumption record.
    #[must_use]
    pub fn state_path(&self) -> &Path {
        &self.state_path
    }

    fn temp_sibling_path(&self) -> PathBuf {
        let seq = LOCKBOX_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let file_name = self
            .state_path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("lockbox_state.json");
        let tmp_name = format!(".{file_name}.tmp.{pid}.{seq}");
        match self.state_path.parent() {
            Some(parent) if !parent.as_os_str().is_empty() => parent.join(tmp_name),
            _ => PathBuf::from(tmp_name),
        }
    }

    fn io_err(&self, detail: impl Into<String>) -> ParityGateError {
        ParityGateError::LockboxIoError {
            path: self.state_path.display().to_string(),
            detail: detail.into(),
        }
    }

    fn replay_refused(&self, pool_id: PoolId) -> ParityGateError {
        let detail = match self.read_lockbox() {
            Ok(Some(prev)) => format!(
                "prior consumption recorded at unix={} (pool_sha256={}, verdict={})",
                prev.consumed_at_unix,
                prev.pool_sha256,
                prev.verdict.as_str()
            ),
            Ok(None) => "lockbox state file already exists on disk".to_owned(),
            Err(err) => format!("existing lockbox state unreadable: {err}"),
        };
        ParityGateError::LockboxReplayRefused {
            pool_id: pool_id.as_str().to_owned(),
            state_path: self.state_path.display().to_string(),
            detail,
        }
    }
}

impl LockboxStore for FileLockboxStore {
    fn read_lockbox(&self) -> Result<Option<LockboxState>, ParityGateError> {
        let raw = match fs::read_to_string(&self.state_path) {
            Ok(contents) => contents,
            Err(err) if err.kind() == io::ErrorKind::NotFound => return Ok(None),
            Err(err) => return Err(self.io_err(format!("read failed: {err}"))),
        };
        let state: LockboxState = serde_json::from_str(&raw)
            .map_err(|err| self.io_err(format!("corrupt lockbox JSON: {err}")))?;
        Ok(Some(state))
    }

    fn write_lockbox_exclusive(&self, state: &LockboxState) -> Result<(), ParityGateError> {
        if let Some(parent) = self.state_path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)
                .map_err(|err| self.io_err(format!("create parent dir failed: {err}")))?;
        }
        let mut payload = serde_json::to_string_pretty(state)
            .map_err(|err| self.io_err(format!("serialize failed: {err}")))?;
        payload.push('\n');

        let tmp_path = self.temp_sibling_path();
        let _guard = TempFileGuard {
            path: tmp_path.clone(),
        };
        let mut file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&tmp_path)
            .map_err(|err| self.io_err(format!("create temp file failed: {err}")))?;
        file.write_all(payload.as_bytes())
            .and_then(|()| file.sync_all())
            .map_err(|err| self.io_err(format!("write/sync temp file failed: {err}")))?;
        drop(file);

        match fs::hard_link(&tmp_path, &self.state_path) {
            Ok(()) => Ok(()),
            Err(err) if err.kind() == io::ErrorKind::AlreadyExists => {
                Err(self.replay_refused(state.pool_id))
            }
            Err(err) => Err(self.io_err(format!("atomic hard_link failed: {err}"))),
        }
    }
}

// ---------------------------------------------------------------------------
// 1. `noble-gate` CLI Subcommands
// ---------------------------------------------------------------------------

/// CLI flag selector for [`LowerMode`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum CliLowerMode {
    StoreWorld,
    StoreWorldRegalloc,
}

impl CliLowerMode {
    const fn to_core(self) -> LowerMode {
        match self {
            Self::StoreWorld => LowerMode::StoreWorld,
            Self::StoreWorldRegalloc => LowerMode::StoreWorldRegalloc,
        }
    }
}

/// Pure-Rust `noble-gate` CLI (`discover`, `smoke`, `verify-nssa`, `verify-nsrc`).
#[derive(Debug, Subcommand)]
pub enum NobleGateCmd {
    /// Discover live `noble` and `noble-lower` binaries and print JSON paths.
    Discover,
    /// Execute the live 4-check Noble verification gate smoke suite.
    Smoke,
    /// Verify a `.nssa` source file end-to-end (`noble check`, `guard-nssa`, `noble-lower`).
    VerifyNssa {
        input: PathBuf,
        #[arg(long)]
        expected_fn: Option<String>,
        #[arg(long)]
        no_require_ct_policy: bool,
        #[arg(long = "required-secret")]
        required_secrets: Vec<String>,
        /// Expected `@pre` directive formatted as `readable_const:<arg>:<bytes>` or `writable_const:<arg>:<bytes>`.
        #[arg(long = "pre")]
        pre_directives: Vec<String>,
        #[arg(long, value_enum, default_value_t = CliLowerMode::StoreWorld)]
        lower_mode: CliLowerMode,
    },
    /// Verify a `.nsrc` source file via `noble playground --json`.
    VerifyNsrc {
        input: PathBuf,
        /// Comma-separated signed 64-bit integer arguments passed via `--args`.
        #[arg(long)]
        args: Option<String>,
        #[arg(long)]
        z3: bool,
        #[arg(long)]
        expected_return: Option<i64>,
        #[arg(long)]
        no_require_parity: bool,
        #[arg(long)]
        no_require_bytearray_ref: bool,
    },
}

fn parse_pre_directive(spec: &str) -> Result<PreDirective> {
    let parts: Vec<&str> = spec.split(':').collect();
    if parts.len() != 3 {
        bail!(
            "invalid --pre `{spec}`: expected `<readable_const|writable_const>:<arg_index>:<byte_len>`"
        );
    }
    let arg_index: u32 = parts[1]
        .trim()
        .parse()
        .with_context(|| format!("invalid arg_index in --pre `{spec}`"))?;
    let byte_len: u64 = parts[2]
        .trim()
        .parse()
        .with_context(|| format!("invalid byte_len in --pre `{spec}`"))?;
    match parts[0].trim() {
        "readable_const" => Ok(PreDirective::readable_const(arg_index, byte_len)),
        "writable_const" => Ok(PreDirective::writable_const(arg_index, byte_len)),
        other => bail!("unknown --pre kind `{other}` (expected readable_const or writable_const)"),
    }
}

fn parse_i64_csv(raw: &str) -> Result<Vec<i64>> {
    raw.split(',')
        .filter(|s| !s.trim().is_empty())
        .map(|s| {
            s.trim()
                .parse::<i64>()
                .with_context(|| format!("invalid i64 value `{s}`"))
        })
        .collect()
}

/// Execute a [`NobleGateCmd`] and return the formatted JSON output string.
pub fn execute_noble_gate_cmd(cmd: NobleGateCmd) -> Result<String> {
    match cmd {
        NobleGateCmd::Discover => {
            let paths = discover_noble_toolchain()?;
            Ok(serde_json::to_string_pretty(&paths)?)
        }
        NobleGateCmd::Smoke => {
            let report = run_noble_gate_smoke()?;
            let rendered = serde_json::to_string_pretty(&report)?;
            if !report.passed {
                println!("{rendered}");
                bail!("noble-gate smoke failed one or more checks");
            }
            Ok(rendered)
        }
        NobleGateCmd::VerifyNssa {
            input,
            expected_fn,
            no_require_ct_policy,
            required_secrets,
            pre_directives,
            lower_mode,
        } => {
            let tc = discover_noble_toolchain()?;
            let src = fs::read_to_string(&input)
                .with_context(|| format!("read .nssa file {}", input.display()))?;
            let secrets_ref: Vec<&str> = required_secrets.iter().map(String::as_str).collect();
            let parsed_pre: Vec<PreDirective> = pre_directives
                .iter()
                .map(|s| parse_pre_directive(s))
                .collect::<Result<Vec<_>>>()?;
            let opts = NssaGateOptions {
                expected_fn: expected_fn.as_deref(),
                require_ct_policy: !no_require_ct_policy,
                required_secrets: &secrets_ref,
                expected_pre_directives: (!parsed_pre.is_empty()).then_some(parsed_pre.as_slice()),
                lower_mode: lower_mode.to_core(),
            };
            let receipt = verify_nssa_end_to_end(&tc, &src, &opts)?;
            Ok(serde_json::to_string_pretty(&receipt)?)
        }
        NobleGateCmd::VerifyNsrc {
            input,
            args,
            z3,
            expected_return,
            no_require_parity,
            no_require_bytearray_ref,
        } => {
            let tc = discover_noble_toolchain()?;
            let src = fs::read_to_string(&input)
                .with_context(|| format!("read .nsrc file {}", input.display()))?;
            let parsed_args = match args.as_deref() {
                Some(csv) => parse_i64_csv(csv)?,
                None => Vec::new(),
            };
            let opts = NsrcPlaygroundOptions {
                args: &parsed_args,
                use_z3: z3,
                expected_return,
                require_parity: !no_require_parity,
                require_bytearray_ref: !no_require_bytearray_ref,
            };
            let receipt = verify_nsrc_via_playground(&tc, &src, &opts)?;
            Ok(serde_json::to_string_pretty(&receipt)?)
        }
    }
}

/// CLI entrypoint printing the JSON output of [`execute_noble_gate_cmd`].
pub fn run_noble_gate_cmd(cmd: NobleGateCmd) -> Result<()> {
    println!("{}", execute_noble_gate_cmd(cmd)?);
    Ok(())
}

// ---------------------------------------------------------------------------
// 2. `domain-router` CLI Subcommands
// ---------------------------------------------------------------------------

/// CLI flag selector for [`RouterRole`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum CliRouterRole {
    Candidate,
    Placebo,
}

impl CliRouterRole {
    const fn to_core(self) -> RouterRole {
        match self {
            Self::Candidate => RouterRole::Candidate,
            Self::Placebo => RouterRole::Placebo,
        }
    }
}

/// Pure-Rust `domain-router` CLI (`fit`, `route`, `verify`).
#[derive(Debug, Subcommand)]
pub enum DomainRouterCmd {
    /// Fit a sealed DEV-only prompt domain specialist router and write `router_state.json`.
    Fit {
        #[arg(long)]
        input: PathBuf,
        #[arg(long)]
        out: PathBuf,
        #[arg(long)]
        cand_nssa: String,
        #[arg(long)]
        cand_triton: String,
        #[arg(long)]
        cand_pyfix_sys: String,
        #[arg(long)]
        placebo_nssa: String,
        #[arg(long)]
        placebo_triton: String,
        #[arg(long)]
        placebo_pyfix_sys: String,
        #[arg(long, default_value = DEFAULT_FROZEN_ADAPTER)]
        frozen_adapter: String,
        #[arg(long, default_value_t = DEFAULT_MIN_CV_ACCURACY)]
        min_cv_accuracy: f64,
        #[arg(long, default_value_t = DEFAULT_CV_FOLDS)]
        n_folds: usize,
        #[arg(long, default_value_t = DEFAULT_MAX_VOCAB)]
        max_vocab: usize,
        #[arg(long)]
        engram: bool,
    },
    /// Route a prompt string or prompt file against a sealed `router_state.json`.
    Route {
        #[arg(long)]
        state: PathBuf,
        #[arg(long)]
        prompt: Option<String>,
        #[arg(long)]
        prompt_file: Option<PathBuf>,
        #[arg(long, value_enum, default_value_t = CliRouterRole::Candidate)]
        role: CliRouterRole,
    },
    /// Verify schema, SHA-256 tamper seal, centroids, and adapter maps of `router_state.json`.
    Verify {
        #[arg(long)]
        state: PathBuf,
    },
}

fn parse_json_array_or_jsonl<T: for<'de> Deserialize<'de>>(path: &Path) -> Result<Vec<T>> {
    let raw = fs::read_to_string(path).with_context(|| format!("read {}", path.display()))?;
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(Vec::new());
    }
    if trimmed.starts_with('[') {
        serde_json::from_str::<Vec<T>>(trimmed)
            .with_context(|| format!("parse JSON array from {}", path.display()))
    } else {
        let mut rows = Vec::new();
        for (idx, line) in trimmed.lines().enumerate() {
            let clean = line.trim();
            if clean.is_empty() {
                continue;
            }
            let item: T = serde_json::from_str(clean)
                .with_context(|| format!("parse JSONL line {} of {}", idx + 1, path.display()))?;
            rows.push(item);
        }
        Ok(rows)
    }
}

fn resolve_prompt_text(prompt: Option<String>, prompt_file: Option<PathBuf>) -> Result<String> {
    match (prompt, prompt_file) {
        (Some(text), None) => Ok(text),
        (None, Some(path)) => {
            fs::read_to_string(&path).with_context(|| format!("read prompt {}", path.display()))
        }
        (Some(_), Some(_)) => bail!("specify exactly one of --prompt or --prompt-file, not both"),
        (None, None) => bail!("must specify either --prompt or --prompt-file"),
    }
}

/// Execute a [`DomainRouterCmd`] and return the formatted JSON output string.
pub fn execute_domain_router_cmd(cmd: DomainRouterCmd) -> Result<String> {
    match cmd {
        DomainRouterCmd::Fit {
            input,
            out,
            cand_nssa,
            cand_triton,
            cand_pyfix_sys,
            placebo_nssa,
            placebo_triton,
            placebo_pyfix_sys,
            frozen_adapter,
            min_cv_accuracy,
            n_folds,
            max_vocab,
            engram,
        } => {
            let rows: Vec<TrainingRow> = parse_json_array_or_jsonl(&input)?;
            let mut cfg = RouterFitConfig::new(
                SpecialistAdapters::new(cand_nssa, cand_triton, cand_pyfix_sys),
                SpecialistAdapters::new(placebo_nssa, placebo_triton, placebo_pyfix_sys),
            );
            cfg.frozen_adapter = frozen_adapter;
            cfg.min_cv_accuracy = min_cv_accuracy;
            cfg.n_folds = n_folds;
            cfg.max_vocab = max_vocab;
            cfg.include_engram_ngrams = engram;
            let state = fit_domain_specialist_router(&rows, &cfg)?;
            save_router_state(&out, &state)?;
            Ok(serde_json::to_string_pretty(&serde_json::json!({
                "ok": true,
                "schema": state.schema,
                "out": out.display().to_string(),
                "router_sha256": state.router_sha256,
                "n_dev_docs": state.n_dev_docs,
                "dev_cv_folds": state.dev_cv_folds,
                "dev_cv_slot_accuracy": state.dev_cv_slot_accuracy,
                "include_engram_ngrams": state.include_engram_ngrams,
            }))?)
        }
        DomainRouterCmd::Route {
            state,
            prompt,
            prompt_file,
            role,
        } => {
            let loaded = load_router_state(&state)?;
            let text = resolve_prompt_text(prompt, prompt_file)?;
            let decision = route_prompt(&loaded, &text, role.to_core())?;
            Ok(serde_json::to_string_pretty(&decision)?)
        }
        DomainRouterCmd::Verify { state } => {
            let loaded = load_router_state(&state)?;
            Ok(serde_json::to_string_pretty(&serde_json::json!({
                "ok": true,
                "schema": loaded.schema,
                "router_sha256": loaded.router_sha256,
                "n_dev_docs": loaded.n_dev_docs,
                "dev_cv_folds": loaded.dev_cv_folds,
                "dev_cv_slot_accuracy": loaded.dev_cv_slot_accuracy,
                "candidate_adapters": loaded.candidate_adapters,
                "placebo_adapters": loaded.placebo_adapters,
            }))?)
        }
    }
}

/// CLI entrypoint printing the JSON output of [`execute_domain_router_cmd`].
pub fn run_domain_router_cmd(cmd: DomainRouterCmd) -> Result<()> {
    println!("{}", execute_domain_router_cmd(cmd)?);
    Ok(())
}

// ---------------------------------------------------------------------------
// 3. `lora-surgery` CLI Subcommands
// ---------------------------------------------------------------------------

/// Output tensor dtype for merged LoRA `safetensors` files.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum CliTensorDtype {
    F32,
    Bf16,
    F64,
}

/// Pure-Rust `lora-surgery` CLI (`sinkhorn-merge`).
#[derive(Debug, Subcommand)]
pub enum LoraSurgeryCmd {
    /// Merge 1+ PEFT LoRA `.safetensors` adapters via Sinkhorn-Knopp Birkhoff SVD consolidation.
    SinkhornMerge {
        /// Input PEFT LoRA `.safetensors` files (repeatable, >= 1).
        #[arg(long = "adapter", required = true)]
        adapters: Vec<PathBuf>,
        /// Output path for the consolidated `.safetensors` adapter.
        #[arg(long)]
        out: PathBuf,
        /// Target merged LoRA rank (`>= 1`).
        #[arg(long)]
        out_rank: usize,
        /// Optional comma-separated prior weights matching `--adapter` count.
        #[arg(long)]
        prior_weights: Option<String>,
        #[arg(long, default_value_t = 20)]
        sinkhorn_iters: usize,
        #[arg(long, default_value_t = 3.0)]
        post_softcap: f64,
        #[arg(long, default_value_t = 1e-6)]
        eps: f64,
        #[arg(long, value_enum, default_value_t = CliTensorDtype::F32)]
        dtype: CliTensorDtype,
        /// Optional JSON file path for per-layer merge diagnostics.
        #[arg(long)]
        diagnostics_out: Option<PathBuf>,
    },
}

/// Summary receipt emitted by `rsi-tools lora-surgery sinkhorn-merge`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SinkhornMergeCliReport {
    pub ok: bool,
    pub out: String,
    pub out_sha256: String,
    pub n_adapters: usize,
    pub n_layers: usize,
    pub out_rank: usize,
    pub per_layer: BTreeMap<String, SinkhornMergeDiagnostics>,
}

fn parse_f64_csv(raw: &str) -> Result<Vec<f64>> {
    raw.split(',')
        .filter(|s| !s.trim().is_empty())
        .map(|s| {
            s.trim()
                .parse::<f64>()
                .with_context(|| format!("invalid f64 value `{s}`"))
        })
        .collect()
}

fn discover_lora_key_pairs(files: &[SafeTensorsFile]) -> Result<Vec<(String, String)>> {
    let Some(first) = files.first() else {
        bail!("E_SINKHORN_EMPTY: need >= 1 LoRA adapter safetensors file");
    };
    let mut pairs: Vec<(String, String)> = Vec::new();
    for key in first.tensors.keys() {
        if let Some(b_key) = matching_lora_b_key(key) {
            if !first.tensors.contains_key(&b_key) {
                bail!("adapter[0] missing paired tensor `{b_key}` for `{key}`");
            }
            pairs.push((key.clone(), b_key));
        }
    }
    if pairs.is_empty() {
        bail!("no `.lora_A.*.weight` / `.lora_A.weight` tensor pairs found in adapter[0]");
    }
    for (idx, file) in files.iter().enumerate().skip(1) {
        if file.tensors.len() != first.tensors.len() {
            bail!(
                "adapter[{idx}] tensor count ({}) != adapter[0] tensor count ({})",
                file.tensors.len(),
                first.tensors.len()
            );
        }
        for (a_key, b_key) in &pairs {
            if !file.tensors.contains_key(a_key) || !file.tensors.contains_key(b_key) {
                bail!("adapter[{idx}] missing LoRA pair (`{a_key}`, `{b_key}`)");
            }
        }
    }
    Ok(pairs)
}

fn matching_lora_b_key(key: &str) -> Option<String> {
    if key.ends_with(".lora_A.weight") {
        let prefix = key.strip_suffix(".lora_A.weight")?;
        return Some(format!("{prefix}.lora_B.weight"));
    }
    if let Some((prefix, suffix)) = key.split_once(".lora_A.")
        && suffix.ends_with(".weight")
    {
        return Some(format!("{prefix}.lora_B.{suffix}"));
    }
    None
}

fn tensor_to_mat64(name: &str, td: &TensorData) -> Result<Mat64> {
    if td.shape.len() != 2 {
        bail!("tensor `{name}` must be 2D, got shape {:?}", td.shape);
    }
    let vals = td.as_f64()?;
    Ok(Mat64::from_row_major(name, td.shape[0], td.shape[1], vals)?)
}

fn mat64_to_tensor(mat: &Mat64, dtype: CliTensorDtype) -> Result<TensorData> {
    let shape = vec![mat.rows(), mat.cols()];
    match dtype {
        CliTensorDtype::F64 => TensorData::from_f64(shape, mat.as_slice()),
        CliTensorDtype::F32 => {
            let f32s: Vec<f32> = mat.as_slice().iter().map(|&v| v as f32).collect();
            TensorData::from_f32(shape, &f32s)
        }
        CliTensorDtype::Bf16 => {
            let f32s: Vec<f32> = mat.as_slice().iter().map(|&v| v as f32).collect();
            TensorData::from_bf16(shape, &f32s)
        }
    }
}

/// Execute a [`LoraSurgeryCmd`] and return the formatted JSON output string.
pub fn execute_lora_surgery_cmd(cmd: LoraSurgeryCmd) -> Result<String> {
    let LoraSurgeryCmd::SinkhornMerge {
        adapters,
        out,
        out_rank,
        prior_weights,
        sinkhorn_iters,
        post_softcap,
        eps,
        dtype,
        diagnostics_out,
    } = cmd;

    let files: Vec<SafeTensorsFile> = adapters
        .iter()
        .map(|p| SafeTensorsFile::load(p))
        .collect::<Result<Vec<_>>>()?;
    let pairs = discover_lora_key_pairs(&files)?;
    let parsed_prior = match prior_weights.as_deref() {
        Some(csv) => Some(parse_f64_csv(csv)?),
        None => None,
    };

    let mut merged_tensors: BTreeMap<String, TensorData> = BTreeMap::new();
    let mut per_layer: BTreeMap<String, SinkhornMergeDiagnostics> = BTreeMap::new();

    for (a_key, b_key) in &pairs {
        let mut owned: Vec<(Mat64, Mat64)> = Vec::with_capacity(files.len());
        for file in &files {
            let td_a = file
                .tensors
                .get(a_key)
                .ok_or_else(|| anyhow::anyhow!("missing tensor `{a_key}`"))?;
            let td_b = file
                .tensors
                .get(b_key)
                .ok_or_else(|| anyhow::anyhow!("missing tensor `{b_key}`"))?;
            owned.push((tensor_to_mat64(a_key, td_a)?, tensor_to_mat64(b_key, td_b)?));
        }
        let refs: Vec<(&Mat64, &Mat64)> = owned.iter().map(|(a, b)| (a, b)).collect();
        let (merged, diag) = sinkhorn_svd_merge_adapters(
            &refs,
            out_rank,
            parsed_prior.as_deref(),
            sinkhorn_iters,
            post_softcap,
            eps,
        )?;
        merged_tensors.insert(a_key.clone(), mat64_to_tensor(&merged.lora_a, dtype)?);
        merged_tensors.insert(b_key.clone(), mat64_to_tensor(&merged.lora_b, dtype)?);
        per_layer.insert(a_key.clone(), diag);
    }

    let out_sha256 = SafeTensorsFile::save(&out, &merged_tensors)?;
    let report = SinkhornMergeCliReport {
        ok: true,
        out: out.display().to_string(),
        out_sha256,
        n_adapters: files.len(),
        n_layers: pairs.len(),
        out_rank,
        per_layer,
    };
    let rendered = serde_json::to_string_pretty(&report)?;
    if let Some(diag_path) = diagnostics_out {
        write_json_pretty(&diag_path, &report)?;
    }
    Ok(rendered)
}

/// CLI entrypoint printing the JSON output of [`execute_lora_surgery_cmd`].
pub fn run_lora_surgery_cmd(cmd: LoraSurgeryCmd) -> Result<()> {
    println!("{}", execute_lora_surgery_cmd(cmd)?);
    Ok(())
}

// ---------------------------------------------------------------------------
// 4. `parity-gate` CLI Subcommands
// ---------------------------------------------------------------------------

/// JSON input payload for `rsi-tools parity-gate wave-eval`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WaveEvalCliInput {
    pub pool_id: PoolId,
    pub pool_sha256: String,
    pub wave: u32,
    pub candidate_results: BTreeMap<String, TaskEvalResult>,
    #[serde(default)]
    pub parent_results: Option<BTreeMap<String, TaskEvalResult>>,
    #[serde(default)]
    pub placebo_results: Option<BTreeMap<String, TaskEvalResult>>,
    pub neon_receipt: NeonReceipt,
    #[serde(default)]
    pub rule_results: Option<BTreeMap<String, TaskEvalResult>>,
    #[serde(default)]
    pub candidate_retention: Option<Retention24Receipt>,
    #[serde(default)]
    pub parent_retention: Option<Retention24Receipt>,
    #[serde(default)]
    pub candidate_anchors: Option<V58Anchors16Receipt>,
    #[serde(default)]
    pub parent_anchors: Option<V58Anchors16Receipt>,
    #[serde(default = "default_target_parity")]
    pub target_parity: f64,
    #[serde(default = "default_mcnemar_alpha")]
    pub alpha: f64,
    #[serde(default)]
    pub now_unix: Option<i64>,
}

const fn default_target_parity() -> f64 {
    DEFAULT_TARGET_PARITY
}

const fn default_mcnemar_alpha() -> f64 {
    DEFAULT_MCNEMAR_ALPHA
}

/// Pure-Rust `parity-gate` CLI (`dev-hold-split`, `dev-hold-eval`, `wave-eval`).
#[derive(Debug, Subcommand)]
pub enum ParityGateCmd {
    /// Deterministically split a `DEV_*` pool into disjoint `dev_train` and `dev_hold` slices.
    DevHoldSplit {
        #[arg(long)]
        input: PathBuf,
        #[arg(long)]
        out_dir: PathBuf,
        #[arg(long, default_value_t = DEFAULT_HOLD_PER_DOMAIN)]
        hold_per_domain: usize,
        #[arg(long, default_value_t = DEFAULT_SPLIT_SEED)]
        seed: u64,
    },
    /// Evaluate a candidate against `B0` on a `DEV_*` holdout slice (shift-left fast-fail gate).
    DevHoldEval {
        #[arg(long)]
        b0: PathBuf,
        #[arg(long)]
        cand: PathBuf,
        #[arg(long)]
        pool_id: String,
        #[arg(long, default_value_t = DEFAULT_MIN_NET_GAIN)]
        min_net_gain: i64,
        #[arg(long, default_value_t = DEFAULT_MIN_HARD_DOMAIN_PASSES)]
        min_hard_domain_passes: usize,
        #[arg(long, default_value_t = DEFAULT_MAX_TRUNC_RATE)]
        max_trunc_rate: f64,
        #[arg(long)]
        out: Option<PathBuf>,
    },
    /// Evaluate a full Parity Arena wave scoreboard with optional atomic on-disk lockbox custody.
    WaveEval {
        #[arg(long)]
        input: PathBuf,
        #[arg(long)]
        lockbox_state: Option<PathBuf>,
        #[arg(long)]
        out: Option<PathBuf>,
    },
}

fn write_json_pretty<T: Serialize>(path: &Path, value: &T) -> Result<()> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }
    let mut rendered = serde_json::to_string_pretty(value)?;
    rendered.push('\n');
    fs::write(path, rendered.as_bytes())
        .with_context(|| format!("write JSON to {}", path.display()))?;
    Ok(())
}

fn load_task_eval_map(path: &Path) -> Result<BTreeMap<String, TaskEvalResult>> {
    let raw = fs::read_to_string(path).with_context(|| format!("read {}", path.display()))?;
    let val: serde_json::Value =
        serde_json::from_str(&raw).with_context(|| format!("parse JSON {}", path.display()))?;
    if let Some(inner) = val.get("per_task") {
        serde_json::from_value(inner.clone())
            .with_context(|| format!("parse `per_task` map in {}", path.display()))
    } else {
        serde_json::from_value(val)
            .with_context(|| format!("parse TaskEvalResult map in {}", path.display()))
    }
}

fn current_unix_timestamp() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .ok()
        .and_then(|d| i64::try_from(d.as_secs()).ok())
        .unwrap_or(0)
}

fn run_dev_hold_split(
    input: &Path,
    out_dir: &Path,
    hold_per_domain: usize,
    seed: u64,
) -> Result<DevHoldSplitManifest> {
    let tasks: Vec<DevTaskRecord> = parse_json_array_or_jsonl(input)?;
    let split = split_dev_pool_stratified(&tasks, hold_per_domain, seed)?;
    fs::create_dir_all(out_dir)?;
    write_json_pretty(&out_dir.join("dev_train.json"), &split.dev_train)?;
    write_json_pretty(&out_dir.join("dev_hold.json"), &split.dev_hold)?;
    write_json_pretty(&out_dir.join("split_manifest.json"), &split.manifest)?;
    Ok(split.manifest)
}

fn run_dev_hold_eval(
    b0_path: &Path,
    cand_path: &Path,
    pool_id: &str,
    cfg: &DevHoldGateConfig,
    out: Option<&Path>,
) -> Result<DevHoldGateReceipt> {
    let b0 = load_task_eval_map(b0_path)?;
    let cand = load_task_eval_map(cand_path)?;
    let receipt = evaluate_dev_hold_gate(&b0, &cand, pool_id, cfg)?;
    if let Some(out_path) = out {
        write_json_pretty(out_path, &receipt)?;
    }
    Ok(receipt)
}

fn run_wave_eval(
    input_path: &Path,
    lockbox_state: Option<PathBuf>,
    out: Option<&Path>,
) -> Result<WaveParityScoreboard> {
    let raw =
        fs::read_to_string(input_path).with_context(|| format!("read {}", input_path.display()))?;
    let payload: WaveEvalCliInput = serde_json::from_str(&raw)?;
    let file_store = lockbox_state.map(FileLockboxStore::new);
    let store_ref: Option<&dyn LockboxStore> = file_store.as_ref().map(|s| s as &dyn LockboxStore);
    let gate_input = WaveParityGateInput {
        pool_id: payload.pool_id,
        pool_sha256: &payload.pool_sha256,
        wave: payload.wave,
        candidate_results: &payload.candidate_results,
        parent_results: payload.parent_results.as_ref(),
        placebo_results: payload.placebo_results.as_ref(),
        neon_receipt: &payload.neon_receipt,
        rule_results: payload.rule_results.as_ref(),
        candidate_retention: payload.candidate_retention.as_ref(),
        parent_retention: payload.parent_retention.as_ref(),
        candidate_anchors: payload.candidate_anchors.as_ref(),
        parent_anchors: payload.parent_anchors.as_ref(),
        target_parity: payload.target_parity,
        alpha: payload.alpha,
        lockbox_store: store_ref,
        now_unix: Some(payload.now_unix.unwrap_or_else(current_unix_timestamp)),
    };
    let scoreboard = evaluate_wave_parity_gate(&gate_input)?;
    if let Some(out_path) = out {
        write_json_pretty(out_path, &scoreboard)?;
    }
    Ok(scoreboard)
}

/// Execute a [`ParityGateCmd`] and return the formatted JSON output string.
pub fn execute_parity_gate_cmd(cmd: ParityGateCmd) -> Result<String> {
    match cmd {
        ParityGateCmd::DevHoldSplit {
            input,
            out_dir,
            hold_per_domain,
            seed,
        } => {
            let manifest = run_dev_hold_split(&input, &out_dir, hold_per_domain, seed)?;
            Ok(serde_json::to_string_pretty(&manifest)?)
        }
        ParityGateCmd::DevHoldEval {
            b0,
            cand,
            pool_id,
            min_net_gain,
            min_hard_domain_passes,
            max_trunc_rate,
            out,
        } => {
            let cfg = DevHoldGateConfig {
                min_net_gain,
                min_hard_domain_passes,
                max_trunc_rate,
            };
            let receipt = run_dev_hold_eval(&b0, &cand, &pool_id, &cfg, out.as_deref())?;
            Ok(serde_json::to_string_pretty(&receipt)?)
        }
        ParityGateCmd::WaveEval {
            input,
            lockbox_state,
            out,
        } => {
            let scoreboard = run_wave_eval(&input, lockbox_state, out.as_deref())?;
            Ok(serde_json::to_string_pretty(&scoreboard)?)
        }
    }
}

/// CLI entrypoint printing the JSON output of [`execute_parity_gate_cmd`].
pub fn run_parity_gate_cmd(cmd: ParityGateCmd) -> Result<()> {
    println!("{}", execute_parity_gate_cmd(cmd)?);
    Ok(())
}

// ---------------------------------------------------------------------------
// Integration Tests (`FileLockboxStore` + All 4 CLI Subcommand Families)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use rsi_governance::parity_arena_gate::{
        ArenaDomain, DevHoldDecision, WaveVerdict, check_and_consume_lockbox,
        verify_dev_hold_receipt_seal, verify_split_manifest_seal,
    };

    struct TestDir(PathBuf);

    impl TestDir {
        fn new(tag: &str) -> Self {
            let seq = LOCKBOX_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
            let dir = std::env::temp_dir().join(format!(
                "rsi_tools_parity_cli_{tag}_{}_{seq}",
                std::process::id()
            ));
            fs::create_dir_all(&dir).expect("create test temp dir");
            Self(dir)
        }

        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for TestDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn file_lockbox_store_atomic_single_use_and_replay_refusal() {
        let tmp = TestDir::new("lockbox");
        let state_path = tmp.path().join("custody/lockbox_arena.json");
        let store = FileLockboxStore::new(&state_path);

        assert_eq!(store.read_lockbox().expect("initial read"), None);

        let first = check_and_consume_lockbox(
            &store,
            PoolId::LockboxArena,
            "a".repeat(64).as_str(),
            WaveVerdict::NemotronParityConfirmed,
            1_798_000_000,
        )
        .expect("first lockbox consumption must succeed");
        assert!(first.consumed);
        assert_eq!(first.pool_id, PoolId::LockboxArena);
        assert!(state_path.is_file());

        let reloaded = store
            .read_lockbox()
            .expect("reload lockbox")
            .expect("state must persist on disk");
        assert_eq!(reloaded, first);

        // Second replay via check_and_consume_lockbox MUST fail closed.
        let err = check_and_consume_lockbox(
            &store,
            PoolId::LockboxArena,
            "a".repeat(64).as_str(),
            WaveVerdict::Hold,
            1_798_000_001,
        )
        .expect_err("second replay must be refused");
        assert_eq!(err.error_code(), "E_LOCKBOX_REPLAY_REFUSED");

        // Direct exclusive write also MUST fail closed via atomic hard_link AlreadyExists.
        let direct_err = store
            .write_lockbox_exclusive(&first)
            .expect_err("direct exclusive overwrite must be refused");
        assert_eq!(direct_err.error_code(), "E_LOCKBOX_REPLAY_REFUSED");

        // Corrupt on-disk lockbox file MUST fail closed (never treated as unconsumed).
        let corrupt_path = tmp.path().join("corrupt.json");
        fs::write(&corrupt_path, b"{not valid json").expect("write corrupt file");
        let corrupt_store = FileLockboxStore::new(&corrupt_path);
        let corrupt_err = corrupt_store
            .read_lockbox()
            .expect_err("corrupt lockbox file must fail closed");
        assert_eq!(corrupt_err.error_code(), "E_LOCKBOX_IO_ERROR");
    }

    #[test]
    fn cli_domain_router_fit_verify_and_route_end_to_end() {
        let tmp = TestDir::new("router");
        let mut rows = Vec::new();
        for i in 0..4 {
            rows.push(TrainingRow::new(
                "latest_noble_nssa_kernels",
                format!("```nssa\n/// @kernel\nfn k_{i}(buf.u8 %a) -> i64 {{ %r = i64.add %x, %y ret %r }}```"),
            ));
            rows.push(TrainingRow::new(
                "triton_blackwell_kernels",
                format!("```python\n@triton.jit\ndef t_{i}(p): x = tl.load(p); tl.store(p, torch.empty_like(x))\n```"),
            ));
            rows.push(TrainingRow::new(
                "multifile_python_bugfix",
                format!("Fix failing pytest traceback ValueError in pkg/mod_{i}.py unit tests."),
            ));
            rows.push(TrainingRow::new(
                "systems_and_meta_policy",
                format!("Design lock-free systemd cgroup memory quota WAL fsync quorum round {i}."),
            ));
            rows.push(TrainingRow::new(
                "v58_dev_noble_replay",
                format!("Implement safe Rust ownership ```rust\npub struct Ring_{i}<const N: usize> {{ head: usize }}\n```"),
            ));
            rows.push(TrainingRow::new(
                "oof_36_chat_replay",
                format!(
                    "Explain in two sentences how photosynthesis turns sunlight {i} into glucose."
                ),
            ));
        }

        let input_path = tmp.path().join("dev_rows.json");
        let state_path = tmp.path().join("router_state.json");
        write_json_pretty(&input_path, &rows).expect("write dev_rows");

        let fit_out = execute_domain_router_cmd(DomainRouterCmd::Fit {
            input: input_path,
            out: state_path.clone(),
            cand_nssa: "B1_nssa".into(),
            cand_triton: "B1_triton".into(),
            cand_pyfix_sys: "B1_pyfix_sys".into(),
            placebo_nssa: "placebo_nssa".into(),
            placebo_triton: "placebo_triton".into(),
            placebo_pyfix_sys: "placebo_pyfix_sys".into(),
            frozen_adapter: DEFAULT_FROZEN_ADAPTER.into(),
            min_cv_accuracy: 0.98,
            n_folds: 4,
            max_vocab: 2048,
            engram: true,
        })
        .expect("domain-router fit must succeed");
        let fit_val: serde_json::Value = serde_json::from_str(&fit_out).expect("parse fit json");
        assert_eq!(fit_val["ok"], true);
        assert_eq!(fit_val["include_engram_ngrams"], true);

        let verify_out = execute_domain_router_cmd(DomainRouterCmd::Verify {
            state: state_path.clone(),
        })
        .expect("domain-router verify must succeed");
        let verify_val: serde_json::Value =
            serde_json::from_str(&verify_out).expect("parse verify json");
        assert_eq!(verify_val["ok"], true);

        let route_out = execute_domain_router_cmd(DomainRouterCmd::Route {
            state: state_path,
            prompt: Some(
                "```nssa\n/// @kernel\nfn f(buf.u8 %x) -> i64 { %z = i64.add %a, %b ret %z }```"
                    .into(),
            ),
            prompt_file: None,
            role: CliRouterRole::Placebo,
        })
        .expect("domain-router route must succeed");
        let route_val: serde_json::Value =
            serde_json::from_str(&route_out).expect("parse route json");
        assert_eq!(route_val["slot"], "nssa");
        assert_eq!(route_val["adapter_name"], "placebo_nssa");
    }

    #[test]
    fn cli_lora_surgery_sinkhorn_merge_safetensors_end_to_end() {
        let tmp = TestDir::new("lora_merge");
        let mut a1_map = BTreeMap::new();
        a1_map.insert(
            "base_model.model.layers.0.q_proj.lora_A.weight".to_owned(),
            TensorData::from_f32(vec![2, 4], &[1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0])
                .expect("a1"),
        );
        a1_map.insert(
            "base_model.model.layers.0.q_proj.lora_B.weight".to_owned(),
            TensorData::from_f32(vec![3, 2], &[0.5, 0.0, 0.0, 0.5, 0.0, 0.0]).expect("b1"),
        );
        let mut a2_map = BTreeMap::new();
        a2_map.insert(
            "base_model.model.layers.0.q_proj.lora_A.weight".to_owned(),
            TensorData::from_f32(vec![2, 4], &[0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0])
                .expect("a2"),
        );
        a2_map.insert(
            "base_model.model.layers.0.q_proj.lora_B.weight".to_owned(),
            TensorData::from_f32(vec![3, 2], &[0.0, 0.0, 0.5, 0.0, 0.0, 0.5]).expect("b2"),
        );

        let p1 = tmp.path().join("adapter1.safetensors");
        let p2 = tmp.path().join("adapter2.safetensors");
        let out_st = tmp.path().join("merged.safetensors");
        let diag_json = tmp.path().join("diag.json");
        SafeTensorsFile::save(&p1, &a1_map).expect("save adapter1");
        SafeTensorsFile::save(&p2, &a2_map).expect("save adapter2");

        let report_str = execute_lora_surgery_cmd(LoraSurgeryCmd::SinkhornMerge {
            adapters: vec![p1, p2],
            out: out_st.clone(),
            out_rank: 4,
            prior_weights: Some("0.5,0.5".into()),
            sinkhorn_iters: 25,
            post_softcap: 3.0,
            eps: 1e-6,
            dtype: CliTensorDtype::F32,
            diagnostics_out: Some(diag_json.clone()),
        })
        .expect("lora-surgery sinkhorn-merge must succeed");

        let report: SinkhornMergeCliReport =
            serde_json::from_str(&report_str).expect("parse merge report");
        assert!(report.ok);
        assert_eq!(report.n_adapters, 2);
        assert_eq!(report.n_layers, 1);
        assert_eq!(report.out_rank, 4);
        assert!(diag_json.is_file());

        let loaded = SafeTensorsFile::load(&out_st).expect("reload merged safetensors");
        assert_eq!(loaded.sha256, report.out_sha256);
        assert_eq!(
            loaded.tensors["base_model.model.layers.0.q_proj.lora_A.weight"].shape,
            vec![4, 4]
        );
        assert_eq!(
            loaded.tensors["base_model.model.layers.0.q_proj.lora_B.weight"].shape,
            vec![3, 4]
        );
    }

    #[test]
    fn cli_parity_gate_dev_hold_split_and_eval_end_to_end() {
        let tmp = TestDir::new("parity_gate");
        let mut dev_tasks = Vec::new();
        for dom in ArenaDomain::ALL {
            for i in 0..6 {
                let tid = format!("DEV_W2_{}_{i:02}", dom.as_str());
                dev_tasks.push(DevTaskRecord {
                    task_id: tid.clone(),
                    pool_id: "DEV_W2".to_owned(),
                    domain: dom,
                    archetype: String::new(),
                    symbol_name: format!("sym_{tid}"),
                    symbols: Vec::new(),
                    prompt: format!("Prompt for {tid}"),
                    normalized_prompt_sha256: String::new(),
                });
            }
        }
        let pool_path = tmp.path().join("dev_w2.json");
        let split_dir = tmp.path().join("split_out");
        write_json_pretty(&pool_path, &dev_tasks).expect("write dev_w2");

        let split_str = execute_parity_gate_cmd(ParityGateCmd::DevHoldSplit {
            input: pool_path,
            out_dir: split_dir.clone(),
            hold_per_domain: 2,
            seed: DEFAULT_SPLIT_SEED,
        })
        .expect("dev-hold-split must succeed");
        let manifest: DevHoldSplitManifest =
            serde_json::from_str(&split_str).expect("parse split manifest");
        assert!(manifest.overlap_ok);
        assert_eq!(manifest.n_dev_hold, 8);
        assert_eq!(manifest.n_dev_train, 16);
        assert!(verify_split_manifest_seal(&manifest));
        assert!(split_dir.join("dev_train.json").is_file());
        assert!(split_dir.join("dev_hold.json").is_file());

        let hold_tasks: Vec<DevTaskRecord> =
            parse_json_array_or_jsonl(&split_dir.join("dev_hold.json")).expect("read dev_hold");
        let mut b0_map = BTreeMap::new();
        let mut cand_map = BTreeMap::new();
        for (idx, t) in hold_tasks.iter().enumerate() {
            b0_map.insert(
                t.task_id.clone(),
                TaskEvalResult {
                    domain: t.domain,
                    passed: idx < 2,
                    truncated: false,
                },
            );
            cand_map.insert(
                t.task_id.clone(),
                TaskEvalResult {
                    domain: t.domain,
                    passed: idx < 6,
                    truncated: false,
                },
            );
        }
        let b0_path = tmp.path().join("b0.json");
        let cand_path = tmp.path().join("cand.json");
        let rcpt_path = tmp.path().join("receipt.json");
        write_json_pretty(&b0_path, &b0_map).expect("write b0");
        write_json_pretty(&cand_path, &cand_map).expect("write cand");

        let eval_str = execute_parity_gate_cmd(ParityGateCmd::DevHoldEval {
            b0: b0_path.clone(),
            cand: cand_path.clone(),
            pool_id: "DEV_W2_HOLD".into(),
            min_net_gain: 3,
            min_hard_domain_passes: 1,
            max_trunc_rate: 0.05,
            out: Some(rcpt_path.clone()),
        })
        .expect("dev-hold-eval must succeed");
        let rcpt: DevHoldGateReceipt =
            serde_json::from_str(&eval_str).expect("parse dev_hold receipt");
        assert_eq!(rcpt.decision, DevHoldDecision::ProceedToPlaceboAndVal);
        assert!(rcpt.proceed);
        assert_eq!(rcpt.net_gain, 4);
        assert!(verify_dev_hold_receipt_seal(&rcpt));
        assert!(rcpt_path.is_file());

        // Non-DEV pool MUST fail closed!
        let err = execute_parity_gate_cmd(ParityGateCmd::DevHoldEval {
            b0: b0_path,
            cand: cand_path,
            pool_id: "VAL_W2".into(),
            min_net_gain: 3,
            min_hard_domain_passes: 1,
            max_trunc_rate: 0.05,
            out: None,
        })
        .expect_err("non-DEV pool must fail closed");
        assert!(err.to_string().contains("E_DEV_HOLD_NON_DEV_FORBIDDEN"));
    }

    #[test]
    fn cli_noble_gate_discover_and_smoke_portable() {
        let Ok(_tc) = discover_noble_toolchain() else {
            if std::env::var("RSI_REQUIRE_NOBLE")
                .ok()
                .is_some_and(|v| v.trim() == "1")
            {
                panic!("RSI_REQUIRE_NOBLE=1 but live Noble toolchain discovery failed");
            }
            return;
        };
        let disc = execute_noble_gate_cmd(NobleGateCmd::Discover).expect("discover");
        let disc_val: serde_json::Value = serde_json::from_str(&disc).expect("parse discover");
        assert!(disc_val["noble"].is_string());

        let smoke = execute_noble_gate_cmd(NobleGateCmd::Smoke).expect("smoke");
        let smoke_val: serde_json::Value = serde_json::from_str(&smoke).expect("parse smoke");
        assert_eq!(smoke_val["passed"], true);
    }
}
