use anyhow::Result;
use clap::{Parser, Subcommand};
use rsi_tools::{
    ablation, compiler, counterfactual, custody, gate, gdn, iroh_ca_cli, lab_bridge, parity_cli,
    projection, qp, ratchet, round, strategy, trace, vjp, world,
};
use serde::Deserialize;
use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;

#[derive(Parser)]
#[command(
    name = "rsi-tools",
    about = "Pure-Rust custody, ablation, projection & zero-teacher QP tooling"
)]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Bit-for-bit parallel tree digest matching `python/scripts/registry.py`.
    Digest { paths: Vec<PathBuf> },
    /// Local custody status audit of `data/registry.jsonl` (0 network/SSH).
    RegistryStatus {
        #[arg(long, default_value = "data/registry.jsonl")]
        registry: PathBuf,
    },
    /// Student-t95 summary (`df = n - 1`) for a comma-separated list of cohort deltas.
    T95 { values: String },
    /// Verify `projection.json` + `projection.safetensors` SHA-256 and architecture dims.
    VerifyProjection { dir: PathBuf },
    /// Solve a `float64` box-constrained dual QP JSON payload (`optimizer_updates = 0`).
    SolveQp { input: PathBuf },
    /// Solve a JSON array of independent `float64` box-constrained dual QPs in parallel (`rayon`).
    SolveQpBatch { input: PathBuf },
    /// Score empirical counterfactual candidate transitions (`rules_calls = 0`, `teacher_calls = 0`).
    CounterfactualScore { input: PathBuf },
    /// Print real Rust `swarm_core::policy::decision::DecisionPolicy` defaults (`#116` parity anchor).
    ParityDefaults,
    /// Aggregate paired cohort outcomes JSON (`{arm: {cond: [{uid: bool}]}}`).
    AblationAggregate { input: PathBuf },
    /// Fast Rust equivalent of `ratchet.py check --quick` (git, registry, bundle, loop log).
    RatchetCheck {
        #[arg(long, default_value = ".")]
        root: PathBuf,
        #[arg(long)]
        offline: bool,
    },
    /// Fail-closed reproducibility audit of a bundle directory (`bundle.json` + components + tree).
    ReproAudit { dir: PathBuf },
    /// Exact `float64` analytical VJP for a `Projection.head` checkpoint (`optimizer_updates = 0`).
    HeadVjp { dir: PathBuf, input: PathBuf },
    /// Pure-Rust `float64` Jacobi SVD principal subspace knee + Tier-1 MGS nullspace bank.
    SvdBank { input: PathBuf },
    /// Canonical `normalized_parent` (SHA-256) and `scenario_hash` (`blake3`) via `swarm_core::scenario::Scenario`.
    WorldHash { input: PathBuf },
    /// `rayon`-parallel zero-overlap TRAIN/VAL scenario pool filter (`normalized_parent` exclusion + dedup).
    WorldFilterPool { input: PathBuf },
    /// Validate an `rsi-strategy/1` JSON config (`#139`) and emit its canonical SHA-256 digest.
    ValidateStrategy { input: PathBuf },
    /// End-to-end pure-Rust zero-teacher `Projection.head` weight compiler (`optimizer_updates = 0`).
    CompileHead {
        parent_dir: PathBuf,
        input: PathBuf,
        #[arg(long)]
        out_dir: Option<PathBuf>,
    },
    /// Evaluate the Round 8+ Option A Compounding RSI Gate across paired cohorts with SHA-256 receipt.
    EvalGate { input: PathBuf },
    /// Audit trace events (JSON array or JSONL) for monotonicity, duplicate IDs, orphans, and causal order.
    TraceAudit { input: PathBuf },
    /// Diff paired baseline vs candidate trace event logs (JSON array or JSONL).
    TraceDiff {
        baseline: PathBuf,
        candidate: PathBuf,
    },
    /// Run pure-Rust Gated DeltaNet working-memory & multi-agent packed-read verification probe.
    GdnProbe { input: PathBuf },
    /// Run pure-Rust zero-teacher weight-compiler round orchestrator.
    RunRound { input: PathBuf },
    /// Pure-Rust `ratchet` CLI (`ratchet check --quick [--json] [--offline]`).
    Ratchet {
        #[command(subcommand)]
        sub: RatchetCmd,
    },
    /// Pure-Rust `registry` CLI (`registry verify` / `registry status`).
    Registry {
        #[command(subcommand)]
        sub: RegistryCmd,
    },
    /// Pure-Rust hash-chained campaign event log verification & enforced STOP/CLOSED guard.
    CampaignEvents {
        #[command(subcommand)]
        sub: CampaignEventsCmd,
    },
    /// Pure-Rust CandidateBundle validation (`read` / `verify`).
    CandidateBundle {
        #[command(subcommand)]
        sub: CandidateBundleCmd,
    },
    /// Pure-Rust exact campaign statistics (`mcnemar`, `stratified-exact`, `cmh`, `obf`, `plan-val-power`).
    CampaignStats {
        #[command(subcommand)]
        sub: CampaignStatsCmd,
    },
    /// Pure-Rust native Noble `.nssa`/`.nsrc` verification gate (`discover`, `smoke`, `verify-nssa`, `verify-nsrc`).
    NobleGate {
        #[command(subcommand)]
        sub: parity_cli::NobleGateCmd,
    },
    /// Pure-Rust prompt-only DEV domain specialist router (`fit`, `route`, `verify`).
    DomainRouter {
        #[command(subcommand)]
        sub: parity_cli::DomainRouterCmd,
    },
    /// Pure-Rust algebraic LoRA weight surgery (`sinkhorn-merge`).
    LoraSurgery {
        #[command(subcommand)]
        sub: parity_cli::LoraSurgeryCmd,
    },
    /// Pure-Rust Parity Arena & shift-left `DEV_HOLD` governance gate (`dev-hold-split`, `dev-hold-eval`, `wave-eval`).
    ParityGate {
        #[command(subcommand)]
        sub: parity_cli::ParityGateCmd,
    },
    /// Pure-Rust tamper-checked content-addressed deterministic eval memo store (`key`, `put`, `get`, `stats`).
    CaMemo {
        #[command(subcommand)]
        sub: iroh_ca_cli::CaMemoCmd,
    },
    /// Pure-Rust Bao/Iroh-verified P2P adapter digest & sync bridge (`digest`, `share`, `pull`).
    CaSync {
        #[command(subcommand)]
        sub: iroh_ca_cli::CaSyncCmd,
    },
    /// Pure-Rust Data Lab & Mneme / Albi cross-lab artifact bridge (`export-data-lab`, `pack-wave-run`, `emit-albi-summary`).
    LabBridge {
        #[command(subcommand)]
        sub: lab_bridge::LabBridgeCmd,
    },
}

#[derive(Subcommand)]
enum RatchetCmd {
    /// Measure git, registry, bundle, and docs invariants against `ratchet.json`.
    Check {
        /// Skip cargo/pytest gate (fast custody/docs/git check).
        #[arg(long)]
        quick: bool,
        /// Emit machine-readable JSON instead of the human table.
        #[arg(long)]
        json: bool,
        /// Skip `git ls-remote origin refs/heads/main`.
        #[arg(long)]
        offline: bool,
        /// Repository root directory.
        #[arg(long, default_value = ".")]
        root: PathBuf,
        /// Baseline file path (defaults to `<root>/ratchet.json`).
        #[arg(long)]
        file: Option<PathBuf>,
    },
}

#[derive(Subcommand)]
enum RegistryCmd {
    /// Verify local host copies in `data/registry.jsonl` by recomputing parallel `tree_digest`s.
    Verify {
        #[arg(long, default_value = ".")]
        root: PathBuf,
        #[arg(long, default_value = "data/registry.jsonl")]
        registry: PathBuf,
        #[arg(long, default_value = "linux-host-b")]
        host: String,
        #[arg(long)]
        id: Vec<String>,
        /// Persist updated verification timestamps/statuses back to `registry.jsonl`.
        #[arg(long)]
        write: bool,
    },
    /// Local custody status summary of `data/registry.jsonl` (including `stale`).
    Status {
        #[arg(long, default_value = "data/registry.jsonl")]
        registry: PathBuf,
    },
}

#[derive(Subcommand)]
enum CampaignEventsCmd {
    /// Verify hash-chain integrity of a JSONL campaign event log.
    Verify {
        path: PathBuf,
        #[arg(long)]
        campaign_id: Option<String>,
    },
    /// Enforced preflight guard: exits non-zero on unoverridden STOP or terminal CLOSED.
    AssertOpen {
        path: PathBuf,
        #[arg(long)]
        campaign_id: Option<String>,
    },
}

#[derive(Subcommand)]
enum CandidateBundleCmd {
    /// Validate a bundle directory (`rwkv-clm-joint-bundle/1` or `/2`, `1 <= rank <= 64`).
    Read { dir: PathBuf },
    /// Verify a derived candidate bundle against its locked source bundle.
    Verify {
        source: PathBuf,
        candidate: PathBuf,
        #[arg(long)]
        repo_root: Option<PathBuf>,
    },
}

#[derive(Subcommand)]
enum CampaignStatsCmd {
    /// Exact paired McNemar binomial test for `(gains, losses)`.
    Mcnemar { gains: usize, losses: usize },
    /// Exact stratified paired convolution test from JSON `{"cohort_pairs": [[g,l], ...], "cohort_weights": [...]}`.
    StratifiedExact { input: PathBuf },
    /// Cochran-Mantel-Haenszel stratified paired test from JSON `{"cohort_pairs": [[g,l], ...], "continuity_correction": false}`.
    Cmh { input: PathBuf },
    /// Exact one-sided group-sequential O'Brien-Fleming boundaries.
    Obf {
        #[arg(long)]
        num_looks: usize,
        #[arg(long, default_value_t = 0.05)]
        alpha: f64,
    },
    /// Exact paired VAL power planner (`plan_val_power`).
    PlanValPower {
        #[arg(long)]
        p_disc: f64,
        #[arg(long)]
        delta_min: f64,
        #[arg(long, default_value_t = 0.80)]
        power: f64,
        #[arg(long, default_value_t = 0.05)]
        alpha: f64,
        #[arg(long, default_value_t = 24)]
        episodes_per_cohort: usize,
        #[arg(long, default_value_t = 8)]
        baseline_cohorts: usize,
        #[arg(long, default_value_t = 4000)]
        exact_max_n: usize,
    },
}

#[derive(Deserialize)]
struct HeadVjpInput {
    x: Vec<f64>,
    d_unit_out: Vec<f64>,
}

#[derive(Deserialize)]
struct SvdBankInput {
    rows: Vec<Vec<f64>>,
    #[serde(default = "default_energy_ratio")]
    energy_ratio: f64,
    #[serde(default)]
    max_rank: Option<usize>,
    #[serde(default)]
    tier1_exact: Vec<Vec<f64>>,
}

fn default_energy_ratio() -> f64 {
    0.99
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.cmd {
        Cmd::Digest { paths } => {
            for p in paths {
                let d = custody::tree_digest(&p)?;
                println!(
                    "{}",
                    serde_json::to_string(&serde_json::json!({
                        "path": p.to_string_lossy(),
                        "exists": d.exists,
                        "dir": d.dir,
                        "bytes": d.bytes,
                        "files": d.files,
                        "tree_sha256": d.tree_sha256,
                    }))?
                );
            }
        }
        Cmd::RegistryStatus { registry } => {
            let s = custody::registry_status(&registry)?;
            println!("{}", serde_json::to_string_pretty(&s)?);
        }
        Cmd::T95 { values } => {
            let nums: Result<Vec<f64>, _> = values
                .split(',')
                .filter(|s| !s.trim().is_empty())
                .map(|s| s.trim().parse::<f64>())
                .collect();
            let summary = ablation::t95_summary(&nums?)?;
            println!("{}", serde_json::to_string_pretty(&summary)?);
        }
        Cmd::VerifyProjection { dir } => {
            let (head, meta) = projection::ProjectionHead::load_dir(&dir)?;
            println!(
                "{}",
                serde_json::to_string_pretty(&serde_json::json!({
                    "ok": true,
                    "projection_sha256": head.sha256,
                    "feature_dim": meta.head_cfg.feature_dim,
                    "width": meta.head_cfg.width,
                    "proj_dim": meta.head_cfg.proj_dim,
                    "depth": meta.head_cfg.depth,
                    "logit_scale": head.logit_scale,
                }))?
            );
        }
        Cmd::SolveQp { input } => {
            let req: qp::QpInput = serde_json::from_str(&fs::read_to_string(&input)?)?;
            let sol = qp::solve_box_dual_qp(&req)?;
            println!("{}", serde_json::to_string_pretty(&sol)?);
        }
        Cmd::SolveQpBatch { input } => {
            let reqs: Vec<qp::QpInput> = serde_json::from_str(&fs::read_to_string(&input)?)?;
            let sols = qp::solve_box_dual_qp_batch(&reqs)?;
            println!("{}", serde_json::to_string_pretty(&sols)?);
        }
        Cmd::CounterfactualScore { input } => {
            let req: counterfactual::CounterfactualRequest =
                serde_json::from_str(&fs::read_to_string(&input)?)?;
            let res = counterfactual::score_counterfactual(&req)?;
            println!("{}", serde_json::to_string_pretty(&res)?);
        }
        Cmd::ParityDefaults => {
            println!(
                "{}",
                serde_json::to_string_pretty(&counterfactual::runtime_decision_policy_defaults())?
            );
        }
        Cmd::AblationAggregate { input } => {
            let outcomes: BTreeMap<String, BTreeMap<String, Vec<BTreeMap<String, bool>>>> =
                serde_json::from_str(&fs::read_to_string(&input)?)?;
            let ref_arm = outcomes
                .get(ablation::REFERENCE_ARM)
                .ok_or_else(|| anyhow::anyhow!("missing reference arm 'full'"))?;
            let mut arms_out = BTreeMap::new();
            for (arm, conds) in &outcomes {
                if arm == ablation::REFERENCE_ARM {
                    continue;
                }
                let mut c_out = BTreeMap::new();
                for (cond, cohorts) in conds {
                    let ref_cohorts = ref_arm
                        .get(cond)
                        .ok_or_else(|| anyhow::anyhow!("missing condition {cond:?} in full arm"))?;
                    c_out.insert(
                        cond.clone(),
                        ablation::paired_summary(ref_cohorts, cohorts)?,
                    );
                }
                arms_out.insert(arm.clone(), c_out);
            }
            println!(
                "{}",
                serde_json::to_string_pretty(&serde_json::json!({
                    "schema": ablation::ABLATION_SCHEMA,
                    "reference": ablation::REFERENCE_ARM,
                    "arms": arms_out,
                    "teacher_calls": 0,
                    "optimizer_updates": 0,
                }))?
            );
        }
        Cmd::RatchetCheck { root, offline } => {
            let rep = rsi_governance::ratchet::ratchet_check_quick(&root, None, offline)?;
            println!("{}", serde_json::to_string_pretty(&rep)?);
            if !rep.ok {
                std::process::exit(1);
            }
        }
        Cmd::ReproAudit { dir } => {
            let rep = ratchet::repro_audit_bundle(&dir)?;
            println!("{}", serde_json::to_string_pretty(&rep)?);
            if !rep.ok {
                std::process::exit(1);
            }
        }
        Cmd::HeadVjp { dir, input } => {
            let (head, _) = projection::ProjectionHead::load_dir(&dir)?;
            let req: HeadVjpInput = serde_json::from_str(&fs::read_to_string(&input)?)?;
            let out = vjp::projection_head_vjp_f64(&head, &req.x, &req.d_unit_out)?;
            println!("{}", serde_json::to_string(&out)?);
        }
        Cmd::SvdBank { input } => {
            let req: SvdBankInput = serde_json::from_str(&fs::read_to_string(&input)?)?;
            let out = vjp::svd_principal_subspace(
                &req.rows,
                req.energy_ratio,
                req.max_rank,
                &req.tier1_exact,
            )?;
            println!("{}", serde_json::to_string(&out)?);
        }
        Cmd::WorldHash { input } => {
            let val: serde_json::Value = serde_json::from_str(&fs::read_to_string(&input)?)?;
            let out = world::hash_scenario(&val)?;
            println!("{}", serde_json::to_string_pretty(&out)?);
        }
        Cmd::WorldFilterPool { input } => {
            let req: world::PoolFilterRequest = serde_json::from_str(&fs::read_to_string(&input)?)?;
            let out = world::filter_pool_zero_overlap(&req)?;
            println!("{}", serde_json::to_string(&out)?);
        }
        Cmd::ValidateStrategy { input } => {
            let cfg: strategy::RsiStrategyConfig =
                serde_json::from_str(&fs::read_to_string(&input)?)?;
            cfg.validate()?;
            println!(
                "{}",
                serde_json::to_string_pretty(&serde_json::json!({
                    "ok": true,
                    "format": cfg.format,
                    "digest": cfg.digest()?,
                }))?
            );
        }
        Cmd::CompileHead {
            parent_dir,
            input,
            out_dir,
        } => {
            let req: compiler::CompileHeadRequest =
                serde_json::from_str(&fs::read_to_string(&input)?)?;
            let res = compiler::compile_head_checkpoint(&parent_dir, out_dir.as_deref(), &req)?;
            println!("{}", serde_json::to_string_pretty(&res)?);
        }
        Cmd::EvalGate { input } => {
            let req: gate::OptionAGateInput = serde_json::from_str(&fs::read_to_string(&input)?)?;
            let verdict = gate::evaluate_option_a_gate(&req)?;
            println!("{}", serde_json::to_string_pretty(&verdict)?);
        }
        Cmd::TraceAudit { input } => {
            let raw = fs::read_to_string(&input)?;
            let events = if raw.trim_start().starts_with('[') {
                serde_json::from_str::<Vec<trace::TraceEvent>>(&raw)?
            } else {
                trace::parse_trace_events_jsonl(&raw)?
            };
            let report = trace::audit_trace_events(&events);
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        Cmd::TraceDiff {
            baseline,
            candidate,
        } => {
            let raw_b = fs::read_to_string(&baseline)?;
            let raw_c = fs::read_to_string(&candidate)?;
            let b_events = if raw_b.trim_start().starts_with('[') {
                serde_json::from_str::<Vec<trace::TraceEvent>>(&raw_b)?
            } else {
                trace::parse_trace_events_jsonl(&raw_b)?
            };
            let c_events = if raw_c.trim_start().starts_with('[') {
                serde_json::from_str::<Vec<trace::TraceEvent>>(&raw_c)?
            } else {
                trace::parse_trace_events_jsonl(&raw_c)?
            };
            let report = trace::diff_traces(&b_events, &c_events);
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        Cmd::GdnProbe { input } => {
            let cfg: gdn::GdnProbeConfig = serde_json::from_str(&fs::read_to_string(&input)?)?;
            let report = gdn::run_working_memory_probe(&cfg)?;
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        Cmd::RunRound { input } => {
            let cfg: round::RoundConfig = serde_json::from_str(&fs::read_to_string(&input)?)?;
            let report = round::run_compiler_round(&cfg)?;
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        Cmd::Ratchet { sub } => match sub {
            RatchetCmd::Check {
                quick: _,
                json,
                offline,
                root,
                file,
            } => {
                let rep =
                    rsi_governance::ratchet::ratchet_check_quick(&root, file.as_deref(), offline)?;
                if json {
                    println!("{}", serde_json::to_string_pretty(&rep)?);
                } else {
                    print!("{}", rsi_governance::ratchet::format_ratchet_table(&rep));
                }
                if !rep.ok {
                    std::process::exit(1);
                }
            }
        },
        Cmd::Registry { sub } => match sub {
            RegistryCmd::Verify {
                root,
                registry,
                host,
                id,
                write,
            } => {
                let reg_path = if registry.is_absolute() {
                    registry
                } else {
                    root.join(registry)
                };
                let ids = if id.is_empty() {
                    None
                } else {
                    Some(id.as_slice())
                };
                let rep = rsi_governance::custody::registry_verify_local(
                    &root, &reg_path, &host, ids, write,
                )?;
                println!("{}", serde_json::to_string_pretty(&rep)?);
                if !rep.ok {
                    std::process::exit(1);
                }
            }
            RegistryCmd::Status { registry } => {
                let st = rsi_governance::custody::registry_status(&registry)?;
                println!("{}", serde_json::to_string_pretty(&st)?);
            }
        },
        Cmd::CampaignEvents { sub } => match sub {
            CampaignEventsCmd::Verify { path, campaign_id } => {
                let evs = rsi_governance::events::load_events_jsonl(&path)?;
                let info =
                    rsi_governance::events::verify_event_chain(&evs, campaign_id.as_deref())?;
                println!("{}", serde_json::to_string_pretty(&info)?);
            }
            CampaignEventsCmd::AssertOpen { path, campaign_id } => {
                let evs = rsi_governance::events::load_events_jsonl(&path)?;
                let receipt =
                    rsi_governance::events::assert_campaign_open(&evs, campaign_id.as_deref())?;
                println!("{}", serde_json::to_string_pretty(&receipt)?);
            }
        },
        Cmd::CandidateBundle { sub } => match sub {
            CandidateBundleCmd::Read { dir } => {
                let meta = rsi_governance::bundle::CandidateBundle::read_bundle(&dir)?;
                println!("{}", serde_json::to_string_pretty(&meta)?);
            }
            CandidateBundleCmd::Verify {
                source,
                candidate,
                repo_root,
            } => {
                let meta = rsi_governance::bundle::CandidateBundle::verify_candidate(
                    &source,
                    &candidate,
                    repo_root.as_deref(),
                )?;
                println!("{}", serde_json::to_string_pretty(&meta)?);
            }
        },
        Cmd::CampaignStats { sub } => match sub {
            CampaignStatsCmd::Mcnemar { gains, losses } => {
                let res = rsi_governance::stats::paired_mcnemar_exact(gains, losses)?;
                println!("{}", serde_json::to_string_pretty(&res)?);
            }
            CampaignStatsCmd::StratifiedExact { input } => {
                #[derive(Deserialize)]
                struct Req {
                    cohort_pairs: Vec<(usize, usize)>,
                    #[serde(default)]
                    cohort_weights: Option<Vec<f64>>,
                }
                let req: Req = serde_json::from_str(&fs::read_to_string(&input)?)?;
                let res = rsi_governance::stats::stratified_exact_paired_test(
                    &req.cohort_pairs,
                    req.cohort_weights.as_deref(),
                )?;
                println!("{}", serde_json::to_string_pretty(&res)?);
            }
            CampaignStatsCmd::Cmh { input } => {
                #[derive(Deserialize)]
                struct Req {
                    cohort_pairs: Vec<(usize, usize)>,
                    #[serde(default)]
                    continuity_correction: bool,
                }
                let req: Req = serde_json::from_str(&fs::read_to_string(&input)?)?;
                let res = rsi_governance::stats::cmh_stratified_paired_test(
                    &req.cohort_pairs,
                    req.continuity_correction,
                )?;
                println!("{}", serde_json::to_string_pretty(&res)?);
            }
            CampaignStatsCmd::Obf { num_looks, alpha } => {
                let res = rsi_governance::stats::obrien_fleming_boundaries(num_looks, alpha, None)?;
                println!("{}", serde_json::to_string_pretty(&res)?);
            }
            CampaignStatsCmd::PlanValPower {
                p_disc,
                delta_min,
                power,
                alpha,
                episodes_per_cohort,
                baseline_cohorts,
                exact_max_n,
            } => {
                let res = rsi_governance::stats::plan_val_power(
                    p_disc,
                    delta_min,
                    power,
                    alpha,
                    episodes_per_cohort,
                    baseline_cohorts,
                    exact_max_n,
                )?;
                println!("{}", serde_json::to_string_pretty(&res)?);
            }
        },
        Cmd::NobleGate { sub } => parity_cli::run_noble_gate_cmd(sub)?,
        Cmd::DomainRouter { sub } => parity_cli::run_domain_router_cmd(sub)?,
        Cmd::LoraSurgery { sub } => parity_cli::run_lora_surgery_cmd(sub)?,
        Cmd::ParityGate { sub } => parity_cli::run_parity_gate_cmd(sub)?,
        Cmd::CaMemo { sub } => {
            let exit_code = iroh_ca_cli::run_ca_memo_cmd(sub)?;
            if exit_code != iroh_ca_cli::CliExitCode::Ok {
                std::process::exit(exit_code.as_i32());
            }
        }
        Cmd::CaSync { sub } => {
            let exit_code = iroh_ca_cli::run_ca_sync_cmd(sub)?;
            if exit_code != iroh_ca_cli::CliExitCode::Ok {
                std::process::exit(exit_code.as_i32());
            }
        }
        Cmd::LabBridge { sub } => {
            let out = lab_bridge::execute_lab_bridge_cmd(sub)?;
            println!("{out}");
        }
    }
    Ok(())
}
