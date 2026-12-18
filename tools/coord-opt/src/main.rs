//! `coord-opt eval | optimize | export`. docs/TRAINING.md, "Self-improving djev program (DSRs)".

use std::sync::Arc;

use anyhow::{Context, Result, bail, ensure};
use clap::{Parser, Subcommand, ValueEnum};
use coord_opt::{
    data::{self, CoordMetric, Row},
    djev::{Samples, Template},
    program::{CoordProgram, template_of_state},
    shim::{self, BridgeConfig, ShimState},
};
use dspy_rs::{
    Budget, COPRO, Engine, EngineConfig, GEPA, LM, MIPROv2, ModuleState, OptimizeTarget, Optimizer, configure,
    forward_all,
};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

/// The metric-call bound; a larger run needs `--allow-over-bound` (and a report first).
const BOUND: usize = 300;
const DSRS_REV: &str = "72b247e2bddc7337f923461fb27b4127c7d104f3";

#[derive(Parser)]
struct Cli {
    #[arg(long, default_value = "http://100.64.0.10:8011")]
    djev_url: String,
    #[arg(long, default_value = "dgemma")]
    djev_model: String,
    #[arg(long, default_value = "auto")]
    samples: String,
    #[arg(long, default_value_t = 42)]
    seed: i64,
    #[arg(long, default_value_t = 4)]
    concurrency: usize,
    /// argv of the omp bridge (whitespace-separated), run in --bridge-cwd.
    #[arg(long, default_value = "uv run --frozen python -m rwkv_clm_adapter.teach.omp_bridge")]
    bridge_cmd: String,
    #[arg(long, default_value = "../../python")]
    bridge_cwd: String,
    /// The proposal / reflection LM (fully qualified; the bridge refuses anything else).
    #[arg(long, default_value = "openai-codex/gpt-6-sol")]
    proposal_model: String,
    #[arg(long, default_value = "off")]
    thinking: String,
    #[arg(long)]
    calls_log: Option<String>,
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Clone, Copy, ValueEnum)]
enum Opt {
    Copro,
    Mipro,
    Gepa,
}

#[derive(Subcommand)]
enum Cmd {
    /// Evaluate the zero-shot program, a saved state or an exported template on one split.
    Eval {
        #[arg(long)]
        data: String,
        #[arg(long, default_value = "test")]
        split: String,
        #[arg(long)]
        state: Option<String>,
        #[arg(long)]
        template: Option<String>,
        #[arg(long)]
        out: String,
    },
    /// Optimise on train (+ val), bounded by --max-metric-calls; writes state, template and test report.
    Optimize {
        #[arg(long)]
        data: String,
        #[arg(long, value_enum)]
        optimizer: Opt,
        #[arg(long, default_value_t = BOUND)]
        max_metric_calls: usize,
        #[arg(long)]
        allow_over_bound: bool,
        #[arg(long)]
        out_dir: String,
        /// COPRO breadth / depth.
        #[arg(long, default_value_t = 4)]
        breadth: usize,
        #[arg(long, default_value_t = 2)]
        depth: usize,
        /// MIPROv2 candidates / trials / demos; GEPA iterations; minibatch for both.
        #[arg(long, default_value_t = 6)]
        num_candidates: usize,
        #[arg(long, default_value_t = 6)]
        num_trials: usize,
        #[arg(long, default_value_t = 2)]
        max_demos: usize,
        #[arg(long, default_value_t = 6)]
        iterations: usize,
        #[arg(long, default_value_t = 16)]
        minibatch: usize,
    },
    /// Saved program state -> exported djev template.
    Export {
        #[arg(long)]
        state: String,
        #[arg(long)]
        out: String,
    },
}

fn quota_for(model: &str) -> Value {
    if model.starts_with("anthropic/") { json!({"5h": 0.5, "7d": 0.85}) } else { json!({"7d": 0.9}) }
}

async fn start(cli: &Cli) -> Result<(Arc<ShimState>, String)> {
    let bridge = BridgeConfig {
        command: cli.bridge_cmd.split_whitespace().map(str::to_string).collect(),
        cwd: Some(cli.bridge_cwd.clone()),
        model: cli.proposal_model.clone(),
        thinking: cli.thinking.clone(),
        quota: Some(quota_for(&cli.proposal_model)),
        // absolute: the bridge runs in --bridge-cwd
        calls_log: cli.calls_log.as_ref().map(|p| std::path::absolute(p).map(|a| a.display().to_string())).transpose()?,
    };
    let st = Arc::new(ShimState::new(&cli.djev_url, &cli.djev_model, Samples::parse(&cli.samples)?, cli.seed, Some(bridge)));
    let base = shim::serve(st.clone()).await?;
    let djev_lm = LM::builder()
        .base_url(format!("{base}/djev/v1"))
        .model(cli.djev_model.clone())
        .temperature(0.0)
        .max_retries(0)
        .build()
        .await?;
    configure(djev_lm);
    Ok((st, base))
}

async fn proposal_lm(base: &str, model: &str) -> Result<LM> {
    LM::builder().base_url(format!("{base}/omp/v1")).model(model.to_string()).max_tokens(4096).max_retries(0).build().await
}

fn split(rows: &[Row], name: &str) -> Vec<Row> {
    rows.iter().filter(|r| r.split == name).cloned().collect()
}

fn file_sha(path: &str) -> Result<String> {
    Ok(hex::encode(Sha256::digest(std::fs::read(path).with_context(|| format!("reading {path}"))?)))
}

async fn evaluate(program: &CoordProgram, rows: &[Row], concurrency: usize, st: &ShimState) -> Value {
    let inputs = rows.iter().map(|r| coord_opt::program::CoordinateInput { situation: r.situation.clone() }).collect();
    let results = forward_all(program, inputs, concurrency).await;
    let mut errors = Vec::new();
    let choices: Vec<Option<usize>> = results
        .into_iter()
        .map(|r| match r {
            Ok(p) => Some(p.action.index()),
            Err(e) => {
                errors.push(format!("{e}"));
                None
            }
        })
        .collect();
    let mut rep = data::report(rows, &choices);
    let reads = st.reads.lock();
    let find_read = |sit: &str| reads.iter().find(|((_, s), _)| s == sit).map(|(_, rec)| rec);
    let tokens: Vec<u64> = rows.iter().filter_map(|r| find_read(&r.situation).and_then(|x| x.input_tokens)).collect();
    let walls: Vec<f64> = rows.iter().filter_map(|r| find_read(&r.situation).map(|x| x.wall_ms)).collect();
    rep["prompt_tokens"] = json!({"n": tokens.len(), "max": tokens.iter().max(),
                                  "mean": tokens.iter().sum::<u64>() as f64 / tokens.len().max(1) as f64});
    rep["wall_ms_mean"] = json!(walls.iter().sum::<f64>() / walls.len().max(1) as f64);
    rep["errors"] = json!(errors.iter().take(5).collect::<Vec<_>>());
    rep
}

fn shim_summary(st: &ShimState) -> Value {
    let calls = st.bridge_calls.lock();
    let (mut tin, mut tout) = (0u64, 0u64);
    for c in calls.iter() {
        tin += c["usage"]["input"].as_u64().unwrap_or(0) + c["usage"]["cacheRead"].as_u64().unwrap_or(0)
            + c["usage"]["cacheWrite"].as_u64().unwrap_or(0);
        tout += c["usage"]["output"].as_u64().unwrap_or(0);
    }
    json!({"template_revisions": st.templates.lock().keys().collect::<Vec<_>>(),
           "djev_errors": st.djev_errors.lock().iter().take(5).collect::<Vec<_>>(),
           "bridge_calls": calls.len(), "bridge_tokens_in": tin, "bridge_tokens_out": tout,
           "bridge_credentials": calls.iter().map(|c| c["credential"].clone()).collect::<Vec<_>>(),
           "stop": *st.stop.lock()})
}

#[tokio::main]
async fn main() -> Result<()> {
    let cli = Cli::parse();
    match &cli.cmd {
        Cmd::Export { state, out } => {
            let t = template_of_state(&ModuleState::load(state)?)?;
            let v = t.export(json!({"state_sha256": file_sha(state)?, "dsrs_rev": DSRS_REV}));
            std::fs::write(out, serde_json::to_vec_pretty(&v)?)?;
            println!("{} {}", t.revision(), t.sha256());
        }
        Cmd::Eval { data: path, split: name, state, template, out } => {
            let rows = split(&data::load(path)?, name);
            let program = match (state, template) {
                (Some(s), None) => {
                    let mut p = CoordProgram::default();
                    ModuleState::load(s)?.apply(&mut p)?;
                    p
                }
                (None, Some(t)) => CoordProgram::from_template(&Template::from_export(&serde_json::from_slice(&std::fs::read(t)?)?)?)?,
                (None, None) => CoordProgram::default(),
                _ => bail!("give --state or --template, not both"),
            };
            let (st, _) = start(&cli).await?;
            let mut rep = evaluate(&program, &rows, cli.concurrency, &st).await;
            rep["split"] = json!(name);
            rep["data_sha256"] = json!(file_sha(path)?);
            rep["shim"] = shim_summary(&st);
            std::fs::write(out, serde_json::to_vec_pretty(&rep)?)?;
            println!("{}", serde_json::to_string(&rep["all"])?);
        }
        Cmd::Optimize {
            data: path, optimizer, max_metric_calls, allow_over_bound, out_dir, breadth, depth, num_candidates,
            num_trials, max_demos, iterations, minibatch,
        } => {
            ensure!(*max_metric_calls <= BOUND || *allow_over_bound,
                    "--max-metric-calls {max_metric_calls} exceeds the bound {BOUND}; report first, then --allow-over-bound");
            std::fs::create_dir_all(out_dir)?;
            let rows = data::load(path)?;
            let (train, val, test) = (split(&rows, "train"), split(&rows, "val"), split(&rows, "test"));
            let (st, base) = start(&cli).await?;
            // the zero-shot program on val: an exported template must beat it there (never chosen on test)
            let zero_val = evaluate(&CoordProgram::default(), &val, cli.concurrency, &st).await;
            let mut program = CoordProgram::default();
            let metric = CoordMetric;
            let t0 = std::time::Instant::now();
            let engine_cfg = EngineConfig {
                concurrency: cli.concurrency,
                budget: Budget { max_metric_calls: Some(*max_metric_calls), max_lm_calls: None, max_tokens: None },
                cache_salt: 0,
            };
            let name = match optimizer {
                Opt::Copro => "COPRO",
                Opt::Mipro => "MIPROv2",
                Opt::Gepa => "GEPA",
            };
            // COPRO and MIPROv2 raise when a round does not fit the budget, so they get a train subsample (id
            // order): COPRO max_metric_calls / breadth rows and no valset; MIPROv2 what is left after its teacher
            // pass over val and its trials (max_metric_calls - |val| - num_trials * minibatch).
            let subsample = |n: usize| -> Vec<Row> {
                let mut t = train.clone();
                t.sort_by(|a, b| a.id.cmp(&b.id));
                t.truncate(n);
                t
            };
            let copro_train = subsample(*max_metric_calls / (*breadth).max(1));
            let mipro_train = subsample(max_metric_calls.saturating_sub(val.len() + num_trials * minibatch));
            let outcome = {
                let mut target = match optimizer {
                    Opt::Copro => OptimizeTarget::module(&mut program, &copro_train, &metric),
                    Opt::Mipro => OptimizeTarget::module_with_valset(&mut program, &mipro_train, Some(&val), &metric),
                    _ => OptimizeTarget::module_with_valset(&mut program, &train, Some(&val), &metric),
                };
                let mut engine = Engine::new(engine_cfg);
                let r = match optimizer {
                    Opt::Copro => {
                        // COPRO at this DSRs rev never calls its prompt_model (its candidates are templated
                        // hint suffixes), so none is given.
                        let o = COPRO::builder().breadth(*breadth).depth(*depth).eval_concurrency(cli.concurrency).build();
                        Optimizer::compile(&o, &mut target, &mut engine).await
                    }
                    Opt::Mipro => {
                        let o = MIPROv2::builder().num_candidates(*num_candidates).num_trials(*num_trials).minibatch_size(*minibatch)
                            .max_bootstrapped_demos(*max_demos).eval_concurrency(cli.concurrency).seed(cli.seed as u64).build();
                        Optimizer::compile(&o, &mut target, &mut engine).await
                    }
                    Opt::Gepa => {
                        let o = GEPA::builder().num_iterations(*iterations).minibatch_size(*minibatch)
                            .prompt_model(proposal_lm(&base, &cli.proposal_model).await?)
                            .eval_concurrency(cli.concurrency).seed(cli.seed as u64).build();
                        Optimizer::compile(&o, &mut target, &mut engine).await
                    }
                };
                (r.map(|_| ()).map_err(|e| format!("{e:#}")), format!("{:?}", engine.spend()))
            };
            let secs = t0.elapsed().as_secs_f64();
            if let Some(reason) = st.stop.lock().clone() {
                let rep = json!({"optimizer": name, "stopped": reason, "outcome": outcome.0, "spend": outcome.1,
                                 "seconds": secs, "shim": shim_summary(&st)});
                std::fs::write(format!("{out_dir}/optimize.json"), serde_json::to_vec_pretty(&rep)?)?;
                bail!("{name} stopped, nothing exported: {reason}");
            }
            let state = ModuleState::from_module(&program)?;
            let state_path = format!("{out_dir}/state.json");
            state.save(&state_path)?;
            let template = template_of_state(&state)?;
            let val_rep = evaluate(&program, &val, cli.concurrency, &st).await;
            let test_rep = evaluate(&program, &test, cli.concurrency, &st).await;
            let seen = st.templates.lock().contains_key(&template.revision());
            let source = json!({"optimizer": name, "dsrs_rev": DSRS_REV, "proposal_model": cli.proposal_model,
                                "max_metric_calls": max_metric_calls, "data_sha256": file_sha(path)?,
                                "state_sha256": file_sha(&state_path)?, "djev_model": cli.djev_model,
                                "val": val_rep["all"], "test": test_rep["all"]});
            let score = |r: &Value| r["all"]["opt"].as_f64().unwrap_or(0.0);
            let exported = template != Template::default() && score(&val_rep) > score(&zero_val);
            let file = if exported { "template.json" } else { "template.not_exported.json" };
            std::fs::write(format!("{out_dir}/{file}"), serde_json::to_vec_pretty(&template.export(source))?)?;
            let train_rows = match optimizer {
                Opt::Copro => copro_train.len(),
                Opt::Mipro => mipro_train.len(),
                Opt::Gepa => train.len(),
            };
            let rep = json!({"optimizer": name, "outcome": outcome.0, "spend": outcome.1, "seconds": secs,
                             "train_rows": train_rows, "val_rows": val.len(),
                             "template_revision": template.revision(), "template_sha256": template.sha256(),
                             "template_seen_by_djev": seen, "demos": template.demos.len(),
                             "instruction": template.instructions, "val": val_rep, "test": test_rep,
                             "zero_shot_val": zero_val, "exported": exported,
                             "shim": shim_summary(&st)});
            std::fs::write(format!("{out_dir}/optimize.json"), serde_json::to_vec_pretty(&rep)?)?;
            println!("{} {} exported {} val {} (zero-shot {}) test {}", name, template.revision(), exported,
                     score(&val_rep), score(&zero_val), serde_json::to_string(&test_rep["all"])?);
            if let Err(e) = outcome.0 {
                bail!("{name} stopped: {e}");
            }
        }
    }
    Ok(())
}
