use anyhow::Result;
use rsi_runner::skill_cache::{SkillValue, execute_bytecode, parse_llm_integer_answer};
use rsi_runner::tts_synthesis::{
    build_synthesis_chat_prompt, compile_dsl_to_bytecode, parse_prompt_problem,
};
use serde_json::{Value, json};
use std::io::{self, BufRead, Write};

fn main() -> Result<()> {
    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut out = io::BufWriter::new(stdout.lock());

    for line in stdin.lock().lines() {
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }
        let req: Value = serde_json::from_str(&line)?;
        let resp = match req["op"].as_str().unwrap_or("") {
            "build_rust_prompt" => {
                let prompt = req["prompt"].as_str().unwrap_or("");
                let variant = req["variant"].as_u64().unwrap_or(0) as usize;
                let fb = if let (Some(c), Some(e)) =
                    (req["prev_code"].as_str(), req["prev_err"].as_str())
                {
                    Some((c, e))
                } else {
                    None
                };
                let full = build_synthesis_chat_prompt(prompt, variant, fb);
                json!({"ok": true, "chat_prompt": full})
            }
            "parse_int" => {
                let text = req["text"].as_str().unwrap_or("");
                json!({"ok": true, "answer": parse_llm_integer_answer(text)})
            }
            "parse_problem" => {
                let prompt = req["prompt"].as_str().unwrap_or("");
                if let Some(p) = parse_prompt_problem(prompt) {
                    json!({
                        "ok": true,
                        "param_names": p.param_names,
                        "public_checks_len": p.public_checks.len(),
                        "target_args": p.target_args,
                    })
                } else {
                    json!({"ok": false, "error": "parse_prompt_problem returned None"})
                }
            }
            "eval_rust_dsl" => {
                let code = req["code"].as_str().unwrap_or("");
                let param_names: Vec<String> = req["param_names"]
                    .as_array()
                    .map(|a| {
                        a.iter()
                            .filter_map(|x| x.as_str().map(str::to_string))
                            .collect()
                    })
                    .unwrap_or_default();
                let probes: Vec<Vec<i64>> = req["probes"]
                    .as_array()
                    .map(|a| {
                        a.iter()
                            .map(|p| {
                                p.as_array()
                                    .map(|xs| xs.iter().filter_map(|v| v.as_i64()).collect())
                                    .unwrap_or_default()
                            })
                            .collect()
                    })
                    .unwrap_or_default();
                match compile_dsl_to_bytecode(code, &param_names, "x4_rust_bool") {
                    Err(e) => json!({"ok": false, "stage": "compile", "error": e}),
                    Ok(prog) => {
                        let mut vals = Vec::with_capacity(probes.len());
                        let mut rt_err: Option<(usize, String)> = None;
                        for (pi, probe) in probes.iter().enumerate() {
                            let sv: Vec<SkillValue> =
                                probe.iter().copied().map(SkillValue::Int).collect();
                            match execute_bytecode(&prog, &sv, true) {
                                Ok((v, _)) => vals.push(v),
                                Err(e) => {
                                    rt_err = Some((pi, e.to_string()));
                                    break;
                                }
                            }
                        }
                        if let Some((pi, err)) = rt_err {
                            json!({"ok": false, "stage": "runtime", "probe_idx": pi, "error": err})
                        } else {
                            json!({"ok": true, "values": vals})
                        }
                    }
                }
            }
            other => json!({"ok": false, "error": format!("unknown op {other}")}),
        };
        writeln!(out, "{}", serde_json::to_string(&resp)?)?;
        out.flush()?;
    }
    Ok(())
}
