//! Comprehensive self-contained pure-Rust unit, contract, and pinned golden parity tests
//! for `rsi-compiler` (ZERO Python runtime invocation).
//!
//! Covers:
//! 1. Pinned Python reference golden parity (`fixtures/python_golden_parity.json`) across:
//!    - Scenario A: `anchor_target = "zero"`, `orth_dw_k = 1`, `reweight_passes = 3` (3-pass IRLS)
//!    - Scenario B: `anchor_target = "v_chosen_minus_z0"`, `binary_self_rollout`, `reweight_passes = 3`
//!    - Scenario C: Gen-2 compositional additive-rank lossless SVD (`W1 + trunc(dW2, 2)` -> `rank = 6`),
//!      `orth_dw_k = 1`, `3-pass IRLS`, `ep_norm = "sqrt_inv"`
//!    - Scenario D: `binary_mc` + `max_frobenius_norm` clipping + structural `solo_drift == 0.0`
//! 2. Pure-Rust real `512-d` saved parent `projection.safetensors` + parent `context_residual.safetensors`
//!    + TRAIN decisions verification when `runs/weight-compiler-served/20261122-served-r7` is present.
//! 3. `.safetensors` + `context_residual.json` save/load roundtrip, SHA-256 verification,
//!    prior-capture verification/refusals, and `#163` default-off associative residual integration.

use rsi_compiler::{
    AnchorScope, AnchorTarget, CompileConfig, CompilerError, DeltaRuleAssociativeConfig,
    DeltaRuleAssociativeState, EpNorm, PriorMultiCaptureSpec, ProjectionHead, RESIDUAL_META_FILE,
    RESIDUAL_WEIGHTS_FILE, ResidualHead, SafeTensorsFile, TargetSource, TargetType, TensorData,
    build_bundle_training_metadata, compile_role_residual_head, context_route, decision_route,
    load_actor_lookup, load_compiled_residual, matmul_f64, residual_state_sha256,
    save_compiled_residual, sha256_file, verify_prior_multi_capture,
};
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .unwrap_or_else(|_| Path::new(env!("CARGO_MANIFEST_DIR")).join("../.."))
}

fn find_real_r7_dir() -> Option<PathBuf> {
    if let Ok(p) = std::env::var("RSI_PARITY_R7_DIR") {
        let pb = PathBuf::from(p);
        if pb.is_dir() {
            return Some(pb);
        }
    }
    let root = repo_root();
    let rel = "runs/weight-compiler-served/20261122-served-r7";
    let candidates = [root.join(rel), root.join("../rwkv-clm").join(rel)];
    candidates.into_iter().find(|p| p.is_dir())
}

fn temp_test_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("rsi_compiler_test_{tag}_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn compare_dense_and_actions_against_golden(
    rust_head: &ResidualHead,
    golden: &serde_json::Value,
    parent_head: &ProjectionHead,
    decisions: &BTreeMap<String, serde_json::Value>,
    feats: &BTreeMap<String, Vec<f32>>,
) -> (f64, usize, usize) {
    let want_rank = golden["rank"].as_u64().unwrap() as usize;
    assert_eq!(rust_head.rank, want_rank);
    let want_routes: Vec<String> = golden["routes"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap().to_string())
        .collect();
    assert_eq!(rust_head.routes, want_routes);

    let mut max_w_diff = 0.0_f64;
    let golden_w = golden["dense_w"].as_object().unwrap();
    for rt in &want_routes {
        let rw = rust_head.dense_route_weight_f64(rt).unwrap();
        let gw_rows = golden_w[rt].as_array().unwrap();
        let dim = rust_head.dim;
        assert_eq!(gw_rows.len(), dim);
        for (i, row) in gw_rows.iter().enumerate() {
            let cols = row.as_array().unwrap();
            assert_eq!(cols.len(), dim);
            for (j, val) in cols.iter().enumerate() {
                let diff = (rw[i * dim + j] - val.as_f64().unwrap()).abs();
                if diff > max_w_diff {
                    max_w_diff = diff;
                }
            }
        }
    }

    let mut flips = 0usize;
    let mut total = 0usize;
    for (key, rec) in decisions {
        let Some(x) = feats.get(key) else {
            continue;
        };
        let z0 = parent_head.project_f32(x).unwrap();
        let rt = decision_route(rec, None);
        let z_rust = rust_head.forward_f32(&z0, rt.as_deref()).unwrap();

        let z_golden = if let Some(ref rname) = rt
            && let Some(gw_rows) = golden_w.get(rname).and_then(|v| v.as_array())
        {
            let dim = rust_head.dim;
            let mut sum = vec![0.0_f64; dim];
            for (i, row) in gw_rows.iter().enumerate() {
                let cols = row.as_array().unwrap();
                let mut acc = z0[i] as f64;
                for (j, val) in cols.iter().enumerate() {
                    acc += val.as_f64().unwrap() * (z0[j] as f64);
                }
                sum[i] = acc;
            }
            let norm = sum.iter().map(|v| v * v).sum::<f64>().sqrt().max(1e-12);
            sum.into_iter().map(|v| (v / norm) as f32).collect()
        } else {
            assert_eq!(z_rust, z0, "solo drift must be exactly 0.0");
            z0.clone()
        };

        if let Some(raw_vecs) = rec.get("vectors").and_then(|v| v.as_array()) {
            let score_argmax = |z: &[f32]| -> usize {
                let mut best_i = 0usize;
                let mut best_s = f32::NEG_INFINITY;
                for (i, rv) in raw_vecs.iter().enumerate() {
                    let s: f32 = rv
                        .as_array()
                        .unwrap()
                        .iter()
                        .zip(z.iter())
                        .map(|(v, &zi)| (v.as_f64().unwrap() as f32) * zi)
                        .sum();
                    if s > best_s {
                        best_s = s;
                        best_i = i;
                    }
                }
                best_i
            };
            if score_argmax(&z_rust) != score_argmax(&z_golden) {
                flips += 1;
            }
            total += 1;
        }
    }

    (max_w_diff, flips, total)
}

#[test]
fn pure_rust_pinned_python_golden_parity_all_modes() {
    let raw = include_str!("fixtures/python_golden_parity.json");
    let fixture: serde_json::Value = serde_json::from_str(raw).unwrap();
    let tmp = temp_test_dir("golden_all_modes");

    // Reconstruct exact ProjectionHead from pinned safetensors tensors
    let mut tensor_map = BTreeMap::new();
    for (name, obj) in fixture["projection_tensors"].as_object().unwrap() {
        let shape: Vec<usize> = obj["shape"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as usize)
            .collect();
        let data: Vec<f32> = obj["data"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap() as f32)
            .collect();
        tensor_map.insert(name.clone(), TensorData::from_f32(shape, &data).unwrap());
    }
    let proj_path = tmp.join("projection.safetensors");
    SafeTensorsFile::save(&proj_path, &tensor_map).unwrap();
    let parent_head = ProjectionHead::load_safetensors(&proj_path).unwrap();

    let feats: BTreeMap<String, Vec<f32>> = fixture["features"]
        .as_object()
        .unwrap()
        .iter()
        .map(|(k, v)| {
            let vec: Vec<f32> = v
                .as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_f64().unwrap() as f32)
                .collect();
            (k.clone(), vec)
        })
        .collect();
    let decisions: BTreeMap<String, serde_json::Value> = fixture["decisions"]
        .as_object()
        .unwrap()
        .iter()
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect();

    let scenarios = fixture["scenarios"].as_object().unwrap();

    // Scenario A: zero + orth_dw_k=1 + 3-pass IRLS
    let cfg_a = CompileConfig {
        routes: vec!["multi_root".into(), "helper".into()],
        rank: Some(4),
        w_ok: 2.0,
        ridge_lambda: 0.1,
        alpha: 1.0,
        anchor_target: AnchorTarget::Zero,
        orth_dw_k: 1,
        reweight_passes: 3,
        reweight_margin_floor: 0.003,
        reweight_boost: 10.0,
        out_dir: Some(tmp.join("rs_a")),
        ..CompileConfig::default()
    };
    let rs_a = compile_role_residual_head(
        &parent_head,
        &decisions,
        Some(&feats),
        &[],
        None,
        None,
        &cfg_a,
    )
    .unwrap();
    assert_eq!(rs_a.receipt["solo_drift_max_f64"], serde_json::json!(0.0));
    let (w_a, flips_a, tot_a) = compare_dense_and_actions_against_golden(
        &rs_a.head,
        &scenarios["a_zero_orth_irls3"],
        &parent_head,
        &decisions,
        &feats,
    );
    assert!(w_a < 1e-5, "Scenario A max_W_diff={w_a:.3e} >= 1e-5");
    assert_eq!(flips_a, 0, "Scenario A flips={flips_a}/{tot_a}");

    // Scenario B: v_chosen_minus_z0 + binary_self_rollout + 3-pass IRLS
    let cfg_b = CompileConfig {
        routes: vec!["multi_root".into()],
        rank: Some(4),
        w_ok: 2.0,
        ridge_lambda: 0.1,
        alpha: 1.0,
        target_source: TargetSource::BinarySelfRollout,
        anchor_target: AnchorTarget::VChosenMinusZ0,
        orth_dw_k: 0,
        reweight_passes: 3,
        out_dir: Some(tmp.join("rs_b")),
        ..CompileConfig::default()
    };
    let rs_b = compile_role_residual_head(
        &parent_head,
        &decisions,
        Some(&feats),
        &[],
        None,
        None,
        &cfg_b,
    )
    .unwrap();
    assert_eq!(rs_b.receipt["solo_drift_max_f64"], serde_json::json!(0.0));
    let (w_b, flips_b, tot_b) = compare_dense_and_actions_against_golden(
        &rs_b.head,
        &scenarios["b_vchosen_binary_self_rollout"],
        &parent_head,
        &decisions,
        &feats,
    );
    assert!(w_b < 1e-5, "Scenario B max_W_diff={w_b:.3e} >= 1e-5");
    assert_eq!(flips_b, 0, "Scenario B flips={flips_b}/{tot_b}");

    // Scenario C: Gen-2 additive_delta_rank=2 -> rank=6 + orth_dw_k=1 + 3-pass IRLS + ep_norm=sqrt_inv
    let cfg_c = CompileConfig {
        routes: vec!["multi_root".into(), "helper".into()],
        rank: Some(6),
        additive_delta_rank: Some(2),
        w_ok: 1.5,
        ridge_lambda: 0.15,
        alpha: 1.0,
        anchor_target: AnchorTarget::Zero,
        orth_dw_k: 1,
        reweight_passes: 3,
        ep_norm: EpNorm::SqrtInv,
        out_dir: Some(tmp.join("rs_c")),
        ..CompileConfig::default()
    };
    let rs_c = compile_role_residual_head(
        &parent_head,
        &decisions,
        Some(&feats),
        &[],
        None,
        Some(&rs_a.head),
        &cfg_c,
    )
    .unwrap();
    assert_eq!(rs_c.head.rank, 6);
    assert_eq!(rs_c.receipt["solo_drift_max_f64"], serde_json::json!(0.0));
    assert!(rs_c.receipt["sum_truncation_err"].as_f64().unwrap() < 1e-12);
    let (w_c, flips_c, tot_c) = compare_dense_and_actions_against_golden(
        &rs_c.head,
        &scenarios["c_gen2_additive_rank6"],
        &parent_head,
        &decisions,
        &feats,
    );
    assert!(w_c < 1e-5, "Scenario C max_W_diff={w_c:.3e} >= 1e-5");
    assert_eq!(flips_c, 0, "Scenario C flips={flips_c}/{tot_c}");

    // Scenario D: binary_mc + max_frobenius_norm clip
    let cfg_d = CompileConfig {
        routes: vec!["multi_root".into(), "helper".into()],
        rank: Some(4),
        w_ok: 2.0,
        ridge_lambda: 0.1,
        alpha: 1.0,
        target_source: TargetSource::BinaryMc,
        max_frobenius_norm: Some(0.5),
        out_dir: Some(tmp.join("rs_d")),
        ..CompileConfig::default()
    };
    let rs_d = compile_role_residual_head(
        &parent_head,
        &decisions,
        Some(&feats),
        &[],
        None,
        None,
        &cfg_d,
    )
    .unwrap();
    assert_eq!(rs_d.receipt["solo_drift_max_f64"], serde_json::json!(0.0));
    let (w_d, flips_d, tot_d) = compare_dense_and_actions_against_golden(
        &rs_d.head,
        &scenarios["d_binary_mc_frob_clip"],
        &parent_head,
        &decisions,
        &feats,
    );
    assert!(w_d < 1e-5, "Scenario D max_W_diff={w_d:.3e} >= 1e-5");
    assert_eq!(flips_d, 0, "Scenario D flips={flips_d}/{tot_d}");

    // Verify deterministic save/load roundtrip on Scenario C
    let loaded_c = load_compiled_residual(&tmp.join("rs_c"), None)
        .unwrap()
        .unwrap();
    assert_eq!(loaded_c, rs_c.head);

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn pure_rust_real_served_r7_parent_and_train_compile_invariants() {
    let Some(r7_dir) = find_real_r7_dir() else {
        eprintln!("skipping real r7 local fixture test: fixture absent");
        return;
    };
    let tmp = temp_test_dir("real_r7_pure_rust");

    // Load real 512-d parent projection + parent context_residual in pure Rust (verifying SHA-256)
    let (parent_head, _meta) = ProjectionHead::load_dir(&r7_dir.join("parent")).unwrap();
    let parent_res = load_compiled_residual(&r7_dir.join("parent"), None)
        .unwrap()
        .expect("real r7 parent context_residual.safetensors");
    assert_eq!(parent_res.dim, 512);
    assert_eq!(parent_res.rank, 8);
    assert_eq!(parent_res.routes, vec!["multi_root".to_string()]);
    let disk_parent_sha = sha256_file(&r7_dir.join("parent").join(RESIDUAL_WEIGHTS_FILE)).unwrap();
    assert_eq!(residual_state_sha256(&parent_res).unwrap(), disk_parent_sha);

    let actor_lookup = load_actor_lookup(&r7_dir.join("pool").join("pool.jsonl")).unwrap();
    let all_decs: BTreeMap<String, serde_json::Value> =
        serde_json::from_str(&fs::read_to_string(r7_dir.join("all-decisions.json")).unwrap())
            .unwrap();
    let all_feats_st = SafeTensorsFile::load(&r7_dir.join("input-features.safetensors")).unwrap();

    // Select a deterministic 48-decision TRAIN subset (multi failing, multi passing, and solo)
    let mut sub_decs = BTreeMap::new();
    let mut sub_feats = BTreeMap::new();
    let (mut n_fail, mut n_ok, mut n_solo) = (0usize, 0usize, 0usize);
    for (k, rec) in &all_decs {
        let fkey = rec
            .get("input_feature_key")
            .and_then(|v| v.as_str())
            .unwrap_or(k);
        let Some(td) = all_feats_st.tensors.get(fkey) else {
            continue;
        };
        let cond = rec.get("condition").and_then(|v| v.as_str()).unwrap_or("");
        let ok = rec
            .get("episode_all_correct")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let take = if cond == "solo" && n_solo < 8 {
            n_solo += 1;
            true
        } else if cond == "multi" && !ok && n_fail < 20 {
            n_fail += 1;
            true
        } else if cond == "multi" && ok && n_ok < 20 {
            n_ok += 1;
            true
        } else {
            false
        };
        if take {
            sub_decs.insert(k.clone(), rec.clone());
            sub_feats.insert(fkey.to_string(), td.as_f32().unwrap());
        }
        if n_fail >= 20 && n_ok >= 20 && n_solo >= 8 {
            break;
        }
    }

    let cfg_add12 = CompileConfig {
        routes: vec!["multi_root".into()],
        rank: Some(12),
        additive_delta_rank: Some(4),
        w_ok: 1.0,
        ridge_lambda: 0.15,
        alpha: 1.0,
        target_type: TargetType::VMinusVc,
        orth_dw_k: 1,
        reweight_passes: 3,
        reweight_margin_floor: 0.003,
        reweight_boost: 10.0,
        out_dir: Some(tmp.join("rs_r7_add12")),
        ..CompileConfig::default()
    };
    let rs_a = compile_role_residual_head(
        &parent_head,
        &sub_decs,
        Some(&sub_feats),
        &[],
        Some(&actor_lookup),
        Some(&parent_res),
        &cfg_add12,
    )
    .unwrap();
    let rs_b = compile_role_residual_head(
        &parent_head,
        &sub_decs,
        Some(&sub_feats),
        &[],
        Some(&actor_lookup),
        Some(&parent_res),
        &CompileConfig {
            out_dir: Some(tmp.join("rs_r7_add12_b")),
            ..cfg_add12
        },
    )
    .unwrap();
    assert_eq!(rs_a.head.rank, 12);
    assert_eq!(rs_a.receipt["solo_drift_max_f64"], serde_json::json!(0.0));
    assert!(rs_a.receipt["sum_truncation_err"].as_f64().unwrap() < 1e-10);
    assert_eq!(
        rs_a.receipt["residual_sha256"], rs_b.receipt["residual_sha256"],
        "pure-Rust compiler must be bit-for-bit deterministic"
    );

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn compiler_parameter_refusals_and_prior_capture_directory_verification() {
    use rsi_compiler::LinearLayer;

    let head = ProjectionHead {
        inp: LinearLayer {
            out_dim: 4,
            in_dim: 4,
            weight: vec![
                1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
            ],
            bias: Some(vec![0.0; 4]),
        },
        hidden: vec![],
        norms: vec![],
        out: LinearLayer {
            out_dim: 4,
            in_dim: 4,
            weight: vec![
                1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
            ],
            bias: Some(vec![0.0; 4]),
        },
        logit_scale: 1.0,
        sha256: "p_sha_1".into(),
        action_head_sha256: Some("ah_sha_1".into()),
    };

    let mut decs = BTreeMap::new();
    decs.insert(
        "multi/ep0/d0".into(),
        serde_json::json!({
            "split": "train",
            "condition": "multi",
            "episode_uid": "ep0",
            "actor": "worker",
            "episode_all_correct": false,
            "candidates": [{"kind": "wait", "args": {}}, {"kind": "request_information", "args": {}}],
            "vectors": [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]],
            "counterfactual": {"scores": [0.0, 5.0]},
            "packet": {"facts": [{"key": "task.origin", "value": "root"}]},
            "input_feature": [1.0, 0.1, 0.0, 0.0],
        }),
    );

    // 1. anchor_target="v_chosen_minus_z0" with anchor_scope="all_non_target" must refuse
    let bad_anchor = CompileConfig {
        anchor_target: AnchorTarget::VChosenMinusZ0,
        anchor_scope: Some(AnchorScope::AllNonTarget),
        ..CompileConfig::default()
    };
    assert!(matches!(
        compile_role_residual_head(&head, &decs, None, &[], None, None, &bad_anchor),
        Err(CompilerError::Refused(_))
    ));

    // 2. orth_dw_k > 1 must refuse (matches VALID_ORTH_DW_K = (0, 1))
    let bad_orth = CompileConfig {
        orth_dw_k: 2,
        ..CompileConfig::default()
    };
    assert!(matches!(
        compile_role_residual_head(&head, &decs, None, &[], None, None, &bad_orth),
        Err(CompilerError::Refused(_))
    ));

    // 3. additive_delta_rank without parent_residual must refuse
    let bad_add = CompileConfig {
        additive_delta_rank: Some(4),
        ..CompileConfig::default()
    };
    assert!(matches!(
        compile_role_residual_head(&head, &decs, None, &[], None, None, &bad_add),
        Err(CompilerError::Refused(_))
    ));

    // 4. Non-TRAIN split must refuse
    let mut val_decs = decs.clone();
    val_decs.get_mut("multi/ep0/d0").unwrap()["split"] = serde_json::json!("val");
    assert!(matches!(
        compile_role_residual_head(
            &head,
            &val_decs,
            None,
            &[],
            None,
            None,
            &CompileConfig::default()
        ),
        Err(CompilerError::Refused(_))
    ));

    // 5. Directory-based prior_multi_capture verification & tamper refusal
    let tmp = temp_test_dir("prior_dir_verify");
    let decs_path = tmp.join("all-decisions.json");
    let feats_path = tmp.join("input-features.safetensors");
    let pt_path = tmp.join("parent-train.json");
    fs::write(&decs_path, serde_json::to_string_pretty(&decs).unwrap()).unwrap();
    let mut feat_map = BTreeMap::new();
    feat_map.insert(
        "multi/ep0/d0".into(),
        TensorData::from_f32(vec![4], &[1.0, 0.1, 0.0, 0.0]).unwrap(),
    );
    let feats_sha = SafeTensorsFile::save(&feats_path, &feat_map).unwrap();
    fs::write(
        &pt_path,
        serde_json::to_string_pretty(&serde_json::json!({
            "projection_sha256": "p_sha_1",
            "split": "train",
        }))
        .unwrap(),
    )
    .unwrap();
    let decs_sha = sha256_file(&decs_path).unwrap();
    let pt_sha = sha256_file(&pt_path).unwrap();
    fs::write(
        tmp.join("CAPTURE_BINDING.json"),
        serde_json::to_string_pretty(&serde_json::json!({
            "served_head_verified": true,
            "action_head_sha256": "ah_sha_1",
            "action_space_revision": {"head_sha256": "ah_sha_1"},
            "files": {
                "all-decisions.json": decs_sha,
                "input-features.safetensors": feats_sha,
                "parent-train.json": pt_sha,
            },
        }))
        .unwrap(),
    )
    .unwrap();

    let spec = PriorMultiCaptureSpec::Directory {
        path: tmp.clone(),
        name: Some("prior-dir-ok".into()),
        served_head_verified: Some(true),
        parent_projection_sha256: Some("p_sha_1".into()),
        parent_residual_sha256: None,
        action_head_sha256: Some("ah_sha_1".into()),
        all_decisions_sha256: None,
        input_features_sha256: None,
        capture_binding_sha256: None,
        expected_multi_decisions: Some(1),
        expected_counterfactual_decisions: Some(1),
    };
    let verified =
        verify_prior_multi_capture(&spec, Some("p_sha_1"), Some("ah_sha_1"), Some(None), None)
            .unwrap();
    assert_eq!(verified.decisions.len(), 1);
    assert_eq!(
        verified.provenance["served_head_verified"],
        serde_json::json!(true)
    );

    // Wrong parent projection SHA must refuse
    assert!(matches!(
        verify_prior_multi_capture(&spec, Some("wrong_sha"), Some("ah_sha_1"), Some(None), None),
        Err(CompilerError::Refused(_))
    ));

    // Tamper all-decisions.json -> SHA mismatch vs CAPTURE_BINDING must refuse
    fs::write(&decs_path, "{}").unwrap();
    assert!(matches!(
        verify_prior_multi_capture(&spec, Some("p_sha_1"), Some("ah_sha_1"), Some(None), None),
        Err(CompilerError::Refused(_))
    ));

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn route_classification_and_refusal_contracts() {
    let solo_pkt = serde_json::json!({
        "question": "q",
        "facts": [{"key": "task.origin", "value": "root"}],
        "evidence": []
    });
    assert_eq!(
        context_route(
            Some(&serde_json::json!({"actor": "worker", "peers": []})),
            &solo_pkt
        ),
        None
    );
    assert_eq!(context_route(None, &solo_pkt), None);
    assert_eq!(
        decision_route(
            &serde_json::json!({"condition": "solo", "packet": solo_pkt}),
            None
        ),
        None
    );
    assert_eq!(
        decision_route(
            &serde_json::json!({"condition": "multi", "team_size": 1, "packet": solo_pkt}),
            None
        ),
        None
    );
    assert_eq!(
        decision_route(
            &serde_json::json!({"condition": "multi", "actor": "coordinator", "packet": solo_pkt}),
            None
        ),
        Some("coordinator".to_string())
    );
    assert_eq!(
        decision_route(
            &serde_json::json!({"condition": "multi", "actor": "worker", "packet": solo_pkt}),
            None
        ),
        Some("multi_root".to_string())
    );

    // Save/load roundtrip + SHA-256 tamper refusal
    let tmp = temp_test_dir("sha_tamper");
    let mut head = ResidualHead::zeros(8, 2, 20261002, &["multi_root".into()]).unwrap();
    head.a.insert("multi_root".into(), vec![0.25f32; 16]);
    head.b.insert("multi_root".into(), vec![-0.5f32; 16]);
    let saved = save_compiled_residual(&tmp, &head, None).unwrap();
    let loaded = load_compiled_residual(&tmp, Some(&saved.residual_sha256))
        .unwrap()
        .unwrap();
    assert_eq!(loaded, head);

    // Tamper with context_residual.json recorded SHA -> must refuse
    let meta_path = tmp.join(RESIDUAL_META_FILE);
    let mut meta: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(&meta_path).unwrap()).unwrap();
    meta["residual_sha256"] = serde_json::json!("0".repeat(64));
    fs::write(&meta_path, serde_json::to_string_pretty(&meta).unwrap()).unwrap();
    let err = load_compiled_residual(&tmp, None).unwrap_err();
    assert!(matches!(err, CompilerError::Refused(_)));

    // Verify build_bundle_training_metadata
    let rcpt = serde_json::json!({
        "residual_sha256": saved.residual_sha256,
        "generation": 2,
        "routes": ["multi_root"],
        "rank": 12,
        "additive_delta_rank": 4,
        "sum_truncation_err": 1e-13,
        "total_frobenius_norm": 4.2,
        "delta_frobenius_norm": 1.1,
        "solo_drift_max_f64": 0.0,
        "anchor_target": "v_chosen_minus_z0",
        "anchor_scope": "ok_only",
        "binary_target_mode": "self_rollout",
        "pure_binary_env_verifier": true,
    });
    let bm = build_bundle_training_metadata(
        &rcpt,
        Some(&["ep-2".into(), "ep-1".into(), "ep-1".into()]),
        None,
        "plan_abc",
    )
    .unwrap();
    assert_eq!(bm["steps"], serde_json::json!(1));
    assert_eq!(bm["optimizer_updates"], serde_json::json!(0));
    assert_eq!(bm["teacher_calls"], serde_json::json!(0));
    assert_eq!(bm["additive_delta_rank"], serde_json::json!(4));
    assert_eq!(bm["anchor_target"], serde_json::json!("v_chosen_minus_z0"));

    // Verify bundled prior_multi_capture refuses unverified capture and non-train split
    let bad_spec = PriorMultiCaptureSpec::Bundled {
        name: "unverified".into(),
        decisions: BTreeMap::new(),
        input_features: BTreeMap::new(),
        actor_lookup: BTreeMap::new(),
        served_head_verified: false,
        parent_projection_sha256: None,
        parent_residual_sha256: None,
        action_head_sha256: None,
        all_decisions_sha256: None,
        input_features_sha256: None,
        capture_binding_sha256: None,
        capture_binding: None,
        expected_multi_decisions: None,
        expected_counterfactual_decisions: None,
    };
    assert!(matches!(
        verify_prior_multi_capture(&bad_spec, None, None, None, None),
        Err(CompilerError::Refused(_))
    ));

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn associative_residual_163_opt_in_roundtrip_and_semantics() {
    let tmp = temp_test_dir("assoc_163");

    // 1. Default head has associative_residual.enabled == false and omits it from JSON metadata
    let mut head_default = ResidualHead::zeros(6, 2, 20261002, &["multi_root".into()]).unwrap();
    head_default.a.insert("multi_root".into(), vec![0.1f32; 12]);
    head_default.b.insert("multi_root".into(), vec![0.2f32; 12]);
    let saved_def = save_compiled_residual(&tmp.join("def"), &head_default, None).unwrap();
    assert!(saved_def.meta.get("associative_residual").is_none());
    let loaded_def = load_compiled_residual(&tmp.join("def"), None)
        .unwrap()
        .unwrap();
    assert!(!loaded_def.associative_residual.enabled);

    // 2. Opt-in head persists associative_residual config and behaves identically to delta-rule
    let mut head_opt = head_default.clone();
    head_opt.associative_residual = DeltaRuleAssociativeConfig {
        enabled: true,
        gamma: 0.9,
        alpha: 0.5,
        normalize_keys: true,
    };
    let saved_opt = save_compiled_residual(&tmp.join("opt"), &head_opt, None).unwrap();
    assert_eq!(
        saved_opt.meta["associative_residual"]["enabled"],
        serde_json::json!(true)
    );
    let loaded_opt = load_compiled_residual(&tmp.join("opt"), None)
        .unwrap()
        .unwrap();
    assert_eq!(
        loaded_opt.associative_residual,
        head_opt.associative_residual
    );

    // 3. Verify frozen snapshot reads (commit=false) vs commit=true updates
    let mut state = DeltaRuleAssociativeState::zeros(6, 6).unwrap();
    let k1 = [1.0f32, 0.0, 0.0, 0.0, 0.0, 0.0];
    let k2 = [0.0f32, 1.0, 0.0, 0.0, 0.0, 0.0];
    let v1 = [0.0f32, 0.0, 1.0, 0.0, 0.0, 0.0];
    let v1_overwrite = [0.0f32, 0.0, 0.0, 0.0, 0.0, 2.0];
    let v2 = [0.0f32, 0.0, 0.0, 1.0, 0.0, 0.0];

    // Commit k1->v1 and k2->v2
    let _ = loaded_opt
        .forward_with_associative_f32(&k1, Some("multi_root"), Some(&mut state), Some(&v1), true)
        .unwrap();
    let _ = loaded_opt
        .forward_with_associative_f32(&k2, Some("multi_root"), Some(&mut state), Some(&v2), true)
        .unwrap();
    let snap = state.state.clone();

    // Frozen snapshot read (commit=false) does NOT mutate S
    let out_snap1 = loaded_opt
        .forward_with_associative_f32(
            &k1,
            Some("multi_root"),
            Some(&mut state),
            Some(&v1_overwrite),
            false,
        )
        .unwrap();
    let out_snap2 = loaded_opt
        .forward_with_associative_f32(&k1, Some("multi_root"), Some(&mut state), None, false)
        .unwrap();
    assert_eq!(state.state, snap);
    assert_eq!(out_snap1, out_snap2);

    // Commit overwrite on k1 erases old v1 and replaces with v1_overwrite
    let _ = loaded_opt
        .forward_with_associative_f32(
            &k1,
            Some("multi_root"),
            Some(&mut state),
            Some(&v1_overwrite),
            true,
        )
        .unwrap();
    let r1 = state.read_snapshot(&k1, true).unwrap();
    for j in 0..6 {
        assert!((r1[j] - v1_overwrite[j]).abs() < 1e-5);
    }
    // Check dense reconstruction helper sanity
    let w = matmul_f64(
        &head_default.b["multi_root"]
            .iter()
            .map(|&v| v as f64)
            .collect::<Vec<_>>(),
        &head_default.a["multi_root"]
            .iter()
            .map(|&v| v as f64)
            .collect::<Vec<_>>(),
        6,
        2,
        6,
    );
    assert_eq!(w.len(), 36);

    let _ = fs::remove_dir_all(&tmp);
}
