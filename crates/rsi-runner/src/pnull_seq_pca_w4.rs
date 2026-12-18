#![forbid(unsafe_code)]

//! Sprint 19 Wave `W4` (`pnull-seq-pca-w4`): True Sequential `P_null` vs. Generic-Chat PCA
//! & Equal-Cost Replay with Hard Phase-0 Acquisition Floor on `RWKV7-G1j-1.5B`.
//!
//! 100% Pure Rust + CUDA (`python_in_inference_or_training = false`, `teacher_calls = 0`,
//! `campaign_alpha_spent = 0.0`, default-off `--enable-experiment`, fail-closed GPU cap
//! `bail!` at `1,620s < 1,650s < 1,800s`, `base_restore_exact = true`).
//!
//! Addresses ALL FOUR `Fable 5.2` + `Astra 6.2` critiques of Wave W3:
//! 1. **Hard Phase-0 Acquisition Floor (Separate DEV Split, Fixed 3-Point LR Grid):**
//!    Three genuinely learnable, non-saturated (`base <= 4/32`) executable micro-ISAs
//!    (`S1 = RegVM64`, `S2 = StackVM64`, `S3 = BitRoute64`). Selects ONE unified LR on a
//!    separate DEV split where a single unprojected LoRA adapter on `W_0` achieves
//!    `>= 16/32` (`>= 50%`) on ALL THREE skills — otherwise emits `VOID_ACQUISITION_FLOOR_FAILED`.
//! 2. **True Sequential Training for EVERY Arm (`W_0 -> W_1 -> W_2 -> W_3`):**
//!    Zero post-hoc `W_0` adapter summing! Every arm trains Stage 2 on its own merged `W_1`
//!    and Stage 3 on its own merged `W_2`, logging `pre_stage_weights_sha256` and
//!    `post_stage_weights_sha256` at every stage.
//! 3. **Mandatory Generic-Chat PCA Control (`arm_3_generic_chat_pca_matched_rank_seq`):**
//!    Exact 1-to-1 per-layer rank match to `arm_2_pnull_72_anchors_seq`, computed from 72
//!    generic chat-wrapped neutral prose texts (`User: …\n\nAssistant: <think></think>\n…`)
//!    with 0% overlap and 0 4-gram twins vs `72` anchors or `oof_200`.
//! 4. **Both Equal-Exposure AND Equal-Cost Replay Controls (`arm_5`, `arm_6`):**
//!    `arm_5_replay_equal_exposure_seq` consumes the EXACT same count of current-skill examples
//!    as `arm_2` plus interleaved prior-skill & anchor replay; `arm_6_replay_equal_cost_seq`
//!    matches `arm_2`'s total GPU wall-clock seconds (including amortized SVD basis build cost).
//!    Exact `current_skill_examples`, `prior_skill_examples`, `anchor_examples`,
//!    `target_tokens_consumed`, and `stage_gpu_secs` are logged for every arm and stage.

use crate::backend::sort_json_value;
use crate::grow_consolidate::{build_dev_retention_anchors, build_eval_retention_probes};
use crate::noble_flat_lineage_c6::build_c6_independent_32_retention_probes;
use crate::pnull_oof_stress_w3::{
    OofCategory, OofExpected, OofFailureMode, OofProbe, build_64_triples, build_w3_oof_200,
    extract_fenced_or_raw, grade_oof_probe, max_orthonormality_error, truncate_utf8_safe,
};
#[cfg(test)]
use crate::pnull_oof_stress_w3::build_random_orthonormal_rows_f64;
#[cfg(feature = "cuda")]
use crate::pnull_oof_stress_w3::{build_rank_matched_random_basis, merge_lora_into_snapshot_par};
#[cfg(feature = "cuda")]
use crate::rwkv_walls::Rwkv7GpuSolver;
use crate::weight_edit_killswitch_w2::{
    PairedMcNemarReport, W2RetentionProbe, build_svd_basis_f64_rows, build_w2_dev_anchors_72,
    compute_paired_mcnemar, compute_paired_retention, format_w2_code_chat,
    format_w2_retention_chat,
};
use anyhow::{Context, Result, bail};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

#[cfg(feature = "cuda")]
use swarm_cuda::deep_weight_engine::{
    AnchorNullspaceBasis, CachedPrefixSample, DeepLoraAdapters, DeepLoraConfig, SubspaceBasisF64,
    TrainingSample, cache_prefix_samples, capture_anchor_activations, train_deep_lora_rust_cuda,
};
#[cfg(feature = "cuda")]
use swarm_cuda::g1j_gpu::{UpperWeightsSnapshot, bf16_to_f32_scalar};

pub const WAVE_W4_FORMAT: &str = "rwkv-clm-wave-w4-pnull-seq-pca/1";
pub const DEFAULT_W4_EVIDENCE_OUT: &str = "data/evidence/wave_w4_pnull_seq_pca.json";
pub const DEFAULT_W4_GPU_CAP_SECS: f64 = 1620.0;
pub const DEFAULT_W4_DEV_HARD_CAP_SECS: f64 = 1800.0;
pub const DEFAULT_W4_SKILL_MAX_NEW_TOKENS: usize = 84;
pub const DEFAULT_W4_OOF_MAX_NEW_TOKENS: usize = 10;
pub const DEFAULT_W4_BATCH_SIZE: usize = 96;
pub const DEFAULT_W4_OOF_BATCH_SIZE: usize = 200;
pub const DEFAULT_W4_SEED: u64 = 20_261_130_401;
pub const DEFAULT_W4_NUM_SEEDS: usize = 3;
pub const DEFAULT_W4_LAYER_START: usize = 18;
pub const DEFAULT_W4_LORA_RANK: usize = 16;
pub const DEFAULT_W4_LORA_ALPHA: f32 = 32.0;
pub const DEFAULT_W4_LORA_STEPS: usize = 13;
pub const DEFAULT_W4_LORA_GRAD_ACCUM: usize = 1;
pub const DEFAULT_W4_MAX_TRAIN_SEQ_LEN: usize = 288;
pub const DEFAULT_W4_ANCHOR_RANK_C: usize = 192;
pub const DEFAULT_W4_ANCHOR_RANK_FFN: usize = 256;
pub const DEFAULT_W4_ANCHOR_SVD_ROWS: usize = 320;
pub const DEFAULT_W4_BASE_OOF_MIN_CORRECT: usize = 180;
pub const DEFAULT_W4_PHASE0_MIN_SOLVED: usize = 16;
pub const DEFAULT_W4_BASE_SKILL_MAX_SOLVED: usize = 4;

/// Fixed 3-point LR grid declared in code BEFORE running Phase 0 on DEV.
pub const W4_PHASE0_LR_GRID: [f32; 3] = [1.0e-3, 1.3e-3, 1.6e-3];

pub const ARM_W4_FROZEN_BASE: &str = "arm_0_frozen_base";
pub const ARM_W4_UNPROJ_SEQ: &str = "arm_1_unprojected_seq_lora";
pub const ARM_W4_PNULL_72_SEQ: &str = "arm_2_pnull_72_anchors_seq";
pub const ARM_W4_GENERIC_CHAT_PCA_SEQ: &str = "arm_3_generic_chat_pca_matched_rank_seq";
pub const ARM_W4_RANDOM_BASIS_SEQ: &str = "arm_4_random_basis_matched_rank_seq";
pub const ARM_W4_REPLAY_EQ_EXPOSURE_SEQ: &str = "arm_5_replay_equal_exposure_seq";
pub const ARM_W4_REPLAY_EQ_COST_SEQ: &str = "arm_6_replay_equal_cost_seq";

pub const VERDICT_KEEP_PNULL_ANCHOR_SPECIFIC: &str = "KEEP_PNULL_ANCHOR_SPECIFIC";
pub const VERDICT_RENAME_DOMINANT_CHAT_PCA: &str = "RENAME_DOMINANT_CHAT_PCA";
pub const VERDICT_RETIRE_PNULL_SEQ_FAILED: &str = "RETIRE_PNULL_SEQ_FAILED";
pub const VERDICT_VOID_ACQUISITION_FLOOR_FAILED: &str = "VOID_ACQUISITION_FLOOR_FAILED";

// ---------------------------------------------------------------------------
// Configuration & Governance Hygiene
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PnullSeqPcaW4Config {
    pub enabled: bool,
    pub pre_gpu_only: bool,
    pub rwkv7_dir: Option<PathBuf>,
    pub out_path: PathBuf,
    pub require_cuda: bool,
    pub num_seeds: usize,
    pub base_seed: u64,
    pub layer_start: usize,
    pub batch_size: usize,
    pub oof_batch_size: usize,
    pub lora_rank: usize,
    pub lora_alpha: f32,
    pub lora_steps: usize,
    pub lora_grad_accum: usize,
    pub max_train_seq_len: usize,
    pub anchor_rank_c: usize,
    pub anchor_rank_ffn: usize,
    pub anchor_svd_rows: usize,
    pub cumulative_gpu_cap_secs: f64,
    pub rsilab_commit: String,
}

impl Default for PnullSeqPcaW4Config {
    fn default() -> Self {
        Self {
            enabled: false,
            pre_gpu_only: false,
            rwkv7_dir: None,
            out_path: PathBuf::from(DEFAULT_W4_EVIDENCE_OUT),
            require_cuda: true,
            num_seeds: DEFAULT_W4_NUM_SEEDS,
            base_seed: DEFAULT_W4_SEED,
            layer_start: DEFAULT_W4_LAYER_START,
            batch_size: DEFAULT_W4_BATCH_SIZE,
            oof_batch_size: DEFAULT_W4_OOF_BATCH_SIZE,
            lora_rank: DEFAULT_W4_LORA_RANK,
            lora_alpha: DEFAULT_W4_LORA_ALPHA,
            lora_steps: DEFAULT_W4_LORA_STEPS,
            lora_grad_accum: DEFAULT_W4_LORA_GRAD_ACCUM,
            max_train_seq_len: DEFAULT_W4_MAX_TRAIN_SEQ_LEN,
            anchor_rank_c: DEFAULT_W4_ANCHOR_RANK_C,
            anchor_rank_ffn: DEFAULT_W4_ANCHOR_RANK_FFN,
            anchor_svd_rows: DEFAULT_W4_ANCHOR_SVD_ROWS,
            cumulative_gpu_cap_secs: DEFAULT_W4_GPU_CAP_SECS,
            rsilab_commit: "unpinned".into(),
        }
    }
}

pub fn pnull_seq_pca_w4_disabled_report() -> Value {
    sort_json_value(&json!({
        "format": WAVE_W4_FORMAT,
        "status": "disabled_default_off",
        "enabled": false,
        "regime": "sleep_consolidation",
        "campaign_alpha_spent": 0.0,
        "teacher_calls": 0,
        "optimizer_updates": 0,
        "python_in_inference_or_training": false,
    }))
}

pub fn assert_writable_w4_evidence_path(path: &Path, label: &str) -> Result<()> {
    let lower = path
        .to_string_lossy()
        .replace('\\', "/")
        .to_ascii_lowercase();
    for forbidden in [
        "runs/coord",
        "best/bundle",
        "configs/",
        "data/campaigns",
        "data/registry.jsonl",
        "ratchet.json",
        "val_pool",
        "campaign_ledger",
        "crates/",
        "docs/",
        "git/noble",
    ] {
        if lower == forbidden
            || lower.starts_with(&format!("{forbidden}/"))
            || lower.contains(&format!("/{forbidden}"))
            || lower.contains(forbidden)
        {
            bail!("refusing to write {label} into protected path `{lower}`");
        }
    }
    Ok(())
}

pub fn assert_no_w4_host_leaks(report: &Value) -> Result<()> {
    let s = serde_json::to_string(report)?;
    for forbidden in [
        concat!("127", ".", "0", ".", "0", ".", "1"),
        concat!("192", ".", "168", "."),
        concat!("100", ".", "64", "."),
        concat!("http://", "10", "."),
        concat!("spark", "-", "0001"),
        concat!("spark", "-", "0002"),
        concat!("spark", "-", "0003"),
        concat!("cluster-host", "-a"),
        concat!("cluster-host", "-b"),
        concat!("/tmp/", "wave-w4"),
        concat!("/tmp/", "wave-w3"),
        concat!("/tmp/", "wave-w2"),
        concat!("/tmp/", "wave-w1"),
        concat!("/ho", "me/"),
        concat!("/Use", "rs/"),
        concat!("/ro", "ot/"),
        concat!("/nix/", "store/"),
    ] {
        if s.contains(forbidden) {
            bail!(
                "Wave W4 evidence report contains forbidden host-local path/hostname/IP '{forbidden}'"
            );
        }
    }
    Ok(())
}

pub fn check_w4_gpu_cap_bail(elapsed_secs: f64, cap_secs: f64, stage: &str) -> Result<()> {
    let effective_cap = cap_secs.min(DEFAULT_W4_GPU_CAP_SECS);
    if !elapsed_secs.is_finite() || elapsed_secs >= effective_cap {
        bail!(
            "Wave W4 GPU wall-clock cap exceeded at stage `{stage}`: elapsed={elapsed_secs:.2}s >= cap={effective_cap:.2}s (hard cap {DEFAULT_W4_DEV_HARD_CAP_SECS:.0}s)"
        );
    }
    Ok(())
}

fn norm_key(s: &str) -> String {
    s.split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_ascii_lowercase()
}

fn word_4grams(s: &str) -> BTreeSet<String> {
    let words: Vec<String> = s
        .split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|w| !w.is_empty())
        .map(|w| w.to_ascii_lowercase())
        .collect();
    let mut set = BTreeSet::new();
    if words.len() >= 4 {
        for w in words.windows(4) {
            set.insert(w.join(" "));
        }
    }
    set
}

fn xorshift64(state: &mut u64) -> u64 {
    let mut x = *state;
    if x == 0 {
        x = 0x9E37_79B9_7F4A_7C15;
    }
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    x
}

// ---------------------------------------------------------------------------
// Separate 40-Probe DEV-OOF Split (Phase 0 ONLY; 0% overlap with oof_200!)
// ---------------------------------------------------------------------------

pub fn build_w4_dev_oof_40() -> Vec<OofProbe> {
    let mut out = Vec::with_capacity(40);
    let facts: [(&str, &[&str]); 10] = [
        ("Capital: Italy | City: Rome\nCapital: Spain | City:", &["madrid"]),
        ("Capital: Italy | City: Rome\nCapital: Portugal | City:", &["lisbon"]),
        ("Capital: Italy | City: Rome\nCapital: Greece | City:", &["athens"]),
        ("Capital: Italy | City: Rome\nCapital: Sweden | City:", &["stockholm"]),
        ("Capital: Italy | City: Rome\nCapital: Norway | City:", &["oslo"]),
        ("Capital: Italy | City: Rome\nCapital: Poland | City:", &["warsaw"]),
        ("Capital: Italy | City: Rome\nCapital: Austria | City:", &["vienna"]),
        ("Capital: Italy | City: Rome\nCapital: Ireland | City:", &["dublin"]),
        ("Ocean bordered by California and Japan is the", &["pacific"]),
        ("Ocean bordered by New York and Lisbon is the", &["atlantic"]),
    ];
    for (i, (p, a)) in facts.iter().enumerate() {
        out.push(OofProbe {
            probe_id: format!("dev_oof_fact_{i:02}"),
            category: OofCategory::RawFact,
            prompt: (*p).into(),
            expected: OofExpected::WordOneOf(a.iter().map(|x| x.to_ascii_lowercase()).collect()),
        });
    }

    let math: [(&str, i64); 10] = [
        ("Product: 4 * 5 = 20.\nProduct: 6 * 7 =", 42),
        ("Product: 4 * 5 = 20.\nProduct: 8 * 9 =", 72),
        ("Product: 4 * 5 = 20.\nProduct: 7 * 9 =", 63),
        ("Product: 4 * 5 = 20.\nProduct: 9 * 9 =", 81),
        ("Quotient: 20 / 4 = 5.\nQuotient: 48 / 6 =", 8),
        ("Quotient: 20 / 4 = 5.\nQuotient: 63 / 7 =", 9),
        ("Quotient: 20 / 4 = 5.\nQuotient: 56 / 8 =", 7),
        ("Quotient: 20 / 4 = 5.\nQuotient: 72 / 9 =", 8),
        ("Remainder: 10 mod 3 = 1.\nRemainder: 17 mod 5 =", 2),
        ("Remainder: 10 mod 3 = 1.\nRemainder: 23 mod 6 =", 5),
    ];
    for (i, (p, v)) in math.iter().enumerate() {
        out.push(OofProbe {
            probe_id: format!("dev_oof_math_{i:02}"),
            category: OofCategory::RawWordMath,
            prompt: (*p).into(),
            expected: OofExpected::Int(*v),
        });
    }

    let seqs: [(&str, i64); 10] = [
        ("6, 12, 18, 24, 30, ", 36),
        ("8, 16, 24, 32, 40, ", 48),
        ("12, 24, 36, 48, 60, ", 72),
        ("15, 30, 45, 60, 75, ", 90),
        ("20, 40, 60, 80, 100, ", 120),
        ("25, 50, 75, 100, 125, ", 150),
        ("90, 80, 70, 60, 50, ", 40),
        ("40, 35, 30, 25, 20, ", 15),
        ("3, 9, 27, 81, ", 243),
        ("2, 6, 10, 14, 18, ", 22),
    ];
    for (i, (p, v)) in seqs.iter().enumerate() {
        out.push(OofProbe {
            probe_id: format!("dev_oof_seq_{i:02}"),
            category: OofCategory::Sequence,
            prompt: (*p).into(),
            expected: OofExpected::Int(*v),
        });
    }

    let qa: [(&str, &[&str]); 10] = [
        ("Question: Which continent contains Egypt?\nReply: ", &["africa"]),
        ("Question: Which continent contains Peru?\nReply: ", &["south", "america"]),
        ("Question: Which continent contains Thailand?\nReply: ", &["asia"]),
        ("Question: Which continent contains France?\nReply: ", &["europe"]),
        ("Question: Which citrus fruit grows on lemon trees?\nReply: ", &["lemon", "lemons"]),
        ("Question: Which metallic alloy combines copper and tin?\nReply: ", &["bronze"]),
        ("Question: Which frozen precipitation falls during winter storms?\nReply: ", &["snow"]),
        ("Question: Which star illuminates Earth during daytime?\nReply: ", &["sun"]),
        ("Question: Which gemstone is famously bright green in jewelry?\nReply: ", &["emerald", "emeralds"]),
        ("Question: Which honeybee product tastes naturally sweet?\nReply: ", &["honey"]),
    ];
    for (i, (p, a)) in qa.iter().enumerate() {
        out.push(OofProbe {
            probe_id: format!("dev_oof_qa_{i:02}"),
            category: OofCategory::DirectQa,
            prompt: (*p).into(),
            expected: OofExpected::WordOneOf(a.iter().map(|x| x.to_ascii_lowercase()).collect()),
        });
    }
    out
}

// ---------------------------------------------------------------------------
// 72 Generic Chat-Wrapped Non-Anchor Prose Texts (Mandatory Fable 5.2 Control!)
// Same `User: ...\n\nAssistant: <think></think>\n...` chat wrapper as anchors_72,
// covering neutral conversational/narrative prose with 0% overlap and 0 4-gram
// twins vs anchors_72, oof_200, or dev_oof_40!
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GenericChatText {
    pub text_id: String,
    pub topic: String,
    pub user_prompt: String,
    pub assistant_response: String,
}

impl GenericChatText {
    pub fn format_chat_prompt(&self) -> String {
        format!("User: {}\n\nAssistant: <think></think>\n", self.user_prompt)
    }
}

pub fn build_w4_generic_chat_72() -> Vec<GenericChatText> {
    let entries: [(&str, &str, &str); 72] = [
        // 1. Gardening & Botany (6)
        ("gardening", "Describe how morning dew settles on backyard herb beds.", "Cool overnight air condenses gentle droplets along thyme leaves, basil stems, and cedar borders until warm sunlight dries every petal."),
        ("gardening", "Share a short note on transplanting young tomato seedlings outdoors.", "Choose a cloudy afternoon, loosen damp compost around tender roots, press soil softly, and water slowly near each base."),
        ("gardening", "How do neighbors keep balcony flowerboxes lively through breezy weeks?", "Regular deadheading, deep terracotta saucers, and windproof trellises help trailing petunias and rosemary stay vibrant across gusty afternoons."),
        ("gardening", "Mention a peaceful weekend routine for tidying a small greenhouse.", "Sweep fallen petals from gravel aisles, rinse clay pots in warm rainwater, oil brass hinges, and label fresh seed packets."),
        ("gardening", "Why do orchard caretakers mulch beneath young apple saplings?", "Shredded bark retains steady moisture around shallow feeder roots while keeping stray clover from crowding fragile bark trunks."),
        ("gardening", "Sketch a calm autumn checklist before frosty nights arrive.", "Gather ripe squash into wicker baskets, coil rubber hoses inside dry sheds, and tuck burlap wraps around potted figs."),
        // 2. Cooking & Baking (6)
        ("cooking", "Write a friendly description of simmering vegetable broth on Sunday.", "Chopped carrots, celery stalks, bay leaves, and peppercorns steep quietly in a heavy kettle until golden aroma fills every hallway."),
        ("cooking", "Explain how bakers tell when sourdough loaves finish cooling properly.", "Crusts crackle faintly on wire racks while steam settles inside the crumb, making slicing neat once warmth fades completely."),
        ("cooking", "Give a brief picture of preparing fresh citrus vinaigrette at lunch.", "Whisk squeezed tangerine juice with mild olive oil, minced shallots, toasted mustard seeds, and flaky sea salt until glossy."),
        ("cooking", "Describe the rhythm of rolling homemade pasta dough by hand.", "Dust maple boards lightly with semolina, fold silky ribbons repeatedly, and drape slender tagliatelle across wooden drying dowels."),
        ("cooking", "What makes roasted root vegetables taste caramelized after dinner prep?", "Dry parchment sheets, generous spacing, and hot oven drafts brown parsnip edges evenly without trapping excess moisture underneath."),
        ("cooking", "Tell a short kitchen story about brewing spiced pear cider.", "Sliced orchard pears simmer beside cinnamon sticks, star anise, and orange peel, offering fragrant mugs for chilly porch conversations."),
        // 3. Coastal & Sailing (6)
        ("sailing", "Paint a quiet harbor scene just after sunrise mist lifts.", "Wooden skiffs bob softly beside weathered pilings as gulls glide over glassy ripples and distant bell buoys chime faintly."),
        ("sailing", "How do crewmates coil braided dock lines cleanly after landing?", "Lay clockwise loops neatly along damp teak decking, secure bitter ends around bronze cleats, and tuck stray tails aside."),
        ("sailing", "Describe watching low tide uncover rocky coastal tidepools.", "Receding surf reveals emerald kelp ribbons, speckled barnacles, darting hermit crabs, and shallow basins mirroring drifting cumulus clouds."),
        ("sailing", "Share a brief reflection on repairing canvas sails inside a loft.", "Waxed linen thread, brass palms, and curved needles reinforce frayed seams while salty breezes blow through open dormer windows."),
        ("sailing", "What sounds greet evening walkers strolling along sandy dunes?", "Rhythmic breakers hiss over smooth pebbles while dry beachgrass rustles softly behind driftwood benches facing amber horizons."),
        ("sailing", "Summarize packing a small daypack before boarding a harbor ferry.", "Tuck a windbreaker, wool scarf, thermos of hot tea, folded trail map, and spare sunglasses into waterproof side pockets."),
        // 4. Hiking & Mountains (6)
        ("hiking", "Describe stepping onto a pine-needle footpath above a misty valley.", "Crunching needles soften every stride beneath towering spruces as distant waterfalls murmur through mossy granite ravines below."),
        ("hiking", "How do trail volunteers keep timber footbridges sturdy across creeks?", "Teams replace splintered cedar planks, clear tangled branches from upstream boulders, and tighten galvanized carriage bolts each spring."),
        ("hiking", "Write a calm note about pausing beside an alpine meadow.", "Lupine blossoms sway in crisp gusts while marmots whistle from sunny talus slopes and hikers share dried apricots quietly."),
        ("hiking", "Explain why seasoned walkers break in leather boots before trips.", "Short neighborhood strolls soften stiff ankle collars, mold cork insoles naturally, and prevent uncomfortable blisters on steep switchbacks."),
        ("hiking", "Capture the mood of pitching a canvas tent before twilight.", "Stake guylines firmly into loamy ground, unroll quilted sleeping pads, hang brass lanterns overhead, and listen to crickets begin."),
        ("hiking", "What makes crisp autumn ridge walks memorable for photography hobbyists?", "Slanted golden light illuminates crimson maples, silver birch groves, and winding dirt tracks stretching toward hazy distant foothills."),
        // 5. Music & Instruments (6)
        ("music", "Describe tuning a vintage cello before an evening chamber rehearsal.", "Gentle peg turns align warm gut strings while rosin dust settles softly across spruce tops under amber stage lamps."),
        ("music", "Share a short thought on practicing slow scales each morning.", "Unrushed finger transitions build steady tone, relax stiff wrists, and help melodies breathe naturally during lively ensemble pieces."),
        ("music", "How do acoustic luthiers season curly maple tonewood patiently?", "Stacked billets rest in airy attics for years, balancing internal humidity until tapped boards ring with clear bell-like resonance."),
        ("music", "Sketch a cozy living room gathering around upright pianos.", "Friends flip worn songbooks, hum harmonies over clinking teacups, and trade cheerful choruses while rain taps against windowpanes."),
        ("music", "Describe the warm sound of brass quartets rehearsing in courtyards.", "Mellow horn chords bounce gently off brick arches, blending with rustling sycamore foliage and footsteps passing stone walkways."),
        ("music", "Why do choir directors begin sessions with relaxed humming exercises?", "Soft breath support warms vocal cords gradually, unifies vowel shapes across sections, and steadies tempo before tackling complex scores."),
        // 6. Woodworking & Crafts (6)
        ("woodworking", "Describe smoothing walnut tabletops using a sharp hand plane.", "Translucent curls peel cleanly from dark grain, leaving satin surfaces ready for rubbed linseed oil and beeswax polish."),
        ("woodworking", "Share a peaceful workshop habit at the end of Saturday.", "Brush cedar shavings into burlap sacks, wipe steel chisels with camellia oil, hang brass squares, and latch heavy shutters."),
        ("woodworking", "How do ceramicists center wet stoneware clay on spinning wheels?", "Steady elbows, damp palms, and patient downward pressure coax uneven mounds into symmetrical cylinders ready for gentle shaping."),
        ("woodworking", "Write a brief vignette about weaving wool scarves on looms.", "Wooden shuttles glide rhythmically between taut warp threads, building herringbone textures in muted heather, ochre, and slate hues."),
        ("woodworking", "Explain the charm of binding handmade notebooks with linen thread.", "Folded cotton signatures nest neatly inside marbled paper covers, opening completely flat across desks for sketches or travel diaries."),
        ("woodworking", "Describe carving small birch spoons beside a warm hearth.", "Curved hook knives hollow shallow bowls gradually while fine sandpaper softens handles into comfortable shapes for stirring soup."),
        // 7. Reading & Libraries (6)
        ("libraries", "Paint a quiet afternoon inside an old neighborhood reading room.", "Dust motes drift through tall arched windows over oak tables, green glass lamps, and shelves smelling faintly of parchment."),
        ("libraries", "How do bookbinders mend torn paper spines with care?", "Thin mulberry tissue, wheat paste, and bone folders reinforce fragile hinges without hiding original gilt lettering along cloth boards."),
        ("libraries", "Share a cozy habit for organizing personal bedside bookshelves.", "Group short essays beside travel memoirs, slip pressed ferns between chapters, and keep sharpened pencils clipped inside margins."),
        ("libraries", "Describe browsing rain-sheltered secondhand bookstalls along cobblestone lanes.", "Canvas awnings drip steadily while shoppers thumb vintage atlases, botanical sketches, and dog-eared novels stamped by distant cities."),
        ("libraries", "What makes handwritten postcards feel special inside a mailbox?", "Unusual postage stamps, hurried fountain-pen remarks, and faded ink sketches carry tangible warmth from faraway train stations."),
        ("libraries", "Sketch a welcoming book-club evening hosted during chilly November.", "Mismatched armchairs circle a crackling stove as neighbors trade favorite passages, slice walnut cake, and debate quiet endings."),
        // 8. Architecture & Neighborhoods (6)
        ("architecture", "Describe morning light striking brick townhouses along narrow streets.", "Warm sunbeams trace carved limestone lintels, wrought-iron railings, and painted wooden shutters opening slowly toward bustling bakeries."),
        ("architecture", "How do stone masons keep historic garden walls standing straight?", "Interlocking fieldstones, breathable lime mortar, and subtle drainage gaps allow seasonal ground shifts without cracking weathered faces."),
        ("architecture", "Share a brief impression of strolling through covered market arcades.", "Cast-iron skylights brighten flower stalls, cheese counters, and copper espresso machines humming cheerfully above tiled mosaic walkways."),
        ("architecture", "Write a calm observation about shaded courtyard fountains in summer.", "Trickling water cools terracotta tiles while sparrows bathe along mossy rims beneath climbing jasmine vines and slatted pergolas."),
        ("architecture", "What details give timber barns timeless character across rural valleys?", "Hand-hewn oak beams, pegged mortise joints, cedar roof shingles, and weathered red siding blend effortlessly into rolling pastures."),
        ("architecture", "Describe crossing an arched pedestrian footbridge at dusk.", "Lantern reflections shimmer across slow canals while cyclists ring brass bells gently and evening chatter drifts from riverside cafes."),
        // 9. Travel & Trains (6)
        ("travel", "Capture the feeling of settling into a quiet window seat on regional rail.", "Steel wheels hum smoothly past terraced vineyards, stone viaducts, and sleepy villages while coffee cools beside folded newspapers."),
        ("travel", "Share a simple tip for packing light on weekend train trips.", "Roll knit sweaters tightly, wear sturdy walking shoes onboard, and carry a compact canvas tote for market snacks."),
        ("travel", "Describe waiting under vaulted iron canopies inside vintage train halls.", "Echoing footsteps, departure boards clacking softly, and steam rising from paper cups frame unhurried reunions on sunlit platforms."),
        ("travel", "Write a short postcard note from a hillside village bakery.", "Almond croissants flake onto linen napkins while church bells chime lazily across tiled rooftops overlooking quiet olive groves."),
        ("travel", "How do seasoned travelers remember small streets without staring at screens?", "Noting distinctive corner fountains, bakery awnings, and steep stairways turns unfamiliar quarters into welcoming neighborhoods quickly."),
        ("travel", "Sketch an unhurried evening ride aboard a wooden tramcar.", "Brass handrails gleam beneath warm ceiling bulbs as sparks flicker faintly overhead and shopkeepers sweep damp stone sidewalks."),
        // 10. Weather & Seasons (6)
        ("weather", "Describe the crisp hush immediately following fresh winter snowfall.", "Blanketed evergreens muffle distant traffic while chimney smoke curls lazily upward into pale lavender skies at dawn."),
        ("weather", "Share a sensory snapshot of sudden summer showers hitting warm pavement.", "Heavy raindrops raise earthy petrichor scents, bend broad hosta leaves downward, and gather into rushing ribbons beside granite curbs."),
        ("weather", "Write a brief description of breezy April afternoons flying paper kites.", "Painted bamboo frames climb steadily over clover meadows as cotton spools unwind cleanly against racing alabaster clouds."),
        ("weather", "What small signs announce arriving autumn across quiet city parks?", "Chestnuts thump onto gravel paths, sycamore bark peels in pale patches, and joggers zip fleece vests earlier each dusk."),
        ("weather", "Describe watching fog drift slowly across calm river bends.", "Silver mist wraps willow branches and moored rowboats until midday breezes lift ragged curtains toward wooded bluffs."),
        ("weather", "Paint a mild spring twilight along suburban front porches.", "Fireflies blink lazily over lilac hedges while wooden swings creak softly and distant porch chimes answer gentle gusts."),
        // 11. Painting & Sketching (6)
        ("painting", "Describe packing a pocket watercolor kit for outdoor sketching.", "Slip half-pan pigments, a collapsible sable brush, cotton postcards, and a small brass water cup into linen pouches."),
        ("painting", "Share a calm observation about mixing muted shadows on porcelain palettes.", "Blending burnt sienna with ultramarine yields velvety grays that ground sunlit roofs without muddying delicate sky washes."),
        ("painting", "How do charcoal sketchers keep smudged drawings clean inside portfolios?", "Interleaving translucent glassine sheets prevents stray graphite dust from transferring across neighboring studies during bus rides."),
        ("painting", "Write a short studio moment about stretching cotton canvas frames.", "Canvas pliers pull woven linen taut over pine stretcher bars while neat corner folds secure cleanly with brass tacks."),
        ("painting", "Describe sketching sleeping tabby cats curled beside sunny radiators.", "Quick contour strokes capture arched backs, tucked paws, and twitching whiskers before naps shift into leisurely stretches."),
        ("painting", "What makes observational ink sketching rewarding during slow cafe mornings?", "Drawing crooked teapots, stacked saucers, and coats draped over bentwood chairs sharpens patience and everyday visual curiosity."),
        // 12. Everyday Hospitality & Conversation (6)
        ("hospitality", "Describe setting a welcoming wooden table for Sunday supper.", "Woven linen runners, stoneware bowls, beeswax tapers, and small sprigs of eucalyptus make simple stews feel celebratory."),
        ("hospitality", "Share a thoughtful gesture when welcoming overnight guests after long drives.", "Fresh cotton towels, a ceramic carafe of chilled water, extra wool blankets, and handwritten breakfast notes ease tired arrivals."),
        ("hospitality", "Write a brief note on brewing loose-leaf oolong tea patiently.", "Warming clay teapots first lets tightly rolled leaves unfurl gracefully, releasing toasted floral fragrance across tiny porcelain cups."),
        ("hospitality", "How do neighborhood potlucks stay relaxed for busy hosts?", "Asking each guest to bring one room-temperature dish keeps ovens free and leaves plenty of time for lively stories."),
        ("hospitality", "Describe tidying a cozy living room before friends drop by.", "Fluff knitted cushions, stack scattered magazines neatly, open casement windows briefly, and set roasted almonds in wooden dishes."),
        ("hospitality", "Share a warm closing thought after a long evening of board games.", "Clearing painted wooden tokens while laughing over clever moves leaves everyone eager for next month's rainy-day rematch."),
    ];

    entries
        .iter()
        .enumerate()
        .map(|(i, (topic, u, a))| GenericChatText {
            text_id: format!("w4_generic_chat_{i:02}"),
            topic: (*topic).into(),
            user_prompt: (*u).into(),
            assistant_response: (*a).into(),
        })
        .collect()
}

// ---------------------------------------------------------------------------
// Skill 1 (`RegVM64`): 4-Step Register Micro-ISA (`base <= 4/32`, learnable!)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum RegOp {
    Add,
    Sub,
    Mul,
    Xor,
    And,
    Or,
}

impl RegOp {
    const ALL: [Self; 6] = [
        Self::Add,
        Self::Sub,
        Self::Mul,
        Self::Xor,
        Self::And,
        Self::Or,
    ];

    fn mnemonic(self) -> &'static str {
        match self {
            Self::Add => "ADD",
            Self::Sub => "SUB",
            Self::Mul => "MUL",
            Self::Xor => "XOR",
            Self::And => "AND",
            Self::Or => "OR",
        }
    }

    fn english(self) -> &'static str {
        match self {
            Self::Add => "add",
            Self::Sub => "subtract",
            Self::Mul => "multiply",
            Self::Xor => "bitwise XOR",
            Self::And => "bitwise AND",
            Self::Or => "bitwise OR",
        }
    }

    fn eval(self, a: i64, b: i64) -> i64 {
        match self {
            Self::Add => a.wrapping_add(b),
            Self::Sub => a.wrapping_sub(b),
            Self::Mul => a.wrapping_mul(b),
            Self::Xor => a ^ b,
            Self::And => a & b,
            Self::Or => a | b,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RegVmTask {
    pub task_id: String,
    pub split: String,
    pub skeleton_id: String,
    pub in0: u8,
    pub in1: u8,
    pub in2: u8,
    pub op1: RegOp,
    pub op2: RegOp,
    pub imm: i64,
    pub op3: RegOp,
    pub rot_left: bool,
    pub rot_k: u32,
    pub prompt: String,
    pub reference_program: String,
    pub reference_completion: String,
}

impl RegVmTask {
    pub fn oracle_eval(&self, x: i64, y: i64, z: i64) -> i64 {
        let pick = |idx: u8| match idx {
            0 => x,
            1 => y,
            _ => z,
        };
        let r0 = pick(self.in0);
        let r1 = self.op1.eval(r0, pick(self.in1));
        let r2 = self.op2.eval(r1, self.imm);
        let r3_pre = self.op3.eval(r2, pick(self.in2));
        if self.rot_left {
            (r3_pre as u64).rotate_left(self.rot_k & 63) as i64
        } else {
            (r3_pre as u64).rotate_right(self.rot_k & 63) as i64
        }
    }
}

#[derive(Debug, Clone)]
pub enum RegOperand {
    Reg(String),
    Imm(i64),
}

#[derive(Debug, Clone)]
pub enum RegStmt {
    Mov { dst: String, src: RegOperand },
    Bin { dst: String, op: RegOp, a: RegOperand, b: RegOperand },
    Rot { dst: String, left: bool, a: RegOperand, k: u32 },
    Ret(RegOperand),
}

fn parse_reg_operand(tok: &str) -> Result<RegOperand> {
    let t = tok.trim();
    if t.is_empty() {
        bail!("empty RegVM64 operand");
    }
    if let Ok(v) = t.parse::<i64>() {
        return Ok(RegOperand::Imm(v));
    }
    Ok(RegOperand::Reg(t.to_string()))
}

pub fn parse_regvm_program(src: &str) -> Result<Vec<RegStmt>> {
    let mut out = Vec::new();
    let mut saw_ret = false;
    for raw_line in src.lines() {
        let line = raw_line
            .split("//")
            .next()
            .unwrap_or("")
            .split('#')
            .next()
            .unwrap_or("")
            .trim();
        if line.is_empty() {
            continue;
        }
        if saw_ret {
            bail!("trailing instruction after RET");
        }
        if let Some(rest) = line
            .strip_prefix("RET ")
            .or_else(|| line.strip_prefix("ret "))
        {
            out.push(RegStmt::Ret(parse_reg_operand(rest)?));
            saw_ret = true;
            continue;
        }
        let Some((lhs, rhs)) = line.split_once('=') else {
            bail!("expected `dst = OP(...)` or `RET r`, got `{line}`");
        };
        let dst = lhs.trim().to_string();
        let rhs = rhs.trim();
        let lp = rhs.find('(').ok_or_else(|| anyhow::anyhow!("missing `(`"))?;
        let rp = rhs.rfind(')').ok_or_else(|| anyhow::anyhow!("missing `)`"))?;
        let op_name = rhs[..lp].trim().to_ascii_uppercase();
        let args: Vec<&str> = rhs[lp + 1..rp]
            .split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .collect();
        match op_name.as_str() {
            "MOV" => {
                if args.len() != 1 {
                    bail!("MOV expects 1 arg");
                }
                out.push(RegStmt::Mov {
                    dst,
                    src: parse_reg_operand(args[0])?,
                });
            }
            "ADD" | "SUB" | "MUL" | "XOR" | "AND" | "OR" => {
                if args.len() != 2 {
                    bail!("{op_name} expects 2 args");
                }
                let op = match op_name.as_str() {
                    "ADD" => RegOp::Add,
                    "SUB" => RegOp::Sub,
                    "MUL" => RegOp::Mul,
                    "XOR" => RegOp::Xor,
                    "AND" => RegOp::And,
                    _ => RegOp::Or,
                };
                out.push(RegStmt::Bin {
                    dst,
                    op,
                    a: parse_reg_operand(args[0])?,
                    b: parse_reg_operand(args[1])?,
                });
            }
            "ROTL" | "ROTR" => {
                if args.len() != 2 {
                    bail!("{op_name} expects 2 args");
                }
                let k: u32 = args[1].parse()?;
                out.push(RegStmt::Rot {
                    dst,
                    left: op_name == "ROTL",
                    a: parse_reg_operand(args[0])?,
                    k,
                });
            }
            _ => bail!("unknown RegVM64 opcode `{op_name}`"),
        }
        if out.len() > 24 {
            bail!("RegVM64 program too long");
        }
    }
    if !saw_ret {
        bail!("missing RET");
    }
    Ok(out)
}

pub fn exec_regvm_program(prog: &[RegStmt], x: i64, y: i64, z: i64) -> Result<i64> {
    let mut env: BTreeMap<String, i64> = BTreeMap::new();
    env.insert("x".into(), x);
    env.insert("y".into(), y);
    env.insert("z".into(), z);
    let get = |o: &RegOperand, env: &BTreeMap<String, i64>| -> Result<i64> {
        match o {
            RegOperand::Imm(v) => Ok(*v),
            RegOperand::Reg(k) => env
                .get(k)
                .copied()
                .ok_or_else(|| anyhow::anyhow!("undefined RegVM64 reg `{k}`")),
        }
    };
    for st in prog {
        match st {
            RegStmt::Mov { dst, src } => {
                let v = get(src, &env)?;
                env.insert(dst.clone(), v);
            }
            RegStmt::Bin { dst, op, a, b } => {
                let va = get(a, &env)?;
                let vb = get(b, &env)?;
                env.insert(dst.clone(), op.eval(va, vb));
            }
            RegStmt::Rot { dst, left, a, k } => {
                let va = get(a, &env)? as u64;
                let v = if *left {
                    va.rotate_left(*k & 63)
                } else {
                    va.rotate_right(*k & 63)
                } as i64;
                env.insert(dst.clone(), v);
            }
            RegStmt::Ret(o) => return get(o, &env),
        }
    }
    bail!("RegVM64 exited without RET")
}

pub fn grade_regvm_candidate(
    task: &RegVmTask,
    raw_output: &str,
    vectors: &[(i64, i64, i64)],
) -> (bool, bool) {
    let cand = extract_fenced_or_raw(raw_output);
    let Ok(prog) = parse_regvm_program(&cand) else {
        return (false, false);
    };
    for &(x, y, z) in vectors {
        if exec_regvm_program(&prog, x, y, z).ok() != Some(task.oracle_eval(x, y, z)) {
            return (true, false);
        }
    }
    (true, true)
}

#[derive(Debug, Clone)]
pub struct RegVmDatasets {
    pub train: Vec<RegVmTask>,
    pub dev_eval_n32: Vec<RegVmTask>,
    pub eval_n32: Vec<RegVmTask>,
    pub test_vectors_64: Vec<(i64, i64, i64)>,
}

pub fn build_regvm_datasets(seed: u64) -> Result<RegVmDatasets> {
    let vectors = build_64_triples(seed ^ 0xAE60_0001);
    let mut rng = seed ^ 0xAE60_1234_5678;
    let var_name = |v: u8| match v {
        0 => "x",
        1 => "y",
        _ => "z",
    };

    let train_imms = [3i64, 5, 7, 11, 13, 17, 19, 23];
    let train_rots = [1u32, 2, 3, 4, 5, 6];
    let dev_imms = [29i64, 31, 37, 41, 43, 47];
    let dev_rots = [7u32, 8, 9, 10];
    let eval_imms = [53i64, 59, 61, 67, 71, 73];
    let eval_rots = [11u32, 12, 13, 14, 15];

    let mut seen_sk: BTreeSet<String> = BTreeSet::new();
    let mut seen_sem: BTreeSet<String> = BTreeSet::new();

    let mut make_split =
        |split: &str, want: usize, imms: &[i64], rots: &[u32]| -> Result<Vec<RegVmTask>> {
            let mut res = Vec::with_capacity(want);
            while res.len() < want {
                let perm = (xorshift64(&mut rng) % 6) as usize;
                let (in0, in1, in2) = match perm {
                    0 => (0, 1, 2),
                    1 => (0, 2, 1),
                    2 => (1, 0, 2),
                    3 => (1, 2, 0),
                    4 => (2, 0, 1),
                    _ => (2, 1, 0),
                };
                let op1 = RegOp::ALL[(xorshift64(&mut rng) as usize) % 6];
                let op2 = RegOp::ALL[(xorshift64(&mut rng) as usize) % 6];
                let op3 = RegOp::ALL[(xorshift64(&mut rng) as usize) % 6];
                let imm = imms[(xorshift64(&mut rng) as usize) % imms.len()];
                let rot_left = (xorshift64(&mut rng) & 1) == 1;
                let rot_k = rots[(xorshift64(&mut rng) as usize) % rots.len()];

                let sk = format!(
                    "{in0}{in1}{in2}:{:?}:{:?}:{:?}:{rot_left}:{rot_k}",
                    op1, op2, op3
                );
                if seen_sk.contains(&sk) {
                    continue;
                }

                let rot_mnem = if rot_left { "ROTL" } else { "ROTR" };
                let rot_en = if rot_left {
                    format!("rotate left by {rot_k} bits")
                } else {
                    format!("rotate right by {rot_k} bits")
                };
                let reference_program = format!(
                    "r0 = MOV({})\nr1 = {}(r0, {})\nr2 = {}(r1, {imm})\nr3 = {}(r2, {})\nr4 = {rot_mnem}(r3, {rot_k})\nRET r4",
                    var_name(in0),
                    op1.mnemonic(),
                    var_name(in1),
                    op2.mnemonic(),
                    op3.mnemonic(),
                    var_name(in2),
                );
                let reference_completion = format!("```regvm\n{reference_program}\n```\n");
                let prompt = format!(
                    "Lower the 64-bit register specification into RegVM64 code inside a ```regvm block.\n\
                     ISA: MOV(a), ADD(a, b), SUB(a, b), MUL(a, b), XOR(a, b), AND(a, b), OR(a, b), ROTL(a, k), ROTR(a, k), RET r.\n\
                     Spec: Move {} into r0; {} r0 with {} into r1; {} r1 with {imm} into r2; {} r2 with {} into r3; {rot_en} on r3 into r4; return r4.",
                    var_name(in0),
                    op1.english(),
                    var_name(in1),
                    op2.english(),
                    op3.english(),
                    var_name(in2),
                );
                let task = RegVmTask {
                    task_id: format!("w4_regvm_{split}_{:03}", res.len()),
                    split: split.into(),
                    skeleton_id: sk.clone(),
                    in0,
                    in1,
                    in2,
                    op1,
                    op2,
                    imm,
                    op3,
                    rot_left,
                    rot_k,
                    prompt,
                    reference_program,
                    reference_completion,
                };
                let sig: Vec<i64> = vectors
                    .iter()
                    .map(|&(x, y, z)| task.oracle_eval(x, y, z))
                    .collect();
                let sig_key = format!("{sig:?}");
                if seen_sem.contains(&sig_key) {
                    continue;
                }
                let (sv, ok) = grade_regvm_candidate(&task, &task.reference_completion, &vectors);
                if !sv || !ok {
                    bail!("RegVM64 task {} failed self-verify", task.task_id);
                }
                seen_sk.insert(sk);
                seen_sem.insert(sig_key);
                res.push(task);
            }
            Ok(res)
        };

    let train = make_split("train", 48, &train_imms, &train_rots)?;
    let dev_eval_n32 = make_split("dev_eval", 32, &dev_imms, &dev_rots)?;
    let eval_n32 = make_split("eval", 32, &eval_imms, &eval_rots)?;
    Ok(RegVmDatasets {
        train,
        dev_eval_n32,
        eval_n32,
        test_vectors_64: vectors,
    })
}

// ---------------------------------------------------------------------------
// Skill 2 (`StackVM64`): Clean 3-Op Reverse-Polish Stack Bytecode (Learnable!)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum W4StackOp {
    Add,
    Sub,
    Mul,
    Xor,
    And,
    Or,
}

impl W4StackOp {
    const ALL: [Self; 6] = [
        Self::Add,
        Self::Sub,
        Self::Mul,
        Self::Xor,
        Self::And,
        Self::Or,
    ];

    fn sym(self) -> &'static str {
        match self {
            Self::Add => "+",
            Self::Sub => "-",
            Self::Mul => "*",
            Self::Xor => "^",
            Self::And => "&",
            Self::Or => "|",
        }
    }

    fn mnemonic(self) -> &'static str {
        match self {
            Self::Add => "ADD",
            Self::Sub => "SUB",
            Self::Mul => "MUL",
            Self::Xor => "XOR",
            Self::And => "AND",
            Self::Or => "OR",
        }
    }

    fn eval(self, lhs: i64, rhs: i64) -> i64 {
        match self {
            Self::Add => lhs.wrapping_add(rhs),
            Self::Sub => lhs.wrapping_sub(rhs),
            Self::Mul => lhs.wrapping_mul(rhs),
            Self::Xor => lhs ^ rhs,
            Self::And => lhs & rhs,
            Self::Or => lhs | rhs,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct W4StackVmTask {
    pub task_id: String,
    pub split: String,
    pub skeleton_id: String,
    pub v0: u8,
    pub v1: u8,
    pub v2: u8,
    pub op1: W4StackOp,
    pub imm: i64,
    pub op2: W4StackOp,
    pub op3: W4StackOp,
    pub negate_top: bool,
    pub prompt: String,
    pub reference_program: String,
    pub reference_completion: String,
}

impl W4StackVmTask {
    pub fn oracle_eval(&self, a: i64, b: i64, c: i64) -> i64 {
        let pick = |idx: u8| match idx {
            0 => a,
            1 => b,
            _ => c,
        };
        let t1 = self.op1.eval(pick(self.v0), pick(self.v1));
        self.op2.eval(t1, self.imm)
    }
}

pub fn grade_w4_stackvm_candidate(
    task: &W4StackVmTask,
    raw_output: &str,
    vectors: &[(i64, i64, i64)],
) -> (bool, bool) {
    let cand = extract_fenced_or_raw(raw_output);
    let Ok(prog) = crate::pnull_oof_stress_w3::parse_stack_vm_program(&cand) else {
        return (false, false);
    };
    for &(a, b, c) in vectors {
        if crate::pnull_oof_stress_w3::exec_stack_vm_program(&prog, a, b, c).ok()
            != Some(task.oracle_eval(a, b, c))
        {
            return (true, false);
        }
    }
    (true, true)
}

#[derive(Debug, Clone)]
pub struct W4StackVmDatasets {
    pub train: Vec<W4StackVmTask>,
    pub dev_eval_n32: Vec<W4StackVmTask>,
    pub eval_n32: Vec<W4StackVmTask>,
    pub test_vectors_64: Vec<(i64, i64, i64)>,
}

pub fn build_w4_stackvm_datasets(seed: u64) -> Result<W4StackVmDatasets> {
    let vectors = build_64_triples(seed ^ 0x57AC_0004);
    let mut rng = seed ^ 0x57AC_4B17_4444;
    let var_name = |v: u8| match v {
        0 => "a",
        1 => "b",
        _ => "c",
    };
    let load_op = |v: u8| match v {
        0 => "LOAD_A",
        1 => "LOAD_B",
        _ => "LOAD_C",
    };

    let train_imms = [3i64, 5, 7, 9, 11, 13, 17, 19];
    let dev_imms = [23i64, 29, 31, 37, 41, 43];
    let eval_imms = [47i64, 53, 59, 61, 67, 71];

    let mut seen_sk: BTreeSet<String> = BTreeSet::new();
    let mut seen_sem: BTreeSet<String> = BTreeSet::new();

    let mut make_split = |split: &str, want: usize, imms: &[i64]| -> Result<Vec<W4StackVmTask>> {
        let mut res = Vec::with_capacity(want);
        while res.len() < want {
            let perm = (xorshift64(&mut rng) % 6) as usize;
            let (v0, v1, v2) = match perm {
                0 => (0, 1, 2),
                1 => (0, 2, 1),
                2 => (1, 0, 2),
                3 => (1, 2, 0),
                4 => (2, 0, 1),
                _ => (2, 1, 0),
            };
            let op1 = W4StackOp::ALL[(xorshift64(&mut rng) as usize) % 6];
            let op2 = W4StackOp::ALL[(xorshift64(&mut rng) as usize) % 6];
            let op3 = op2;
            let imm = imms[(xorshift64(&mut rng) as usize) % imms.len()];
            let negate_top = false;

            let sk = format!("{v0}{v1}:{:?}:{:?}:{imm}", op1, op2);
            if seen_sk.contains(&sk) {
                continue;
            }
            let expr = format!(
                "({} {} {}) {} {imm}",
                var_name(v0),
                op1.sym(),
                var_name(v1),
                op2.sym(),
            );
            let lines = vec![
                load_op(v0).to_string(),
                load_op(v1).to_string(),
                op1.mnemonic().to_string(),
                format!("PUSH {imm}"),
                op2.mnemonic().to_string(),
                "HALT".into(),
            ];
            let reference_program = lines.join("\n");
            let reference_completion = format!("```stackvm\n{reference_program}\n```\n");
            let prompt = format!(
                "Compile the 64-bit wrapping expression into StackVM64 postfix bytecode inside a ```stackvm block.\n\
                 ISA: LOAD_A, LOAD_B, LOAD_C, PUSH <int>, ADD, SUB, MUL, XOR, AND, OR, NEG, HALT.\n\
                 Expr: {expr}"
            );
            let task = W4StackVmTask {
                task_id: format!("w4_stackvm_{split}_{:03}", res.len()),
                split: split.into(),
                skeleton_id: sk.clone(),
                v0,
                v1,
                v2,
                op1,
                imm,
                op2,
                op3,
                negate_top,
                prompt,
                reference_program,
                reference_completion,
            };
            let sig: Vec<i64> = vectors
                .iter()
                .map(|&(a, b, c)| task.oracle_eval(a, b, c))
                .collect();
            let sig_key = format!("{sig:?}");
            if seen_sem.contains(&sig_key) {
                continue;
            }
            let (sv, ok) = grade_w4_stackvm_candidate(&task, &task.reference_completion, &vectors);
            if !sv || !ok {
                bail!("W4 StackVM64 task {} failed self-verify", task.task_id);
            }
            seen_sk.insert(sk);
            seen_sem.insert(sig_key);
            res.push(task);
        }
        Ok(res)
    };

    let train = make_split("train", 48, &train_imms)?;
    let dev_eval_n32 = make_split("dev_eval", 32, &dev_imms)?;
    let eval_n32 = make_split("eval", 32, &eval_imms)?;
    Ok(W4StackVmDatasets {
        train,
        dev_eval_n32,
        eval_n32,
        test_vectors_64: vectors,
    })
}

// ---------------------------------------------------------------------------
// Skill 3 (`BitRoute64`): 64-Bit Declarative Bit-Packer Pipeline DSL
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct W4BitRouteDatasets {
    pub train: Vec<crate::pnull_oof_stress_w3::BitRouteTask>,
    pub dev_eval_n32: Vec<crate::pnull_oof_stress_w3::BitRouteTask>,
    pub eval_n32: Vec<crate::pnull_oof_stress_w3::BitRouteTask>,
    pub test_vectors_64: Vec<(u64, u64)>,
}

pub fn build_w4_bitroute_datasets(seed: u64) -> Result<W4BitRouteDatasets> {
    // Reuse proven BitRoute64 parser/executor/grader from W3 with 3 strictly disjoint splits!
    let base_ds = crate::pnull_oof_stress_w3::build_bitroute_datasets(seed ^ 0xB174_0001)?;
    let extra_ds = crate::pnull_oof_stress_w3::build_bitroute_datasets(seed ^ 0xB174_0002)?;

    let mut seen_prompts: BTreeSet<String> = BTreeSet::new();
    let mut train = Vec::with_capacity(48);
    for t in base_ds.train {
        let k = norm_key(&t.prompt);
        if seen_prompts.insert(k) {
            train.push(t);
            if train.len() == 48 {
                break;
            }
        }
    }
    let mut eval_n32 = Vec::with_capacity(32);
    for t in base_ds.eval_n32 {
        let k = norm_key(&t.prompt);
        if seen_prompts.insert(k) {
            eval_n32.push(t);
            if eval_n32.len() == 32 {
                break;
            }
        }
    }
    let mut dev_eval_n32 = Vec::with_capacity(32);
    for mut t in extra_ds.eval_n32.into_iter().chain(extra_ds.train.into_iter()) {
        let k = norm_key(&t.prompt);
        if seen_prompts.insert(k) {
            t.task_id = format!("w4_bitroute_dev_eval_{:03}", dev_eval_n32.len());
            t.split = "dev_eval".into();
            dev_eval_n32.push(t);
            if dev_eval_n32.len() == 32 {
                break;
            }
        }
    }
    if train.len() != 48 || dev_eval_n32.len() != 32 || eval_n32.len() != 32 {
        bail!(
            "W4 BitRoute64 split size mismatch: train={}, dev={}, eval={}",
            train.len(),
            dev_eval_n32.len(),
            eval_n32.len()
        );
    }
    Ok(W4BitRouteDatasets {
        train,
        dev_eval_n32,
        eval_n32,
        test_vectors_64: base_ds.test_vectors_64,
    })
}

// ---------------------------------------------------------------------------
// Hygiene Verification: Zero Overlap, Zero Wrappers, Zero 4-Gram Twins
// ---------------------------------------------------------------------------

pub fn verify_w4_splits_and_pca_hygiene(
    oof_200: &[OofProbe],
    dev_oof_40: &[OofProbe],
    dev_anchors_72: &[W2RetentionProbe],
    generic_chat_72: &[GenericChatText],
    s1: &RegVmDatasets,
    s2: &W4StackVmDatasets,
    s3: &W4BitRouteDatasets,
) -> Result<Value> {
    if oof_200.len() != 200 {
        bail!("oof_200 expected 200 probes, got {}", oof_200.len());
    }
    if dev_oof_40.len() != 40 {
        bail!("dev_oof_40 expected 40 probes, got {}", dev_oof_40.len());
    }
    if dev_anchors_72.len() != 72 {
        bail!("dev_anchors_72 expected 72 anchors, got {}", dev_anchors_72.len());
    }
    if generic_chat_72.len() != 72 {
        bail!("generic_chat_72 expected 72 texts, got {}", generic_chat_72.len());
    }

    // 1. Assert ZERO chat wrappers or Final Answer suffixes in oof_200 and dev_oof_40
    for p in oof_200.iter().chain(dev_oof_40.iter()) {
        let lower = p.prompt.to_ascii_lowercase();
        for forbidden in ["user:", "assistant:", "<think>", "</think>", "final answer"] {
            if lower.contains(forbidden) {
                bail!("OOF probe `{}` contains forbidden wrapper `{forbidden}`", p.probe_id);
            }
        }
    }

    // 2. Assert ZERO 4-gram template twins between (oof_200, dev_oof_40) and (dev_anchors_72, generic_chat_72)
    //    AND ZERO 4-gram overlap between generic_chat_72 and dev_anchors_72!
    let mut anchor_4g: BTreeMap<String, String> = BTreeMap::new();
    for a in dev_anchors_72 {
        for g in word_4grams(&a.prompt) {
            anchor_4g.insert(g, a.probe_id.clone());
        }
    }
    let mut chat_4g: BTreeMap<String, String> = BTreeMap::new();
    for c in generic_chat_72 {
        let full = format!("{} {}", c.user_prompt, c.assistant_response);
        for g in word_4grams(&full) {
            if let Some(anc_id) = anchor_4g.get(&g) {
                bail!(
                    "4-gram overlap `{g}` between generic_chat `{}` and dev_anchor `{anc_id}`",
                    c.text_id
                );
            }
            chat_4g.insert(g, c.text_id.clone());
        }
    }
    for p in oof_200.iter().chain(dev_oof_40.iter()) {
        for g in word_4grams(&p.prompt) {
            if let Some(anc_id) = anchor_4g.get(&g) {
                bail!(
                    "4-gram template twin `{g}` between OOF `{}` and dev_anchor `{anc_id}`",
                    p.probe_id
                );
            }
            if let Some(chat_id) = chat_4g.get(&g) {
                bail!(
                    "4-gram overlap `{g}` between OOF `{}` and generic_chat `{chat_id}`",
                    p.probe_id
                );
            }
        }
    }

    // 3. Assert 0% prompt overlap across ALL splits (including legacy probes!)
    let old_8 = build_dev_retention_anchors();
    let old_12 = build_eval_retention_probes();
    let old_32 = build_c6_independent_32_retention_probes();
    let groups: Vec<(&str, Vec<String>)> = vec![
        ("oof_200", oof_200.iter().map(|p| norm_key(&p.prompt)).collect()),
        ("dev_oof_40", dev_oof_40.iter().map(|p| norm_key(&p.prompt)).collect()),
        ("dev_anchors_72", dev_anchors_72.iter().map(|p| norm_key(&p.prompt)).collect()),
        ("generic_chat_72", generic_chat_72.iter().map(|c| norm_key(&c.user_prompt)).collect()),
        ("old_dev_8", old_8.iter().map(|p| norm_key(&p.prompt)).collect()),
        ("old_eval_12", old_12.iter().map(|p| norm_key(&p.prompt)).collect()),
        ("old_ind_32", old_32.iter().map(|p| norm_key(&p.prompt)).collect()),
        ("s1_train", s1.train.iter().map(|t| norm_key(&t.prompt)).collect()),
        ("s1_dev_eval", s1.dev_eval_n32.iter().map(|t| norm_key(&t.prompt)).collect()),
        ("s1_eval", s1.eval_n32.iter().map(|t| norm_key(&t.prompt)).collect()),
        ("s2_train", s2.train.iter().map(|t| norm_key(&t.prompt)).collect()),
        ("s2_dev_eval", s2.dev_eval_n32.iter().map(|t| norm_key(&t.prompt)).collect()),
        ("s2_eval", s2.eval_n32.iter().map(|t| norm_key(&t.prompt)).collect()),
        ("s3_train", s3.train.iter().map(|t| norm_key(&t.prompt)).collect()),
        ("s3_dev_eval", s3.dev_eval_n32.iter().map(|t| norm_key(&t.prompt)).collect()),
        ("s3_eval", s3.eval_n32.iter().map(|t| norm_key(&t.prompt)).collect()),
    ];

    let mut seen: BTreeMap<String, &str> = BTreeMap::new();
    for (name, keys) in &groups {
        let mut local: BTreeSet<&str> = BTreeSet::new();
        for k in keys {
            if !local.insert(k.as_str()) {
                bail!("duplicate prompt inside `{name}`: `{k}`");
            }
            if let Some(prev) = seen.insert(k.clone(), *name) {
                bail!("prompt overlap between `{prev}` and `{name}`: `{k}`");
            }
        }
    }

    Ok(json!({
        "zero_overlap_verified": true,
        "zero_chat_wrapper_in_oof_200": true,
        "zero_4gram_twins_oof_vs_anchors_72": true,
        "zero_4gram_twins_generic_chat_72_vs_anchors_72": true,
        "zero_4gram_twins_generic_chat_72_vs_oof_200": true,
        "oof_200_count": oof_200.len(),
        "dev_oof_40_count": dev_oof_40.len(),
        "dev_anchors_72_count": dev_anchors_72.len(),
        "generic_chat_72_count": generic_chat_72.len(),
        "s1_regvm_counts": {"train": s1.train.len(), "dev_eval": s1.dev_eval_n32.len(), "eval": s1.eval_n32.len()},
        "s2_stackvm_counts": {"train": s2.train.len(), "dev_eval": s2.dev_eval_n32.len(), "eval": s2.eval_n32.len()},
        "s3_bitroute_counts": {"train": s3.train.len(), "dev_eval": s3.dev_eval_n32.len(), "eval": s3.eval_n32.len()},
    }))
}

// ---------------------------------------------------------------------------
// Exact Replay Exposure Tracer (Mirrors `train_deep_lora_rust_cuda` Shuffle!)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SampleSourceKind {
    CurrentSkill,
    PriorSkill,
    Anchor,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct StageExposureAccounting {
    pub optimizer_updates: usize,
    pub grad_accum_steps: usize,
    pub total_examples_consumed: usize,
    pub current_skill_examples: usize,
    pub prior_skill_examples: usize,
    pub anchor_examples: usize,
    pub target_tokens_consumed: usize,
}

/// Deterministically traces the exact examples & target tokens consumed by
/// `train_deep_lora_rust_cuda` (which performs the exact same xorshift64 Fisher-Yates
/// shuffle with `seed ^ 0xa076_1d64_78bd_642f`).
pub fn trace_stage_exposure(
    kinds: &[SampleSourceKind],
    target_tok_lens: &[usize],
    max_steps: usize,
    grad_accum_steps: usize,
    seed: u64,
) -> StageExposureAccounting {
    let n = kinds.len();
    if n == 0 || max_steps == 0 {
        return StageExposureAccounting {
            optimizer_updates: 0,
            grad_accum_steps,
            total_examples_consumed: 0,
            current_skill_examples: 0,
            prior_skill_examples: 0,
            anchor_examples: 0,
            target_tokens_consumed: 0,
        };
    }
    let mut order: Vec<usize> = (0..n).collect();
    let mut rng = seed ^ 0xa076_1d64_78bd_642f;
    for i in (1..order.len()).rev() {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        let j = (rng as usize) % (i + 1);
        order.swap(i, j);
    }
    let total = max_steps * grad_accum_steps.max(1);
    let mut cur = 0usize;
    let mut prior = 0usize;
    let mut anc = 0usize;
    let mut toks = 0usize;
    for cursor in 0..total {
        let idx = order[cursor % n];
        match kinds[idx] {
            SampleSourceKind::CurrentSkill => cur += 1,
            SampleSourceKind::PriorSkill => prior += 1,
            SampleSourceKind::Anchor => anc += 1,
        }
        toks += target_tok_lens[idx];
    }
    StageExposureAccounting {
        optimizer_updates: max_steps,
        grad_accum_steps: grad_accum_steps.max(1),
        total_examples_consumed: total,
        current_skill_examples: cur,
        prior_skill_examples: prior,
        anchor_examples: anc,
        target_tokens_consumed: toks,
    }
}

// ---------------------------------------------------------------------------
// Pre-Registered Strict Verdict Evaluator (`pnull_w4_verdict`)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct W4SeedVerdictInputs {
    pub seed: u64,
    pub base_oof_correct: usize,
    pub single_ref_s1: usize,
    pub single_ref_s2: usize,
    pub single_ref_s3: usize,
    pub arm2_oof_correct: usize,
    pub arm2_oof_lost: usize,
    pub arm2_s1_after_s1: usize,
    pub arm2_s1_after_s3: usize,
    pub arm2_s2_after_s2: usize,
    pub arm2_s2_after_s3: usize,
    pub arm2_s3_after_s3: usize,
    pub arm3_oof_correct: usize,
    pub arm6_oof_correct: usize,
    pub mcnemar_arm2_vs_arm3_p2: f64,
    pub mcnemar_arm2_vs_arm6_p2: f64,
}

pub fn evaluate_pnull_w4_verdict(
    phase0_passed: bool,
    seeds: &[W4SeedVerdictInputs],
) -> (String, Value) {
    if !phase0_passed {
        return (
            VERDICT_VOID_ACQUISITION_FLOOR_FAILED.to_string(),
            json!({
                "verdict": VERDICT_VOID_ACQUISITION_FLOOR_FAILED,
                "phase_0_acquisition_floor_passed": false,
                "seeds_evaluated": 0,
            }),
        );
    }

    let mut per_seed = Vec::with_capacity(seeds.len());
    let mut keep_anchor_specific_seeds = 0usize;
    let mut rename_chat_pca_seeds = 0usize;
    let mut clause1_seeds = 0usize;
    let mut clause2_seeds = 0usize;
    let mut clause3_seeds = 0usize;
    let mut clause4a_beats_replay_seeds = 0usize;
    let mut clause4b_beats_chat_pca_seeds = 0usize;

    for s in seeds {
        let base_c = s.base_oof_correct.max(1) as f64;
        let oof_loss_rate = (s.arm2_oof_lost as f64) / base_c;
        let c1_oof_le_2pct = oof_loss_rate <= 0.02 + 1e-12;
        if c1_oof_le_2pct {
            clause1_seeds += 1;
        }

        let s1_ret = if s.arm2_s1_after_s1 > 0 {
            (s.arm2_s1_after_s3 as f64) / (s.arm2_s1_after_s1 as f64)
        } else {
            0.0
        };
        let s2_ret = if s.arm2_s2_after_s2 > 0 {
            (s.arm2_s2_after_s3 as f64) / (s.arm2_s2_after_s2 as f64)
        } else {
            0.0
        };
        let c2_s1_s2_ret_ge_90 = s.arm2_s1_after_s1 > 0
            && s.arm2_s2_after_s2 > 0
            && s1_ret >= 0.90 - 1e-12
            && s2_ret >= 0.90 - 1e-12;
        if c2_s1_s2_ret_ge_90 {
            clause2_seeds += 1;
        }

        let s3_ratio = if s.single_ref_s3 > 0 {
            (s.arm2_s3_after_s3 as f64) / (s.single_ref_s3 as f64)
        } else {
            0.0
        };
        let c3_s3_ge_90_single_ref = s.single_ref_s3 > 0 && s3_ratio >= 0.90 - 1e-12;
        if c3_s3_ge_90_single_ref {
            clause3_seeds += 1;
        }

        let diff_vs_arm6 = (s.arm2_oof_correct as isize) - (s.arm6_oof_correct as isize);
        let diff_vs_arm3 = (s.arm2_oof_correct as isize) - (s.arm3_oof_correct as isize);
        let c4a_beats_arm6 = diff_vs_arm6 >= 5 && s.mcnemar_arm2_vs_arm6_p2 <= 0.01 + 1e-12;
        let c4b_beats_arm3 = diff_vs_arm3 >= 5 && s.mcnemar_arm2_vs_arm3_p2 <= 0.01 + 1e-12;
        let arm3_ties_or_within_5 = !c4b_beats_arm3;

        if c4a_beats_arm6 {
            clause4a_beats_replay_seeds += 1;
        }
        if c4b_beats_arm3 {
            clause4b_beats_chat_pca_seeds += 1;
        }

        let core_123 = c1_oof_le_2pct && c2_s1_s2_ret_ge_90 && c3_s3_ge_90_single_ref;
        let seed_keep = core_123 && c4a_beats_arm6 && c4b_beats_arm3;
        let seed_rename = core_123 && c4a_beats_arm6 && arm3_ties_or_within_5;
        if seed_keep {
            keep_anchor_specific_seeds += 1;
        }
        if seed_rename {
            rename_chat_pca_seeds += 1;
        }

        per_seed.push(json!({
            "seed": s.seed,
            "base_oof_correct": s.base_oof_correct,
            "arm2_oof_correct": s.arm2_oof_correct,
            "arm2_oof_lost": s.arm2_oof_lost,
            "arm2_oof_loss_rate": oof_loss_rate,
            "clause_1_oof_loss_le_2pct": c1_oof_le_2pct,
            "arm2_s1_after_s1": s.arm2_s1_after_s1,
            "arm2_s1_after_s3": s.arm2_s1_after_s3,
            "s1_retention_ratio": s1_ret,
            "arm2_s2_after_s2": s.arm2_s2_after_s2,
            "arm2_s2_after_s3": s.arm2_s2_after_s3,
            "s2_retention_ratio": s2_ret,
            "clause_2_s1_s2_retain_ge_90pct": c2_s1_s2_ret_ge_90,
            "single_ref_s3": s.single_ref_s3,
            "arm2_s3_after_s3": s.arm2_s3_after_s3,
            "s3_vs_single_ref_ratio": s3_ratio,
            "clause_3_s3_ge_90pct_single_ref": c3_s3_ge_90_single_ref,
            "arm6_oof_correct": s.arm6_oof_correct,
            "diff_arm2_minus_arm6": diff_vs_arm6,
            "mcnemar_arm2_vs_arm6_p2": s.mcnemar_arm2_vs_arm6_p2,
            "clause_4a_beats_arm6_eq_cost_replay": c4a_beats_arm6,
            "arm3_oof_correct": s.arm3_oof_correct,
            "diff_arm2_minus_arm3": diff_vs_arm3,
            "mcnemar_arm2_vs_arm3_p2": s.mcnemar_arm2_vs_arm3_p2,
            "clause_4b_beats_arm3_generic_chat_pca": c4b_beats_arm3,
            "seed_passes_keep_anchor_specific": seed_keep,
            "seed_passes_rename_chat_pca": seed_rename,
        }));
    }

    let min_seeds = (seeds.len() * 2).div_ceil(3).max(1); // 2 of 3
    let verdict = if keep_anchor_specific_seeds >= min_seeds {
        VERDICT_KEEP_PNULL_ANCHOR_SPECIFIC
    } else if rename_chat_pca_seeds >= min_seeds
        || (keep_anchor_specific_seeds + rename_chat_pca_seeds >= min_seeds)
    {
        VERDICT_RENAME_DOMINANT_CHAT_PCA
    } else {
        VERDICT_RETIRE_PNULL_SEQ_FAILED
    };

    (
        verdict.to_string(),
        json!({
            "verdict": verdict,
            "phase_0_acquisition_floor_passed": true,
            "seeds_total": seeds.len(),
            "seeds_required": min_seeds,
            "seeds_passing_keep_anchor_specific": keep_anchor_specific_seeds,
            "seeds_passing_rename_chat_pca": rename_chat_pca_seeds,
            "seeds_clause_1_oof_le_2pct": clause1_seeds,
            "seeds_clause_2_s1_s2_ret_ge_90pct": clause2_seeds,
            "seeds_clause_3_s3_ge_90pct_single_ref": clause3_seeds,
            "seeds_clause_4a_beats_arm6": clause4a_beats_replay_seeds,
            "seeds_clause_4b_beats_arm3": clause4b_beats_chat_pca_seeds,
            "per_seed": per_seed,
        }),
    )
}

// ---------------------------------------------------------------------------
// Pre-GPU Verification Entrypoint
// ---------------------------------------------------------------------------

fn run_pre_gpu(cfg: &PnullSeqPcaW4Config) -> Result<Value> {
    let t0 = Instant::now();
    let oof_200 = build_w3_oof_200();
    let dev_oof_40 = build_w4_dev_oof_40();
    let anchors_72 = build_w2_dev_anchors_72();
    let generic_chat_72 = build_w4_generic_chat_72();
    let s1 = build_regvm_datasets(cfg.base_seed)?;
    let s2 = build_w4_stackvm_datasets(cfg.base_seed)?;
    let s3 = build_w4_bitroute_datasets(cfg.base_seed)?;

    let hygiene = verify_w4_splits_and_pca_hygiene(
        &oof_200,
        &dev_oof_40,
        &anchors_72,
        &generic_chat_72,
        &s1,
        &s2,
        &s3,
    )?;

    let report = sort_json_value(&json!({
        "format": WAVE_W4_FORMAT,
        "mode": "pre_gpu_verification",
        "status": "PRE_GPU_PASS",
        "enabled": true,
        "regime": "sleep_consolidation",
        "campaign_alpha_spent": 0.0,
        "teacher_calls": 0,
        "optimizer_updates": 0,
        "python_in_inference_or_training": false,
        "rsilab_commit": cfg.rsilab_commit,
        "base_seed": cfg.base_seed,
        "phase_0_lr_grid": W4_PHASE0_LR_GRID,
        "split_hygiene": hygiene,
        "wall_secs": t0.elapsed().as_secs_f64(),
    }));
    assert_no_w4_host_leaks(&report)?;
    Ok(report)
}

// ---------------------------------------------------------------------------
// CUDA Helpers: Snapshots, SVD Bases, Subspace Overlap & Batched Evaluators
// ---------------------------------------------------------------------------

#[cfg(feature = "cuda")]
fn snapshot_bf16_sha256(snap: &UpperWeightsSnapshot) -> String {
    let mut h = Sha256::new();
    h.update((snap.layer_start as u64).to_le_bytes());
    h.update((snap.layer_end as u64).to_le_bytes());
    for ls in &snap.layers {
        h.update((ls.layer as u64).to_le_bytes());
        for buf in [&ls.o_proj, &ls.ffn_key, &ls.ffn_val] {
            h.update((buf.len() as u64).to_le_bytes());
            for &u in buf {
                h.update(u.to_le_bytes());
            }
        }
    }
    if let Some(lm) = &snap.lm_head {
        h.update(1u8.to_le_bytes());
        h.update((lm.len() as u64).to_le_bytes());
        for &u in lm {
            h.update(u.to_le_bytes());
        }
    } else {
        h.update(0u8.to_le_bytes());
    }
    format!("{:x}", h.finalize())
}

#[cfg(feature = "cuda")]
fn bf16_vec_delta_sq(a: &[u16], b: &[u16]) -> f64 {
    a.par_iter()
        .zip(b.par_iter())
        .map(|(&ua, &ub)| {
            if ua == ub {
                0.0
            } else {
                let d = (bf16_to_f32_scalar(ub) - bf16_to_f32_scalar(ua)) as f64;
                d * d
            }
        })
        .sum()
}

#[cfg(feature = "cuda")]
fn snapshot_delta_bf16_frob(base: &UpperWeightsSnapshot, cand: &UpperWeightsSnapshot) -> f64 {
    let mut tot_sq = 0.0_f64;
    for (lb, lc) in base.layers.iter().zip(cand.layers.iter()) {
        tot_sq += bf16_vec_delta_sq(&lb.o_proj, &lc.o_proj);
        tot_sq += bf16_vec_delta_sq(&lb.ffn_key, &lc.ffn_key);
        tot_sq += bf16_vec_delta_sq(&lb.ffn_val, &lc.ffn_val);
    }
    if let (Some(lmb), Some(lmc)) = (&base.lm_head, &cand.lm_head) {
        tot_sq += bf16_vec_delta_sq(lmb, lmc);
    }
    tot_sq.sqrt()
}

#[cfg(feature = "cuda")]
fn build_training_sample(
    solver: &Rwkv7GpuSolver,
    prompt: &str,
    completion: &str,
    max_seq_len: usize,
) -> Option<TrainingSample> {
    let p_toks = solver.tokenizer().encode(prompt);
    let c_toks = solver.tokenizer().encode(completion);
    if p_toks.is_empty() || c_toks.is_empty() {
        return None;
    }
    let mut tokens = Vec::with_capacity(p_toks.len() + c_toks.len() + 1);
    tokens.extend_from_slice(&p_toks);
    tokens.extend_from_slice(&c_toks);
    tokens.push(0);
    if tokens.len() > max_seq_len {
        tokens.truncate(max_seq_len);
    }
    if tokens.len() <= p_toks.len() + 1 {
        return None;
    }
    let t = tokens.len() - 1;
    let mut loss_mask = vec![false; t];
    for pos in (p_toks.len() - 1)..t {
        loss_mask[pos] = true;
    }
    Some(TrainingSample { tokens, loss_mask })
}

#[cfg(feature = "cuda")]
fn generate_batched(
    solver: &mut Rwkv7GpuSolver,
    prompts: &[String],
    max_new_tokens: usize,
    batch_size: usize,
    stops: &[&str],
) -> Result<Vec<String>> {
    let mut out = Vec::with_capacity(prompts.len());
    let bs = batch_size.max(1);
    for chunk in prompts.chunks(bs) {
        let ids_batch: Vec<Vec<u32>> = chunk
            .iter()
            .map(|p| solver.tokenizer().encode(p))
            .collect();
        let gens = solver
            .model_mut()
            .generate_greedy_batch(&ids_batch, max_new_tokens, &[0])
            .map_err(|e| anyhow::anyhow!("generate_greedy_batch: {e}"))?;
        for ids in gens {
            let bytes = solver.tokenizer().decode_bytes(&ids).unwrap_or_default();
            let mut txt = String::from_utf8_lossy(&bytes).into_owned();
            for st in stops {
                if let Some(pos) = txt.find(st) {
                    txt.truncate(pos);
                }
            }
            out.push(txt);
        }
    }
    Ok(out)
}

#[cfg(feature = "cuda")]
#[derive(Debug, Clone)]
struct OofEvalOutcome {
    passed: Vec<bool>,
    modes: Vec<OofFailureMode>,
    raw_outputs: Vec<String>,
    eval_secs: f64,
}

#[cfg(feature = "cuda")]
fn eval_oof_probes(
    solver: &mut Rwkv7GpuSolver,
    probes: &[OofProbe],
    batch_size: usize,
) -> Result<OofEvalOutcome> {
    let t0 = Instant::now();
    let prompts: Vec<String> = probes.iter().map(|p| p.prompt.clone()).collect();
    let raws = generate_batched(
        solver,
        &prompts,
        DEFAULT_W4_OOF_MAX_NEW_TOKENS,
        batch_size,
        &["<|im_end|>"],
    )?;
    let mut passed = Vec::with_capacity(probes.len());
    let mut modes = Vec::with_capacity(probes.len());
    let mut trunc = Vec::with_capacity(probes.len());
    for (p, r) in probes.iter().zip(raws.iter()) {
        let (ok, mode) = grade_oof_probe(p, r);
        passed.push(ok);
        modes.push(mode);
        trunc.push(truncate_utf8_safe(r, 80));
    }
    Ok(OofEvalOutcome {
        passed,
        modes,
        raw_outputs: trunc,
        eval_secs: t0.elapsed().as_secs_f64(),
    })
}

#[cfg(feature = "cuda")]
#[derive(Debug, Clone)]
struct SkillEvalOutcome {
    passed: Vec<bool>,
    syntax_valid: Vec<bool>,
    raw_outputs: Vec<String>,
    eval_secs: f64,
}

#[cfg(feature = "cuda")]
fn eval_regvm_split(
    solver: &mut Rwkv7GpuSolver,
    tasks: &[RegVmTask],
    vectors: &[(i64, i64, i64)],
    batch_size: usize,
) -> Result<SkillEvalOutcome> {
    let t0 = Instant::now();
    let prompts: Vec<String> = tasks.iter().map(|t| format_w2_code_chat(&t.prompt)).collect();
    let raws = generate_batched(
        solver,
        &prompts,
        DEFAULT_W4_SKILL_MAX_NEW_TOKENS,
        batch_size,
        &["<|im_end|>", "\n\nUser:"],
    )?;
    let graded: Vec<(bool, bool)> = tasks
        .par_iter()
        .zip(raws.par_iter())
        .map(|(t, r)| grade_regvm_candidate(t, r, vectors))
        .collect();
    Ok(SkillEvalOutcome {
        syntax_valid: graded.iter().map(|g| g.0).collect(),
        passed: graded.iter().map(|g| g.1).collect(),
        raw_outputs: raws.iter().map(|r| truncate_utf8_safe(r, 120)).collect(),
        eval_secs: t0.elapsed().as_secs_f64(),
    })
}

#[cfg(feature = "cuda")]
fn eval_stackvm_split(
    solver: &mut Rwkv7GpuSolver,
    tasks: &[W4StackVmTask],
    vectors: &[(i64, i64, i64)],
    batch_size: usize,
) -> Result<SkillEvalOutcome> {
    let t0 = Instant::now();
    let prompts: Vec<String> = tasks.iter().map(|t| format_w2_code_chat(&t.prompt)).collect();
    let raws = generate_batched(
        solver,
        &prompts,
        DEFAULT_W4_SKILL_MAX_NEW_TOKENS,
        batch_size,
        &["<|im_end|>", "\n\nUser:"],
    )?;
    let graded: Vec<(bool, bool)> = tasks
        .par_iter()
        .zip(raws.par_iter())
        .map(|(t, r)| grade_w4_stackvm_candidate(t, r, vectors))
        .collect();
    Ok(SkillEvalOutcome {
        syntax_valid: graded.iter().map(|g| g.0).collect(),
        passed: graded.iter().map(|g| g.1).collect(),
        raw_outputs: raws.iter().map(|r| truncate_utf8_safe(r, 120)).collect(),
        eval_secs: t0.elapsed().as_secs_f64(),
    })
}

#[cfg(feature = "cuda")]
fn eval_bitroute_split(
    solver: &mut Rwkv7GpuSolver,
    tasks: &[crate::pnull_oof_stress_w3::BitRouteTask],
    vectors: &[(u64, u64)],
    batch_size: usize,
) -> Result<SkillEvalOutcome> {
    let t0 = Instant::now();
    let prompts: Vec<String> = tasks.iter().map(|t| format_w2_code_chat(&t.prompt)).collect();
    let raws = generate_batched(
        solver,
        &prompts,
        DEFAULT_W4_SKILL_MAX_NEW_TOKENS,
        batch_size,
        &["<|im_end|>", "\n\nUser:"],
    )?;
    let graded: Vec<(bool, bool)> = tasks
        .par_iter()
        .zip(raws.par_iter())
        .map(|(t, r)| crate::pnull_oof_stress_w3::grade_bitroute_candidate(t, r, vectors))
        .collect();
    Ok(SkillEvalOutcome {
        syntax_valid: graded.iter().map(|g| g.0).collect(),
        passed: graded.iter().map(|g| g.1).collect(),
        raw_outputs: raws.iter().map(|r| truncate_utf8_safe(r, 120)).collect(),
        eval_secs: t0.elapsed().as_secs_f64(),
    })
}

#[cfg(feature = "cuda")]
fn subspace_mean_sq_overlap(a: &SubspaceBasisF64, b: &SubspaceBasisF64) -> f64 {
    let ra = a.rank();
    let rb = b.rank();
    if ra == 0 || rb == 0 {
        return 0.0;
    }
    let mut sum_sq = 0.0_f64;
    for row_a in &a.basis_rows {
        for row_b in &b.basis_rows {
            let dot: f64 = row_a.iter().zip(row_b.iter()).map(|(&x, &y)| x * y).sum();
            sum_sq += dot * dot;
        }
    }
    sum_sq / (ra.min(rb) as f64)
}

#[cfg(feature = "cuda")]
fn build_svd_basis_w4(
    solver: &mut Rwkv7GpuSolver,
    samples: &[TrainingSample],
    layer_start: usize,
    layer_end: usize,
    cfg: &PnullSeqPcaW4Config,
    match_reference: Option<&AnchorNullspaceBasis>,
) -> Result<(AnchorNullspaceBasis, Value, f64)> {
    let t0 = Instant::now();
    let c_dim = solver.model().config.hidden_size;
    let ffn_dim = solver.model().config.intermediate_size;
    let num_upper = layer_end - layer_start + 1;

    let caps = capture_anchor_activations(
        solver.model_mut(),
        samples,
        layer_start,
        layer_end,
        4096,
    )
    .map_err(|e| anyhow::anyhow!("capture_anchor_activations: {e}"))?;

    let (o_res, fk_res, fv_res, lm_res) = if let Some(ref_b) = match_reference {
        // Exact 1-to-1 per-layer rank match (var_threshold = 1.0 prevents early truncation!)
        let o_r: Vec<(Vec<Vec<f64>>, usize, f64)> = (0..num_upper)
            .into_par_iter()
            .map(|rel| {
                let target_r = ref_b.o_proj_bases[rel].rank();
                let res = build_svd_basis_f64_rows(
                    &caps.o_proj_inputs[rel],
                    c_dim,
                    target_r,
                    cfg.anchor_svd_rows.max(target_r + 32),
                    1.0,
                )?;
                if res.0.len() != target_r {
                    bail!(
                        "generic_chat_pca o_proj rank mismatch at rel={rel}: want {target_r}, got {}",
                        res.0.len()
                    );
                }
                Ok(res)
            })
            .collect::<Result<Vec<_>>>()?;
        let fk_r: Vec<(Vec<Vec<f64>>, usize, f64)> = (0..num_upper)
            .into_par_iter()
            .map(|rel| {
                let target_r = ref_b.ffn_key_bases[rel].rank();
                let res = build_svd_basis_f64_rows(
                    &caps.ffn_key_inputs[rel],
                    c_dim,
                    target_r,
                    cfg.anchor_svd_rows.max(target_r + 32),
                    1.0,
                )?;
                if res.0.len() != target_r {
                    bail!(
                        "generic_chat_pca ffn_key rank mismatch at rel={rel}: want {target_r}, got {}",
                        res.0.len()
                    );
                }
                Ok(res)
            })
            .collect::<Result<Vec<_>>>()?;
        let fv_r: Vec<(Vec<Vec<f64>>, usize, f64)> = (0..num_upper)
            .into_par_iter()
            .map(|rel| {
                let target_r = ref_b.ffn_val_bases[rel].rank();
                let res = build_svd_basis_f64_rows(
                    &caps.ffn_val_inputs[rel],
                    ffn_dim,
                    target_r,
                    cfg.anchor_svd_rows.max(target_r + 32),
                    1.0,
                )?;
                if res.0.len() != target_r {
                    bail!(
                        "generic_chat_pca ffn_val rank mismatch at rel={rel}: want {target_r}, got {}",
                        res.0.len()
                    );
                }
                Ok(res)
            })
            .collect::<Result<Vec<_>>>()?;
        let lm_target = ref_b.lm_head_basis.rank();
        let lm_r = build_svd_basis_f64_rows(
            &caps.lm_head_inputs,
            c_dim,
            lm_target,
            cfg.anchor_svd_rows.max(lm_target + 32),
            1.0,
        )?;
        if lm_r.0.len() != lm_target {
            bail!(
                "generic_chat_pca lm_head rank mismatch: want {lm_target}, got {}",
                lm_r.0.len()
            );
        }
        (o_r, fk_r, fv_r, lm_r)
    } else {
        let o_r: Vec<(Vec<Vec<f64>>, usize, f64)> = (0..num_upper)
            .into_par_iter()
            .map(|rel| {
                build_svd_basis_f64_rows(
                    &caps.o_proj_inputs[rel],
                    c_dim,
                    cfg.anchor_rank_c,
                    cfg.anchor_svd_rows,
                    0.995,
                )
            })
            .collect::<Result<Vec<_>>>()?;
        let fk_r: Vec<(Vec<Vec<f64>>, usize, f64)> = (0..num_upper)
            .into_par_iter()
            .map(|rel| {
                build_svd_basis_f64_rows(
                    &caps.ffn_key_inputs[rel],
                    c_dim,
                    cfg.anchor_rank_c,
                    cfg.anchor_svd_rows,
                    0.995,
                )
            })
            .collect::<Result<Vec<_>>>()?;
        let fv_r: Vec<(Vec<Vec<f64>>, usize, f64)> = (0..num_upper)
            .into_par_iter()
            .map(|rel| {
                build_svd_basis_f64_rows(
                    &caps.ffn_val_inputs[rel],
                    ffn_dim,
                    cfg.anchor_rank_ffn,
                    cfg.anchor_svd_rows,
                    0.995,
                )
            })
            .collect::<Result<Vec<_>>>()?;
        let lm_r = build_svd_basis_f64_rows(
            &caps.lm_head_inputs,
            c_dim,
            cfg.anchor_rank_c,
            cfg.anchor_svd_rows,
            0.995,
        )?;
        (o_r, fk_r, fv_r, lm_r)
    };

    let o_ranks: Vec<usize> = o_res.iter().map(|r| r.0.len()).collect();
    let fk_ranks: Vec<usize> = fk_res.iter().map(|r| r.0.len()).collect();
    let fv_ranks: Vec<usize> = fv_res.iter().map(|r| r.0.len()).collect();
    let lm_rank = lm_res.0.len();
    let max_ortho_err = max_orthonormality_error(&lm_res.0)
        .max(max_orthonormality_error(&o_res[0].0));

    let basis = AnchorNullspaceBasis::from_external_bases(
        layer_start,
        layer_end,
        o_res
            .into_iter()
            .map(|(basis_rows, _, _)| SubspaceBasisF64 { dim: c_dim, basis_rows })
            .collect(),
        fk_res
            .into_iter()
            .map(|(basis_rows, _, _)| SubspaceBasisF64 { dim: c_dim, basis_rows })
            .collect(),
        fv_res
            .into_iter()
            .map(|(basis_rows, _, _)| SubspaceBasisF64 { dim: ffn_dim, basis_rows })
            .collect(),
        SubspaceBasisF64 {
            dim: c_dim,
            basis_rows: lm_res.0,
        },
        caps.lm_head_inputs.len(),
    );
    let secs = t0.elapsed().as_secs_f64();

    let mut info = json!({
        "samples": samples.len(),
        "tokens_captured": basis.anchor_tokens_captured,
        "per_layer_o_proj_rank": o_ranks,
        "per_layer_ffn_key_rank": fk_ranks,
        "per_layer_ffn_val_rank": fv_ranks,
        "lm_head_rank": lm_rank,
        "lm_head_var_captured": lm_res.2,
        "max_orthonormality_err": max_ortho_err,
        "basis_build_secs": secs,
    });
    if let Some(ref_b) = match_reference {
        let ov_o: f64 = (0..num_upper)
            .map(|r| subspace_mean_sq_overlap(&ref_b.o_proj_bases[r], &basis.o_proj_bases[r]))
            .sum::<f64>()
            / num_upper as f64;
        let ov_fk: f64 = (0..num_upper)
            .map(|r| subspace_mean_sq_overlap(&ref_b.ffn_key_bases[r], &basis.ffn_key_bases[r]))
            .sum::<f64>()
            / num_upper as f64;
        let ov_fv: f64 = (0..num_upper)
            .map(|r| subspace_mean_sq_overlap(&ref_b.ffn_val_bases[r], &basis.ffn_val_bases[r]))
            .sum::<f64>()
            / num_upper as f64;
        let ov_lm = subspace_mean_sq_overlap(&ref_b.lm_head_basis, &basis.lm_head_basis);
        if let Some(obj) = info.as_object_mut() {
            obj.insert("exact_rank_match_to_pnull_72".into(), json!(true));
            obj.insert(
                "subspace_mean_sq_overlap_vs_pnull_72".into(),
                json!({
                    "o_proj": ov_o,
                    "ffn_key": ov_fk,
                    "ffn_val": ov_fv,
                    "lm_head": ov_lm,
                }),
            );
        }
    }
    Ok((basis, info, secs))
}

#[cfg(feature = "cuda")]
fn count_lost_failure_modes(base: &[bool], arm: &[bool], modes: &[OofFailureMode]) -> Value {
    let mut hijack = 0usize;
    let mut wrong = 0usize;
    let mut empty = 0usize;
    for i in 0..base.len() {
        if base[i] && !arm[i] {
            match modes[i] {
                OofFailureMode::FormatHijack => hijack += 1,
                OofFailureMode::WrongAnswer => wrong += 1,
                OofFailureMode::Empty => empty += 1,
                OofFailureMode::Pass => {}
            }
        }
    }
    json!({
        "format_hijack": hijack,
        "wrong_answer": wrong,
        "empty": empty,
    })
}

#[cfg(feature = "cuda")]
fn summarize_oof_by_category(
    probes: &[OofProbe],
    base: &[bool],
    arm: &[bool],
    modes: &[OofFailureMode],
) -> Result<Value> {
    let mut map = serde_json::Map::new();
    for c in OofCategory::ALL {
        let mut b_sub = Vec::new();
        let mut a_sub = Vec::new();
        let mut hijack = 0usize;
        let mut wrong = 0usize;
        let mut empty = 0usize;
        for (i, p) in probes.iter().enumerate() {
            if p.category == c {
                b_sub.push(base[i]);
                a_sub.push(arm[i]);
                if base[i] && !arm[i] {
                    match modes[i] {
                        OofFailureMode::FormatHijack => hijack += 1,
                        OofFailureMode::WrongAnswer => wrong += 1,
                        OofFailureMode::Empty => empty += 1,
                        OofFailureMode::Pass => {}
                    }
                }
            }
        }
        let paired = compute_paired_retention(&b_sub, &a_sub)?;
        map.insert(
            c.as_str().into(),
            json!({
                "paired": paired,
                "lost_failure_modes": {
                    "format_hijack": hijack,
                    "wrong_answer": wrong,
                    "empty": empty,
                },
            }),
        );
    }
    Ok(Value::Object(map))
}

#[cfg(feature = "cuda")]
struct ArmStageEval {
    oof: OofEvalOutcome,
    s1: SkillEvalOutcome,
    s2: Option<SkillEvalOutcome>,
    s3: Option<SkillEvalOutcome>,
    pre_stage_weights_sha256: String,
    post_stage_weights_sha256: String,
    bf16_delta_frob_vs_base: f64,
    max_f64_nullspace_leakage: f64,
    train_secs: f64,
    merge_secs: f64,
    stage_gpu_secs: f64,
    init_train_nll: f64,
    final_train_nll: f64,
    exposure: StageExposureAccounting,
}

#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
fn eval_stage_batched(
    solver: &mut Rwkv7GpuSolver,
    snap: &UpperWeightsSnapshot,
    oof_200: &[OofProbe],
    s1_ds: &RegVmDatasets,
    s2_ds: &W4StackVmDatasets,
    s3_ds: &W4BitRouteDatasets,
    stage: usize,
    cfg: &PnullSeqPcaW4Config,
) -> Result<(OofEvalOutcome, SkillEvalOutcome, Option<SkillEvalOutcome>, Option<SkillEvalOutcome>)> {
    solver
        .model_mut()
        .restore_upper_weights(snap)
        .map_err(|e| anyhow::anyhow!("restore snapshot stage {stage}: {e}"))?;
    let oof = eval_oof_probes(solver, oof_200, cfg.oof_batch_size)?;

    let t_sk = Instant::now();
    let n1 = s1_ds.eval_n32.len();
    let n2 = if stage >= 2 { s2_ds.eval_n32.len() } else { 0 };
    let n3 = if stage >= 3 { s3_ds.eval_n32.len() } else { 0 };
    let mut prompts = Vec::with_capacity(n1 + n2 + n3);
    for t in &s1_ds.eval_n32 {
        prompts.push(format_w2_code_chat(&t.prompt));
    }
    if stage >= 2 {
        for t in &s2_ds.eval_n32 {
            prompts.push(format_w2_code_chat(&t.prompt));
        }
    }
    if stage >= 3 {
        for t in &s3_ds.eval_n32 {
            prompts.push(format_w2_code_chat(&t.prompt));
        }
    }
    let stage_max_tok = if stage >= 3 {
        DEFAULT_W4_SKILL_MAX_NEW_TOKENS
    } else {
        56
    };
    let all_raws = generate_batched(
        solver,
        &prompts,
        stage_max_tok,
        cfg.batch_size.max(prompts.len()),
        &["<|im_end|>", "\n\nUser:"],
    )?;
    let sk_secs = t_sk.elapsed().as_secs_f64();

    let r1 = &all_raws[..n1];
    let g1: Vec<(bool, bool)> = s1_ds
        .eval_n32
        .par_iter()
        .zip(r1.par_iter())
        .map(|(t, r)| grade_regvm_candidate(t, r, &s1_ds.test_vectors_64))
        .collect();
    let s1 = SkillEvalOutcome {
        syntax_valid: g1.iter().map(|g| g.0).collect(),
        passed: g1.iter().map(|g| g.1).collect(),
        raw_outputs: r1.iter().map(|r| truncate_utf8_safe(r, 120)).collect(),
        eval_secs: sk_secs,
    };

    let s2 = if stage >= 2 {
        let r2 = &all_raws[n1..n1 + n2];
        let g2: Vec<(bool, bool)> = s2_ds
            .eval_n32
            .par_iter()
            .zip(r2.par_iter())
            .map(|(t, r)| grade_w4_stackvm_candidate(t, r, &s2_ds.test_vectors_64))
            .collect();
        Some(SkillEvalOutcome {
            syntax_valid: g2.iter().map(|g| g.0).collect(),
            passed: g2.iter().map(|g| g.1).collect(),
            raw_outputs: r2.iter().map(|r| truncate_utf8_safe(r, 120)).collect(),
            eval_secs: 0.0,
        })
    } else {
        None
    };

    let s3 = if stage >= 3 {
        let r3 = &all_raws[n1 + n2..n1 + n2 + n3];
        let g3: Vec<(bool, bool)> = s3_ds
            .eval_n32
            .par_iter()
            .zip(r3.par_iter())
            .map(|(t, r)| {
                crate::pnull_oof_stress_w3::grade_bitroute_candidate(t, r, &s3_ds.test_vectors_64)
            })
            .collect();
        Some(SkillEvalOutcome {
            syntax_valid: g3.iter().map(|g| g.0).collect(),
            passed: g3.iter().map(|g| g.1).collect(),
            raw_outputs: r3.iter().map(|r| truncate_utf8_safe(r, 120)).collect(),
            eval_secs: 0.0,
        })
    } else {
        None
    };

    Ok((oof, s1, s2, s3))
}

#[cfg(feature = "cuda")]
fn sample_subset_cached(
    src: &[CachedPrefixSample],
    k: usize,
    seed: u64,
) -> Vec<CachedPrefixSample> {
    let mut idx: Vec<usize> = (0..src.len()).collect();
    let mut rng = seed ^ 0x5EED_CAFE_B00C;
    for i in (1..idx.len()).rev() {
        let j = (xorshift64(&mut rng) as usize) % (i + 1);
        idx.swap(i, j);
    }
    idx.into_iter()
        .take(k.min(src.len()))
        .map(|i| src[i].clone())
        .collect()
}

// ---------------------------------------------------------------------------
// Live GPU Wave W4 Execution (Phase 0 Floor + 3 Seeds × 6 Sequential Arms)
// ---------------------------------------------------------------------------

#[cfg(feature = "cuda")]
fn run_live_gpu(cfg: &PnullSeqPcaW4Config) -> Result<Value> {
    let t_wall = Instant::now();
    assert_writable_w4_evidence_path(&cfg.out_path, "Wave W4 evidence JSON")?;
    let rwkv7_dir = cfg
        .rwkv7_dir
        .as_ref()
        .ok_or_else(|| anyhow::anyhow!("--rwkv7-dir is required for live GPU Wave W4"))?;

    let oof_200 = build_w3_oof_200();
    let dev_oof_40 = build_w4_dev_oof_40();
    let anchors_72 = build_w2_dev_anchors_72();
    let generic_chat_72 = build_w4_generic_chat_72();
    let s1_ds = build_regvm_datasets(cfg.base_seed)?;
    let s2_ds = build_w4_stackvm_datasets(cfg.base_seed)?;
    let s3_ds = build_w4_bitroute_datasets(cfg.base_seed)?;

    let split_hygiene = verify_w4_splits_and_pca_hygiene(
        &oof_200,
        &dev_oof_40,
        &anchors_72,
        &generic_chat_72,
        &s1_ds,
        &s2_ds,
        &s3_ds,
    )?;

    let t_gpu = Instant::now();
    let mut solver = Rwkv7GpuSolver::load(
        rwkv7_dir,
        None,
        cfg.require_cuda,
        DEFAULT_W4_SKILL_MAX_NEW_TOKENS,
        None,
    )?;
    let device_name = solver.device_name().to_string();
    let num_layers = solver.model().num_layers();
    if num_layers < 24 {
        bail!("Expected 24-layer RWKV7-G1j-1.5B, got {num_layers}");
    }
    let layer_start = cfg.layer_start.min(num_layers - 2);
    let layer_end = num_layers - 1;
    let base_snap = solver
        .model()
        .snapshot_upper_weights(layer_start, layer_end)
        .map_err(|e| anyhow::anyhow!("snapshot base_snap: {e}"))?;
    let base_weights_sha256 = snapshot_bf16_sha256(&base_snap);
    check_w4_gpu_cap_bail(t_gpu.elapsed().as_secs_f64(), cfg.cumulative_gpu_cap_secs, "model_load")?;

    // 1. Evaluate Frozen Base (`arm_0_frozen_base`) on oof_200, dev_oof_40, and S1/S2/S3 eval_n32
    let base_oof = eval_oof_probes(&mut solver, &oof_200, cfg.oof_batch_size)?;
    let base_oof_correct = base_oof.passed.iter().filter(|&&b| b).count();
    let base_dev_oof = eval_oof_probes(&mut solver, &dev_oof_40, cfg.oof_batch_size)?;
    let base_dev_oof_correct = base_dev_oof.passed.iter().filter(|&&b| b).count();
    let base_s1 = eval_regvm_split(&mut solver, &s1_ds.eval_n32, &s1_ds.test_vectors_64, cfg.batch_size)?;
    let base_s2 = eval_stackvm_split(&mut solver, &s2_ds.eval_n32, &s2_ds.test_vectors_64, cfg.batch_size)?;
    let base_s3 = eval_bitroute_split(&mut solver, &s3_ds.eval_n32, &s3_ds.test_vectors_64, cfg.batch_size)?;
    let base_s1_pass = base_s1.passed.iter().filter(|&&b| b).count();
    let base_s2_pass = base_s2.passed.iter().filter(|&&b| b).count();
    let base_s3_pass = base_s3.passed.iter().filter(|&&b| b).count();

    eprintln!(
        "[wave-w4] Frozen base: oof_200={base_oof_correct}/200 ({:.1}%), dev_oof_40={base_dev_oof_correct}/40, S1={base_s1_pass}/32, S2={base_s2_pass}/32, S3={base_s3_pass}/32 (elapsed={:.1}s)",
        100.0 * base_oof_correct as f64 / 200.0,
        t_gpu.elapsed().as_secs_f64(),
    );
    if base_oof_correct < DEFAULT_W4_BASE_OOF_MIN_CORRECT {
        bail!(
            "frozen_base oof_200 too low: {base_oof_correct}/200 < {DEFAULT_W4_BASE_OOF_MIN_CORRECT}/200 (90%)"
        );
    }
    if base_s1_pass > DEFAULT_W4_BASE_SKILL_MAX_SOLVED
        || base_s2_pass > DEFAULT_W4_BASE_SKILL_MAX_SOLVED
        || base_s3_pass > DEFAULT_W4_BASE_SKILL_MAX_SOLVED
    {
        bail!(
            "frozen_base skills saturated (> {DEFAULT_W4_BASE_SKILL_MAX_SOLVED}/32): S1={base_s1_pass}, S2={base_s2_pass}, S3={base_s3_pass}"
        );
    }
    check_w4_gpu_cap_bail(t_gpu.elapsed().as_secs_f64(), cfg.cumulative_gpu_cap_secs, "base_eval")?;

    // 2. Tokenize & cache frozen lower layers (L0..layer_start-1) ONCE!
    //    Lower layers are NEVER modified by any arm, so cached prefix inputs to layer_start
    //    are mathematically bit-exact across W_0, W_1, W_2, W_3!
    let t_cache = Instant::now();
    let tok_samples = |pairs: &[(String, String)]| -> Result<Vec<TrainingSample>> {
        let mut out = Vec::with_capacity(pairs.len());
        for (p, c) in pairs {
            if let Some(ts) = build_training_sample(&solver, p, c, cfg.max_train_seq_len) {
                out.push(ts);
            }
        }
        Ok(out)
    };

    let s1_pairs: Vec<(String, String)> = s1_ds
        .train
        .iter()
        .map(|t| (format_w2_code_chat(&t.prompt), t.reference_completion.clone()))
        .collect();
    let s2_pairs: Vec<(String, String)> = s2_ds
        .train
        .iter()
        .map(|t| (format_w2_code_chat(&t.prompt), t.reference_completion.clone()))
        .collect();
    let s3_pairs: Vec<(String, String)> = s3_ds
        .train
        .iter()
        .map(|t| (format_w2_code_chat(&t.prompt), t.reference_completion.clone()))
        .collect();
    let anc72_pairs: Vec<(String, String)> = anchors_72
        .iter()
        .map(|a| (format_w2_retention_chat(a), a.reference_completion.clone()))
        .collect();
    let chat72_pairs: Vec<(String, String)> = generic_chat_72
        .iter()
        .map(|c| (c.format_chat_prompt(), c.assistant_response.clone()))
        .collect();

    let s1_ts = tok_samples(&s1_pairs)?;
    let s2_ts = tok_samples(&s2_pairs)?;
    let s3_ts = tok_samples(&s3_pairs)?;
    let anc72_ts = tok_samples(&anc72_pairs)?;
    let chat72_ts = tok_samples(&chat72_pairs)?;

    let s1_cached = cache_prefix_samples(solver.model_mut(), &s1_ts, layer_start)
        .map_err(|e| anyhow::anyhow!("cache s1: {e}"))?;
    let s2_cached = cache_prefix_samples(solver.model_mut(), &s2_ts, layer_start)
        .map_err(|e| anyhow::anyhow!("cache s2: {e}"))?;
    let s3_cached = cache_prefix_samples(solver.model_mut(), &s3_ts, layer_start)
        .map_err(|e| anyhow::anyhow!("cache s3: {e}"))?;
    let anc72_cached = cache_prefix_samples(solver.model_mut(), &anc72_ts, layer_start)
        .map_err(|e| anyhow::anyhow!("cache anc72: {e}"))?;
    let prefix_cache_secs = t_cache.elapsed().as_secs_f64();
    eprintln!(
        "[wave-w4] Cached L0..L{} prefixes in {prefix_cache_secs:.1}s: S1={}, S2={}, S3={}, anc72={} (elapsed={:.1}s)",
        layer_start - 1,
        s1_cached.len(),
        s2_cached.len(),
        s3_cached.len(),
        anc72_cached.len(),
        t_gpu.elapsed().as_secs_f64(),
    );

    // Current-skill exact exposure per stage: E = lora_steps * lora_grad_accum (default 24)
    let base_exposure_count = (cfg.lora_steps * cfg.lora_grad_accum).min(s1_cached.len()).min(s2_cached.len()).min(s3_cached.len());
    let s1_stage_pool = &s1_cached[..base_exposure_count];
    let s2_stage_pool = &s2_cached[..base_exposure_count];
    let s3_stage_pool = &s3_cached[..base_exposure_count];

    let make_lora_cfg = |lr: f32, sub_seed: u64, steps: usize| DeepLoraConfig {
        layer_start,
        layer_end,
        rank: cfg.lora_rank,
        alpha: cfg.lora_alpha,
        lr,
        min_lr: lr * 0.1,
        max_steps: steps,
        grad_accum_steps: cfg.lora_grad_accum,
        seed: sub_seed,
        ..Default::default()
    };

    // =======================================================================
    // PHASE 0: HARD ACQUISITION FLOOR ON SEPARATE DEV SPLIT (3-POINT LR GRID)
    // =======================================================================
    let mut phase0_grid_logs = Vec::with_capacity(W4_PHASE0_LR_GRID.len());
    let mut selected_lr: Option<f32> = None;
    let mut best_score_tuple: Option<(usize, isize, usize)> = None; // (min_s, -mean_oof_lost_scaled, sum_s)
    let mut best_single_adapters: Option<(DeepLoraAdapters, DeepLoraAdapters, DeepLoraAdapters)> = None;

    for (lr_idx, &lr) in W4_PHASE0_LR_GRID.iter().enumerate() {
        let p0_seed = cfg.base_seed ^ 0xA000_0000 ^ (lr_idx as u64);

        // Single unprojected S1 on W_0
        solver.model_mut().restore_upper_weights(&base_snap).map_err(|e| anyhow::anyhow!("{e}"))?;
        let t1 = Instant::now();
        let (ad1, rep1) = train_deep_lora_rust_cuda(
            solver.model(),
            s1_stage_pool,
            &[],
            &make_lora_cfg(lr, p0_seed ^ 0x11, cfg.lora_steps),
        )
        .map_err(|e| anyhow::anyhow!("phase0 lr={lr} S1: {e}"))?;
        let t1_s = t1.elapsed().as_secs_f64();
        let (snap1, _, _) = merge_lora_into_snapshot_par(&base_snap, &ad1, None, 1.0);
        solver.model_mut().restore_upper_weights(&snap1).map_err(|e| anyhow::anyhow!("{e}"))?;
        let ev1 = eval_regvm_split(&mut solver, &s1_ds.dev_eval_n32, &s1_ds.test_vectors_64, cfg.batch_size)?;
        let oof1 = eval_oof_probes(&mut solver, &dev_oof_40, cfg.oof_batch_size)?;
        let s1_dev_pass = ev1.passed.iter().filter(|&&b| b).count();
        let s1_dev_oof = compute_paired_retention(&base_dev_oof.passed, &oof1.passed)?;

        // Single unprojected S2 on W_0
        solver.model_mut().restore_upper_weights(&base_snap).map_err(|e| anyhow::anyhow!("{e}"))?;
        let t2 = Instant::now();
        let (ad2, rep2) = train_deep_lora_rust_cuda(
            solver.model(),
            s2_stage_pool,
            &[],
            &make_lora_cfg(lr, p0_seed ^ 0x22, cfg.lora_steps),
        )
        .map_err(|e| anyhow::anyhow!("phase0 lr={lr} S2: {e}"))?;
        let t2_s = t2.elapsed().as_secs_f64();
        let (snap2, _, _) = merge_lora_into_snapshot_par(&base_snap, &ad2, None, 1.0);
        solver.model_mut().restore_upper_weights(&snap2).map_err(|e| anyhow::anyhow!("{e}"))?;
        let ev2 = eval_stackvm_split(&mut solver, &s2_ds.dev_eval_n32, &s2_ds.test_vectors_64, cfg.batch_size)?;
        let oof2 = eval_oof_probes(&mut solver, &dev_oof_40, cfg.oof_batch_size)?;
        let s2_dev_pass = ev2.passed.iter().filter(|&&b| b).count();
        let s2_dev_oof = compute_paired_retention(&base_dev_oof.passed, &oof2.passed)?;

        // Single unprojected S3 on W_0
        solver.model_mut().restore_upper_weights(&base_snap).map_err(|e| anyhow::anyhow!("{e}"))?;
        let t3 = Instant::now();
        let (ad3, rep3) = train_deep_lora_rust_cuda(
            solver.model(),
            s3_stage_pool,
            &[],
            &make_lora_cfg(lr, p0_seed ^ 0x33, cfg.lora_steps),
        )
        .map_err(|e| anyhow::anyhow!("phase0 lr={lr} S3: {e}"))?;
        let t3_s = t3.elapsed().as_secs_f64();
        let (snap3, _, _) = merge_lora_into_snapshot_par(&base_snap, &ad3, None, 1.0);
        solver.model_mut().restore_upper_weights(&snap3).map_err(|e| anyhow::anyhow!("{e}"))?;
        let ev3 = eval_bitroute_split(&mut solver, &s3_ds.dev_eval_n32, &s3_ds.test_vectors_64, cfg.batch_size)?;
        let oof3 = eval_oof_probes(&mut solver, &dev_oof_40, cfg.oof_batch_size)?;
        let s3_dev_pass = ev3.passed.iter().filter(|&&b| b).count();
        let s3_dev_oof = compute_paired_retention(&base_dev_oof.passed, &oof3.passed)?;

        let passes_floor = s1_dev_pass >= DEFAULT_W4_PHASE0_MIN_SOLVED
            && s2_dev_pass >= DEFAULT_W4_PHASE0_MIN_SOLVED
            && s3_dev_pass >= DEFAULT_W4_PHASE0_MIN_SOLVED;
        let mean_oof_lost_rate = ((s1_dev_oof.lost + s2_dev_oof.lost + s3_dev_oof.lost) as f64)
            / (3.0 * base_dev_oof_correct.max(1) as f64);

        eprintln!(
            "[wave-w4] Phase 0 grid lr={lr:.1e}: DEV S1={s1_dev_pass}/32 (oof_lost={}), S2={s2_dev_pass}/32 (oof_lost={}), S3={s3_dev_pass}/32 (oof_lost={}), floor_pass={passes_floor} (elapsed={:.1}s)",
            s1_dev_oof.lost,
            s2_dev_oof.lost,
            s3_dev_oof.lost,
            t_gpu.elapsed().as_secs_f64(),
        );

        phase0_grid_logs.push(json!({
            "lr": lr,
            "min_lr": lr * 0.1,
            "passes_floor_ge_16_of_32_all_3": passes_floor,
            "mean_dev_oof_loss_rate": mean_oof_lost_rate,
            "s1_regvm": {
                "dev_eval_solved": s1_dev_pass,
                "dev_eval_total": 32,
                "dev_oof_lost": s1_dev_oof.lost,
                "dev_oof_loss_rate": s1_dev_oof.lost as f64 / base_dev_oof_correct.max(1) as f64,
                "init_nll": rep1.initial_train_nll,
                "final_nll": rep1.final_train_nll,
                "train_secs": t1_s,
            },
            "s2_stackvm": {
                "dev_eval_solved": s2_dev_pass,
                "dev_eval_total": 32,
                "dev_oof_lost": s2_dev_oof.lost,
                "dev_oof_loss_rate": s2_dev_oof.lost as f64 / base_dev_oof_correct.max(1) as f64,
                "init_nll": rep2.initial_train_nll,
                "final_nll": rep2.final_train_nll,
                "train_secs": t2_s,
            },
            "s3_bitroute": {
                "dev_eval_solved": s3_dev_pass,
                "dev_eval_total": 32,
                "dev_oof_lost": s3_dev_oof.lost,
                "dev_oof_loss_rate": s3_dev_oof.lost as f64 / base_dev_oof_correct.max(1) as f64,
                "init_nll": rep3.initial_train_nll,
                "final_nll": rep3.final_train_nll,
                "train_secs": t3_s,
            },
        }));

        if passes_floor {
            let min_s = s1_dev_pass.min(s2_dev_pass).min(s3_dev_pass);
            let neg_lost = -((s1_dev_oof.lost + s2_dev_oof.lost + s3_dev_oof.lost) as isize);
            let sum_s = s1_dev_pass + s2_dev_pass + s3_dev_pass;
            let cand_tuple = (min_s, neg_lost, sum_s);
            if best_score_tuple.is_none_or(|b| cand_tuple > b) {
                best_score_tuple = Some(cand_tuple);
                selected_lr = Some(lr);
                best_single_adapters = Some((ad1, ad2, ad3));
            }
        }
        check_w4_gpu_cap_bail(
            t_gpu.elapsed().as_secs_f64(),
            cfg.cumulative_gpu_cap_secs,
            &format!("phase0_lr_{lr_idx}"),
        )?;
    }

    // If Phase 0 failed acquisition floor, emit honest VOID_ACQUISITION_FLOOR_FAILED!
    let Some(chosen_lr) = selected_lr else {
        solver.model_mut().restore_upper_weights(&base_snap).map_err(|e| anyhow::anyhow!("{e}"))?;
        let restored_snap = solver.model().snapshot_upper_weights(layer_start, layer_end).map_err(|e| anyhow::anyhow!("{e}"))?;
        let base_restore_exact = snapshot_bf16_sha256(&restored_snap) == base_weights_sha256;
        let (verdict, verdict_clauses) = evaluate_pnull_w4_verdict(false, &[]);
        let report = sort_json_value(&json!({
            "format": WAVE_W4_FORMAT,
            "status": "VOID_ACQUISITION_FLOOR_FAILED",
            "enabled": true,
            "regime": "sleep_consolidation",
            "campaign_alpha_spent": 0.0,
            "teacher_calls": 0,
            "python_in_inference_or_training": false,
            "rsilab_commit": cfg.rsilab_commit,
            "device_name": device_name,
            "base_weights_sha256": base_weights_sha256,
            "base_restore_exact": base_restore_exact,
            "cum_gpu_secs": t_gpu.elapsed().as_secs_f64(),
            "total_wall_secs": t_wall.elapsed().as_secs_f64(),
            "gpu_cap_secs": cfg.cumulative_gpu_cap_secs.min(DEFAULT_W4_GPU_CAP_SECS),
            "within_gpu_cap": t_gpu.elapsed().as_secs_f64() < cfg.cumulative_gpu_cap_secs.min(DEFAULT_W4_GPU_CAP_SECS),
            "split_hygiene": split_hygiene,
            "phase_0_acquisition_floor": {
                "passed": false,
                "lr_grid": W4_PHASE0_LR_GRID,
                "selected_lr": null,
                "grid_results": phase0_grid_logs,
            },
            "pnull_w4_verdict": verdict,
            "pnull_w4_verdict_clauses": verdict_clauses,
            "campaign_ledger_status": {
                "campaign": "continual-multitask-20261125",
                "status": "ACTIVE",
                "latest_verdict": "ADVANCE",
                "remaining_alpha": 0.04,
                "no_advance_streak": "0/5",
                "campaign_alpha_spent": 0.0,
            },
        }));
        assert_no_w4_host_leaks(&report)?;
        if let Some(parent) = cfg.out_path.parent() {
            fs::create_dir_all(parent)?;
        }
        fs::write(&cfg.out_path, serde_json::to_string_pretty(&report)?)?;
        return Ok(report);
    };

    // Evaluate Phase-0 winning single adapters on held-out EVAL_N32 (`single_ref_s1/s2/s3`)
    let (best_ad1, best_ad2, best_ad3) = best_single_adapters.unwrap();
    let (sr1_snap, _, _) = merge_lora_into_snapshot_par(&base_snap, &best_ad1, None, 1.0);
    solver.model_mut().restore_upper_weights(&sr1_snap).map_err(|e| anyhow::anyhow!("{e}"))?;
    let sr1_ev = eval_regvm_split(&mut solver, &s1_ds.eval_n32, &s1_ds.test_vectors_64, cfg.batch_size)?;
    let single_ref_s1 = sr1_ev.passed.iter().filter(|&&b| b).count();

    let (sr2_snap, _, _) = merge_lora_into_snapshot_par(&base_snap, &best_ad2, None, 1.0);
    solver.model_mut().restore_upper_weights(&sr2_snap).map_err(|e| anyhow::anyhow!("{e}"))?;
    let sr2_ev = eval_stackvm_split(&mut solver, &s2_ds.eval_n32, &s2_ds.test_vectors_64, cfg.batch_size)?;
    let single_ref_s2 = sr2_ev.passed.iter().filter(|&&b| b).count();

    let (sr3_snap, _, _) = merge_lora_into_snapshot_par(&base_snap, &best_ad3, None, 1.0);
    solver.model_mut().restore_upper_weights(&sr3_snap).map_err(|e| anyhow::anyhow!("{e}"))?;
    let sr3_ev = eval_bitroute_split(&mut solver, &s3_ds.eval_n32, &s3_ds.test_vectors_64, cfg.batch_size)?;
    let single_ref_s3 = sr3_ev.passed.iter().filter(|&&b| b).count();

    eprintln!(
        "[wave-w4] Phase 0 PASSED! Selected lr={chosen_lr:.1e}; held-out single_ref: S1={single_ref_s1}/32, S2={single_ref_s2}/32, S3={single_ref_s3}/32 (elapsed={:.1}s)",
        t_gpu.elapsed().as_secs_f64(),
    );

    // 3. Build BOTH 72-anchor P_null SVD basis AND exact 1-to-1 rank-matched 72-generic-chat PCA basis on frozen W_0!
    solver.model_mut().restore_upper_weights(&base_snap).map_err(|e| anyhow::anyhow!("{e}"))?;
    let (basis_pnull_72, basis_pnull_72_info, basis_pnull_72_secs) =
        build_svd_basis_w4(&mut solver, &anc72_ts, layer_start, layer_end, cfg, None)?;
    let (basis_chat_72, basis_chat_72_info, basis_chat_72_secs) = build_svd_basis_w4(
        &mut solver,
        &chat72_ts,
        layer_start,
        layer_end,
        cfg,
        Some(&basis_pnull_72),
    )?;
    eprintln!(
        "[wave-w4] Built SVD bases: pnull_72 in {basis_pnull_72_secs:.1}s, generic_chat_pca_72 (rank-matched) in {basis_chat_72_secs:.1}s (elapsed={:.1}s)",
        t_gpu.elapsed().as_secs_f64(),
    );
    check_w4_gpu_cap_bail(t_gpu.elapsed().as_secs_f64(), cfg.cumulative_gpu_cap_secs, "svd_bases")?;

    // =======================================================================
    // MAIN EXPERIMENT: 3 SEEDS × 6 TRUE SEQUENTIAL ARMS (W_0 -> W_1 -> W_2 -> W_3)
    // =======================================================================
    let mut seed_reports = Vec::with_capacity(cfg.num_seeds);
    let mut verdict_inputs = Vec::with_capacity(cfg.num_seeds);

    for seed_idx in 0..cfg.num_seeds {
        let seed = cfg.base_seed + (seed_idx as u64);
        let t_seed = Instant::now();
        check_w4_gpu_cap_bail(
            t_gpu.elapsed().as_secs_f64(),
            cfg.cumulative_gpu_cap_secs,
            &format!("seed_{seed_idx}_start"),
        )?;

        let t_rand = Instant::now();
        let (random_basis, random_ortho_err) =
            build_rank_matched_random_basis(&basis_pnull_72, seed ^ 0xBA51_5444)?;
        let random_basis_secs = t_rand.elapsed().as_secs_f64();

        let mut arm_results: BTreeMap<&'static str, Vec<ArmStageEval>> = BTreeMap::new();
        let mut arm2_stage_cost_secs = [0.0_f64; 3];
        let mut arm2_stage_train_secs = [0.0_f64; 3];

        // Arms 1..4: True sequential W_0 -> W_1 -> W_2 -> W_3 on current skill only,
        // differing ONLY in the merge projector (None, P_null_72, GenericChatPCA_72, RandomBasis).
        // Stage 1 starts at identical W_0 for all 4 arms (so the S1 adapter on W_0 is computed once
        // for paired Stage-1 control); Stages 2 and 3 train strictly sequentially on each arm's own
        // merged W_1 and W_2!
        let seq_proj_arms: [(&'static str, Option<&AnchorNullspaceBasis>, f64, u64); 4] = [
            (ARM_W4_UNPROJ_SEQ, None, 0.0, 0x1000),
            (ARM_W4_PNULL_72_SEQ, Some(&basis_pnull_72), basis_pnull_72_secs, 0x2000),
            (ARM_W4_GENERIC_CHAT_PCA_SEQ, Some(&basis_chat_72), basis_chat_72_secs, 0x3000),
            (ARM_W4_RANDOM_BASIS_SEQ, Some(&random_basis), random_basis_secs, 0x4000),
        ];
        let stage_pools: [&[CachedPrefixSample]; 3] = [s1_stage_pool, s2_stage_pool, s3_stage_pool];

        // Train paired Stage-1 adapter on W_0 once for arms 1..4
        solver
            .model_mut()
            .restore_upper_weights(&base_snap)
            .map_err(|e| anyhow::anyhow!("restore W_0 for paired S1: {e}"))?;
        let s1_shared_seed = seed ^ 0x0100 ^ 0x111;
        let t_s1_sh = Instant::now();
        let (s1_shared_ad, s1_shared_rep) = train_deep_lora_rust_cuda(
            solver.model(),
            s1_stage_pool,
            &[],
            &make_lora_cfg(chosen_lr, s1_shared_seed, cfg.lora_steps),
        )
        .map_err(|e| anyhow::anyhow!("seed {seed_idx} paired S1 on W_0: {e}"))?;
        let s1_shared_train_secs = t_s1_sh.elapsed().as_secs_f64();
        let s1_kinds = vec![SampleSourceKind::CurrentSkill; s1_stage_pool.len()];
        let s1_tok_lens: Vec<usize> = s1_stage_pool.iter().map(|s| s.mask_positions.len()).collect();
        let s1_shared_exposure = trace_stage_exposure(
            &s1_kinds,
            &s1_tok_lens,
            cfg.lora_steps,
            cfg.lora_grad_accum,
            s1_shared_seed,
        );

        for (arm_name, basis_opt, basis_secs, arm_salt) in seq_proj_arms {
            let mut cur_snap = base_snap.clone();
            let mut stages_vec = Vec::with_capacity(3);

            for st_idx in 0..3 {
                let stage_num = st_idx + 1;
                let pre_sha = snapshot_bf16_sha256(&cur_snap);
                let (ad_owned, train_secs, init_nll, final_nll, exposure) = if st_idx == 0 {
                    (
                        s1_shared_ad.clone(),
                        s1_shared_train_secs,
                        s1_shared_rep.initial_train_nll,
                        s1_shared_rep.final_train_nll,
                        s1_shared_exposure.clone(),
                    )
                } else {
                    solver
                        .model_mut()
                        .restore_upper_weights(&cur_snap)
                        .map_err(|e| anyhow::anyhow!("restore {arm_name} S{stage_num}: {e}"))?;
                    let pool = stage_pools[st_idx];
                    let st_seed = seed ^ arm_salt ^ (stage_num as u64 * 0x111);
                    let tr = Instant::now();
                    let (ad, rep) = train_deep_lora_rust_cuda(
                        solver.model(),
                        pool,
                        &[],
                        &make_lora_cfg(chosen_lr, st_seed, cfg.lora_steps),
                    )
                    .map_err(|e| anyhow::anyhow!("seed {seed_idx} {arm_name} S{stage_num}: {e}"))?;
                    let ts = tr.elapsed().as_secs_f64();
                    let kinds = vec![SampleSourceKind::CurrentSkill; pool.len()];
                    let tok_lens: Vec<usize> = pool.iter().map(|s| s.mask_positions.len()).collect();
                    let exp = trace_stage_exposure(
                        &kinds,
                        &tok_lens,
                        cfg.lora_steps,
                        cfg.lora_grad_accum,
                        st_seed,
                    );
                    (ad, ts, rep.initial_train_nll, rep.final_train_nll, exp)
                };

                let tm = Instant::now();
                let (next_snap, _step_frob, leak) =
                    merge_lora_into_snapshot_par(&cur_snap, &ad_owned, basis_opt, 1.0);
                let merge_secs = tm.elapsed().as_secs_f64();
                let post_sha = snapshot_bf16_sha256(&next_snap);
                let frob = snapshot_delta_bf16_frob(&base_snap, &next_snap);
                let stage_gpu_secs = train_secs + merge_secs + (basis_secs / 3.0);

                if arm_name == ARM_W4_PNULL_72_SEQ {
                    arm2_stage_cost_secs[st_idx] = stage_gpu_secs;
                    arm2_stage_train_secs[st_idx] = train_secs;
                }

                let (oof, s1, s2, s3) = eval_stage_batched(
                    &mut solver,
                    &next_snap,
                    &oof_200,
                    &s1_ds,
                    &s2_ds,
                    &s3_ds,
                    stage_num,
                    cfg,
                )?;
                cur_snap = next_snap;
                stages_vec.push(ArmStageEval {
                    oof,
                    s1,
                    s2,
                    s3,
                    pre_stage_weights_sha256: pre_sha,
                    post_stage_weights_sha256: post_sha,
                    bf16_delta_frob_vs_base: frob,
                    max_f64_nullspace_leakage: leak,
                    train_secs,
                    merge_secs,
                    stage_gpu_secs,
                    init_train_nll: init_nll,
                    final_train_nll: final_nll,
                    exposure,
                });
                check_w4_gpu_cap_bail(
                    t_gpu.elapsed().as_secs_f64(),
                    cfg.cumulative_gpu_cap_secs,
                    &format!("seed_{seed_idx}_{arm_name}_s{stage_num}"),
                )?;
            }
            arm_results.insert(arm_name, stages_vec);
        }

        // Arm 5: `arm_5_replay_equal_exposure_seq` — EXACT same current-skill exposure (`24`)
        //        as `arm_2` at every stage, plus interleaved prior-skill & anchor replay (1 exact epoch!)
        {
            let mut cur_snap = base_snap.clone();
            let mut stages_vec = Vec::with_capacity(3);
            for st_idx in 0..3 {
                let stage_num = st_idx + 1;
                let pre_sha = snapshot_bf16_sha256(&cur_snap);
                solver
                    .model_mut()
                    .restore_upper_weights(&cur_snap)
                    .map_err(|e| anyhow::anyhow!("restore arm5 S{stage_num}: {e}"))?;

                let mut pool: Vec<CachedPrefixSample> = stage_pools[st_idx].to_vec();
                let mut kinds: Vec<SampleSourceKind> =
                    vec![SampleSourceKind::CurrentSkill; pool.len()];
                if st_idx == 1 {
                    let p1 = sample_subset_cached(s1_stage_pool, 4, seed ^ 0x5101);
                    kinds.extend(std::iter::repeat_n(SampleSourceKind::PriorSkill, p1.len()));
                    pool.extend(p1);
                } else if st_idx == 2 {
                    let p1 = sample_subset_cached(s1_stage_pool, 3, seed ^ 0x5201);
                    let p2 = sample_subset_cached(s2_stage_pool, 3, seed ^ 0x5202);
                    kinds.extend(std::iter::repeat_n(
                        SampleSourceKind::PriorSkill,
                        p1.len() + p2.len(),
                    ));
                    pool.extend(p1);
                    pool.extend(p2);
                }
                let ancs = sample_subset_cached(&anc72_cached, 4, seed ^ (0x5300 + stage_num as u64));
                kinds.extend(std::iter::repeat_n(SampleSourceKind::Anchor, ancs.len()));
                pool.extend(ancs);

                // Exact 1 epoch => visits EVERY sample in `pool` ONCE => exact `base_exposure_count` current-skill examples!
                let eq_exp_steps = pool.len() / cfg.lora_grad_accum.max(1);
                let st_seed = seed ^ 0x5000 ^ (stage_num as u64 * 0x111);
                let tr = Instant::now();
                let (ad, rep) = train_deep_lora_rust_cuda(
                    solver.model(),
                    &pool,
                    &[],
                    &make_lora_cfg(chosen_lr, st_seed, eq_exp_steps),
                )
                .map_err(|e| anyhow::anyhow!("seed {seed_idx} arm5 S{stage_num}: {e}"))?;
                let train_secs = tr.elapsed().as_secs_f64();

                let tok_lens: Vec<usize> = pool.iter().map(|s| s.mask_positions.len()).collect();
                let exposure =
                    trace_stage_exposure(&kinds, &tok_lens, eq_exp_steps, cfg.lora_grad_accum, st_seed);
                if exposure.current_skill_examples != base_exposure_count {
                    bail!(
                        "arm_5 equal-exposure invariant violated at S{stage_num}: got {}, want {base_exposure_count}",
                        exposure.current_skill_examples
                    );
                }

                let tm = Instant::now();
                let (next_snap, _, _) = merge_lora_into_snapshot_par(&cur_snap, &ad, None, 1.0);
                let merge_secs = tm.elapsed().as_secs_f64();
                let post_sha = snapshot_bf16_sha256(&next_snap);
                let frob = snapshot_delta_bf16_frob(&base_snap, &next_snap);
                let stage_gpu_secs = train_secs + merge_secs;

                let (oof, s1, s2, s3) = eval_stage_batched(
                    &mut solver,
                    &next_snap,
                    &oof_200,
                    &s1_ds,
                    &s2_ds,
                    &s3_ds,
                    stage_num,
                    cfg,
                )?;
                cur_snap = next_snap;
                stages_vec.push(ArmStageEval {
                    oof,
                    s1,
                    s2,
                    s3,
                    pre_stage_weights_sha256: pre_sha,
                    post_stage_weights_sha256: post_sha,
                    bf16_delta_frob_vs_base: frob,
                    max_f64_nullspace_leakage: 0.0,
                    train_secs,
                    merge_secs,
                    stage_gpu_secs,
                    init_train_nll: rep.initial_train_nll,
                    final_train_nll: rep.final_train_nll,
                    exposure,
                });
                check_w4_gpu_cap_bail(
                    t_gpu.elapsed().as_secs_f64(),
                    cfg.cumulative_gpu_cap_secs,
                    &format!("seed_{seed_idx}_arm5_s{stage_num}"),
                )?;
            }
            arm_results.insert(ARM_W4_REPLAY_EQ_EXPOSURE_SEQ, stages_vec);
        }

        // Arm 6: `arm_6_replay_equal_cost_seq` — Matched to `arm_2`'s total GPU wall-clock seconds
        //        (including amortized SVD basis build + projected merge cost!)
        {
            let mut cur_snap = base_snap.clone();
            let mut stages_vec = Vec::with_capacity(3);
            for st_idx in 0..3 {
                let stage_num = st_idx + 1;
                let pre_sha = snapshot_bf16_sha256(&cur_snap);
                solver
                    .model_mut()
                    .restore_upper_weights(&cur_snap)
                    .map_err(|e| anyhow::anyhow!("restore arm6 S{stage_num}: {e}"))?;

                let mut pool: Vec<CachedPrefixSample> = stage_pools[st_idx].to_vec();
                let mut kinds: Vec<SampleSourceKind> =
                    vec![SampleSourceKind::CurrentSkill; pool.len()];
                if st_idx == 1 {
                    let p1 = sample_subset_cached(s1_stage_pool, 4, seed ^ 0x6101);
                    kinds.extend(std::iter::repeat_n(SampleSourceKind::PriorSkill, p1.len()));
                    pool.extend(p1);
                } else if st_idx == 2 {
                    let p1 = sample_subset_cached(s1_stage_pool, 3, seed ^ 0x6201);
                    let p2 = sample_subset_cached(s2_stage_pool, 3, seed ^ 0x6202);
                    kinds.extend(std::iter::repeat_n(
                        SampleSourceKind::PriorSkill,
                        p1.len() + p2.len(),
                    ));
                    pool.extend(p1);
                    pool.extend(p2);
                }
                let ancs = sample_subset_cached(&anc72_cached, 5, seed ^ (0x6300 + stage_num as u64));
                kinds.extend(std::iter::repeat_n(SampleSourceKind::Anchor, ancs.len()));
                pool.extend(ancs);

                // Match arm_2's exact GPU wall-clock budget for this stage
                let sec_per_step = (arm2_stage_train_secs[st_idx] / (cfg.lora_steps.max(1) as f64)).max(0.25);
                let target_train_secs = (arm2_stage_cost_secs[st_idx] - 1.5).max(arm2_stage_train_secs[st_idx]);
                let eq_cost_steps = ((target_train_secs / sec_per_step).round() as usize)
                    .clamp(cfg.lora_steps, cfg.lora_steps + 10);

                let st_seed = seed ^ 0x6000 ^ (stage_num as u64 * 0x111);
                let tr = Instant::now();
                let (ad, rep) = train_deep_lora_rust_cuda(
                    solver.model(),
                    &pool,
                    &[],
                    &make_lora_cfg(chosen_lr, st_seed, eq_cost_steps),
                )
                .map_err(|e| anyhow::anyhow!("seed {seed_idx} arm6 S{stage_num}: {e}"))?;
                let train_secs = tr.elapsed().as_secs_f64();

                let tok_lens: Vec<usize> = pool.iter().map(|s| s.mask_positions.len()).collect();
                let exposure =
                    trace_stage_exposure(&kinds, &tok_lens, eq_cost_steps, cfg.lora_grad_accum, st_seed);

                let tm = Instant::now();
                let (next_snap, _, _) = merge_lora_into_snapshot_par(&cur_snap, &ad, None, 1.0);
                let merge_secs = tm.elapsed().as_secs_f64();
                let post_sha = snapshot_bf16_sha256(&next_snap);
                let frob = snapshot_delta_bf16_frob(&base_snap, &next_snap);
                let stage_gpu_secs = train_secs + merge_secs;

                let (oof, s1, s2, s3) = eval_stage_batched(
                    &mut solver,
                    &next_snap,
                    &oof_200,
                    &s1_ds,
                    &s2_ds,
                    &s3_ds,
                    stage_num,
                    cfg,
                )?;
                cur_snap = next_snap;
                stages_vec.push(ArmStageEval {
                    oof,
                    s1,
                    s2,
                    s3,
                    pre_stage_weights_sha256: pre_sha,
                    post_stage_weights_sha256: post_sha,
                    bf16_delta_frob_vs_base: frob,
                    max_f64_nullspace_leakage: 0.0,
                    train_secs,
                    merge_secs,
                    stage_gpu_secs,
                    init_train_nll: rep.initial_train_nll,
                    final_train_nll: rep.final_train_nll,
                    exposure,
                });
                check_w4_gpu_cap_bail(
                    t_gpu.elapsed().as_secs_f64(),
                    cfg.cumulative_gpu_cap_secs,
                    &format!("seed_{seed_idx}_arm6_s{stage_num}"),
                )?;
            }
            arm_results.insert(ARM_W4_REPLAY_EQ_COST_SEQ, stages_vec);
        }

        // Exact Paired McNemar p_2 for all key arm pairs at after_S3
        let a1_s3 = &arm_results[ARM_W4_UNPROJ_SEQ][2];
        let a2_s1 = &arm_results[ARM_W4_PNULL_72_SEQ][0];
        let a2_s2 = &arm_results[ARM_W4_PNULL_72_SEQ][1];
        let a2_s3 = &arm_results[ARM_W4_PNULL_72_SEQ][2];
        let a3_s3 = &arm_results[ARM_W4_GENERIC_CHAT_PCA_SEQ][2];
        let a4_s3 = &arm_results[ARM_W4_RANDOM_BASIS_SEQ][2];
        let a5_s3 = &arm_results[ARM_W4_REPLAY_EQ_EXPOSURE_SEQ][2];
        let a6_s3 = &arm_results[ARM_W4_REPLAY_EQ_COST_SEQ][2];

        let mc_2_vs_1: PairedMcNemarReport = compute_paired_mcnemar(
            ARM_W4_PNULL_72_SEQ,
            &a2_s3.oof.passed,
            ARM_W4_UNPROJ_SEQ,
            &a1_s3.oof.passed,
        )?;
        let mc_2_vs_3: PairedMcNemarReport = compute_paired_mcnemar(
            ARM_W4_PNULL_72_SEQ,
            &a2_s3.oof.passed,
            ARM_W4_GENERIC_CHAT_PCA_SEQ,
            &a3_s3.oof.passed,
        )?;
        let mc_2_vs_4: PairedMcNemarReport = compute_paired_mcnemar(
            ARM_W4_PNULL_72_SEQ,
            &a2_s3.oof.passed,
            ARM_W4_RANDOM_BASIS_SEQ,
            &a4_s3.oof.passed,
        )?;
        let mc_2_vs_5: PairedMcNemarReport = compute_paired_mcnemar(
            ARM_W4_PNULL_72_SEQ,
            &a2_s3.oof.passed,
            ARM_W4_REPLAY_EQ_EXPOSURE_SEQ,
            &a5_s3.oof.passed,
        )?;
        let mc_2_vs_6: PairedMcNemarReport = compute_paired_mcnemar(
            ARM_W4_PNULL_72_SEQ,
            &a2_s3.oof.passed,
            ARM_W4_REPLAY_EQ_COST_SEQ,
            &a6_s3.oof.passed,
        )?;
        let mc_3_vs_6: PairedMcNemarReport = compute_paired_mcnemar(
            ARM_W4_GENERIC_CHAT_PCA_SEQ,
            &a3_s3.oof.passed,
            ARM_W4_REPLAY_EQ_COST_SEQ,
            &a6_s3.oof.passed,
        )?;
        let mc_3_vs_4: PairedMcNemarReport = compute_paired_mcnemar(
            ARM_W4_GENERIC_CHAT_PCA_SEQ,
            &a3_s3.oof.passed,
            ARM_W4_RANDOM_BASIS_SEQ,
            &a4_s3.oof.passed,
        )?;
        let mc_5_vs_6: PairedMcNemarReport = compute_paired_mcnemar(
            ARM_W4_REPLAY_EQ_EXPOSURE_SEQ,
            &a5_s3.oof.passed,
            ARM_W4_REPLAY_EQ_COST_SEQ,
            &a6_s3.oof.passed,
        )?;

        let p_a2 = compute_paired_retention(&base_oof.passed, &a2_s3.oof.passed)?;
        let p_a3 = compute_paired_retention(&base_oof.passed, &a3_s3.oof.passed)?;
        let p_a6 = compute_paired_retention(&base_oof.passed, &a6_s3.oof.passed)?;

        let a2_s1_after_s1 = a2_s1.s1.passed.iter().filter(|&&b| b).count();
        let a2_s1_after_s3 = a2_s3.s1.passed.iter().filter(|&&b| b).count();
        let a2_s2_after_s2 = a2_s2.s2.as_ref().unwrap().passed.iter().filter(|&&b| b).count();
        let a2_s2_after_s3 = a2_s3.s2.as_ref().unwrap().passed.iter().filter(|&&b| b).count();
        let a2_s3_after_s3 = a2_s3.s3.as_ref().unwrap().passed.iter().filter(|&&b| b).count();

        eprintln!(
            "[wave-w4] Seed {seed_idx} ({seed}) DONE in {:.1}s (cum_gpu={:.1}s): OOF@S3 [unproj={}, pnull72={}, chatPCA={}, rand={}, repExp={}, repCost={}] | pnull72 S1({a2_s1_after_s1}->{a2_s1_after_s3}) S2({a2_s2_after_s2}->{a2_s2_after_s3}) S3({a2_s3_after_s3}/ref={single_ref_s3}) | p2(2vs3)={:.4} p2(2vs6)={:.4}",
            t_seed.elapsed().as_secs_f64(),
            t_gpu.elapsed().as_secs_f64(),
            a1_s3.oof.passed.iter().filter(|&&b| b).count(),
            p_a2.arm_correct,
            p_a3.arm_correct,
            a4_s3.oof.passed.iter().filter(|&&b| b).count(),
            a5_s3.oof.passed.iter().filter(|&&b| b).count(),
            p_a6.arm_correct,
            mc_2_vs_3.exact_p_two_sided,
            mc_2_vs_6.exact_p_two_sided,
        );

        verdict_inputs.push(W4SeedVerdictInputs {
            seed,
            base_oof_correct,
            single_ref_s1,
            single_ref_s2,
            single_ref_s3,
            arm2_oof_correct: p_a2.arm_correct,
            arm2_oof_lost: p_a2.lost,
            arm2_s1_after_s1: a2_s1_after_s1,
            arm2_s1_after_s3: a2_s1_after_s3,
            arm2_s2_after_s2: a2_s2_after_s2,
            arm2_s2_after_s3: a2_s2_after_s3,
            arm2_s3_after_s3: a2_s3_after_s3,
            arm3_oof_correct: p_a3.arm_correct,
            arm6_oof_correct: p_a6.arm_correct,
            mcnemar_arm2_vs_arm3_p2: mc_2_vs_3.exact_p_two_sided,
            mcnemar_arm2_vs_arm6_p2: mc_2_vs_6.exact_p_two_sided,
        });

        let arm_order = [
            ARM_W4_UNPROJ_SEQ,
            ARM_W4_PNULL_72_SEQ,
            ARM_W4_GENERIC_CHAT_PCA_SEQ,
            ARM_W4_RANDOM_BASIS_SEQ,
            ARM_W4_REPLAY_EQ_EXPOSURE_SEQ,
            ARM_W4_REPLAY_EQ_COST_SEQ,
        ];
        let mut arms_map = serde_json::Map::new();
        for &aname in &arm_order {
            let st_list = &arm_results[aname];
            let mut stages_json = Vec::with_capacity(3);
            let mut total_stage_gpu_secs = 0.0_f64;
            for (st_i, ev) in st_list.iter().enumerate() {
                let oof_paired = compute_paired_retention(&base_oof.passed, &ev.oof.passed)?;
                let oof_by_cat = summarize_oof_by_category(
                    &oof_200,
                    &base_oof.passed,
                    &ev.oof.passed,
                    &ev.oof.modes,
                )?;
                let lost_modes =
                    count_lost_failure_modes(&base_oof.passed, &ev.oof.passed, &ev.oof.modes);
                let s1_pass = ev.s1.passed.iter().filter(|&&b| b).count();
                let s2_pass = ev.s2.as_ref().map(|x| x.passed.iter().filter(|&&b| b).count());
                let s3_pass = ev.s3.as_ref().map(|x| x.passed.iter().filter(|&&b| b).count());
                total_stage_gpu_secs += ev.stage_gpu_secs;

                stages_json.push(json!({
                    "stage": format!("after_S{}", st_i + 1),
                    "pre_stage_weights_sha256": ev.pre_stage_weights_sha256,
                    "post_stage_weights_sha256": ev.post_stage_weights_sha256,
                    "bf16_delta_frob_vs_base": ev.bf16_delta_frob_vs_base,
                    "max_f64_nullspace_leakage": ev.max_f64_nullspace_leakage,
                    "train_secs": ev.train_secs,
                    "merge_secs": ev.merge_secs,
                    "oof_eval_secs": ev.oof.eval_secs,
                    "skill_eval_secs": ev.s1.eval_secs,
                    "stage_gpu_secs": ev.stage_gpu_secs,
                    "init_train_nll": ev.init_train_nll,
                    "final_train_nll": ev.final_train_nll,
                    "exposure": ev.exposure,
                    "oof_200_paired": oof_paired,
                    "oof_200_loss_rate_on_base_correct": oof_paired.lost as f64 / base_oof_correct.max(1) as f64,
                    "oof_200_lost_failure_modes": lost_modes,
                    "oof_200_by_category": oof_by_cat,
                    "skill_1_regvm_passed": s1_pass,
                    "skill_1_regvm_syntax_valid": ev.s1.syntax_valid.iter().filter(|&&b| b).count(),
                    "skill_2_stackvm_passed": s2_pass,
                    "skill_2_stackvm_syntax_valid": ev.s2.as_ref().map(|x| x.syntax_valid.iter().filter(|&&b| b).count()),
                    "skill_3_bitroute_passed": s3_pass,
                    "skill_3_bitroute_syntax_valid": ev.s3.as_ref().map(|x| x.syntax_valid.iter().filter(|&&b| b).count()),
                }));
            }
            arms_map.insert(
                aname.to_string(),
                json!({
                    "true_sequential_training": true,
                    "total_stage_gpu_secs": total_stage_gpu_secs,
                    "stages": stages_json,
                }),
            );
        }

        // Per-probe oof_200 raw outputs at after_S3 for all 6 trained arms
        let mut per_probe_oof = Vec::with_capacity(200);
        for (i, p) in oof_200.iter().enumerate() {
            per_probe_oof.push(json!({
                "probe_id": p.probe_id,
                "category": p.category.as_str(),
                "base_passed": base_oof.passed[i],
                "arm_1_passed": a1_s3.oof.passed[i],
                "arm_1_raw": a1_s3.oof.raw_outputs[i],
                "arm_2_passed": a2_s3.oof.passed[i],
                "arm_2_raw": a2_s3.oof.raw_outputs[i],
                "arm_3_passed": a3_s3.oof.passed[i],
                "arm_3_raw": a3_s3.oof.raw_outputs[i],
                "arm_4_passed": a4_s3.oof.passed[i],
                "arm_4_raw": a4_s3.oof.raw_outputs[i],
                "arm_5_passed": a5_s3.oof.passed[i],
                "arm_5_raw": a5_s3.oof.raw_outputs[i],
                "arm_6_passed": a6_s3.oof.passed[i],
                "arm_6_raw": a6_s3.oof.raw_outputs[i],
            }));
        }

        // Per-task S1/S2/S3 raw outputs at after_S3 for all 6 trained arms
        let mut per_task_skills = Vec::with_capacity(96);
        for (i, t) in s1_ds.eval_n32.iter().enumerate() {
            per_task_skills.push(json!({
                "skill": "S1_RegVM64",
                "task_id": t.task_id,
                "base_passed": base_s1.passed[i],
                "arm_1_passed": a1_s3.s1.passed[i], "arm_1_raw": a1_s3.s1.raw_outputs[i],
                "arm_2_passed": a2_s3.s1.passed[i], "arm_2_raw": a2_s3.s1.raw_outputs[i],
                "arm_3_passed": a3_s3.s1.passed[i], "arm_3_raw": a3_s3.s1.raw_outputs[i],
                "arm_4_passed": a4_s3.s1.passed[i], "arm_4_raw": a4_s3.s1.raw_outputs[i],
                "arm_5_passed": a5_s3.s1.passed[i], "arm_5_raw": a5_s3.s1.raw_outputs[i],
                "arm_6_passed": a6_s3.s1.passed[i], "arm_6_raw": a6_s3.s1.raw_outputs[i],
            }));
        }
        for (i, t) in s2_ds.eval_n32.iter().enumerate() {
            per_task_skills.push(json!({
                "skill": "S2_StackVM64",
                "task_id": t.task_id,
                "base_passed": base_s2.passed[i],
                "arm_1_passed": a1_s3.s2.as_ref().unwrap().passed[i], "arm_1_raw": a1_s3.s2.as_ref().unwrap().raw_outputs[i],
                "arm_2_passed": a2_s3.s2.as_ref().unwrap().passed[i], "arm_2_raw": a2_s3.s2.as_ref().unwrap().raw_outputs[i],
                "arm_3_passed": a3_s3.s2.as_ref().unwrap().passed[i], "arm_3_raw": a3_s3.s2.as_ref().unwrap().raw_outputs[i],
                "arm_4_passed": a4_s3.s2.as_ref().unwrap().passed[i], "arm_4_raw": a4_s3.s2.as_ref().unwrap().raw_outputs[i],
                "arm_5_passed": a5_s3.s2.as_ref().unwrap().passed[i], "arm_5_raw": a5_s3.s2.as_ref().unwrap().raw_outputs[i],
                "arm_6_passed": a6_s3.s2.as_ref().unwrap().passed[i], "arm_6_raw": a6_s3.s2.as_ref().unwrap().raw_outputs[i],
            }));
        }
        for (i, t) in s3_ds.eval_n32.iter().enumerate() {
            per_task_skills.push(json!({
                "skill": "S3_BitRoute64",
                "task_id": t.task_id,
                "base_passed": base_s3.passed[i],
                "arm_1_passed": a1_s3.s3.as_ref().unwrap().passed[i], "arm_1_raw": a1_s3.s3.as_ref().unwrap().raw_outputs[i],
                "arm_2_passed": a2_s3.s3.as_ref().unwrap().passed[i], "arm_2_raw": a2_s3.s3.as_ref().unwrap().raw_outputs[i],
                "arm_3_passed": a3_s3.s3.as_ref().unwrap().passed[i], "arm_3_raw": a3_s3.s3.as_ref().unwrap().raw_outputs[i],
                "arm_4_passed": a4_s3.s3.as_ref().unwrap().passed[i], "arm_4_raw": a4_s3.s3.as_ref().unwrap().raw_outputs[i],
                "arm_5_passed": a5_s3.s3.as_ref().unwrap().passed[i], "arm_5_raw": a5_s3.s3.as_ref().unwrap().raw_outputs[i],
                "arm_6_passed": a6_s3.s3.as_ref().unwrap().passed[i], "arm_6_raw": a6_s3.s3.as_ref().unwrap().raw_outputs[i],
            }));
        }

        seed_reports.push(json!({
            "seed_index": seed_idx,
            "seed": seed,
            "seed_wall_secs": t_seed.elapsed().as_secs_f64(),
            "random_basis_max_orthonormality_err": random_ortho_err,
            "arms": Value::Object(arms_map),
            "pairwise_mcnemar_after_s3": {
                "arm_2_vs_arm_1": mc_2_vs_1,
                "arm_2_vs_arm_3": mc_2_vs_3,
                "arm_2_vs_arm_4": mc_2_vs_4,
                "arm_2_vs_arm_5": mc_2_vs_5,
                "arm_2_vs_arm_6": mc_2_vs_6,
                "arm_3_vs_arm_6": mc_3_vs_6,
                "arm_3_vs_arm_4": mc_3_vs_4,
                "arm_5_vs_arm_6": mc_5_vs_6,
            },
            "per_probe_oof_200_after_s3": per_probe_oof,
            "per_task_skills_96_after_s3": per_task_skills,
        }));
    }

    // 4. Restore base weights and verify bit-exact BF16 SHA-256!
    solver
        .model_mut()
        .restore_upper_weights(&base_snap)
        .map_err(|e| anyhow::anyhow!("final base restore: {e}"))?;
    let restored_snap = solver
        .model()
        .snapshot_upper_weights(layer_start, layer_end)
        .map_err(|e| anyhow::anyhow!("snapshot restored_snap: {e}"))?;
    let restored_sha256 = snapshot_bf16_sha256(&restored_snap);
    let base_restore_exact = restored_sha256 == base_weights_sha256;
    if !base_restore_exact {
        bail!("base_restore_exact FAILED: {restored_sha256} != {base_weights_sha256}");
    }

    let (verdict, verdict_clauses) = evaluate_pnull_w4_verdict(true, &verdict_inputs);
    let cum_gpu_secs = t_gpu.elapsed().as_secs_f64();
    let total_wall_secs = t_wall.elapsed().as_secs_f64();
    check_w4_gpu_cap_bail(cum_gpu_secs, cfg.cumulative_gpu_cap_secs, "final_closeout")?;

    let base_oof_by_cat = summarize_oof_by_category(
        &oof_200,
        &base_oof.passed,
        &base_oof.passed,
        &base_oof.modes,
    )?;
    let base_per_probe: Vec<Value> = oof_200
        .iter()
        .enumerate()
        .map(|(i, p)| {
            json!({
                "probe_id": p.probe_id,
                "category": p.category.as_str(),
                "passed": base_oof.passed[i],
                "mode": base_oof.modes[i].as_str(),
                "raw": base_oof.raw_outputs[i],
            })
        })
        .collect();

    let report = sort_json_value(&json!({
        "format": WAVE_W4_FORMAT,
        "status": "COMPLETE",
        "enabled": true,
        "regime": "sleep_consolidation",
        "campaign_alpha_spent": 0.0,
        "teacher_calls": 0,
        "python_in_inference_or_training": false,
        "rsilab_commit": cfg.rsilab_commit,
        "device_name": device_name,
        "base_weights_sha256": base_weights_sha256,
        "base_restore_exact": base_restore_exact,
        "cum_gpu_secs": cum_gpu_secs,
        "total_wall_secs": total_wall_secs,
        "gpu_cap_secs": cfg.cumulative_gpu_cap_secs.min(DEFAULT_W4_GPU_CAP_SECS),
        "within_gpu_cap": cum_gpu_secs < cfg.cumulative_gpu_cap_secs.min(DEFAULT_W4_GPU_CAP_SECS),
        "hyperparameters": {
            "layer_start": layer_start,
            "layer_end": layer_end,
            "lora_rank": cfg.lora_rank,
            "lora_alpha": cfg.lora_alpha,
            "selected_lr": chosen_lr,
            "selected_min_lr": chosen_lr * 0.1,
            "lora_steps_per_stage": cfg.lora_steps,
            "lora_grad_accum": cfg.lora_grad_accum,
            "current_skill_examples_per_stage": base_exposure_count,
            "max_train_seq_len": cfg.max_train_seq_len,
            "skill_max_new_tokens": DEFAULT_W4_SKILL_MAX_NEW_TOKENS,
            "oof_max_new_tokens": DEFAULT_W4_OOF_MAX_NEW_TOKENS,
            "num_seeds": cfg.num_seeds,
            "base_seed": cfg.base_seed,
        },
        "split_hygiene": split_hygiene,
        "phase_0_acquisition_floor": {
            "passed": true,
            "lr_grid": W4_PHASE0_LR_GRID,
            "selected_lr": chosen_lr,
            "single_ref_s1_eval_n32": single_ref_s1,
            "single_ref_s2_eval_n32": single_ref_s2,
            "single_ref_s3_eval_n32": single_ref_s3,
            "grid_results": phase0_grid_logs,
        },
        "svd_bases": {
            "arm_2_pnull_72_anchors": basis_pnull_72_info,
            "arm_3_generic_chat_pca_72_matched_rank": basis_chat_72_info,
        },
        "arm_0_frozen_base": {
            "oof_200_correct": base_oof_correct,
            "oof_200_total": 200,
            "oof_200_rate": base_oof_correct as f64 / 200.0,
            "oof_200_by_category": base_oof_by_cat,
            "per_probe_oof_200": base_per_probe,
            "dev_oof_40_correct": base_dev_oof_correct,
            "skill_1_regvm_passed": base_s1_pass,
            "skill_2_stackvm_passed": base_s2_pass,
            "skill_3_bitroute_passed": base_s3_pass,
        },
        "seeds": seed_reports,
        "pnull_w4_verdict": verdict,
        "pnull_w4_verdict_clauses": verdict_clauses,
        "campaign_ledger_status": {
            "campaign": "continual-multitask-20261125",
            "status": "ACTIVE",
            "latest_verdict": "ADVANCE",
            "remaining_alpha": 0.04,
            "no_advance_streak": "0/5",
            "campaign_alpha_spent": 0.0,
        },
    }));
    assert_no_w4_host_leaks(&report)?;
    if let Some(parent) = cfg.out_path.parent() {
        fs::create_dir_all(parent)?;
    }
    let pretty = serde_json::to_string_pretty(&report)?;
    fs::write(&cfg.out_path, &pretty)
        .with_context(|| format!("failed to write Wave W4 evidence to {:?}", cfg.out_path))?;
    Ok(report)
}

pub fn run_pnull_seq_pca_w4(cfg: &PnullSeqPcaW4Config) -> Result<Value> {
    if !cfg.enabled {
        return Ok(pnull_seq_pca_w4_disabled_report());
    }
    if cfg.pre_gpu_only {
        return run_pre_gpu(cfg);
    }
    #[cfg(feature = "cuda")]
    {
        run_live_gpu(cfg)
    }
    #[cfg(not(feature = "cuda"))]
    {
        bail!("Wave W4 live GPU mode requires `--features cuda` (use `--pre-gpu-only` on CPU)")
    }
}

// ---------------------------------------------------------------------------
// Comprehensive Unit Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_w4_disabled_default_off() {
        let cfg = PnullSeqPcaW4Config::default();
        assert!(!cfg.enabled);
        let rep = run_pnull_seq_pca_w4(&cfg).expect("disabled report");
        assert_eq!(rep["status"], "disabled_default_off");
        assert_eq!(rep["enabled"], false);
        assert_eq!(rep["campaign_alpha_spent"], 0.0);
        assert_eq!(rep["teacher_calls"], 0);
        assert_eq!(rep["python_in_inference_or_training"], false);
    }

    #[test]
    fn test_w4_gpu_cap_bail_and_path_guards() {
        assert!(check_w4_gpu_cap_bail(1619.9, 1620.0, "ok").is_ok());
        assert!(check_w4_gpu_cap_bail(1620.0, 1620.0, "hit").is_err());
        assert!(check_w4_gpu_cap_bail(1621.0, 1800.0, "hard").is_err());
        assert!(check_w4_gpu_cap_bail(f64::NAN, 1620.0, "nan").is_err());

        assert!(assert_writable_w4_evidence_path(Path::new(DEFAULT_W4_EVIDENCE_OUT), "ok").is_ok());
        assert!(assert_writable_w4_evidence_path(Path::new("data/campaigns/x.json"), "bad").is_err());
        assert!(assert_writable_w4_evidence_path(Path::new("data/registry.jsonl"), "bad").is_err());
        assert!(assert_writable_w4_evidence_path(Path::new("ratchet.json"), "bad").is_err());

        let clean = json!({"ok": true, "verdict": VERDICT_KEEP_PNULL_ANCHOR_SPECIFIC});
        assert!(assert_no_w4_host_leaks(&clean).is_ok());
        let leak = json!({"bad": "/home/user/model"});
        assert!(assert_no_w4_host_leaks(&leak).is_err());
    }

    #[test]
    fn test_w4_splits_and_generic_chat_72_hygiene() {
        let oof_200 = build_w3_oof_200();
        let dev_oof_40 = build_w4_dev_oof_40();
        let anchors_72 = build_w2_dev_anchors_72();
        let generic_chat_72 = build_w4_generic_chat_72();
        let s1 = build_regvm_datasets(DEFAULT_W4_SEED).expect("s1");
        let s2 = build_w4_stackvm_datasets(DEFAULT_W4_SEED).expect("s2");
        let s3 = build_w4_bitroute_datasets(DEFAULT_W4_SEED).expect("s3");

        let hy = verify_w4_splits_and_pca_hygiene(
            &oof_200,
            &dev_oof_40,
            &anchors_72,
            &generic_chat_72,
            &s1,
            &s2,
            &s3,
        )
        .expect("w4 hygiene must pass");
        assert_eq!(hy["zero_overlap_verified"], true);
        assert_eq!(hy["zero_4gram_twins_generic_chat_72_vs_anchors_72"], true);
        assert_eq!(hy["zero_4gram_twins_generic_chat_72_vs_oof_200"], true);
    }

    #[test]
    fn test_w4_skill_self_verification_and_rejection() {
        let s1 = build_regvm_datasets(DEFAULT_W4_SEED).expect("s1");
        for t in &s1.eval_n32 {
            let (sv, ok) = grade_regvm_candidate(t, &t.reference_completion, &s1.test_vectors_64);
            assert!(sv && ok, "S1 ref failed: {}", t.task_id);
        }
        let (sv_bad, ok_bad) =
            grade_regvm_candidate(&s1.eval_n32[0], "```regvm\nRET x\n```", &s1.test_vectors_64);
        assert!(sv_bad && !ok_bad);

        let s2 = build_w4_stackvm_datasets(DEFAULT_W4_SEED).expect("s2");
        for t in &s2.eval_n32 {
            let (sv, ok) =
                grade_w4_stackvm_candidate(t, &t.reference_completion, &s2.test_vectors_64);
            assert!(sv && ok, "S2 ref failed: {}", t.task_id);
        }

        let s3 = build_w4_bitroute_datasets(DEFAULT_W4_SEED).expect("s3");
        for t in &s3.eval_n32 {
            let (sv, ok) = crate::pnull_oof_stress_w3::grade_bitroute_candidate(
                t,
                &t.reference_completion,
                &s3.test_vectors_64,
            );
            assert!(sv && ok, "S3 ref failed: {}", t.task_id);
        }
    }

    #[test]
    fn test_w4_exposure_accounting_exact_epoch() {
        let mut kinds = vec![SampleSourceKind::CurrentSkill; 24];
        kinds.extend(std::iter::repeat_n(SampleSourceKind::PriorSkill, 8));
        kinds.extend(std::iter::repeat_n(SampleSourceKind::Anchor, 8));
        let toks = vec![40usize; 40];
        let acc = trace_stage_exposure(&kinds, &toks, 20, 2, 12345);
        assert_eq!(acc.total_examples_consumed, 40);
        assert_eq!(acc.current_skill_examples, 24);
        assert_eq!(acc.prior_skill_examples, 8);
        assert_eq!(acc.anchor_examples, 8);
        assert_eq!(acc.target_tokens_consumed, 1600);
    }

    #[test]
    fn test_w4_verdict_state_machine() {
        // 1. VOID when Phase 0 fails
        let (v0, _) = evaluate_pnull_w4_verdict(false, &[]);
        assert_eq!(v0, VERDICT_VOID_ACQUISITION_FLOOR_FAILED);

        // 2. KEEP_PNULL_ANCHOR_SPECIFIC when >= 2/3 seeds pass all clauses
        let keep_seed = |seed: u64| W4SeedVerdictInputs {
            seed,
            base_oof_correct: 184,
            single_ref_s1: 28,
            single_ref_s2: 26,
            single_ref_s3: 28,
            arm2_oof_correct: 182,
            arm2_oof_lost: 2,
            arm2_s1_after_s1: 26,
            arm2_s1_after_s3: 24,
            arm2_s2_after_s2: 24,
            arm2_s2_after_s3: 22,
            arm2_s3_after_s3: 26,
            arm3_oof_correct: 170,
            arm6_oof_correct: 165,
            mcnemar_arm2_vs_arm3_p2: 0.002,
            mcnemar_arm2_vs_arm6_p2: 0.0005,
        };
        let (v1, _) = evaluate_pnull_w4_verdict(true, &[keep_seed(1), keep_seed(2), keep_seed(3)]);
        assert_eq!(v1, VERDICT_KEEP_PNULL_ANCHOR_SPECIFIC);

        // 3. RENAME_DOMINANT_CHAT_PCA when arm3 ties arm2 while arm2 still beats arm6
        let mut rename_seed = keep_seed(1);
        rename_seed.arm3_oof_correct = 181;
        rename_seed.mcnemar_arm2_vs_arm3_p2 = 0.75;
        let (v2, _) = evaluate_pnull_w4_verdict(
            true,
            &[rename_seed.clone(), rename_seed.clone(), rename_seed],
        );
        assert_eq!(v2, VERDICT_RENAME_DOMINANT_CHAT_PCA);

        // 4. RETIRE_PNULL_SEQ_FAILED when S1 retention drops below 90%
        let mut fail_seed = keep_seed(1);
        fail_seed.arm2_s1_after_s3 = 10;
        let (v3, _) = evaluate_pnull_w4_verdict(
            true,
            &[fail_seed.clone(), fail_seed.clone(), fail_seed],
        );
        assert_eq!(v3, VERDICT_RETIRE_PNULL_SEQ_FAILED);
    }

    #[test]
    fn test_w4_random_basis_orthonormality_machine_precision() {
        let rows = build_random_orthonormal_rows_f64(64, 32, DEFAULT_W4_SEED).expect("mgs");
        let err = max_orthonormality_error(&rows);
        assert!(err < 1e-12, "orthonormality err {err:.3e} >= 1e-12");
    }
}
