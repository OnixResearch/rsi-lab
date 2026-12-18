//! Exact Rust mirror of `sim/scenarios.py`: scenario validation, canonical JSON,
//! `blake3` `scenario_hash`, `single_agent`, `cooperative_with`, `random_episode`,
//! seeded episode family generators (`nontrivial_local_vs_remote`, `harbor_shape`,
//! `delayed_fact`, `correction`, `changed_question`, `absent_correct`,
//! `invalid_candidates`, `no_comm`, `dependent`, `runtime_random`), and `sample_episode`.

use crate::intervene::Intervention;
use crate::py_random::PyRandom;
use crate::runtime::{ShardDoc, content_hash, find_value, hex_encode, search_documents};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use swarm_core::protocol::ValueRule;
use swarm_core::scenario::{
    Action, SCENARIO_FORMAT, SCENARIO_VERSION, Scenario, ScenarioAgent, ScenarioDocument,
    ScenarioEvent, ScenarioFact, ScenarioShard, ScenarioTask, Trigger,
};
use thiserror::Error;

pub const FORMAT: &str = SCENARIO_FORMAT;
pub const VERSION: u32 = SCENARIO_VERSION;
pub const MAX_ID: usize = 48;

pub const NONTRIVIAL_REMOTE_TOPICS: &[&str] = &["fuel", "ground", "mission", "orbit"];
pub const NONTRIVIAL_LOCAL_TOPICS: &[&str] = &["payload", "power", "schedule", "thermal"];
pub const NONTRIVIAL_UNIFORM_BUDGET: u64 = 58;
pub const NONTRIVIAL_TIMEOUT_MS: u64 = 1000;
pub const NONTRIVIAL_VARIANTS: &[&str] = &["remote_needed", "local_needed"];

pub const SAMPLE_CATEGORIES: &[&str] = &[
    "delayed_fact",
    "correction",
    "changed_question",
    "no_comm",
    "dependent",
    "runtime_random",
];

const IV_KINDS: &[&str] = &[
    "all",
    "finding,evidence_response",
    "delegate,evidence_request",
    "result",
    "ack",
    "progress",
    "correction",
    "finding,evidence_response,result",
];

const LABEL_WORDS: &[&str] = &[
    "correct",
    "best",
    "gold",
    "right answer",
    "wrong",
    "incorrect",
    "should choose",
    "recommended",
];

const BIRDS: &[&str] = &[
    "Kestrel",
    "Heron",
    "Osprey",
    "Plover",
    "Merlin",
    "Falcon",
    "Harrier",
    "Egret",
    "Ibis",
    "Petrel",
    "Tern",
    "Curlew",
    "Dunlin",
    "Avocet",
    "Bittern",
    "Condor",
    "Gannet",
    "Kite",
    "Lapwing",
    "Martin",
    "Nightjar",
    "Oriole",
    "Puffin",
    "Redstart",
    "Shrike",
    "Swift",
    "Warbler",
    "Wren",
    "Siskin",
    "Linnet",
    "Pipit",
    "Rook",
    "Stilt",
    "Teal",
    "Whimbrel",
    "Crane",
    "Fulmar",
    "Jacana",
    "Kittiwake",
    "Sandpiper",
];

const SYL: &[&str] = &[
    "ka", "ro", "vel", "tan", "mi", "sor", "el", "dra", "qu", "ny", "bel", "or", "zan", "ti",
    "mar", "len", "ko", "vi", "ra", "sel", "du", "per", "ist", "lo",
];

const MONTHS: &[&str] = &[
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
];

const TOPICS: &[&str] = &[
    "fuel",
    "ground",
    "mission",
    "orbit",
    "payload",
    "power",
    "schedule",
    "telemetry",
    "thermal",
];

const BRIEFS: &[&str] = &[
    "launch brief",
    "status report",
    "readiness summary",
    "handover note",
    "review packet",
];

const LABELS: &[&str] = &["Brief", "Report", "Summary", "Note"];

const CALLSIGNS: &[&str] = &[
    "lynx", "otter", "badger", "marten", "stoat", "vole", "hare", "mink", "bison", "ibex",
];

const EXTRA_CALLSIGNS: &[&str] = &["wren", "finch", "shrew", "pika", "newt", "lark"];

const TAG_ALPHABET: &[u8] = b"0123456789bcdfghjkmnpqrstvwxz";
const ANCHOR: &str = "mission_codename";

#[derive(Debug, Error)]
#[error("{0}")]
pub struct ScenarioError(pub String);

// ---------------------------------------------------------------------------- wrappers over swarm_core::scenario
pub fn validate_scenario_json(s: &Value) -> Result<Scenario, ScenarioError> {
    let sc: Scenario =
        serde_json::from_value(s.clone()).map_err(|e| ScenarioError(e.to_string()))?;
    sc.validate().map_err(|e| ScenarioError(e.to_string()))?;
    Ok(sc)
}

pub fn validate_scenario(sc: &Scenario) -> Result<(), ScenarioError> {
    sc.validate().map_err(|e| ScenarioError(e.to_string()))
}

pub fn canonical_scenario(sc: &Scenario) -> Value {
    serde_json::to_value(sc).expect("Scenario serializes to JSON Value")
}

pub fn scenario_json(sc: &Scenario) -> String {
    sc.to_json()
}

pub fn scenario_hash(sc: &Scenario) -> String {
    let pretty = sc.to_json();
    let digest = blake3::hash(pretty.as_bytes());
    hex_encode(&digest.as_bytes()[..8])
}

pub fn intervention_seed(eval_seed: u64, sc: &Scenario) -> u64 {
    let h = u64::from_str_radix(&scenario_hash(sc), 16).expect("8-byte hex parses as u64");
    eval_seed ^ h
}

pub fn single_agent(sc: &Scenario) -> Scenario {
    swarm_core::scenario::single_agent(sc)
}

pub fn cooperative(n: usize, seed: u64) -> Scenario {
    swarm_core::scenario::cooperative(n, seed)
}

pub fn cooperative_with(n: usize, seed: u64, dependent: bool) -> Scenario {
    swarm_core::scenario::cooperative_with(n, seed, dependent)
}

pub fn changed_question_event(sc: &Scenario) -> Option<ScenarioEvent> {
    swarm_core::scenario::changed_question_event(sc)
}

pub fn random_episode(seed: u64) -> Scenario {
    swarm_core::scenario::random_episode(seed)
}

pub fn has_dependencies(sc: &Scenario) -> bool {
    swarm_core::scenario::has_dependencies(sc)
}

pub fn codename_rule() -> ValueRule {
    swarm_core::scenario::codename_rule()
}

pub fn placeholders(query: &str) -> BTreeSet<String> {
    let mut out = BTreeSet::new();
    let mut rest = query;
    while let Some(i) = rest.find('{') {
        let tail = &rest[i + 1..];
        let Some(j) = tail.find('}') else { break };
        out.insert(tail[..j].to_string());
        rest = &tail[j + 1..];
    }
    out
}

pub fn episode_facts(sc: &Scenario) -> Vec<ScenarioFact> {
    let mut out: Vec<ScenarioFact> = sc
        .tasks
        .iter()
        .flat_map(|t| t.facts.iter().cloned())
        .collect();
    for e in &sc.events {
        if let Action::UpdateTask {
            facts: Some(facts), ..
        } = &e.action
        {
            out.extend(facts.iter().cloned());
        }
    }
    out
}

// ---------------------------------------------------------------------------- fact kinds
#[derive(Debug, Clone, Copy)]
enum ValueSpec {
    Int(usize, usize, &'static str),
    Choice(&'static [&'static str]),
    Date,
}

#[derive(Debug, Clone, Copy)]
struct FactKind {
    key: &'static str,
    topic: &'static str,
    sentence: &'static str,
    corrected: &'static str,
    query: &'static str,
    phrase: &'static str,
    values: ValueSpec,
}

fn fact_kinds_for(topic: &str) -> &'static [FactKind] {
    match topic {
        "orbit" => &[
            FactKind {
                key: "orbit_altitude",
                topic: "orbit",
                sentence: "The orbit altitude of {M} is {v}.",
                corrected: "The orbit altitude of {M} is now {v} after the trim burn.",
                query: "orbit altitude {M}",
                phrase: "orbit altitude",
                values: ValueSpec::Int(380, 900, "km"),
            },
            FactKind {
                key: "orbit_inclination",
                topic: "orbit",
                sentence: "The orbit inclination of {M} is {v}.",
                corrected: "The orbit inclination of {M} is now {v} after the plane change.",
                query: "orbit inclination {M}",
                phrase: "orbit inclination",
                values: ValueSpec::Int(10, 99, "degrees"),
            },
        ],
        "fuel" => &[
            FactKind {
                key: "fuel_type",
                topic: "fuel",
                sentence: "{M} uses {v} fuel for its ion thrusters.",
                corrected: "{M} now uses {v} fuel for its ion thrusters after the refit.",
                query: "{M} fuel",
                phrase: "fuel",
                values: ValueSpec::Choice(&["xenon", "krypton", "hydrazine", "argon", "iodine"]),
            },
            FactKind {
                key: "tank_pressure",
                topic: "fuel",
                sentence: "The tank pressure of {M} is {v}.",
                corrected: "The tank pressure of {M} is now {v} after venting.",
                query: "tank pressure {M}",
                phrase: "tank pressure",
                values: ValueSpec::Int(150, 350, "bar"),
            },
        ],
        "schedule" => &[
            FactKind {
                key: "launch_window",
                topic: "schedule",
                sentence: "The launch window for {M} opens on {v}.",
                corrected: "The launch window for {M} now opens on {v} after the slip.",
                query: "launch window {M}",
                phrase: "launch window",
                values: ValueSpec::Date,
            },
            FactKind {
                key: "review_date",
                topic: "schedule",
                sentence: "The design review of {M} is held on {v}.",
                corrected: "The design review of {M} is now held on {v} after the delay.",
                query: "design review {M}",
                phrase: "design review date",
                values: ValueSpec::Date,
            },
        ],
        "mission" => &[
            FactKind {
                key: "mission_codename",
                topic: "mission",
                sentence: "Mission {M} is the codename for the {v}.",
                corrected: "Mission {M} is now the codename for the {v}.",
                query: "{M} codename",
                phrase: "codename",
                values: ValueSpec::Choice(&[
                    "relay satellite",
                    "weather probe",
                    "survey drone",
                    "cargo tug",
                    "science buoy",
                    "radar mapper",
                ]),
            },
            FactKind {
                key: "mission_sponsor",
                topic: "mission",
                sentence: "The sponsor of mission {M} is the {v}.",
                corrected: "The sponsor of mission {M} is now the {v}.",
                query: "sponsor mission {M}",
                phrase: "sponsor",
                values: ValueSpec::Choice(&[
                    "coastal agency",
                    "polar institute",
                    "harbor authority",
                    "survey office",
                    "river council",
                ]),
            },
        ],
        "payload" => &[
            FactKind {
                key: "payload_mass",
                topic: "payload",
                sentence: "The payload mass of {M} is {v}.",
                corrected: "The payload mass of {M} is now {v} after the trim.",
                query: "payload mass {M}",
                phrase: "payload mass",
                values: ValueSpec::Int(40, 900, "kg"),
            },
            FactKind {
                key: "camera_model",
                topic: "payload",
                sentence: "The camera aboard {M} is the {v} imager.",
                corrected: "The camera aboard {M} is now the {v} imager.",
                query: "camera aboard {M}",
                phrase: "camera",
                values: ValueSpec::Choice(&["Lynx", "Otter", "Marten", "Badger", "Stoat"]),
            },
        ],
        "telemetry" => &[
            FactKind {
                key: "downlink_band",
                topic: "telemetry",
                sentence: "The downlink band of {M} is {v} band.",
                corrected: "The downlink band of {M} is now {v} band.",
                query: "downlink band {M}",
                phrase: "downlink band",
                values: ValueSpec::Choice(&["S", "X", "Ka", "Ku", "L"]),
            },
            FactKind {
                key: "telemetry_rate",
                topic: "telemetry",
                sentence: "The telemetry rate of {M} is {v}.",
                corrected: "The telemetry rate of {M} is now {v} after the upgrade.",
                query: "telemetry rate {M}",
                phrase: "telemetry rate",
                values: ValueSpec::Int(8, 512, "kbps"),
            },
        ],
        "power" => &[
            FactKind {
                key: "array_power",
                topic: "power",
                sentence: "The solar array of {M} produces {v}.",
                corrected: "The solar array of {M} now produces {v} after degradation.",
                query: "solar array {M}",
                phrase: "array power",
                values: ValueSpec::Int(200, 4000, "watts"),
            },
            FactKind {
                key: "battery_capacity",
                topic: "power",
                sentence: "The battery capacity of {M} is {v}.",
                corrected: "The battery capacity of {M} is now {v} after the swap.",
                query: "battery capacity {M}",
                phrase: "battery capacity",
                values: ValueSpec::Int(20, 200, "amp hours"),
            },
        ],
        "ground" => &[
            FactKind {
                key: "ground_station",
                topic: "ground",
                sentence: "The ground station for {M} is {v}.",
                corrected: "The ground station for {M} is now {v}.",
                query: "ground station {M}",
                phrase: "ground station",
                values: ValueSpec::Choice(&[
                    "Svalbard",
                    "Kiruna",
                    "Awarua",
                    "Wallops",
                    "Hartebeesthoek",
                    "Inuvik",
                ]),
            },
            FactKind {
                key: "contact_minutes",
                topic: "ground",
                sentence: "The daily contact time of {M} is {v}.",
                corrected: "The daily contact time of {M} is now {v}.",
                query: "contact time {M}",
                phrase: "contact time",
                values: ValueSpec::Int(10, 120, "minutes"),
            },
        ],
        "thermal" => &[
            FactKind {
                key: "radiator_limit",
                topic: "thermal",
                sentence: "The radiator limit of {M} is {v}.",
                corrected: "The radiator limit of {M} is now {v} after recalibration.",
                query: "radiator limit {M}",
                phrase: "radiator limit",
                values: ValueSpec::Int(250, 400, "kelvin"),
            },
            FactKind {
                key: "heater_setpoint",
                topic: "thermal",
                sentence: "The heater setpoint of {M} is {v}.",
                corrected: "The heater setpoint of {M} is now {v}.",
                query: "heater setpoint {M}",
                phrase: "heater setpoint",
                values: ValueSpec::Int(260, 310, "kelvin"),
            },
        ],
        _ => panic!("unknown topic {topic}"),
    }
}

fn role_for(topic: &str) -> &'static str {
    match topic {
        "orbit" => "orbital analyst",
        "fuel" => "propulsion engineer",
        "schedule" => "launch scheduler",
        "mission" => "mission planner",
        "payload" => "payload specialist",
        "telemetry" => "telemetry engineer",
        "power" => "power engineer",
        "ground" => "ground controller",
        "thermal" => "thermal engineer",
        _ => "specialist",
    }
}

fn doc_name_for(topic: &str) -> &'static str {
    match topic {
        "orbit" => "orbit",
        "fuel" => "propulsion",
        "schedule" => "schedule",
        "mission" => "brief",
        "payload" => "payload",
        "telemetry" => "telemetry",
        "power" => "power",
        "ground" => "ground",
        "thermal" => "thermal",
        _ => "doc",
    }
}

fn filler_for(topic: &str) -> &'static [&'static str] {
    match topic {
        "orbit" => &["Tracking summary.", "Inclination is nominal."],
        "fuel" => &[
            "Propulsion notes.",
            "Propellant logistics are reviewed yearly.",
        ],
        "schedule" => &["Range safety meets every morning."],
        "mission" => &["The ground segment is staffed around the clock."],
        "payload" => &["Payload integration is complete."],
        "telemetry" => &["Telemetry frames are archived nightly."],
        "power" => &["Power margins are tracked weekly."],
        "ground" => &["Antenna maintenance is scheduled monthly."],
        "thermal" => &["Thermal vacuum tests are finished."],
        _ => &["Notes."],
    }
}

pub fn base_tag(mut n: u64) -> String {
    let base = TAG_ALPHABET.len() as u64;
    let mut out = Vec::new();
    loop {
        let r = (n % base) as usize;
        n /= base;
        out.push(TAG_ALPHABET[r] as char);
        if n == 0 {
            out.reverse();
            return out.into_iter().collect();
        }
    }
}

pub fn has_label_word(text: &str) -> bool {
    let low = text.to_lowercase();
    LABEL_WORDS.iter().any(|w| low.contains(w))
}

fn capitalize_ascii(s: &str) -> String {
    let mut chars = s.chars();
    match chars.next() {
        None => String::new(),
        Some(first) => {
            let mut out = first.to_uppercase().to_string();
            out.push_str(&chars.as_str().to_lowercase());
            out
        }
    }
}

// ---------------------------------------------------------------------------- EpisodeSpec & Knobs
pub type NearMissSpec = (String, String, String, Vec<String>);

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct EpisodeKnobs {
    #[serde(default)]
    pub link_ms: u64,
    #[serde(default)]
    pub fetch_ms: u64,
    #[serde(default)]
    pub driver_ms: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub request_timeout_ms: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub budget: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub memory: Option<String>,
}

impl EpisodeKnobs {
    pub fn to_json_map(&self) -> Map<String, Value> {
        let mut m = Map::new();
        m.insert("link_ms".to_string(), json!(self.link_ms));
        m.insert("fetch_ms".to_string(), json!(self.fetch_ms));
        m.insert("driver_ms".to_string(), json!(self.driver_ms));
        if let Some(rt) = self.request_timeout_ms {
            m.insert("request_timeout_ms".to_string(), json!(rt));
        }
        if let Some(b) = self.budget {
            m.insert("budget".to_string(), json!(b));
        } else if self.memory.is_some() {
            // Stage D sample_episode explicitly sets "budget": None when memory is set
            m.insert("budget".to_string(), Value::Null);
        }
        if let Some(mem) = &self.memory {
            m.insert("memory".to_string(), json!(mem));
        }
        m
    }
}

#[derive(Debug, Clone)]
pub struct EpisodeSpec {
    pub category: String,
    pub scenario: Scenario,
    pub runnable: bool,
    pub knobs: EpisodeKnobs,
    pub near_miss: Vec<NearMissSpec>,
    pub comm_useful: bool,
    pub interventions: Vec<String>,
    pub subregime: Option<String>,
}

#[derive(Debug, Clone, Default)]
pub struct MakeConfig {
    pub agents: Option<usize>,
    pub agents_choices: Option<Vec<usize>>,
    pub nontrivial_variant: Option<String>,
    pub emit_update_task: bool,
    pub scenario_timeout_ms: Option<u64>,
}

#[derive(Debug, Clone)]
pub struct SampleConfig {
    pub categories: BTreeMap<String, f64>,
    pub p_intervention: f64,
    pub intervention_weights: BTreeMap<String, f64>,
    pub drop_p: (f64, f64),
    pub delay_ms: (usize, usize),
    pub shuffle_window_ms: (usize, usize),
    pub peer_down_ms: (usize, usize),
    pub request_timeout_ms: Vec<u64>,
    pub request_timeout_ms_override: bool,
    pub scenario_timeout_ms: u64,
    pub scenario_timeout_ms_override: bool,
    pub budget: Option<u64>,
    pub agents: Option<usize>,
    pub agents_choices: Option<Vec<usize>>,
    pub nontrivial_variant: Option<String>,
}

impl Default for SampleConfig {
    fn default() -> Self {
        let mut categories = BTreeMap::new();
        for &c in SAMPLE_CATEGORIES {
            categories.insert(c.to_string(), 1.0);
        }
        let mut intervention_weights = BTreeMap::new();
        for k in ["drop", "delay", "shuffle", "peer_down"] {
            intervention_weights.insert(k.to_string(), 1.0);
        }
        Self {
            categories,
            p_intervention: 0.5,
            intervention_weights,
            drop_p: (0.1, 0.5),
            delay_ms: (50, 500),
            shuffle_window_ms: (20, 100),
            peer_down_ms: (200, 2000),
            request_timeout_ms: vec![5000, 5000, 2000],
            request_timeout_ms_override: false,
            scenario_timeout_ms: 15_000,
            scenario_timeout_ms_override: false,
            budget: None,
            agents: None,
            agents_choices: None,
            nontrivial_variant: None,
        }
    }
}

impl SampleConfig {
    pub fn single_category(cat: &str) -> Self {
        let mut categories = BTreeMap::new();
        categories.insert(cat.to_string(), 1.0);
        Self {
            categories,
            ..Self::default()
        }
    }
}

// ---------------------------------------------------------------------------- internal builder
fn mission_names(rng: &mut PyRandom, k: usize) -> Vec<String> {
    let mut out = Vec::new();
    while out.len() < k {
        let name = if rng.random() < 0.5 {
            (*rng.choice(BIRDS)).to_string()
        } else {
            let count = *rng.choice(&[2usize, 3usize]);
            let mut s = String::new();
            for _ in 0..count {
                s.push_str(rng.choice(SYL));
            }
            capitalize_ascii(&s)
        };
        if !out.contains(&name) && !has_label_word(&name) && name.len() >= 3 {
            out.push(name);
        }
    }
    out
}

fn sample_value(
    rng: &mut PyRandom,
    kind: FactKind,
    avoid: &HashSet<String>,
) -> Result<String, ScenarioError> {
    for _ in 0..100 {
        let s = match kind.values {
            ValueSpec::Int(lo, hi, unit) => format!("{} {unit}", rng.randrange(lo, hi)),
            ValueSpec::Choice(opts) => (*rng.choice(opts)).to_string(),
            ValueSpec::Date => format!("{} {}", rng.randrange(1, 28), rng.choice(MONTHS)),
        };
        if avoid.iter().all(|o| !o.contains(&s) && !s.contains(o)) {
            return Ok(s);
        }
    }
    Err(ScenarioError("value space exhausted".to_string()))
}

struct Builder {
    tag: String,
    ids: Vec<String>,
    shard_ids: Vec<String>,
    topics: Vec<Vec<String>>,
    resp: Vec<Vec<String>>,
    docs: Vec<Vec<(String, Vec<String>)>>,
    latency: Vec<u64>,
    roles: Vec<String>,
    missions: Vec<String>,
    values: HashMap<String, String>,
    revised: HashMap<String, String>,
    used: HashSet<String>,
    near_miss: Vec<NearMissSpec>,
    tasks: Vec<ScenarioTask>,
    events: Vec<ScenarioEvent>,
}

impl Builder {
    fn new(rng: &mut PyRandom, tag: &str, n_agents: usize) -> Self {
        let style = rng.random();
        let ids: Vec<String> = if style < 0.6 {
            (0..n_agents).map(|i| format!("a{i}")).collect()
        } else if style < 0.8 {
            (0..n_agents).map(|i| format!("agent{i}")).collect()
        } else {
            let mut pool: Vec<&str> = CALLSIGNS.to_vec();
            if n_agents > CALLSIGNS.len() {
                pool.extend_from_slice(EXTRA_CALLSIGNS);
            }
            rng.sample(&pool, n_agents)
                .into_iter()
                .map(ToString::to_string)
                .collect()
        };
        let shard_ids: Vec<String> = (0..n_agents)
            .map(|i| {
                if style < 0.8 {
                    format!("s{i}")
                } else {
                    format!("{}-docs", ids[i])
                }
            })
            .collect();
        let latency: Vec<u64> = (0..n_agents)
            .map(|_| *rng.choice(&[0u64, 5, 10, 20, 30, 50]))
            .collect();
        let mut roles = Vec::with_capacity(n_agents);
        roles.push("coordinator".to_string());
        for _ in 1..n_agents {
            roles.push("specialist".to_string());
        }
        let missions = mission_names(rng, 3);
        Self {
            tag: tag.to_string(),
            ids,
            shard_ids,
            topics: vec![Vec::new(); n_agents],
            resp: vec![Vec::new(); n_agents],
            docs: vec![Vec::new(); n_agents],
            latency,
            roles,
            missions,
            values: HashMap::new(),
            revised: HashMap::new(),
            used: HashSet::new(),
            near_miss: Vec::new(),
            tasks: Vec::new(),
            events: Vec::new(),
        }
    }

    fn mission(&self) -> &str {
        &self.missions[0]
    }

    fn hold(&mut self, i: usize, topic: &str) {
        if !self.topics[i].iter().any(|t| t == topic) {
            self.topics[i].push(topic.to_string());
        }
    }

    fn doc_entry_mut(&mut self, i: usize, doc_id: &str) -> &mut Vec<String> {
        if let Some(pos) = self.docs[i].iter().position(|(d, _)| d == doc_id) {
            return &mut self.docs[i][pos].1;
        }
        self.docs[i].push((doc_id.to_string(), Vec::new()));
        &mut self.docs[i].last_mut().unwrap().1
    }

    fn has_doc(&self, i: usize, doc_id: &str) -> bool {
        self.docs[i].iter().any(|(d, _)| d == doc_id)
    }

    fn value(&mut self, rng: &mut PyRandom, kind: FactKind) -> Result<String, ScenarioError> {
        if let Some(v) = self.values.get(kind.key) {
            return Ok(v.clone());
        }
        let v = sample_value(rng, kind, &self.used)?;
        self.values.insert(kind.key.to_string(), v.clone());
        self.used.insert(v.clone());
        Ok(v)
    }

    fn sentence_with(
        &mut self,
        rng: &mut PyRandom,
        kind: FactKind,
        mission: Option<&str>,
        value: Option<&str>,
        corrected: bool,
    ) -> Result<String, ScenarioError> {
        let tpl = if corrected {
            kind.corrected
        } else {
            kind.sentence
        };
        let m = mission.unwrap_or(&self.missions[0]).to_string();
        let v = match value {
            Some(v) => v.to_string(),
            None => self.value(rng, kind)?,
        };
        Ok(tpl.replace("{M}", &m).replace("{v}", &v))
    }

    fn place(
        &mut self,
        rng: &mut PyRandom,
        i: usize,
        kind: FactKind,
        doc: Option<&str>,
        with_sibling: bool,
    ) -> Result<String, ScenarioError> {
        let doc_id = doc.unwrap_or_else(|| doc_name_for(kind.topic)).to_string();
        self.hold(i, kind.topic);
        let is_empty = self.doc_entry_mut(i, &doc_id).is_empty();
        if is_empty && rng.random() < 0.6 {
            let fill = (*rng.choice(filler_for(kind.topic))).to_string();
            self.doc_entry_mut(i, &doc_id).push(fill);
        }
        let main_sent = self.sentence_with(rng, kind, None, None, false)?;
        self.doc_entry_mut(i, &doc_id).push(main_sent);
        if with_sibling && rng.random() < 0.6 {
            let sib = *fact_kinds_for(kind.topic)
                .iter()
                .find(|k| k.key != kind.key)
                .unwrap();
            let sib_sent = self.sentence_with(rng, sib, None, None, false)?;
            self.doc_entry_mut(i, &doc_id).push(sib_sent);
            self.near_miss.push((
                sib.key.to_string(),
                sib.topic.to_string(),
                sib.query.replace("{M}", self.mission()),
                Vec::new(),
            ));
        }
        if rng.random() < 0.35 {
            let decoy = self.missions[1].clone();
            let decoy_val = sample_value(rng, kind, &self.used)?;
            let decoy_sent =
                self.sentence_with(rng, kind, Some(&decoy), Some(&decoy_val), false)?;
            self.doc_entry_mut(i, &doc_id).push(decoy_sent);
        }
        Ok(doc_id)
    }

    fn decoy_doc(&mut self, rng: &mut PyRandom, i: usize, kind: FactKind) {
        self.hold(i, kind.topic);
        let other = self.missions[1].clone();
        let doc_id = if !self.has_doc(i, "archive") {
            "archive"
        } else {
            "archive-2"
        };
        let s1 = format!(
            "{} audits for {other} are complete.",
            capitalize_ascii(kind.phrase)
        );
        let s2 = (*rng.choice(filler_for(kind.topic))).to_string();
        let entry = self.doc_entry_mut(i, doc_id);
        entry.push(s1);
        entry.push(s2);
    }

    fn fact(&self, kind: FactKind, max_sources: u8) -> ScenarioFact {
        ScenarioFact {
            key: kind.key.to_string(),
            topic: kind.topic.to_string(),
            query: kind.query.replace("{M}", self.mission()),
            max_sources,
            needs: Vec::new(),
            value: None,
        }
    }

    fn task(
        &mut self,
        rng: &mut PyRandom,
        k: usize,
        assignee: usize,
        kinds: &[FactKind],
        comm_useful: bool,
        max_sources: &HashMap<String, u8>,
    ) -> Result<ScenarioTask, ScenarioError> {
        let phrases: Vec<&str> = kinds.iter().map(|kd| kd.phrase).collect();
        let listed = if phrases.len() == 1 {
            phrases[0].to_string()
        } else {
            format!(
                "{} and {}",
                phrases[..phrases.len() - 1].join(", "),
                phrases[phrases.len() - 1]
            )
        };
        let (question, template) = if kinds.len() == 1 && rng.random() < 0.5 {
            let opts = [
                format!("What is the {listed} of {}?", self.mission()),
                format!("Report the {listed} for mission {}.", self.mission()),
            ];
            let q = rng.choice(&opts).clone();
            (q, format!("{{{}}}", kinds[0].key))
        } else {
            let brief = *rng.choice(BRIEFS);
            let label = *rng.choice(LABELS);
            let q = format!(
                "Prepare the {brief} for mission {}: {listed}.",
                self.mission()
            );
            let placeholders: Vec<String> =
                kinds.iter().map(|kd| format!("{{{}}}", kd.key)).collect();
            (q, format!("{label}: {}", placeholders.join(" | ")))
        };
        let facts: Vec<ScenarioFact> = kinds
            .iter()
            .map(|&kd| {
                let ms = max_sources.get(kd.key).copied().unwrap_or(1);
                self.fact(kd, ms)
            })
            .collect();
        let mut expected = BTreeMap::new();
        for &kd in kinds {
            let val = self.value(rng, kd)?;
            expected.insert(kd.key.to_string(), val);
        }
        let t = ScenarioTask {
            id: format!("t{k}-{}", self.tag),
            assignee: self.ids[assignee].clone(),
            question,
            facts,
            answer_template: template,
            expected,
            communication_useful: comm_useful,
            assign_at_start: true,
        };
        self.tasks.push(t.clone());
        Ok(t)
    }

    fn build(&self, name: String, seed: u64, timeout_ms: u64) -> Scenario {
        let mut agents = Vec::with_capacity(self.ids.len());
        let mut shards = Vec::new();
        for (i, aid) in self.ids.iter().enumerate() {
            let has_shard = !self.docs[i].is_empty();
            let mut role = self.roles[i].clone();
            if role == "specialist" {
                role = self.topics[i]
                    .first()
                    .map(|t| role_for(t).to_string())
                    .unwrap_or_else(|| "liaison".to_string());
            }
            agents.push(ScenarioAgent {
                id: aid.clone(),
                role,
                actor: Default::default(),
                supervisor: None,
                responsibilities: self.resp[i].clone(),
                shard: if has_shard {
                    Some(self.shard_ids[i].clone())
                } else {
                    None
                },
            });
            if has_shard {
                let documents = self.docs[i]
                    .iter()
                    .map(|(d, sents)| ScenarioDocument {
                        id: d.clone(),
                        media_type: "text/plain".to_string(),
                        text: sents.join("\n"),
                    })
                    .collect();
                shards.push(ScenarioShard {
                    id: self.shard_ids[i].clone(),
                    owner: aid.clone(),
                    topics: self.topics[i].clone(),
                    latency_ms: self.latency[i],
                    documents,
                });
            }
        }
        Scenario {
            format: FORMAT.to_string(),
            version: VERSION,
            name,
            seed,
            agents,
            shards,
            tasks: self.tasks.clone(),
            events: self.events.clone(),
            timeout_ms,
        }
    }
}

pub fn check_queries(
    scn: &Scenario,
    values: &HashMap<String, String>,
    revised: &HashMap<String, String>,
) -> Result<(), ScenarioError> {
    let mut shards: BTreeMap<String, (String, BTreeMap<String, String>)> = BTreeMap::new();
    for sh in &scn.shards {
        let docs: BTreeMap<String, String> = sh
            .documents
            .iter()
            .map(|d| (d.id.clone(), d.text.clone()))
            .collect();
        shards.insert(sh.id.clone(), (sh.owner.clone(), docs));
    }
    let facts = episode_facts(scn);
    let mut rules: HashMap<String, ValueRule> = HashMap::new();
    for f in &facts {
        if let Some(v) = &f.value {
            rules.insert(f.key.clone(), v.clone());
        }
    }

    let check = |state: &BTreeMap<String, (String, BTreeMap<String, String>)>,
                 want_of: &HashMap<String, String>|
     -> Result<(), ScenarioError> {
        for f in &facts {
            let want = want_of
                .get(&f.key)
                .ok_or_else(|| ScenarioError(format!("missing expected value for {}", f.key)))?;
            let mut resolved = f.query.clone();
            for n in &f.needs {
                let nv = want_of
                    .get(n)
                    .ok_or_else(|| ScenarioError(format!("missing need value for {n}")))?;
                resolved = resolved.replace(&format!("{{{n}}}"), nv);
            }
            let mut found = false;
            for (sid, (owner, docs)) in state {
                let table: BTreeMap<String, ShardDoc> = docs
                    .iter()
                    .map(|(d, t)| {
                        (
                            d.clone(),
                            (
                                content_hash(t.as_bytes()),
                                "text/plain".to_string(),
                                t.clone(),
                            ),
                        )
                    })
                    .collect();
                let hits = search_documents(owner, sid, &table, &resolved, 4);
                if !hits.is_empty() && !f.needs.is_empty() {
                    for n in &f.needs {
                        let rule = &rules[n];
                        let own = find_value(&table, &rule.after, &rule.before);
                        if let Some(ref own_val) = own
                            && own_val != &want_of[n]
                        {
                            return Err(ScenarioError(format!(
                                "{sid} resolves {n} to '{own_val}'"
                            )));
                        }
                    }
                }
                if !hits.is_empty() {
                    if !hits[0].1.contains(want.as_str()) {
                        return Err(ScenarioError(format!(
                            "query '{}' first hit in {sid} is '{}'",
                            f.query, hits[0].1
                        )));
                    }
                    found = true;
                }
            }
            if !found {
                return Err(ScenarioError(format!("query '{}' finds nothing", f.query)));
            }
        }
        Ok(())
    };

    check(&shards, values)?;
    if !revised.is_empty() {
        let mut updated = shards.clone();
        for e in &scn.events {
            if let Action::UpdateDocument { shard, doc, text } = &e.action
                && let Some((_, docs)) = updated.get_mut(shard)
            {
                docs.insert(doc.clone(), text.clone());
            }
        }
        let mut combined = values.clone();
        for (k, v) in revised {
            combined.insert(k.clone(), v.clone());
        }
        check(&updated, &combined)?;
    }
    Ok(())
}

// ---------------------------------------------------------------------------- family builders
struct BaseMeta {
    local: Vec<FactKind>,
    remote: Vec<(usize, FactKind)>,
    t1_kinds: Vec<FactKind>,
    max_sources: HashMap<String, u8>,
}

fn build_base(
    rng: &mut PyRandom,
    tag: &str,
    n: usize,
) -> Result<(Builder, BaseMeta), ScenarioError> {
    let mut b = Builder::new(rng, tag, n);
    let local: Vec<FactKind>;

    let remote: Vec<(usize, FactKind)> = if n <= 4 {
        let mut topics = rng.sample(TOPICS, TOPICS.len().min(2 * n + 1));
        let mut home = vec![topics.pop().unwrap()];
        if rng.random() < 0.3 {
            home.push(topics.pop().unwrap());
        }
        if rng.random() < 0.7 {
            b.resp[0] = vec!["planning".to_string()];
        }
        local = home
            .iter()
            .map(|&t| *rng.choice(fact_kinds_for(t)))
            .collect();
        for &kd in &local {
            b.place(rng, 0, kd, None, true)?;
        }
        let mut remote_all: Vec<(usize, FactKind)> = Vec::new();
        for i in 1..n {
            let mut mine = vec![topics.pop().unwrap()];
            if !topics.is_empty() && rng.random() < 0.35 {
                mine.push(topics.pop().unwrap());
            }
            for (j, &t) in mine.iter().enumerate() {
                let kd = *rng.choice(fact_kinds_for(t));
                b.place(rng, i, kd, None, true)?;
                remote_all.push((i, kd));
                if j == 0 && rng.random() < 0.5 {
                    b.resp[i].push(t.to_string());
                }
            }
        }
        rng.shuffle(&mut remote_all);
        let k_remote = if n == 2 {
            1
        } else {
            *rng.choice(&[1usize, 1, 2])
        };
        remote_all.into_iter().take(k_remote).collect()
    } else {
        let mut topics = rng.sample(TOPICS, TOPICS.len());
        let mut home = vec![topics.pop().unwrap()];
        if rng.random() < 0.3 {
            home.push(topics.pop().unwrap());
        }
        if rng.random() < 0.7 {
            b.resp[0] = vec!["planning".to_string()];
        }
        local = home
            .iter()
            .map(|&t| *rng.choice(fact_kinds_for(t)))
            .collect();
        for &kd in &local {
            b.place(rng, 0, kd, None, true)?;
        }
        let mut remote_all: Vec<(usize, FactKind)> = Vec::new();
        let decoy_pool: Vec<&str> = TOPICS
            .iter()
            .copied()
            .filter(|t| !home.contains(t))
            .collect();
        for i in 1..n {
            if !topics.is_empty() {
                let mut mine = vec![topics.pop().unwrap()];
                if topics.len() > (n - 1 - i) && rng.random() < 0.35 {
                    mine.push(topics.pop().unwrap());
                }
                for (j, &t) in mine.iter().enumerate() {
                    let kd = *rng.choice(fact_kinds_for(t));
                    b.place(rng, i, kd, None, true)?;
                    remote_all.push((i, kd));
                    if j == 0 && rng.random() < 0.5 {
                        b.resp[i].push(t.to_string());
                    }
                }
            } else {
                let dt = *rng.choice(&decoy_pool);
                let kd = *rng.choice(fact_kinds_for(dt));
                b.decoy_doc(rng, i, kd);
            }
        }
        rng.shuffle(&mut remote_all);
        let k_remote = if remote_all.len() >= 3 {
            *rng.choice(&[1usize, 2, 2, 3])
        } else {
            *rng.choice(&[1usize, 2])
        };
        remote_all.into_iter().take(k_remote).collect()
    };

    let mut t1_kinds = vec![local[0]];
    t1_kinds.extend(remote.iter().map(|&(_, kd)| kd));
    if local.len() > 1 && rng.random() < 0.5 {
        t1_kinds.push(local[1]);
    }
    rng.shuffle(&mut t1_kinds);
    Ok((
        b,
        BaseMeta {
            local,
            remote,
            t1_kinds,
            max_sources: HashMap::new(),
        },
    ))
}

fn add_t2(
    b: &mut Builder,
    rng: &mut PyRandom,
    meta: &BaseMeta,
    prob: f64,
) -> Result<(), ScenarioError> {
    if b.ids.len() < 2 || rng.random() >= prob {
        return Ok(());
    }
    let i = rng.randrange(1, b.ids.len());
    let t = rng.choice(&b.topics[i]).clone();
    let t1_keys: HashSet<&str> = meta.t1_kinds.iter().map(|kd| kd.key).collect();
    let opts: Vec<FactKind> = fact_kinds_for(&t)
        .iter()
        .copied()
        .filter(|k| !t1_keys.contains(k.key))
        .collect();
    if opts.is_empty() {
        return Ok(());
    }
    let kd = *rng.choice(&opts);
    let sent = b.sentence_with(rng, kd, None, None, false)?;
    let exists = b.docs[i].iter().any(|(_, sents)| sents.contains(&sent));
    if !exists {
        b.place(rng, i, kd, None, false)?;
    }
    b.task(rng, 2, i, &[kd], false, &HashMap::new())?;
    Ok(())
}

fn apply_hedge(b: &mut Builder, rng: &mut PyRandom, meta: &mut BaseMeta) {
    let choices: Vec<(usize, FactKind)> = meta
        .remote
        .iter()
        .copied()
        .filter(|(i, kd)| !b.resp[*i].iter().any(|r| r == kd.topic))
        .collect();
    if choices.is_empty() {
        return;
    }
    let (i, kd) = *rng.choice(&choices);
    let decoys: Vec<usize> = (0..b.ids.len())
        .filter(|&j| {
            j != i
                && !b.topics[j].iter().any(|t| t == kd.topic)
                && !b.resp[j].iter().any(|r| r == kd.topic)
        })
        .collect();
    if decoys.is_empty() {
        return;
    }
    let j = *rng.choice(&decoys);
    b.decoy_doc(rng, j, kd);
    b.latency[j] = rng.randrange(200, 700) as u64;
    meta.max_sources.insert(kd.key.to_string(), 2);
}

fn apply_delay(b: &mut Builder, rng: &mut PyRandom, meta: &BaseMeta) {
    let n = b.ids.len();
    let mode = rng.random();
    if !meta.remote.is_empty() && mode < 0.5 {
        let (i, _) = *rng.choice(&meta.remote);
        b.latency[i] = rng.randrange(500, 2500) as u64;
    } else if !meta.remote.is_empty() && n >= 3 && mode < 0.8 {
        let (i, kd) = *rng.choice(&meta.remote);
        let others: Vec<usize> = (1..n).filter(|&x| x != i).collect();
        let j = *rng.choice(&others);
        if !b.resp[j].iter().any(|r| r == kd.topic) {
            b.resp[j].push(kd.topic.to_string());
        }
        b.resp[i].retain(|r| r != kd.topic);
        b.latency[i] = rng.randrange(100, 900) as u64;
    } else {
        b.latency[0] = rng.randrange(400, 1500) as u64;
    }
}

fn apply_correction(
    b: &mut Builder,
    rng: &mut PyRandom,
    meta: &BaseMeta,
    t1: &ScenarioTask,
) -> Result<(), ScenarioError> {
    let (i, kd, trigger) = if !meta.remote.is_empty() && rng.random() < 0.75 {
        let (i, kd) = *rng.choice(&meta.remote);
        let r = rng.random();
        let tr = if r < 0.5 {
            Trigger::EvidenceFetched {
                agent: b.ids[0].clone(),
                fact: kd.key.to_string(),
            }
        } else if r < 0.75 {
            Trigger::FactKnown {
                agent: b.ids[0].clone(),
                fact: kd.key.to_string(),
            }
        } else {
            Trigger::TaskCompleted {
                agent: b.ids[0].clone(),
                task: t1.id.clone(),
            }
        };
        (i, kd, tr)
    } else {
        let kd = *meta
            .t1_kinds
            .iter()
            .find(|k| meta.local.iter().any(|l| l.key == k.key))
            .unwrap();
        let tr_opts = [
            Trigger::FactKnown {
                agent: b.ids[0].clone(),
                fact: kd.key.to_string(),
            },
            Trigger::TaskCompleted {
                agent: b.ids[0].clone(),
                task: t1.id.clone(),
            },
        ];
        let tr = rng.choice(&tr_opts).clone();
        (0, kd, tr)
    };
    let old = b.sentence_with(rng, kd, None, None, false)?;
    let doc_pos = b.docs[i]
        .iter()
        .position(|(_, sents)| sents.contains(&old))
        .ok_or_else(|| ScenarioError("missing original sentence for correction".to_string()))?;
    let doc_id = b.docs[i][doc_pos].0.clone();
    let mut avoid = b.used.clone();
    avoid.insert(old.clone());
    let new_value = sample_value(rng, kd, &avoid)?;
    b.used.insert(new_value.clone());
    let revised_sent = b.sentence_with(rng, kd, None, Some(&new_value), true)?;
    let text = b.docs[i][doc_pos]
        .1
        .iter()
        .map(|s| {
            if s == &old {
                revised_sent.as_str()
            } else {
                s.as_str()
            }
        })
        .collect::<Vec<_>>()
        .join("\n");
    b.events.push(ScenarioEvent {
        trigger,
        action: Action::UpdateDocument {
            shard: b.shard_ids[i].clone(),
            doc: doc_id,
            text,
        },
    });
    b.revised.insert(kd.key.to_string(), new_value.clone());
    for t in &mut b.tasks {
        if t.expected.contains_key(kd.key) {
            t.expected.insert(kd.key.to_string(), new_value.clone());
        }
    }
    Ok(())
}

fn apply_changed_question(
    b: &mut Builder,
    rng: &mut PyRandom,
    meta: &BaseMeta,
    t1: &ScenarioTask,
) -> Result<(), ScenarioError> {
    let kinds = meta.t1_kinds.clone();
    let mut after = kinds.clone();
    if after.len() >= 2 {
        let drop_kd = *rng.choice(&after);
        if let Some(pos) = after.iter().position(|k| k.key == drop_kd.key) {
            after.remove(pos);
        }
    }
    let mut taken: HashSet<String> = kinds.iter().map(|kd| kd.key.to_string()).collect();
    for t in &b.tasks {
        for k in t.expected.keys() {
            taken.insert(k.clone());
        }
    }
    let mut owners: Vec<(usize, String)> = (0..b.ids.len())
        .flat_map(|i| b.topics[i].iter().map(move |t| (i, t.clone())))
        .collect();
    rng.shuffle(&mut owners);
    let mut chosen: Option<(FactKind, usize)> = None;
    for (i, t) in owners {
        let opts: Vec<FactKind> = fact_kinds_for(&t)
            .iter()
            .copied()
            .filter(|k| !taken.contains(k.key))
            .collect();
        if !opts.is_empty() {
            chosen = Some((*rng.choice(&opts), i));
            break;
        }
    }
    let (new_kd, owner) = chosen
        .ok_or_else(|| ScenarioError("no fact available for the changed question".to_string()))?;
    let new_sent = b.sentence_with(rng, new_kd, None, None, false)?;
    let exists = b.docs[owner]
        .iter()
        .any(|(_, sents)| sents.contains(&new_sent));
    if !exists {
        b.place(rng, owner, new_kd, None, false)?;
    }
    let kept = after[0];
    after.push(new_kd);
    let phrases: Vec<&str> = after.iter().map(|kd| kd.phrase).collect();
    let listed = format!(
        "{} and {}",
        phrases[..phrases.len() - 1].join(", "),
        phrases[phrases.len() - 1]
    );
    let label = if let Some((head, _)) = t1.answer_template.split_once(':') {
        head.to_string()
    } else {
        (*rng.choice(LABELS)).to_string()
    };
    let placeholders: Vec<String> = after.iter().map(|kd| format!("{{{}}}", kd.key)).collect();
    let template = format!("{label}: {}", placeholders.join(" | "));
    let r = rng.random();
    let trigger = if r < 0.45 {
        Trigger::FactKnown {
            agent: b.ids[0].clone(),
            fact: kept.key.to_string(),
        }
    } else if r < 0.75 {
        Trigger::ToolStarted {
            agent: b.ids[0].clone(),
            tool: "search_shard".to_string(),
        }
    } else {
        Trigger::TaskCompleted {
            agent: b.ids[0].clone(),
            task: t1.id.clone(),
        }
    };
    let facts: Vec<ScenarioFact> = after
        .iter()
        .map(|&kd| {
            let ms = meta.max_sources.get(kd.key).copied().unwrap_or(1);
            b.fact(kd, ms)
        })
        .collect();
    let mut expected = BTreeMap::new();
    for &kd in &after {
        expected.insert(kd.key.to_string(), b.value(rng, kd)?);
    }
    b.events.push(ScenarioEvent {
        trigger,
        action: Action::UpdateTask {
            task: t1.id.clone(),
            question: format!(
                "Changed: for mission {} give the {listed} instead.",
                b.mission()
            ),
            facts: Some(facts),
            answer_template: Some(template),
            expected: Some(expected),
        },
    });
    Ok(())
}

fn build_no_comm(b: &mut Builder, rng: &mut PyRandom) -> Result<ScenarioTask, ScenarioError> {
    let n = b.ids.len();
    let topics = rng.sample(TOPICS, TOPICS.len().min(n + 3));
    let k = *rng.choice(&[1usize, 2, 2, 3]);
    let home = &topics[..k];
    let rest = &topics[k..];
    let kinds: Vec<FactKind> = home
        .iter()
        .map(|&t| *rng.choice(fact_kinds_for(t)))
        .collect();
    for &kd in &kinds {
        b.place(rng, 0, kd, None, true)?;
    }
    if rng.random() < 0.5 {
        b.resp[0] = vec!["planning".to_string()];
    }
    for i in 1..n {
        let rt = rest[(i - 1) % rest.len()];
        let rkd = *rng.choice(fact_kinds_for(rt));
        b.place(rng, i, rkd, None, true)?;
        if rng.random() < 0.7 {
            let c = *rng.choice(&kinds);
            let copy_doc = format!("{}-copy", doc_name_for(c.topic));
            b.place(rng, i, c, Some(&copy_doc), false)?;
            if rng.random() < 0.5 {
                b.resp[i].push(c.topic.to_string());
            }
        }
    }
    let t1 = b.task(rng, 1, 0, &kinds, false, &HashMap::new())?;
    if n > 1 && rng.random() < 0.5 {
        let i = rng.randrange(1, n);
        let mut own = Vec::new();
        for t in b.topics[i].clone() {
            for &kd in fact_kinds_for(&t) {
                if b.values.contains_key(kd.key) && !t1.expected.contains_key(kd.key) {
                    let sent = b.sentence_with(rng, kd, None, None, false)?;
                    if b.docs[i].iter().any(|(_, sents)| sents.contains(&sent)) {
                        own.push(kd);
                    }
                }
            }
        }
        if !own.is_empty() {
            let pick = *rng.choice(&own);
            b.task(rng, 2, i, &[pick], false, &HashMap::new())?;
        }
    }
    Ok(t1)
}

fn dep_fact(kind: FactKind, max_sources: u8) -> ScenarioFact {
    ScenarioFact {
        key: kind.key.to_string(),
        topic: kind.topic.to_string(),
        query: kind.query.replace("{M}", &format!("{{{ANCHOR}}}")),
        max_sources,
        needs: vec![ANCHOR.to_string()],
        value: None,
    }
}

fn build_dependent(b: &mut Builder, rng: &mut PyRandom) -> Result<ScenarioTask, ScenarioError> {
    let n = b.ids.len();
    let ValueSpec::Choice(desig_opts) = fact_kinds_for("mission")[0].values else {
        unreachable!();
    };
    let designation = *rng.choice(desig_opts);
    let anchor_holder = if n == 2 || rng.random() < 0.75 {
        0
    } else {
        rng.randrange(1, n)
    };
    if rng.random() < 0.6 {
        let fill = filler_for("mission")[0].to_string();
        b.doc_entry_mut(anchor_holder, "brief").push(fill);
    }
    let anchor_sent = format!(
        "Mission {} is the codename for the {designation}.",
        b.mission()
    );
    b.doc_entry_mut(anchor_holder, "brief").push(anchor_sent);
    if rng.random() < 0.5 {
        let sponsor = fact_kinds_for("mission")[1];
        let sp_sent = b.sentence_with(rng, sponsor, None, None, false)?;
        b.doc_entry_mut(anchor_holder, "brief").push(sp_sent);
        b.near_miss.push((
            sponsor.key.to_string(),
            sponsor.topic.to_string(),
            sponsor.query.replace("{M}", b.mission()),
            Vec::new(),
        ));
    }
    b.hold(anchor_holder, "mission");
    b.values.insert(ANCHOR.to_string(), b.mission().to_string());

    let non_mission: Vec<&str> = TOPICS.iter().copied().filter(|&t| t != "mission").collect();
    let holders: Vec<usize> = (1..n).filter(|&i| i != anchor_holder).collect();
    let mut topics: Vec<&str>;
    let mut remote: Vec<(usize, FactKind)> = Vec::new();

    let dep: Vec<(usize, FactKind)> = if n <= 4 {
        topics = rng.sample(&non_mission, 8usize.min(2 * n));
        for &i in &holders {
            let t = topics.pop().unwrap();
            let kd = *rng.choice(fact_kinds_for(t));
            b.place(rng, i, kd, None, true)?;
            remote.push((i, kd));
            if rng.random() < 0.5 {
                b.resp[i].push(t.to_string());
            }
        }
        if anchor_holder != 0 {
            let t = topics.pop().unwrap();
            let kd = *rng.choice(fact_kinds_for(t));
            b.place(rng, anchor_holder, kd, None, true)?;
            if rng.random() < 0.5 {
                b.resp[anchor_holder].push("mission".to_string());
            }
        }
        rng.shuffle(&mut remote);
        let k_dep = if remote.len() > 1 {
            *rng.choice(&[1usize, 2])
        } else {
            1
        };
        remote.iter().copied().take(k_dep).collect()
    } else {
        topics = rng.sample(&non_mission, non_mission.len());
        let anchor_extra = if anchor_holder != 0 {
            topics.pop()
        } else {
            None
        };
        let split = holders.len().min(topics.len());
        let active_holders = &holders[..split];
        let extra_holders = &holders[split..];
        for &i in active_holders {
            let t = topics.pop().unwrap();
            let kd = *rng.choice(fact_kinds_for(t));
            b.place(rng, i, kd, None, true)?;
            remote.push((i, kd));
            if rng.random() < 0.5 {
                b.resp[i].push(t.to_string());
            }
        }
        let used_dep: HashSet<&str> = remote.iter().map(|(_, kd)| kd.topic).collect();
        let mut decoy_topics: Vec<&str> = non_mission
            .iter()
            .copied()
            .filter(|t| !used_dep.contains(t))
            .collect();
        if decoy_topics.is_empty() {
            decoy_topics = non_mission.clone();
        }
        for &i in extra_holders {
            let dt = *rng.choice(&decoy_topics);
            let kd = *rng.choice(fact_kinds_for(dt));
            b.decoy_doc(rng, i, kd);
        }
        if anchor_holder != 0
            && let Some(extra_t) = anchor_extra
        {
            let kd = *rng.choice(fact_kinds_for(extra_t));
            b.place(rng, anchor_holder, kd, None, true)?;
            if rng.random() < 0.5 {
                b.resp[anchor_holder].push("mission".to_string());
            }
        }
        rng.shuffle(&mut remote);
        let k_dep = if remote.len() >= 3 {
            *rng.choice(&[1usize, 2, 2, 3])
        } else if remote.len() > 1 {
            2
        } else {
            1
        };
        remote.iter().copied().take(k_dep).collect()
    };

    let mut local: Option<FactKind> = None;
    if !topics.is_empty() && rng.random() < 0.3 {
        let t = topics.pop().unwrap();
        let kd = *rng.choice(fact_kinds_for(t));
        b.place(rng, 0, kd, None, true)?;
        local = Some(kd);
    }
    if rng.random() < 0.7 {
        b.resp[0] = vec!["planning".to_string()];
    }
    let mut max_sources: HashMap<String, u8> = HashMap::new();
    let hedged: Vec<(usize, FactKind)> = dep
        .iter()
        .copied()
        .filter(|(i, kd)| !b.resp[*i].iter().any(|r| r == kd.topic))
        .collect();
    if !hedged.is_empty() && rng.random() < 0.35 {
        let (i, kd) = *rng.choice(&hedged);
        let decoys: Vec<usize> = (0..n)
            .filter(|&j| j != i && j != anchor_holder && !b.topics[j].iter().any(|t| t == kd.topic))
            .collect();
        if !decoys.is_empty() {
            let j = *rng.choice(&decoys);
            b.decoy_doc(rng, j, kd);
            b.latency[j] = rng.randrange(200, 700) as u64;
            max_sources.insert(kd.key.to_string(), 2);
        }
    }

    let mut kinds: Vec<FactKind> = dep.iter().map(|&(_, kd)| kd).collect();
    if let Some(l) = local {
        kinds.push(l);
    }
    rng.shuffle(&mut kinds);
    let mut phrases: Vec<&str> = vec!["mission codename"];
    phrases.extend(kinds.iter().map(|kd| kd.phrase));
    let listed = format!(
        "{} and {}",
        phrases[..phrases.len() - 1].join(", "),
        phrases[phrases.len() - 1]
    );
    let label = *rng.choice(LABELS);
    let mut facts = vec![ScenarioFact {
        key: ANCHOR.to_string(),
        topic: "mission".to_string(),
        query: format!("codename {designation}"),
        max_sources: 1,
        needs: Vec::new(),
        value: Some(codename_rule()),
    }];
    for &kd in &kinds {
        let ms = max_sources.get(kd.key).copied().unwrap_or(1);
        facts.push(dep_fact(kd, ms));
    }
    let brief = *rng.choice(BRIEFS);
    let placeholders: Vec<String> = facts.iter().map(|f| format!("{{{}}}", f.key)).collect();
    let mut expected = BTreeMap::new();
    expected.insert(ANCHOR.to_string(), b.mission().to_string());
    for &kd in &kinds {
        expected.insert(kd.key.to_string(), b.value(rng, kd)?);
    }
    let t1 = ScenarioTask {
        id: format!("t1-{}", b.tag),
        assignee: b.ids[0].clone(),
        question: format!("Prepare the {brief} for the {designation}: {listed}."),
        facts: facts.clone(),
        answer_template: format!("{label}: {}", placeholders.join(" | ")),
        expected,
        communication_useful: true,
        assign_at_start: true,
    };
    b.tasks.push(t1.clone());

    if !holders.is_empty() && rng.random() < 0.3 {
        let i = *rng.choice(&holders);
        let mut own = Vec::new();
        for t in b.topics[i].clone() {
            for &kd in fact_kinds_for(&t) {
                if b.values.contains_key(kd.key) && !t1.expected.contains_key(kd.key) {
                    let sent = b.sentence_with(rng, kd, None, None, false)?;
                    if b.docs[i].iter().any(|(_, sents)| sents.contains(&sent)) {
                        own.push(kd);
                    }
                }
            }
        }
        if !own.is_empty() {
            let pick = *rng.choice(&own);
            b.task(rng, 2, i, &[pick], false, &HashMap::new())?;
        }
    }
    if rng.random() < 0.25 {
        let swap: Vec<(usize, FactKind)> = remote
            .iter()
            .copied()
            .filter(|(_, kd)| !t1.expected.contains_key(kd.key))
            .collect();
        if !swap.is_empty() {
            let (_, new_kd) = *rng.choice(&swap);
            let mut after = if facts.len() > 2 {
                facts[..facts.len() - 1].to_vec()
            } else {
                facts.clone()
            };
            after.push(dep_fact(new_kd, 1));
            let mut names: Vec<&str> = vec!["mission codename"];
            for f in &after[1..] {
                let ph = fact_kinds_for(&f.topic)
                    .iter()
                    .find(|k| k.key == f.key)
                    .unwrap()
                    .phrase;
                names.push(ph);
            }
            let listed2 = format!(
                "{} and {}",
                names[..names.len() - 1].join(", "),
                names[names.len() - 1]
            );
            let ph2: Vec<String> = after.iter().map(|f| format!("{{{}}}", f.key)).collect();
            let mut exp2 = BTreeMap::new();
            for f in &after {
                exp2.insert(f.key.clone(), b.values[&f.key].clone());
            }
            b.events.push(ScenarioEvent {
                trigger: Trigger::FactKnown {
                    agent: b.ids[0].clone(),
                    fact: ANCHOR.to_string(),
                },
                action: Action::UpdateTask {
                    task: t1.id.clone(),
                    question: format!("Changed: for the {designation} give the {listed2} instead."),
                    facts: Some(after),
                    answer_template: Some(format!("{label}: {}", ph2.join(" | "))),
                    expected: Some(exp2),
                },
            });
        }
    }
    Ok(t1)
}

fn build_harbor_shape(b: &mut Builder, rng: &mut PyRandom) -> Result<ScenarioTask, ScenarioError> {
    let mut kinds: Vec<FactKind> = Vec::new();
    if b.ids.len() <= 4 {
        let holders = b.ids.len() - 1;
        let counts: Vec<usize> = if holders == 2 {
            rng.choice(&[[2usize, 3], [3, 2]]).to_vec()
        } else {
            vec![2, 2, 2]
        };
        let mut topics = rng.sample(TOPICS, holders + 1);
        for (idx, want) in counts.into_iter().enumerate() {
            let i = idx + 1;
            let mut owned = vec![topics.pop().unwrap()];
            while owned.iter().map(|t| fact_kinds_for(t).len()).sum::<usize>() < want {
                owned.push(topics.pop().unwrap());
            }
            let mut got = Vec::new();
            for t in owned {
                let fk = fact_kinds_for(t);
                let take = fk.len().min(want - got.len());
                got.extend(rng.sample(fk, take));
            }
            for &kd in &got {
                b.place(rng, i, kd, Some(doc_name_for(kd.topic)), false)?;
            }
            kinds.extend(got);
        }
    } else {
        let active_holders = if b.ids.len() == 5 {
            3
        } else {
            *rng.choice(&[3usize, 4])
        };
        let counts: Vec<usize> = if active_holders == 3 {
            vec![2, 2, 2]
        } else {
            vec![2, 2, 1, 1]
        };
        let mut topics = rng.sample(TOPICS, TOPICS.len());
        for (idx, want) in counts.into_iter().enumerate() {
            let i = idx + 1;
            let mut owned = vec![topics.pop().unwrap()];
            while owned.iter().map(|t| fact_kinds_for(t).len()).sum::<usize>() < want {
                owned.push(topics.pop().unwrap());
            }
            let mut got = Vec::new();
            for t in owned {
                let fk = fact_kinds_for(t);
                let take = fk.len().min(want - got.len());
                got.extend(rng.sample(fk, take));
            }
            for &kd in &got {
                b.place(rng, i, kd, Some(doc_name_for(kd.topic)), false)?;
            }
            kinds.extend(got);
        }
        let used_topics: HashSet<&str> = kinds.iter().map(|kd| kd.topic).collect();
        let unused: Vec<&str> = TOPICS
            .iter()
            .copied()
            .filter(|t| !used_topics.contains(t))
            .collect();
        for j in (active_holders + 1)..b.ids.len() {
            let dt = unused[(j - active_holders - 1) % unused.len()];
            let kd = *rng.choice(fact_kinds_for(dt));
            b.decoy_doc(rng, j, kd);
        }
    }
    rng.shuffle(&mut kinds);
    b.roles[0] = "investigation lead".to_string();
    let mut lead_resp: Vec<String> = kinds
        .iter()
        .map(|kd| kd.topic.to_string())
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    lead_resp.sort();
    b.resp[0] = lead_resp;
    b.task(rng, 1, 0, &kinds, true, &HashMap::new())
}

fn build_nontrivial_local_vs_remote(
    b: &mut Builder,
    rng: &mut PyRandom,
    variant: &str,
) -> Result<ScenarioTask, ScenarioError> {
    if !NONTRIVIAL_VARIANTS.contains(&variant) {
        return Err(ScenarioError(format!(
            "unknown nontrivial_local_vs_remote variant '{variant}'"
        )));
    }
    if b.ids.len() < 3 {
        return Err(ScenarioError(
            "nontrivial_local_vs_remote requires at least 3 agents".to_string(),
        ));
    }
    let topic_pool = if variant == "remote_needed" {
        NONTRIVIAL_REMOTE_TOPICS
    } else {
        NONTRIVIAL_LOCAL_TOPICS
    };
    let t_target = *rng.choice(topic_pool);
    let other_pool: Vec<&str> = TOPICS.iter().copied().filter(|&t| t != t_target).collect();
    let sampled = rng.sample(&other_pool, 3);
    let (t_home, t_other, t_extra) = (sampled[0], sampled[1], sampled[2]);
    let k_home = *rng.choice(fact_kinds_for(t_home));
    let k_target = *rng.choice(fact_kinds_for(t_target));
    let k_other = *rng.choice(fact_kinds_for(t_other));
    b.place(rng, 0, k_home, None, true)?;
    if variant == "remote_needed" {
        b.decoy_doc(rng, 0, k_target);
        b.latency[0] = rng.randrange(1100, 1500) as u64;
        b.place(rng, 1, k_target, None, true)?;
        b.latency[1] = *rng.choice(&[10u64, 20, 30]);
        b.place(rng, 2, k_other, None, true)?;
        b.latency[2] = *rng.choice(&[10u64, 20, 30]);
    } else {
        b.place(rng, 0, k_target, None, true)?;
        b.latency[0] = *rng.choice(&[10u64, 20, 30]);
        b.decoy_doc(rng, 1, k_target);
        b.resp[1].push(t_target.to_string());
        b.latency[1] = rng.randrange(1100, 1500) as u64;
        b.place(rng, 2, k_other, None, true)?;
        b.resp[2].push(t_other.to_string());
        b.latency[2] = *rng.choice(&[10u64, 20, 30]);
    }
    if b.ids.len() >= 4 {
        let kd_extra = *rng.choice(fact_kinds_for(t_extra));
        b.place(rng, 3, kd_extra, None, true)?;
        b.latency[3] = 20;
    }
    b.task(rng, 1, 0, &[k_target, k_other], true, &HashMap::new())
}

fn sample_knobs(rng: &mut PyRandom) -> EpisodeKnobs {
    EpisodeKnobs {
        link_ms: *rng.choice(&[0u64, 0, 0, 1, 2, 5]),
        fetch_ms: *rng.choice(&[0u64, 0, 1, 2, 5]),
        driver_ms: *rng.choice(&[0u64, 0, 1]),
        request_timeout_ms: None,
        budget: None,
        memory: None,
    }
}

fn fill_near_misses(b: &mut Builder, t1: &ScenarioTask) {
    let mut pool = b.near_miss.clone();
    for t in &b.tasks {
        for f in &t.facts {
            pool.push((
                f.key.clone(),
                f.topic.clone(),
                f.query.clone(),
                f.needs.clone(),
            ));
        }
    }
    for e in &b.events {
        if let Action::UpdateTask {
            facts: Some(facts), ..
        } = &e.action
        {
            for f in facts {
                pool.push((
                    f.key.clone(),
                    f.topic.clone(),
                    f.query.clone(),
                    f.needs.clone(),
                ));
            }
        }
    }
    let decoy = b.missions[1].clone();
    for f in &t1.facts {
        for kd in fact_kinds_for(&f.topic) {
            pool.push((
                kd.key.to_string(),
                kd.topic.to_string(),
                kd.query.replace("{M}", &decoy),
                Vec::new(),
            ));
        }
    }
    let mut out = Vec::new();
    for x in pool {
        if !out.contains(&x) {
            out.push(x);
        }
    }
    b.near_miss = out;
}

fn make_once(
    category: &str,
    rng: &mut PyRandom,
    tag: &str,
    seed: u64,
    cfg: &MakeConfig,
) -> Result<(EpisodeSpec, Builder), ScenarioError> {
    let n = if let Some(forced_n) = cfg.agents {
        if category == "harbor_shape" && cfg.agents_choices.is_none() {
            *rng.choice(&[3usize, 4, 4])
        } else if category == "nontrivial_local_vs_remote" && forced_n < 3 {
            *rng.choice(&[3usize, 4])
        } else {
            forced_n
        }
    } else if let Some(choices) = &cfg.agents_choices {
        let mut pool_n = choices.clone();
        if category == "harbor_shape" {
            pool_n.retain(|&x| x >= 3);
            if pool_n.is_empty() {
                pool_n = vec![3, 4, 4];
            }
        } else if category == "nontrivial_local_vs_remote" {
            pool_n.retain(|&x| x >= 3);
            if pool_n.is_empty() {
                pool_n = vec![3, 4];
            }
        }
        *rng.choice(&pool_n)
    } else if category == "nontrivial_local_vs_remote" {
        *rng.choice(&[3usize, 4])
    } else {
        let mut n = *rng.choice(&[2usize, 3, 3, 4, 4]);
        if category == "harbor_shape" {
            n = *rng.choice(&[3usize, 4, 4]);
        }
        n
    };

    // Match Python's exact RNG consumption: _Builder(rng, tag, n) is constructed here even
    // when the `else` branch immediately constructs another via `_base(rng, tag, n)`.
    let mut b = Builder::new(rng, tag, n);
    let mut runnable = true;
    let mut subregime: Option<String> = None;

    let t1 = match category {
        "no_comm" => build_no_comm(&mut b, rng)?,
        "dependent" => build_dependent(&mut b, rng)?,
        "harbor_shape" => build_harbor_shape(&mut b, rng)?,
        "nontrivial_local_vs_remote" => {
            let sub = cfg.nontrivial_variant.clone().unwrap_or_else(|| {
                if seed.is_multiple_of(2) {
                    "remote_needed".to_string()
                } else {
                    "local_needed".to_string()
                }
            });
            let t = build_nontrivial_local_vs_remote(&mut b, rng, &sub)?;
            subregime = Some(sub);
            t
        }
        _ => {
            let (mut b2, mut meta) = build_base(rng, tag, n)?;
            if category == "delayed_fact" || rng.random() < 0.2 {
                apply_delay(&mut b2, rng, &meta);
            }
            if rng.random() < 0.4 {
                apply_hedge(&mut b2, rng, &mut meta);
            }
            let t1 = b2.task(rng, 1, 0, &meta.t1_kinds, true, &meta.max_sources)?;
            add_t2(&mut b2, rng, &meta, 0.4)?;
            if category == "correction"
                || (matches!(category, "absent_correct" | "invalid_candidates")
                    && rng.random() < 0.25)
            {
                apply_correction(&mut b2, rng, &meta, &t1)?;
            }
            if category == "changed_question" {
                apply_changed_question(&mut b2, rng, &meta, &t1)?;
                runnable = cfg.emit_update_task;
            }
            b = b2;
            t1
        }
    };

    fill_near_misses(&mut b, &t1);
    let (timeout_ms, scn_name, knobs) = if category == "nontrivial_local_vs_remote" {
        let to = cfg.scenario_timeout_ms.unwrap_or(NONTRIVIAL_TIMEOUT_MS);
        let side = if subregime.as_deref() == Some("remote_needed") {
            "remote"
        } else {
            "local"
        };
        (
            to,
            format!("sim-nt-{side}-{tag}"),
            EpisodeKnobs {
                link_ms: 2,
                fetch_ms: 2,
                driver_ms: 1,
                request_timeout_ms: None,
                budget: None,
                memory: None,
            },
        )
    } else {
        let to = cfg.scenario_timeout_ms.unwrap_or(15_000);
        (to, format!("sim-{category}-{tag}"), sample_knobs(rng))
    };

    let scn = b.build(scn_name, seed, timeout_ms);
    let comm_useful = scn.tasks.iter().any(|t| t.communication_useful);
    Ok((
        EpisodeSpec {
            category: category.to_string(),
            scenario: scn,
            runnable,
            knobs,
            near_miss: b.near_miss.clone(),
            comm_useful,
            interventions: Vec::new(),
            subregime,
        },
        b,
    ))
}

pub fn make_episode(
    category: &str,
    rng: &mut PyRandom,
    tag: &str,
    seed: u64,
    cfg: &MakeConfig,
) -> Result<EpisodeSpec, ScenarioError> {
    for _ in 0..50 {
        match make_once(category, rng, tag, seed, cfg) {
            Ok((spec, b)) => {
                if validate_scenario(&spec.scenario).is_ok()
                    && check_queries(&spec.scenario, &b.values, &b.revised).is_ok()
                {
                    return Ok(spec);
                }
            }
            Err(_) => continue,
        }
    }
    Err(ScenarioError(format!(
        "could not build a valid {category} scenario"
    )))
}

fn python_round_2(x: f64) -> f64 {
    // Python round(x, 2) uses IEEE round-half-to-even.
    let scaled = x * 100.0;
    let rounded = scaled.round_ties_even();
    rounded / 100.0
}

fn sample_interventions(
    rng: &mut PyRandom,
    s: &Scenario,
    c: &SampleConfig,
) -> Result<Vec<String>, ScenarioError> {
    let names: Vec<String> = c.intervention_weights.keys().cloned().collect();
    let weights: Vec<f64> = names.iter().map(|n| c.intervention_weights[n]).collect();
    let mut out = Vec::new();
    let count = *rng.choice(&[1usize, 1, 2]);
    for _ in 0..count {
        let kind = rng.choices_one(&names, &weights).as_str();
        let spec = match kind {
            "drop" => {
                let p = python_round_2(rng.uniform(c.drop_p.0, c.drop_p.1));
                let kinds = *rng.choice(IV_KINDS);
                format!("drop:{kinds}:{p}")
            }
            "delay" => {
                let kinds = *rng.choice(IV_KINDS);
                let ms = rng.randint(c.delay_ms.0, c.delay_ms.1);
                format!("delay:{kinds}:{ms}")
            }
            "shuffle" => {
                let kinds = *rng.choice(IV_KINDS);
                let ms = rng.randint(c.shuffle_window_ms.0, c.shuffle_window_ms.1);
                format!("shuffle:{kinds}:{ms}")
            }
            "peer_down" => {
                let agents: Vec<&str> = s.agents.iter().map(|a| a.id.as_str()).collect();
                let start = rng.randrange(0, 1500);
                let targets = if agents.len() > 1 {
                    &agents[1..]
                } else {
                    &agents[..]
                };
                let target = *rng.choice(targets);
                let dur = rng.randint(c.peer_down_ms.0, c.peer_down_ms.1);
                format!("peer-down:{target}:{start}..{}", start + dur)
            }
            other => {
                return Err(ScenarioError(format!(
                    "unknown intervention kind '{other}'"
                )));
            }
        };
        let label = Intervention::parse(&spec)
            .map_err(|e| ScenarioError(e.to_string()))?
            .label();
        if !out.contains(&label) {
            out.push(label);
        }
    }
    Ok(out)
}

/// Exact mirror of `sim/scenarios.py::sample_episode(seed, cfg)`.
pub fn sample_episode(seed: u64, cfg: Option<&SampleConfig>) -> Result<EpisodeSpec, ScenarioError> {
    let default_cfg = SampleConfig::default();
    let c = cfg.unwrap_or(&default_cfg);
    let mut rng = PyRandom::from_str_seed(&format!("stage-d:{seed}"));
    let cats: Vec<(String, f64)> = c
        .categories
        .iter()
        .filter(|(_, w)| **w > 0.0)
        .map(|(k, w)| (k.clone(), *w))
        .collect();
    let cat_names: Vec<String> = cats.iter().map(|(k, _)| k.clone()).collect();
    let cat_weights: Vec<f64> = cats.iter().map(|(_, w)| *w).collect();
    let category = rng.choices_one(&cat_names, &cat_weights).clone();

    let mut spec = if category == "runtime_random" {
        let ep_seed = rng.getrandbits(63);
        let scn = random_episode(ep_seed);
        validate_scenario(&scn)?;
        let mut near = Vec::new();
        for f in episode_facts(&scn) {
            let x = (f.key, f.topic, f.query, f.needs);
            if !near.contains(&x) {
                near.push(x);
            }
        }
        let comm_useful = scn.tasks.iter().any(|t| t.communication_useful);
        EpisodeSpec {
            category,
            scenario: scn,
            runnable: true,
            knobs: sample_knobs(&mut rng),
            near_miss: near,
            comm_useful,
            interventions: Vec::new(),
            subregime: None,
        }
    } else if matches!(
        category.as_str(),
        "delayed_fact"
            | "correction"
            | "changed_question"
            | "absent_correct"
            | "invalid_candidates"
            | "no_comm"
            | "dependent"
            | "harbor_shape"
            | "nontrivial_local_vs_remote"
    ) {
        let tag = base_tag(seed % (1u64 << 40));
        if category == "nontrivial_local_vs_remote" {
            let nt_timeout = if c.scenario_timeout_ms_override {
                c.scenario_timeout_ms
            } else {
                NONTRIVIAL_TIMEOUT_MS
            };
            let mcfg = MakeConfig {
                agents: c.agents,
                agents_choices: c.agents_choices.clone(),
                nontrivial_variant: c.nontrivial_variant.clone(),
                emit_update_task: true,
                scenario_timeout_ms: Some(nt_timeout),
            };
            let mut spec = make_episode(&category, &mut rng, &tag, seed, &mcfg)?;
            let nt_req_timeout = if c.request_timeout_ms_override {
                *rng.choice(&c.request_timeout_ms)
            } else {
                NONTRIVIAL_TIMEOUT_MS
            };
            let nt_budget = c.budget.unwrap_or(NONTRIVIAL_UNIFORM_BUDGET);
            spec.knobs.request_timeout_ms = Some(nt_req_timeout);
            spec.knobs.budget = Some(nt_budget);
            spec.knobs.memory = Some("adapter".to_string());
            spec.interventions = if rng.random() < c.p_intervention {
                sample_interventions(&mut rng, &spec.scenario, c)?
            } else {
                Vec::new()
            };
            return Ok(spec);
        }
        let mcfg = MakeConfig {
            agents: c.agents,
            agents_choices: c.agents_choices.clone(),
            nontrivial_variant: None,
            emit_update_task: true,
            scenario_timeout_ms: Some(c.scenario_timeout_ms),
        };
        make_episode(&category, &mut rng, &tag, seed, &mcfg)?
    } else {
        return Err(ScenarioError(format!(
            "unknown episode category '{category}'"
        )));
    };

    spec.knobs.request_timeout_ms = Some(*rng.choice(&c.request_timeout_ms));
    spec.knobs.budget = c.budget;
    spec.knobs.memory = Some("adapter".to_string());
    spec.interventions = if rng.random() < c.p_intervention {
        sample_interventions(&mut rng, &spec.scenario, c)?
    } else {
        Vec::new()
    };
    Ok(spec)
}
