//! A Rust client for Clef's *joint-schema-head* SystemOne API.
//!
//! This does not accept a generic next-token classifier as Clef. The caller must bind
//! the endpoint to a separately verified backbone and joint-head deployment.
//! Scores are conditional on the supplied candidate set, not success probabilities.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::path::Path;
use std::time::Duration;

use reqwest::header::HeaderMap;
use reqwest::{Client, Url, redirect::Policy};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use thiserror::Error;
use tokenizers::Tokenizer;

use crate::CandidateAction;

const QUESTION_ID: &str = "action";
pub const MODEL: &str = "Cloudflare/Clef";
pub const HF_REVISION: &str = "2f3de3dd85f379784083b0814d997ab627200f0c";
pub const JOINT_HEAD_SHA256: &str =
    "a010ac04f078e699988e4049cbea5e62c962393f59fec366640b64e8d69a4953";
pub const TOKENIZER_SHA256: &str =
    "06b9509352d2af50381ab2247e083b80d32d5c0aba91c272ca9ff729b6a0e523";
const IDENTITY_SHA256: &str = "39b74f5a41872f509f3702991f06ee7ef2d411140e364dcbebbb92e6589e5310";
const CHECKPOINT_SHA256: &str = "d05c7f2bb30ac5b344105f8553fb64c5e10e22ef52e1e8a01c9e17b0ec69734b";
const TENSOR_CACHE: &str = "empty-at-startup";
const RELEASE_CODE_SHA256: &str =
    "0e304cf7c6500e8bb59bef7e2afd2c6373f82596dfb3b57d1aa93c175e2dc3a3";
// Every released file from the TT package's source-pinned clef-models.nix.
// Identity and checkpoint digests bind the complete ordered map, not merely
// the joint head or tokenizer. No model bytes are copied into this crate.
const CHECKPOINT_FILES: [(&str, &str); 23] = [
    (
        "LICENSE",
        "bbedc3fda3305820b977265f01b8619d87570a6739de3a5582c3464840f1e57a",
    ),
    (
        "chat_template.jinja",
        "c3cf9e34abf4f9e36c2d72165aa9c132d3e2a725b6c2586aaa3a8af9d7a81041",
    ),
    (
        "config.json",
        "c42e88892bd3fd84e8276b2ad90df58c1c3b797676ea161035006a72ad468c58",
    ),
    (
        "generation_config.json",
        "dc36854b2b25176764cfeeda32a3d80fb4fcffbef2b00d55c6614079bf21eb9f",
    ),
    (
        "joint_head.safetensors",
        "a010ac04f078e699988e4049cbea5e62c962393f59fec366640b64e8d69a4953",
    ),
    (
        "joint_head_config.json",
        "890be585d75b981201eb96a35f98a9967afe37bc8d220cfdea2e72d56507534f",
    ),
    (
        "joint_schema_model.py",
        "0e304cf7c6500e8bb59bef7e2afd2c6373f82596dfb3b57d1aa93c175e2dc3a3",
    ),
    (
        "model-00001-of-00012.safetensors",
        "54d83c1d36631de231876217a8e0c2483eccee8746369a482b79442bdfc5d958",
    ),
    (
        "model-00002-of-00012.safetensors",
        "464086af08be8e2ec14960a4dcff083ebc39974ade00d79d35497385f960ab3a",
    ),
    (
        "model-00003-of-00012.safetensors",
        "092212d3a02fafacd6424723eda59d60e5282d2068d68f0e37cb891f63bbb658",
    ),
    (
        "model-00004-of-00012.safetensors",
        "d06ff197668c782145fafa74bba61bbc296fb27e39afb15fd522918ce3514dc5",
    ),
    (
        "model-00005-of-00012.safetensors",
        "cc693b8829614a72e0c2be303fb290cf05dbb4d7ded872a817b97bb222a78427",
    ),
    (
        "model-00006-of-00012.safetensors",
        "e7cce15da2443cb8b84aaed66a9a71f0c87dc9d043f83b5f58f4a89f64ba60ad",
    ),
    (
        "model-00007-of-00012.safetensors",
        "75fc7e76b57d5d17a5d85fff3e879d07dd33edc885a8ee04ad437a899bcd5307",
    ),
    (
        "model-00008-of-00012.safetensors",
        "189b15cb6b1af48d5f118951446e15639bfeaf76081d5f20aed1f1b4253afe1d",
    ),
    (
        "model-00009-of-00012.safetensors",
        "8101e2664bb14684fc7051f2e1f84903dbdf5489b17cae3212ac08a0af744a60",
    ),
    (
        "model-00010-of-00012.safetensors",
        "a8e69016a1a8dab1c9ce8dd151c0d3224412ab864cf06d3a5e2b8a5775cfdfb8",
    ),
    (
        "model-00011-of-00012.safetensors",
        "b328d21c36ab384696e40a30ac86a95aaf6dd82da89438ba009cb97d87c1d6b9",
    ),
    (
        "model-00012-of-00012.safetensors",
        "7505eed910a84ea18e66953572476f8a8a6a6ef54192a6643d6e9cd21a3bb978",
    ),
    (
        "model.safetensors.index.json",
        "a600c6626eb1eb653a3f078ab3dd1c7a8fab2e71185c7ef3aa923a39aaa637be",
    ),
    (
        "processor_config.json",
        "d89ef49ce9cd37fbf510158e13c1ef063d9286411c1ec9049932dbe0487143b1",
    ),
    (
        "tokenizer.json",
        "06b9509352d2af50381ab2247e083b80d32d5c0aba91c272ca9ff729b6a0e523",
    ),
    (
        "tokenizer_config.json",
        "91a08f825d370d085d692e04cf117cdd7faad7bf18e996f1e6031b6dab03db72",
    ),
];
const PREFIX: &str = "<|im_start|>system\nRead the complete state and schema. Decide every field jointly. Each answer must be exactly one of that field's allowed options.<|im_end|>\n<|im_start|>user\nSTATE:\n";
const SUFFIX: &str =
    "\n<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nJOINT SCHEMA DECISIONS:";

#[derive(Debug, Error)]
pub enum ClefError {
    #[error("invalid Clef configuration: {0}")]
    Configuration(String),
    #[error("invalid decision request: {0}")]
    Request(String),
    #[error("Clef schema needs {fixed} tokens; maximum is {limit}")]
    SchemaTooLarge { fixed: usize, limit: usize },
    #[error("Clef state needs {state} tokens but only {available} remain after the schema")]
    StateTooLarge { state: usize, available: usize },
    #[error("Clef tokenizer failed: {0}")]
    Tokenizer(String),
    #[error("Clef transport failed: {0}")]
    Transport(#[from] reqwest::Error),
    #[error("Clef returned HTTP {0}")]
    Http(reqwest::StatusCode),
    #[error("Clef response exceeds {0} bytes")]
    ResponseTooLarge(usize),
    #[error("invalid Clef response: {0}")]
    Response(String),
    #[error("Clef endpoint identity differs from pinned joint-head deployment: {0}")]
    Identity(String),
}

/// The complete, ordered result of one real Clef joint-head choice read.
#[derive(Clone, Debug, PartialEq)]
pub struct Choice {
    pub option_ids: Vec<String>,
    pub probabilities: Vec<f32>,
    pub chosen: usize,
    pub input_tokens: usize,
}

/// No model state or weights are owned by this HTTP client. `attest` must
/// verify the pinned TT service identity before it can send any decision.
/// A direct, trusted SSH tunnel is still required: HTTP headers are not
/// cryptographic proof against a malicious proxy.
pub struct ClefClient {
    http: Client,
    endpoint: Url,
    tokenizer: Tokenizer,
    max_length: usize,
    max_response_bytes: usize,
}

/// A checked direct connection to the staged TT identity protocol. Even after
/// this GET, every POST response is bound to the same served-weights identity.
pub struct AttestedClef {
    client: ClefClient,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Identity {
    schema: String,
    model: String,
    accepted_models: Vec<String>,
    variant: String,
    hf_repo: String,
    hf_revision: String,
    checkpoint_files: BTreeMap<String, String>,
    checkpoint_sha256: String,
    release_code_sha256: String,
    tt_tensor_cache: String,
    max_length: usize,
    max_body_bytes: usize,
    endpoint: String,
}

#[derive(Serialize)]
struct Question {
    #[serde(rename = "type")]
    kind: &'static str,
    instructions: &'static str,
    criteria: BTreeMap<String, serde_json::Value>,
}

#[derive(Serialize)]
struct Request<'a> {
    model: &'a str,
    state: &'a str,
    questions: BTreeMap<&'static str, Question>,
}

#[derive(Deserialize)]
struct Response {
    model: String,
    answers: BTreeMap<String, Answer>,
    usage: Usage,
}

#[derive(Deserialize)]
struct Answer {
    #[serde(rename = "type")]
    kind: String,
    choice: String,
    probabilities: BTreeMap<String, f64>,
}

#[derive(Deserialize)]
struct Usage {
    input_tokens: usize,
}

impl ClefClient {
    fn direct_http() -> Result<Client, ClefError> {
        Client::builder()
            .no_proxy()
            // Never resend an attested state or agent decision to a redirect target.
            .redirect(Policy::none())
            .timeout(Duration::from_secs(60))
            .build()
            .map_err(ClefError::Transport)
    }

    /// The only allowed endpoint is loopback :8190 `/v1/systemone` (which may
    /// be a separately verified SSH tunnel to the TT host), not mesh, nor
    /// the incompatible next-token :8000 proxy. `tokenizer_path` contains
    /// the tokenizer pinned by the published TT Nix deployment.
    pub fn new(endpoint: Url, tokenizer_path: &Path, max_length: usize) -> Result<Self, ClefError> {
        if endpoint.scheme() != "http"
            || endpoint.host_str() != Some("127.0.0.1")
            || endpoint.port() != Some(8190)
            || endpoint.path() != "/v1/systemone"
            || endpoint.query().is_some()
            || endpoint.fragment().is_some()
            || max_length != 2048
        {
            return Err(ClefError::Configuration(
                "need direct loopback :8190 /v1/systemone at pinned 2048-token limit".into(),
            ));
        }
        let bytes = std::fs::read(tokenizer_path)
            .map_err(|e| ClefError::Configuration(format!("reading tokenizer: {e}")))?;
        let digest = format!("{:x}", Sha256::digest(&bytes));
        if digest != TOKENIZER_SHA256 {
            return Err(ClefError::Configuration(
                "tokenizer bytes do not match the pinned Clef revision".into(),
            ));
        }
        let tokenizer =
            Tokenizer::from_bytes(&bytes).map_err(|e| ClefError::Tokenizer(e.to_string()))?;
        Ok(Self {
            http: Self::direct_http()?,
            endpoint,
            tokenizer,
            max_length,
            max_response_bytes: 1024 * 1024,
        })
    }

    /// The staged TT route is not deployed. This method fails closed until a
    /// genuine deployment serves the pinned GET and response headers.
    pub async fn attest(self) -> Result<AttestedClef, ClefError> {
        let mut identity_endpoint = self.endpoint.clone();
        identity_endpoint.set_path("/v1/identity");
        let response = self.http.get(identity_endpoint).send().await?;
        if !response.status().is_success() {
            return Err(ClefError::Http(response.status()));
        }
        Self::check_identity_headers(response.headers())?;
        let bytes = Self::limited_body(response, self.max_response_bytes).await?;
        let identity: Identity = serde_json::from_slice(&bytes)
            .map_err(|e| ClefError::Identity(format!("invalid identity document: {e}")))?;
        Self::validate_identity(&identity)?;
        Ok(AttestedClef { client: self })
    }

    fn validate_identity(identity: &Identity) -> Result<(), ClefError> {
        let canonical =
            serde_json::to_vec(&serde_json::to_value(identity).expect("identity serialization"))
                .expect("canonical identity JSON");
        let digest = format!("{:x}", Sha256::digest(&canonical));
        let expected_files: BTreeMap<String, String> = CHECKPOINT_FILES
            .iter()
            .map(|(name, hash)| (name.to_string(), hash.to_string()))
            .collect();
        let checkpoint_canonical =
            serde_json::to_vec(&identity.checkpoint_files).expect("checkpoint JSON serialization");
        let checkpoint_digest = format!("{:x}", Sha256::digest(checkpoint_canonical));
        if digest != IDENTITY_SHA256
            || identity.schema != "clef-tt-identity/1"
            || identity.model != MODEL
            || identity.accepted_models != ["clef", "Cloudflare/clef", MODEL]
            || identity.variant != "clef"
            || identity.hf_repo != "Cloudflare/clef"
            || identity.hf_revision != HF_REVISION
            || identity.checkpoint_files != expected_files
            || checkpoint_digest != CHECKPOINT_SHA256
            || identity.checkpoint_sha256 != CHECKPOINT_SHA256
            || identity.release_code_sha256 != RELEASE_CODE_SHA256
            || identity.tt_tensor_cache != TENSOR_CACHE
            || identity.max_length != 2048
            || identity.max_body_bytes != 16_777_216
            || identity.endpoint != "POST /v1/systemone"
        {
            return Err(ClefError::Identity(
                "identity fields or canonical digest differ".into(),
            ));
        }
        Ok(())
    }

    fn check_identity_headers(headers: &HeaderMap) -> Result<(), ClefError> {
        for (name, expected) in [
            ("x-clef-identity-sha256", IDENTITY_SHA256),
            ("x-clef-revision", HF_REVISION),
            ("x-clef-checkpoint-sha256", CHECKPOINT_SHA256),
            ("x-clef-tensor-cache", TENSOR_CACHE),
        ] {
            if headers.get(name).and_then(|v| v.to_str().ok()) != Some(expected) {
                return Err(ClefError::Identity(format!("{name} missing or changed")));
            }
        }
        Ok(())
    }

    async fn limited_body(
        mut response: reqwest::Response,
        maximum: usize,
    ) -> Result<Vec<u8>, ClefError> {
        if response
            .content_length()
            .is_some_and(|size| size > maximum as u64)
        {
            return Err(ClefError::ResponseTooLarge(maximum));
        }
        let mut bytes = Vec::new();
        while let Some(chunk) = response.chunk().await? {
            if chunk.len() > maximum.saturating_sub(bytes.len()) {
                return Err(ClefError::ResponseTooLarge(maximum));
            }
            bytes.extend_from_slice(&chunk);
        }
        Ok(bytes)
    }

    fn token_count(&self, text: &str) -> Result<usize, ClefError> {
        self.tokenizer
            .encode(text, false)
            .map(|e| e.len())
            .map_err(|e| ClefError::Tokenizer(e.to_string()))
    }

    /// Reproduce the upstream `encode_record` token budget, including separate
    /// tokenization of every schema fragment. It silently truncates state after
    /// the fixed schema; we instead reject *before* contacting the server.
    fn preflight(
        &self,
        state: &str,
        criteria: &BTreeMap<String, serde_json::Value>,
    ) -> Result<usize, ClefError> {
        let mut schema = self.token_count("\n\nSCHEMA FIELDS:\n")?;
        schema += self.token_count("\nFIELD 1\nID: action\nTYPE: choice\nINSTRUCTION: ")?;
        schema += self.token_count("Choose the best valid action for the current state.")?;
        schema += self.token_count("\nALLOWED OPTIONS:\n")?;
        for (index, (id, description)) in criteria.iter().enumerate() {
            schema += self.token_count(&format!("OPTION {}: ", index + 1))?;
            let semantics = serde_json::json!({"description": description, "option_id": id});
            schema += self.token_count(&semantics.to_string())?;
            schema += self.token_count("\n")?;
        }
        schema += self.token_count("END FIELD\n")?;
        let fixed = self.token_count(PREFIX)? + schema + self.token_count(SUFFIX)?;
        if fixed > self.max_length {
            return Err(ClefError::SchemaTooLarge {
                fixed,
                limit: self.max_length,
            });
        }
        let state_tokens = self.token_count(state)?;
        let available = self.max_length - fixed;
        if state_tokens > available {
            return Err(ClefError::StateTooLarge {
                state: state_tokens,
                available,
            });
        }
        Ok(fixed + state_tokens)
    }
}

impl AttestedClef {
    /// The pinned served-weight identity checked at attestation and each
    /// subsequent decision. Changes to this identity invalidate checkpoints.
    pub fn identity_sha256(&self) -> &'static str {
        IDENTITY_SHA256
    }

    /// Return only actual joint-head probabilities. No score fallback, ranking
    /// on a different model, or silent option substitution is permitted.
    pub async fn choose(
        &self,
        state: &str,
        candidates: &[CandidateAction],
    ) -> Result<Choice, ClefError> {
        let client = &self.client;
        let mut criteria = BTreeMap::new();
        let mut option_ids = Vec::with_capacity(candidates.len());
        if candidates.len() < 2 {
            return Err(ClefError::Request(
                "choice needs at least two actions".into(),
            ));
        }
        for candidate in candidates {
            let mut id = String::with_capacity(66);
            id.push_str("a_");
            for byte in candidate.definition_hash() {
                write!(&mut id, "{byte:02x}").expect("writing to String");
            }
            let description = serde_json::to_value(candidate)
                .map_err(|e| ClefError::Request(format!("encoding candidate: {e}")))?;
            if criteria.insert(id.clone(), description).is_some() {
                return Err(ClefError::Request("duplicate candidate definition".into()));
            }
            option_ids.push(id);
        }
        let expected_tokens = client.preflight(state, &criteria)?;
        let request = Request {
            model: MODEL,
            state,
            questions: BTreeMap::from([(
                QUESTION_ID,
                Question {
                    kind: "choice",
                    instructions: "Choose the best valid action for the current state.",
                    criteria,
                },
            )]),
        };
        let response = client
            .http
            .post(client.endpoint.clone())
            .json(&request)
            .send()
            .await?;
        if !response.status().is_success() {
            return Err(ClefError::Http(response.status()));
        }
        ClefClient::check_identity_headers(response.headers())?;
        let bytes = ClefClient::limited_body(response, client.max_response_bytes).await?;
        let answer: Response = serde_json::from_slice(&bytes)
            .map_err(|e| ClefError::Response(format!("invalid JSON/schema: {e}")))?;
        ClefClient::validate(answer, MODEL, &option_ids, expected_tokens)
    }
}

impl ClefClient {
    fn validate(
        response: Response,
        model: &str,
        option_ids: &[String],
        expected_tokens: usize,
    ) -> Result<Choice, ClefError> {
        if response.model != model || response.usage.input_tokens != expected_tokens {
            return Err(ClefError::Response(
                "served model or tokenization differs from the pinned request".into(),
            ));
        }
        if response.answers.len() != 1 {
            return Err(ClefError::Response("expected exactly one answer".into()));
        }
        let answer = response
            .answers
            .get(QUESTION_ID)
            .ok_or_else(|| ClefError::Response("missing action answer".into()))?;
        let keys: BTreeSet<&str> = answer.probabilities.keys().map(String::as_str).collect();
        if answer.kind != "choice" || keys != option_ids.iter().map(String::as_str).collect() {
            return Err(ClefError::Response(
                "answer type or candidate identities differ".into(),
            ));
        }
        let mut probabilities = Vec::with_capacity(option_ids.len());
        let mut sum = 0.0;
        for id in option_ids {
            let p = answer.probabilities[id];
            if !p.is_finite() || !(0.0..=1.0).contains(&p) {
                return Err(ClefError::Response(
                    "nonfinite or invalid probability".into(),
                ));
            }
            sum += p;
            probabilities.push(p as f32);
        }
        // HF SystemOne rounds each probability to four decimal places.
        if (sum - 1.0).abs() > 0.000051 * option_ids.len() as f64 {
            return Err(ClefError::Response(
                "probabilities do not sum to one".into(),
            ));
        }
        let chosen = option_ids
            .iter()
            .position(|id| id == &answer.choice)
            .ok_or_else(|| ClefError::Response("chosen option was not supplied".into()))?;
        // Clef picks the first maximum in sorted option-id order; the response
        // itself is rounded to four decimals, so ties in this response may hide
        // the winner before rounding. Do not invent an argmax from those ties.
        let top = option_ids
            .iter()
            .map(|id| answer.probabilities[id])
            .max_by(f64::total_cmp)
            .expect("nonempty candidates");
        if answer.probabilities[&answer.choice] != top {
            return Err(ClefError::Response(
                "chosen option conflicts with returned probabilities".into(),
            ));
        }
        Ok(Choice {
            option_ids: option_ids.to_vec(),
            probabilities,
            chosen,
            input_tokens: expected_tokens,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Read, Write};
    use std::net::TcpListener;

    fn serve_one(response: String) -> (Url, std::thread::JoinHandle<()>) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let endpoint: Url = format!("http://{}/v1/systemone", listener.local_addr().unwrap())
            .parse()
            .unwrap();
        let worker = std::thread::spawn(move || {
            let (mut connection, _) = listener.accept().unwrap();
            connection
                .set_read_timeout(Some(Duration::from_secs(5)))
                .unwrap();
            let mut bytes = [0; 8192];
            assert!(connection.read(&mut bytes).unwrap() > 0);
            connection.write_all(response.as_bytes()).unwrap();
        });
        (endpoint, worker)
    }

    fn local_client(endpoint: Url) -> ClefClient {
        ClefClient {
            http: ClefClient::direct_http().unwrap(),
            endpoint,
            tokenizer: Tokenizer::new(tokenizers::models::bpe::BPE::default()),
            max_length: 2048,
            max_response_bytes: 1024 * 1024,
        }
    }

    #[tokio::test]
    async fn http_errors_precede_attestation_headers_and_redirects_never_contact_targets() {
        let unavailable =
            "HTTP/1.1 503 Service Unavailable\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
        let (url, listener) = serve_one(unavailable.into());
        let result = local_client(url).attest().await;
        listener.join().unwrap();
        assert!(matches!(
            result,
            Err(ClefError::Http(reqwest::StatusCode::SERVICE_UNAVAILABLE))
        ));

        let candidates = [
            CandidateAction::new("wait", "Wait"),
            CandidateAction::new("complete", "Complete"),
        ];
        let (url, listener) = serve_one(unavailable.into());
        let result = AttestedClef {
            client: local_client(url),
        }
        .choose("state", &candidates)
        .await;
        listener.join().unwrap();
        assert!(matches!(
            result,
            Err(ClefError::Http(reqwest::StatusCode::SERVICE_UNAVAILABLE))
        ));

        let target = TcpListener::bind("127.0.0.1:0").unwrap();
        target.set_nonblocking(true).unwrap();
        let redirect = format!(
            "HTTP/1.1 307 Temporary Redirect\r\nLocation: http://{}/disclose\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
            target.local_addr().unwrap()
        );
        let (url, listener) = serve_one(redirect);
        let result = AttestedClef {
            client: local_client(url),
        }
        .choose("private event history", &candidates)
        .await;
        listener.join().unwrap();
        assert!(matches!(
            result,
            Err(ClefError::Http(reqwest::StatusCode::TEMPORARY_REDIRECT))
        ));
        assert_eq!(
            target.accept().unwrap_err().kind(),
            std::io::ErrorKind::WouldBlock
        );
    }

    fn response(ids: &[&str], choice: &str, probs: &[f64]) -> Response {
        Response {
            model: MODEL.into(),
            answers: BTreeMap::from([(
                QUESTION_ID.into(),
                Answer {
                    kind: "choice".into(),
                    choice: choice.into(),
                    probabilities: ids
                        .iter()
                        .zip(probs)
                        .map(|(id, p)| ((*id).into(), *p))
                        .collect(),
                },
            )]),
            usage: Usage { input_tokens: 42 },
        }
    }

    #[test]
    fn preserves_candidate_order_despite_lexicographic_option_order() {
        let ids = ["z", "a", "m"];
        let answer = response(&ids, "a", &[0.1, 0.7, 0.2]);
        let result = ClefClient::validate(answer, MODEL, &ids.map(str::to_owned), 42).unwrap();
        assert_eq!(result.probabilities, vec![0.1, 0.7, 0.2]);
        assert_eq!(result.chosen, 1);
    }

    #[test]
    fn refuses_wrong_option_set_and_false_probability_claims() {
        let ids = ["z".to_owned(), "a".to_owned()];
        assert!(matches!(
            ClefClient::validate(response(&["z", "wrong"], "z", &[0.7, 0.3]), MODEL, &ids, 42),
            Err(ClefError::Response(_))
        ));
        assert!(matches!(
            ClefClient::validate(
                response(&["z", "a"], "z", &[f64::NAN, 0.3]),
                MODEL,
                &ids,
                42
            ),
            Err(ClefError::Response(_))
        ));
        assert!(matches!(
            ClefClient::validate(response(&["z", "a"], "z", &[0.1, 0.9]), MODEL, &ids, 42),
            Err(ClefError::Response(_))
        ));
        assert!(matches!(
            ClefClient::validate(response(&["z", "a"], "a", &[0.2, 0.8]), "other", &ids, 42),
            Err(ClefError::Response(_))
        ));
        assert!(matches!(
            ClefClient::validate(response(&["z", "a"], "a", &[0.2, 0.8]), MODEL, &ids, 43),
            Err(ClefError::Response(_))
        ));
    }

    #[test]
    fn refuses_unattested_proxy_endpoint_before_io() {
        let result = ClefClient::new(
            "http://127.0.0.1:9337/v1/systemone".parse().unwrap(),
            Path::new("/no/tokenizer/needed"),
            2048,
        );
        assert!(matches!(result, Err(ClefError::Configuration(_))));
    }

    /// Each reply rule refuses by its own message on an otherwise valid reply (the test
    /// above only asserts the error type, so whichever rule runs first answers for all).
    #[test]
    fn each_reply_rule_refuses_by_its_own_message() {
        let ids = ["z".to_owned(), "a".to_owned()];
        let refused = |r: Response, rule: &str| match ClefClient::validate(r, MODEL, &ids, 42) {
            Err(ClefError::Response(m)) => assert_eq!(m, rule),
            other => panic!("{rule}: {other:?}"),
        };
        let valid = || response(&["z", "a"], "a", &[0.2, 0.8]);
        ClefClient::validate(valid(), MODEL, &ids, 42).unwrap();
        let mut two = valid();
        let second = valid().answers.remove(QUESTION_ID).unwrap();
        two.answers.insert("second".into(), second);
        refused(two, "expected exactly one answer");
        let mut elsewhere = valid();
        let answer = elsewhere.answers.remove(QUESTION_ID).unwrap();
        elsewhere.answers.insert("other".into(), answer);
        refused(elsewhere, "missing action answer");
        let mut ranking = valid();
        ranking.answers.get_mut(QUESTION_ID).unwrap().kind = "ranking".into();
        refused(ranking, "answer type or candidate identities differ");
        let out_of_range = response(&["z", "a"], "a", &[-0.5, 1.5]);
        refused(out_of_range, "nonfinite or invalid probability");
        let unnormalized = response(&["z", "a"], "a", &[0.4, 0.8]);
        refused(unnormalized, "probabilities do not sum to one");
        refused(
            response(&["z", "a"], "q", &[0.2, 0.8]),
            "chosen option was not supplied",
        );
        // Edges: a certain choice; three thirds rounded to four decimals fall within the
        // rounding allowance (5.1e-5 per option), a 1e-3 excess over two options does not.
        ClefClient::validate(response(&["z", "a"], "a", &[0.0, 1.0]), MODEL, &ids, 42).unwrap();
        let three = ["z".to_owned(), "a".to_owned(), "m".to_owned()];
        let thirds = response(&["z", "a", "m"], "z", &[0.3333, 0.3333, 0.3333]);
        ClefClient::validate(thirds, MODEL, &three, 42).unwrap();
        refused(
            response(&["z", "a"], "a", &[0.4995, 0.5015]),
            "probabilities do not sum to one",
        );
    }

    #[test]
    fn every_pinned_response_header_is_required() {
        let pinned = [
            ("x-clef-identity-sha256", IDENTITY_SHA256),
            ("x-clef-revision", HF_REVISION),
            ("x-clef-checkpoint-sha256", CHECKPOINT_SHA256),
            ("x-clef-tensor-cache", TENSOR_CACHE),
        ];
        let headers = || {
            let mut h = HeaderMap::new();
            for (name, value) in pinned {
                h.insert(name, value.parse().unwrap());
            }
            h
        };
        ClefClient::check_identity_headers(&headers()).unwrap();
        for (name, _) in pinned {
            let mut changed = headers();
            changed.insert(name, "0".repeat(64).parse().unwrap());
            match ClefClient::check_identity_headers(&changed) {
                Err(ClefError::Identity(m)) => assert_eq!(m, format!("{name} missing or changed")),
                other => panic!("{name}: {other:?}"),
            }
        }
    }

    #[test]
    fn pinned_tt_identity_and_response_headers_are_required() {
        let checkpoint_files: BTreeMap<_, _> = CHECKPOINT_FILES
            .iter()
            .map(|(name, hash)| (name.to_string(), hash.to_string()))
            .collect();
        let fixture = serde_json::json!({
            "schema":"clef-tt-identity/1",
            "model":"Cloudflare/Clef",
            "accepted_models":["clef","Cloudflare/clef","Cloudflare/Clef"],
            "variant":"clef",
            "hf_repo":"Cloudflare/clef",
            "hf_revision":HF_REVISION,
            "checkpoint_files":checkpoint_files,
            "checkpoint_sha256":CHECKPOINT_SHA256,
            "release_code_sha256":RELEASE_CODE_SHA256,
            "tt_tensor_cache":TENSOR_CACHE,
            "max_length":2048,
            "max_body_bytes":16777216,
            "endpoint":"POST /v1/systemone"
        });
        let identity: Identity = serde_json::from_value(fixture.clone()).unwrap();
        ClefClient::validate_identity(&identity).unwrap();
        let mut wrong = fixture.clone();
        wrong["checkpoint_files"]["joint_head.safetensors"] = "base-qwen-head-not-clef".into();
        assert!(matches!(
            ClefClient::validate_identity(&serde_json::from_value(wrong).unwrap()),
            Err(ClefError::Identity(_))
        ));
        let mut reused = fixture;
        reused["tt_tensor_cache"] = "preexisting-unattested".into();
        assert!(matches!(
            ClefClient::validate_identity(&serde_json::from_value(reused).unwrap()),
            Err(ClefError::Identity(_))
        ));
        let mut headers = HeaderMap::new();
        headers.insert("x-clef-identity-sha256", IDENTITY_SHA256.parse().unwrap());
        headers.insert("x-clef-revision", HF_REVISION.parse().unwrap());
        headers.insert(
            "x-clef-checkpoint-sha256",
            CHECKPOINT_SHA256.parse().unwrap(),
        );
        headers.insert("x-clef-tensor-cache", TENSOR_CACHE.parse().unwrap());
        ClefClient::check_identity_headers(&headers).unwrap();
        headers.insert(
            "x-clef-tensor-cache",
            "preexisting-unattested".parse().unwrap(),
        );
        assert!(matches!(
            ClefClient::check_identity_headers(&headers),
            Err(ClefError::Identity(_))
        ));
        headers.insert("x-clef-tensor-cache", TENSOR_CACHE.parse().unwrap());
        headers.remove("x-clef-checkpoint-sha256");
        assert!(matches!(
            ClefClient::check_identity_headers(&headers),
            Err(ClefError::Identity(_))
        ));
    }
}
