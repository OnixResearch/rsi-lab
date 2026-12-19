//! Pure Functional Core for self-hosted `rsi-lab` Noble v3 kernels.
//!
//! Zero I/O, zero subprocesses, zero wall-clock time: all domain types, reference oracles,
//! deterministic test batteries, and candidate admission verdict algebra live here.

use serde::{Deserialize, Serialize};

/// Canonical self-hosted `rsi-lab` Functional Core kernels authored in Noble v3 Rust-subset.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NobleCoreKernelId {
    /// Fixed-point Q8/Q16 skill-router dot-product & argmax cluster selector (`UnsupervisedSkillRouter`).
    SkillRouterDot,
    /// Constant-time (`@ct`) paired discordant-count & ceiling-gated Stage-A admission kernel.
    PairedGate,
    /// Signed `int8` × packed-`int4` quantized Q16 GEMV + floor right-shift + ReLU kernel.
    Q16GemvRelu,
    /// Bounded TLV stream framing & rolling integrity accumulator for evidence ledgers.
    EvidenceTlvCrc,
}

/// Complete static contract specification for a self-hosted Noble core kernel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KernelContractSpec {
    pub id: NobleCoreKernelId,
    pub fn_name: &'static str,
    /// Canonical native Noble SSA (`.nssa`) source — the sole TCB input lowered by `noble-lower`.
    pub nssa_source: &'static str,
    /// Authoring Rust-subset source (`*.noble.rs`) retained for LLM candidate synthesis & `eval-json`.
    pub source: &'static str,
    pub require_ct: bool,
    pub require_pre_count: usize,
    pub require_post_count: usize,
}

impl NobleCoreKernelId {
    /// Exhaustive list of all self-hosted `rsi-lab` Noble core kernels.
    pub const ALL: [Self; 4] = [
        Self::SkillRouterDot,
        Self::PairedGate,
        Self::Q16GemvRelu,
        Self::EvidenceTlvCrc,
    ];

    /// Return the embedded canonical `.nssa` source, authoring `.noble.rs` source, and contract spec.
    #[must_use]
    pub const fn spec(self) -> KernelContractSpec {
        match self {
            Self::SkillRouterDot => KernelContractSpec {
                id: self,
                fn_name: "rsi_skill_router_dot",
                nssa_source: include_str!("../kernels/rsi_skill_router_dot.nssa"),
                source: include_str!("../kernels/rsi_skill_router_dot.noble.rs"),
                require_ct: false,
                require_pre_count: 4,
                require_post_count: 1,
            },
            Self::PairedGate => KernelContractSpec {
                id: self,
                fn_name: "rsi_paired_gate",
                nssa_source: include_str!("../kernels/rsi_paired_gate.nssa"),
                source: include_str!("../kernels/rsi_paired_gate.noble.rs"),
                require_ct: true,
                require_pre_count: 4,
                require_post_count: 1,
            },
            Self::Q16GemvRelu => KernelContractSpec {
                id: self,
                fn_name: "rsi_q16_gemv_relu",
                nssa_source: include_str!("../kernels/rsi_q16_gemv_relu.nssa"),
                source: include_str!("../kernels/rsi_q16_gemv_relu.noble.rs"),
                require_ct: false,
                require_pre_count: 4,
                require_post_count: 1,
            },
            Self::EvidenceTlvCrc => KernelContractSpec {
                id: self,
                fn_name: "rsi_evidence_tlv_crc",
                nssa_source: include_str!("../kernels/rsi_evidence_tlv_crc.nssa"),
                source: include_str!("../kernels/rsi_evidence_tlv_crc.noble.rs"),
                require_ct: false,
                require_pre_count: 3,
                require_post_count: 0,
            },
        }
    }

    /// Deterministic BLAKE3 digest of the canonical native `.nssa` source.
    #[must_use]
    pub fn nssa_blake3(self) -> String {
        blake3::hash(self.spec().nssa_source.as_bytes()).to_hex().to_string()
    }

    /// Deterministic BLAKE3 digest of the authoring `.noble.rs` source.
    #[must_use]
    pub fn source_blake3(self) -> String {
        blake3::hash(self.spec().source.as_bytes()).to_hex().to_string()
    }
}

/// Wire argument matching `noble-rust-to-nssa eval-json`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum EvalJsonArg {
    U64 { u64: u64 },
    I64 { i64: i64 },
    Buf { buf: Vec<u8> },
}

/// Expected output buffer assertion matching `noble-rust-to-nssa eval-json`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExpectedBuf {
    pub arg_idx: usize,
    pub bytes: Vec<u8>,
}

/// Concrete evaluation test case matching `noble-rust-to-nssa eval-json`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct EvalJsonCase {
    pub args: Vec<EvalJsonArg>,
    pub expected_ret: i64,
    #[serde(default)]
    pub expected_bufs: Vec<ExpectedBuf>,
}

/// Request payload sent to `noble-rust-to-nssa eval-json`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct EvalJsonRequest {
    pub source: String,
    pub expected_fn: Option<String>,
    pub require_ct: bool,
    pub require_pre_count: usize,
    pub require_post_count: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_nssa_stmts: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_nssa_branches: Option<usize>,
    pub cases: Vec<EvalJsonCase>,
}

/// Structured deterministic response from `noble-rust-to-nssa eval-json`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct EvalJsonResponse {
    pub ok: bool,
    #[serde(default)]
    pub error_code: Option<String>,
    #[serde(default)]
    pub error_message: Option<String>,
    #[serde(default)]
    pub line: usize,
    #[serde(default)]
    pub column: usize,
    #[serde(default)]
    pub fn_name: Option<String>,
    #[serde(default)]
    pub ssa_blake3: Option<String>,
    #[serde(default)]
    pub num_slots: usize,
    #[serde(default)]
    pub frame_bytes: usize,
    #[serde(default)]
    pub nssa_stmt_count: usize,
    #[serde(default)]
    pub nssa_branch_count: usize,
    #[serde(default)]
    pub ct_checked: bool,
    #[serde(default)]
    pub pre_count: usize,
    #[serde(default)]
    pub post_count: usize,
    #[serde(default)]
    pub cases_passed: usize,
    #[serde(default)]
    pub cases_total: usize,
    #[serde(default)]
    pub first_failure: Option<String>,
}

/// Static complexity metrics extracted from a verified Noble `.nssa` lowering.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct KernelMetrics {
    pub nssa_stmt_count: usize,
    pub nssa_branch_count: usize,
    pub frame_bytes: usize,
    pub ct_checked: bool,
}

/// Typed admission verdict for an untrusted candidate replacement of a self-hosted `rsi-lab` kernel.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "verdict", rename_all = "snake_case")]
pub enum KernelAdmissionVerdict {
    /// Candidate passed all contracts & differential parity AND strictly reduced `.nssa` statements or branches.
    AdmitOptimized {
        kernel_id: NobleCoreKernelId,
        baseline_ssa_blake3: String,
        candidate_ssa_blake3: String,
        baseline: KernelMetrics,
        candidate: KernelMetrics,
        stmt_reduction_bps: i64,
    },
    /// Candidate passed all contracts & differential parity with equal complexity (no regression, no strict win).
    RetainEquivalent {
        kernel_id: NobleCoreKernelId,
        baseline_ssa_blake3: String,
        candidate_ssa_blake3: String,
        baseline: KernelMetrics,
        candidate: KernelMetrics,
    },
    /// Candidate failed static Noble verification, `@pre`/`@post`/`@ct` contract checking, or termination safety.
    RejectContractViolation {
        kernel_id: NobleCoreKernelId,
        error_code: String,
        detail: String,
    },
    /// Candidate failed behavioral parity on one or more differential test cases.
    RejectBehavioralMismatch {
        kernel_id: NobleCoreKernelId,
        cases_passed: usize,
        cases_total: usize,
        detail: String,
    },
    /// Candidate passed semantics but regressed `.nssa` statement or branch complexity relative to incumbent.
    RejectComplexityRegression {
        kernel_id: NobleCoreKernelId,
        baseline: KernelMetrics,
        candidate: KernelMetrics,
    },
}

/// Pure candidate admission decision algebra (zero I/O, deterministic).
#[must_use]
pub fn evaluate_candidate_admission(
    kernel_id: NobleCoreKernelId,
    baseline_resp: &EvalJsonResponse,
    candidate_resp: &EvalJsonResponse,
) -> KernelAdmissionVerdict {
    if !candidate_resp.ok {
        let code = candidate_resp
            .error_code
            .clone()
            .unwrap_or_else(|| "E_NOBLE_VERIFY_FAILED".to_owned());
        let detail = candidate_resp
            .error_message
            .clone()
            .or_else(|| candidate_resp.first_failure.clone())
            .unwrap_or_else(|| "unknown verifier failure".to_owned());
        if code.starts_with("E_EVAL_") {
            return KernelAdmissionVerdict::RejectBehavioralMismatch {
                kernel_id,
                cases_passed: candidate_resp.cases_passed,
                cases_total: candidate_resp.cases_total,
                detail,
            };
        }
        return KernelAdmissionVerdict::RejectContractViolation {
            kernel_id,
            error_code: code,
            detail,
        };
    }

    let baseline = KernelMetrics {
        nssa_stmt_count: baseline_resp.nssa_stmt_count,
        nssa_branch_count: baseline_resp.nssa_branch_count,
        frame_bytes: baseline_resp.frame_bytes,
        ct_checked: baseline_resp.ct_checked,
    };
    let candidate = KernelMetrics {
        nssa_stmt_count: candidate_resp.nssa_stmt_count,
        nssa_branch_count: candidate_resp.nssa_branch_count,
        frame_bytes: candidate_resp.frame_bytes,
        ct_checked: candidate_resp.ct_checked,
    };

    if candidate.nssa_stmt_count > baseline.nssa_stmt_count
        || candidate.nssa_branch_count > baseline.nssa_branch_count
    {
        return KernelAdmissionVerdict::RejectComplexityRegression {
            kernel_id,
            baseline,
            candidate,
        };
    }

    let baseline_ssa_blake3 = baseline_resp.ssa_blake3.clone().unwrap_or_default();
    let candidate_ssa_blake3 = candidate_resp.ssa_blake3.clone().unwrap_or_default();
    let strictly_better = candidate.nssa_stmt_count < baseline.nssa_stmt_count
        || candidate.nssa_branch_count < baseline.nssa_branch_count;

    if strictly_better {
        let b_stmts = baseline.nssa_stmt_count.max(1) as i64;
        let diff = (baseline.nssa_stmt_count as i64) - (candidate.nssa_stmt_count as i64);
        let stmt_reduction_bps = (diff.saturating_mul(10_000)) / b_stmts;
        KernelAdmissionVerdict::AdmitOptimized {
            kernel_id,
            baseline_ssa_blake3,
            candidate_ssa_blake3,
            baseline,
            candidate,
            stmt_reduction_bps,
        }
    } else {
        KernelAdmissionVerdict::RetainEquivalent {
            kernel_id,
            baseline_ssa_blake3,
            candidate_ssa_blake3,
            baseline,
            candidate,
        }
    }
}

/// Pure Rust reference oracle for [`NobleCoreKernelId::SkillRouterDot`].
#[must_use]
pub fn reference_skill_router_dot(
    query: &[u8; 16],
    centroids: &[u8; 64],
    n_clusters: u64,
    threshold: u64,
) -> i64 {
    let mut best_cluster: i64 = -1;
    let mut best_score: u64 = 0;
    for c in 0..n_clusters {
        let base = ((c & 3) << 4) as usize;
        let mut dot: u64 = 0;
        for d in 0..16usize {
            dot = dot.wrapping_add(u64::from(query[d]).wrapping_mul(u64::from(centroids[(base + d) & 63])));
        }
        if dot >= threshold && (best_cluster < 0 || dot > best_score) {
            best_cluster = c as i64;
            best_score = dot;
        }
    }
    best_cluster
}

/// Pure Rust reference oracle for [`NobleCoreKernelId::PairedGate`].
#[must_use]
pub fn reference_paired_gate(pairs: &[u8; 64], n: u64, ceiling_pct: u64) -> (i64, [u8; 32]) {
    let mut wins: u64 = 0;
    let mut losses: u64 = 0;
    let mut g0_pass: u64 = 0;
    let mut g1_pass: u64 = 0;
    for i in 0..(n as usize) {
        let b = u64::from(pairs[i & 63]);
        let g0 = b & 1;
        let g1 = (b >> 1) & 1;
        if g0 == 0 && g1 == 1 {
            wins += 1;
        }
        if g0 == 1 && g1 == 0 {
            losses += 1;
        }
        g0_pass += g0;
        g1_pass += g1;
    }
    let mut out = [0u8; 32];
    out[0..8].copy_from_slice(&wins.to_le_bytes());
    out[8..16].copy_from_slice(&losses.to_le_bytes());
    out[16..24].copy_from_slice(&g0_pass.to_le_bytes());
    out[24..32].copy_from_slice(&g1_pass.to_le_bytes());
    let admit = (wins > losses) || (wins >= losses && g0_pass * 100 >= n * ceiling_pct);
    (if admit { 1 } else { 0 }, out)
}

/// Pure Rust reference oracle for [`NobleCoreKernelId::Q16GemvRelu`].
#[must_use]
pub fn reference_q16_gemv_relu(io: &[u8; 64], rows: u64, scale_q16: u64) -> (i64, [u8; 32]) {
    let mut out = [0u8; 32];
    let mut total: i64 = 0;
    let scale_i = scale_q16 as i64;
    for r in 0..(rows as usize) {
        let mut dot: i64 = 0;
        let row_base = 16 + ((r & 3) << 3);
        for c in 0..16usize {
            let a_val = i64::from(io[c] as i8);
            let pbyte = io[row_base + (c >> 1)];
            let nib = if (c & 1) == 0 { pbyte & 0x0F } else { (pbyte >> 4) & 0x0F };
            let w_val = if nib >= 8 { i64::from(nib) - 16 } else { i64::from(nib) };
            dot = dot.wrapping_add(a_val.wrapping_mul(w_val));
        }
        let scaled = dot.wrapping_mul(scale_i);
        let floored = scaled >> 16;
        let relu = floored.max(0);
        out[(r << 3)..((r << 3) + 8)].copy_from_slice(&(relu as u64).to_le_bytes());
        total = total.wrapping_add(relu);
    }
    (total, out)
}

/// Pure Rust reference oracle for [`NobleCoreKernelId::EvidenceTlvCrc`].
#[must_use]
pub fn reference_evidence_tlv_crc(io: &[u8; 128], len: u64, mul: u64) -> i64 {
    let mut off: u64 = 0;
    let mut acc: u64 = 1;
    for _ in 0..32u64 {
        if off >= len {
            break;
        }
        if off + 2 > len {
            return -1;
        }
        let tag = u64::from(io[(off & 127) as usize]);
        let rlen = u64::from(io[((off + 1) & 127) as usize]);
        if tag == 255 {
            break;
        }
        off += 2;
        if off + rlen > len {
            return -1;
        }
        for j in 0..rlen {
            let b = u64::from(io[((off + j) & 127) as usize]) ^ tag;
            acc = acc.wrapping_mul(mul).wrapping_add(b);
        }
        off += rlen;
    }
    (acc & 0x7FFF_FFFF) as i64
}

/// Build the deterministic differential-parity test battery for any self-hosted Noble kernel.
#[must_use]
pub fn differential_test_battery(id: NobleCoreKernelId) -> Vec<EvalJsonCase> {
    match id {
        NobleCoreKernelId::SkillRouterDot => build_skill_router_battery(),
        NobleCoreKernelId::PairedGate => build_paired_gate_battery(),
        NobleCoreKernelId::Q16GemvRelu => build_q16_gemv_battery(),
        NobleCoreKernelId::EvidenceTlvCrc => build_tlv_crc_battery(),
    }
}

/// Build a full `EvalJsonRequest` for a candidate source against a kernel's official contract & test battery.
#[must_use]
pub fn build_eval_request(id: NobleCoreKernelId, source: &str) -> EvalJsonRequest {
    let spec = id.spec();
    EvalJsonRequest {
        source: source.to_owned(),
        expected_fn: Some(spec.fn_name.to_owned()),
        require_ct: spec.require_ct,
        require_pre_count: spec.require_pre_count,
        require_post_count: spec.require_post_count,
        max_nssa_stmts: None,
        max_nssa_branches: None,
        cases: differential_test_battery(id),
    }
}

fn next_u64(state: &mut u64) -> u64 {
    *state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    *state
}

fn build_skill_router_battery() -> Vec<EvalJsonCase> {
    let mut cases = Vec::new();
    let mut seed = 0x51A1_0001u64;
    // Case 0: OOD rejection below threshold -> -1
    let q0 = [1u8; 16];
    let c0 = [2u8; 64];
    let r0 = reference_skill_router_dot(&q0, &c0, 4, 100);
    cases.push(EvalJsonCase {
        args: vec![
            EvalJsonArg::Buf { buf: q0.to_vec() },
            EvalJsonArg::Buf { buf: c0.to_vec() },
            EvalJsonArg::U64 { u64: 4 },
            EvalJsonArg::U64 { u64: 100 },
        ],
        expected_ret: r0,
        expected_bufs: Vec::new(),
    });
    // Case 1: exact tie -> deterministic lowest index 0
    let r1 = reference_skill_router_dot(&q0, &c0, 4, 32);
    cases.push(EvalJsonCase {
        args: vec![
            EvalJsonArg::Buf { buf: q0.to_vec() },
            EvalJsonArg::Buf { buf: c0.to_vec() },
            EvalJsonArg::U64 { u64: 4 },
            EvalJsonArg::U64 { u64: 32 },
        ],
        expected_ret: r1,
        expected_bufs: Vec::new(),
    });
    // Cases 2..15: deterministic pseudorandom centroids & thresholds
    for i in 0..14u64 {
        let mut q = [0u8; 16];
        let mut cent = [0u8; 64];
        for b in &mut q {
            *b = (next_u64(&mut seed) >> 56) as u8;
        }
        for b in &mut cent {
            *b = (next_u64(&mut seed) >> 56) as u8;
        }
        let n_clusters = 1 + (i % 4);
        let threshold = (next_u64(&mut seed) >> 48) % 300_000;
        let expected = reference_skill_router_dot(&q, &cent, n_clusters, threshold);
        cases.push(EvalJsonCase {
            args: vec![
                EvalJsonArg::Buf { buf: q.to_vec() },
                EvalJsonArg::Buf { buf: cent.to_vec() },
                EvalJsonArg::U64 { u64: n_clusters },
                EvalJsonArg::U64 { u64: threshold },
            ],
            expected_ret: expected,
            expected_bufs: Vec::new(),
        });
    }
    cases
}

fn build_paired_gate_battery() -> Vec<EvalJsonCase> {
    let mut cases = Vec::new();
    // Encoding: bit0 = g0, bit1 = g1 (0=FF, 1=TF loss, 2=FT win, 3=TT hold)
    let scripted: [(&[u8], u64, u64); 5] = [
        // Unsaturated 50% (3/6) with 0W:0L -> REJECT (0) at ceiling_pct=75
        (&[3, 3, 3, 0, 0, 0], 6, 75),
        // Near-ceiling 83.3% (5/6) with 0W:0L -> ADMIT (1) at ceiling_pct=75
        (&[3, 3, 3, 3, 3, 0], 6, 75),
        // Ceiling 100% (6/6) with 0W:0L -> ADMIT (1)
        (&[3, 3, 3, 3, 3, 3], 6, 75),
        // Strict gain 0/6 -> 3/6 (+3W:0L) -> ADMIT (1) even from 0% G0
        (&[2, 2, 2, 0, 0, 0], 6, 75),
        // Regression 5/6 -> 4/6 (0W:1L) -> REJECT (0) even above ceiling
        (&[3, 3, 3, 3, 1, 0], 6, 75),
    ];
    for (pat, n, ceil) in scripted {
        let mut pairs = [0u8; 64];
        pairs[..pat.len()].copy_from_slice(pat);
        let (ret, out) = reference_paired_gate(&pairs, n, ceil);
        cases.push(EvalJsonCase {
            args: vec![
                EvalJsonArg::Buf { buf: vec![0u8; 32] },
                EvalJsonArg::Buf { buf: pairs.to_vec() },
                EvalJsonArg::U64 { u64: n },
                EvalJsonArg::U64 { u64: ceil },
            ],
            expected_ret: ret,
            expected_bufs: vec![ExpectedBuf {
                arg_idx: 0,
                bytes: out.to_vec(),
            }],
        });
    }
    let mut seed = 0x51A1_0002u64;
    for i in 0..11u64 {
        let mut pairs = [0u8; 64];
        for b in &mut pairs {
            *b = ((next_u64(&mut seed) >> 56) & 3) as u8;
        }
        let n = 4 + ((i * 5) % 60);
        let ceil = [0u64, 50, 75, 90][(i % 4) as usize];
        let (ret, out) = reference_paired_gate(&pairs, n, ceil);
        cases.push(EvalJsonCase {
            args: vec![
                EvalJsonArg::Buf { buf: vec![0u8; 32] },
                EvalJsonArg::Buf { buf: pairs.to_vec() },
                EvalJsonArg::U64 { u64: n },
                EvalJsonArg::U64 { u64: ceil },
            ],
            expected_ret: ret,
            expected_bufs: vec![ExpectedBuf {
                arg_idx: 0,
                bytes: out.to_vec(),
            }],
        });
    }
    cases
}

fn build_q16_gemv_battery() -> Vec<EvalJsonCase> {
    let mut cases = Vec::new();
    let mut seed = 0x51A1_0003u64;
    for i in 0..16u64 {
        let mut io = [0u8; 64];
        if i == 0 {
            // All negative dot product -> ReLU clamps every row to 0
            for b in &mut io[..16] {
                *b = 200u8; // -56 as i8
            }
            for b in &mut io[16..48] {
                *b = 0x33u8; // +3, +3
            }
        } else {
            for b in &mut io[..48] {
                *b = (next_u64(&mut seed) >> 56) as u8;
            }
        }
        let rows = 1 + (i % 4);
        let scale = 1 + ((next_u64(&mut seed) >> 48) % 65_535);
        let (ret, out) = reference_q16_gemv_relu(&io, rows, scale);
        cases.push(EvalJsonCase {
            args: vec![
                EvalJsonArg::Buf { buf: vec![0u8; 32] },
                EvalJsonArg::Buf { buf: io.to_vec() },
                EvalJsonArg::U64 { u64: rows },
                EvalJsonArg::U64 { u64: scale },
            ],
            expected_ret: ret,
            expected_bufs: vec![ExpectedBuf {
                arg_idx: 0,
                bytes: out.to_vec(),
            }],
        });
    }
    cases
}

fn build_tlv_crc_battery() -> Vec<EvalJsonCase> {
    let mut cases = Vec::new();
    // Case 0: empty stream -> acc = 1
    let z = [0u8; 128];
    cases.push(EvalJsonCase {
        args: vec![
            EvalJsonArg::Buf { buf: z.to_vec() },
            EvalJsonArg::U64 { u64: 0 },
            EvalJsonArg::U64 { u64: 31 },
        ],
        expected_ret: reference_evidence_tlv_crc(&z, 0, 31),
        expected_bufs: Vec::new(),
    });
    // Case 1: truncated 1-byte header -> -1
    cases.push(EvalJsonCase {
        args: vec![
            EvalJsonArg::Buf { buf: z.to_vec() },
            EvalJsonArg::U64 { u64: 1 },
            EvalJsonArg::U64 { u64: 31 },
        ],
        expected_ret: -1,
        expected_bufs: Vec::new(),
    });
    // Case 2: two valid records + 0xFF sentinel
    let mut stream = [0u8; 128];
    let rec = [0x0Au8, 3, 10, 20, 30, 0x0B, 2, 99, 42, 0xFF, 0];
    stream[..rec.len()].copy_from_slice(&rec);
    let r2 = reference_evidence_tlv_crc(&stream, rec.len() as u64, 31);
    cases.push(EvalJsonCase {
        args: vec![
            EvalJsonArg::Buf { buf: stream.to_vec() },
            EvalJsonArg::U64 { u64: rec.len() as u64 },
            EvalJsonArg::U64 { u64: 31 },
        ],
        expected_ret: r2,
        expected_bufs: Vec::new(),
    });
    // Cases 3..15: pseudorandom valid and truncated streams
    let mut seed = 0x51A1_0004u64;
    for i in 0..13u64 {
        let mut buf = [0u8; 128];
        let mut pos = 0usize;
        let n_recs = 1 + ((i % 5) as usize);
        for _ in 0..n_recs {
            if pos + 8 >= 120 {
                break;
            }
            let tag = ((next_u64(&mut seed) >> 56) as u8).min(250);
            let rlen = ((next_u64(&mut seed) >> 56) as usize) % 6;
            buf[pos] = tag;
            buf[pos + 1] = rlen as u8;
            pos += 2;
            for _ in 0..rlen {
                buf[pos] = (next_u64(&mut seed) >> 56) as u8;
                pos += 1;
            }
        }
        let len = if i % 4 == 3 && pos > 1 {
            (pos - 1) as u64 // intentionally truncated payload
        } else {
            pos as u64
        };
        let mul = 17 + (i * 4);
        let expected = reference_evidence_tlv_crc(&buf, len, mul);
        cases.push(EvalJsonCase {
            args: vec![
                EvalJsonArg::Buf { buf: buf.to_vec() },
                EvalJsonArg::U64 { u64: len },
                EvalJsonArg::U64 { u64: mul },
            ],
            expected_ret: expected,
            expected_bufs: Vec::new(),
        });
    }
    cases
}
