//! Content-addressed Wave 14 compiled-skill manifest linking `rsi-compiler`
//! projection metadata and `.safetensors` residual weight digests onto
//! `derive-world-silicon-rsi-continuum` promotion receipts.

use crate::error::{CompilerError, Result};
use crate::projection::ProjectionMeta;
use crate::residual_head::{ResidualRoutingMode, SavedResidual};
use crate::safetensors::{SafeTensorsFile, canonical_json_bytes, sha256_bytes};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::BTreeSet;
use std::fmt::Write as _;

/// Canonical schema version for Wave 14 compiled-skill manifests.
pub const COMPILED_SKILL_MANIFEST_SCHEMA_V1: &str = "rsi-compiler.derive-world-manifest.v1";

/// Maximum low-rank residual rank permitted by `rsi-governance` / `rsi-compiler`.
pub const MAX_COMPILED_SKILL_RANK: usize = 64;

const COMPILED_SKILL_MANIFEST_DOMAIN_V1: &[u8] =
    b"rsi-compiler.derive-world.compiled-skill-manifest.v1\x00";

fn is_canonical_hex64(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|byte| matches!(byte, b'0'..=b'9' | b'a'..=b'f'))
}

fn validate_hex64(value: &str, field: &str) -> Result<()> {
    if !is_canonical_hex64(value) {
        return Err(CompilerError::refused(format!(
            "derive_world_manifest: {field} must be a canonical 64-char lowercase hex digest, got `{value}`"
        )));
    }
    Ok(())
}

fn validate_text(value: &str, field: &str) -> Result<()> {
    if value.trim().is_empty() || value.bytes().any(|b| b.is_ascii_control()) {
        return Err(CompilerError::refused(format!(
            "derive_world_manifest: {field} must be non-empty printable text"
        )));
    }
    Ok(())
}

fn push_framed(hasher: &mut Sha256, bytes: &[u8]) {
    let len = u64::try_from(bytes.len()).unwrap_or(u64::MAX);
    hasher.update(len.to_le_bytes());
    hasher.update(bytes);
}

fn sha256_hex(hasher: Sha256) -> String {
    let digest = hasher.finalize();
    let mut out = String::with_capacity(64);
    for byte in digest {
        let _ = write!(&mut out, "{byte:02x}");
    }
    out
}

/// Content-addressed compiled-skill manifest linking `rsi-compiler` projection/safetensors
/// digests onto Wave 14 promotion receipts (`RsiDeriveWorldGateV1` & `ModelPromotionReceiptV1`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CompiledSkillDeriveWorldManifestV1 {
    pub schema_version: String,
    pub candidate_id: String,
    pub skill_role: String,
    pub parent_theta_blake3: String,
    pub prereg_manifest_sha256: String,
    pub projection_sha256: String,
    pub projection_meta_sha256: String,
    pub safetensors_sha256: String,
    pub residual_state_sha256: String,
    pub rank: usize,
    pub routing_mode: ResidualRoutingMode,
    pub tensor_names: Vec<String>,
    pub manifest_sha256: String,
}

impl CompiledSkillDeriveWorldManifestV1 {
    /// Seal and verify a compiled-skill manifest from explicit canonical digests.
    ///
    /// Sorts `tensor_names` canonically before hashing.
    #[allow(clippy::too_many_arguments)]
    pub fn seal(
        candidate_id: impl Into<String>,
        skill_role: impl Into<String>,
        parent_theta_blake3: impl Into<String>,
        prereg_manifest_sha256: impl Into<String>,
        projection_sha256: impl Into<String>,
        projection_meta_sha256: impl Into<String>,
        safetensors_sha256: impl Into<String>,
        residual_state_sha256: impl Into<String>,
        rank: usize,
        routing_mode: ResidualRoutingMode,
        mut tensor_names: Vec<String>,
    ) -> Result<Self> {
        tensor_names.sort();
        let mut manifest = Self {
            schema_version: COMPILED_SKILL_MANIFEST_SCHEMA_V1.to_owned(),
            candidate_id: candidate_id.into(),
            skill_role: skill_role.into(),
            parent_theta_blake3: parent_theta_blake3.into(),
            prereg_manifest_sha256: prereg_manifest_sha256.into(),
            projection_sha256: projection_sha256.into(),
            projection_meta_sha256: projection_meta_sha256.into(),
            safetensors_sha256: safetensors_sha256.into(),
            residual_state_sha256: residual_state_sha256.into(),
            rank,
            routing_mode,
            tensor_names,
            manifest_sha256: String::new(),
        };
        manifest.manifest_sha256 = manifest.compute_manifest_sha256();
        manifest.verify()?;
        Ok(manifest)
    }

    /// Build and seal a Wave 14 compiled-skill manifest directly from a [`ProjectionMeta`]
    /// and raw `.safetensors` bytes, parsing the SafeTensors header to bind its exact sorted
    /// tensor inventory and SHA-256 content digest.
    #[allow(clippy::too_many_arguments)]
    pub fn from_projection_and_safetensors(
        candidate_id: impl Into<String>,
        skill_role: impl Into<String>,
        parent_theta_blake3: impl Into<String>,
        prereg_manifest_sha256: impl Into<String>,
        projection_meta: &ProjectionMeta,
        rank: usize,
        routing_mode: ResidualRoutingMode,
        safetensors_bytes: &[u8],
        residual_state_sha256: impl Into<String>,
    ) -> Result<Self> {
        let parsed = SafeTensorsFile::from_bytes(safetensors_bytes)?;
        let tensor_names: Vec<String> = parsed.tensors.keys().cloned().collect();
        let safetensors_sha256 = sha256_bytes(safetensors_bytes);
        let meta_json = serde_json::to_value(projection_meta)?;
        let projection_meta_sha256 = sha256_bytes(&canonical_json_bytes(&meta_json)?);

        Self::seal(
            candidate_id,
            skill_role,
            parent_theta_blake3,
            prereg_manifest_sha256,
            projection_meta.projection_sha256.clone(),
            projection_meta_sha256,
            safetensors_sha256,
            residual_state_sha256,
            rank,
            routing_mode,
            tensor_names,
        )
    }

    /// Build and seal a Wave 14 compiled-skill manifest directly from a persisted
    /// [`SavedResidual`] directory output and its [`ProjectionMeta`].
    #[allow(clippy::too_many_arguments)]
    pub fn from_saved_residual(
        candidate_id: impl Into<String>,
        skill_role: impl Into<String>,
        parent_theta_blake3: impl Into<String>,
        prereg_manifest_sha256: impl Into<String>,
        projection_meta: &ProjectionMeta,
        saved: &SavedResidual,
        rank: usize,
        routing_mode: ResidualRoutingMode,
        residual_state_sha256: impl Into<String>,
    ) -> Result<Self> {
        let weights_bytes = std::fs::read(&saved.weights_path)?;
        let actual_sha = sha256_bytes(&weights_bytes);
        if actual_sha != saved.residual_sha256 {
            return Err(CompilerError::refused(format!(
                "derive_world_manifest: saved weights SHA-256 `{actual_sha}` != recorded `{}`",
                saved.residual_sha256
            )));
        }
        Self::from_projection_and_safetensors(
            candidate_id,
            skill_role,
            parent_theta_blake3,
            prereg_manifest_sha256,
            projection_meta,
            rank,
            routing_mode,
            &weights_bytes,
            residual_state_sha256,
        )
    }

    /// Compute the deterministic domain-separated SHA-256 digest over all manifest fields.
    #[must_use]
    pub fn compute_manifest_sha256(&self) -> String {
        let mut h = Sha256::new();
        h.update(COMPILED_SKILL_MANIFEST_DOMAIN_V1);
        push_framed(&mut h, self.schema_version.as_bytes());
        push_framed(&mut h, self.candidate_id.as_bytes());
        push_framed(&mut h, self.skill_role.as_bytes());
        push_framed(&mut h, self.parent_theta_blake3.as_bytes());
        push_framed(&mut h, self.prereg_manifest_sha256.as_bytes());
        push_framed(&mut h, self.projection_sha256.as_bytes());
        push_framed(&mut h, self.projection_meta_sha256.as_bytes());
        push_framed(&mut h, self.safetensors_sha256.as_bytes());
        push_framed(&mut h, self.residual_state_sha256.as_bytes());
        let rank_u64 = u64::try_from(self.rank).unwrap_or(u64::MAX);
        h.update(rank_u64.to_le_bytes());
        let mode_tag = match self.routing_mode {
            ResidualRoutingMode::RoleOnly => "role_only",
            ResidualRoutingMode::Obs4Phase => "obs_4phase",
        };
        push_framed(&mut h, mode_tag.as_bytes());
        let count = u64::try_from(self.tensor_names.len()).unwrap_or(u64::MAX);
        h.update(count.to_le_bytes());
        for name in &self.tensor_names {
            push_framed(&mut h, name.as_bytes());
        }
        sha256_hex(h)
    }

    /// Fail-closed verification of all manifest invariants and content-addressed digests.
    pub fn verify(&self) -> Result<()> {
        if self.schema_version != COMPILED_SKILL_MANIFEST_SCHEMA_V1 {
            return Err(CompilerError::refused(format!(
                "derive_world_manifest: invalid schema `{}`, expected `{COMPILED_SKILL_MANIFEST_SCHEMA_V1}`",
                self.schema_version
            )));
        }
        validate_text(&self.candidate_id, "candidate_id")?;
        validate_text(&self.skill_role, "skill_role")?;
        validate_hex64(&self.parent_theta_blake3, "parent_theta_blake3")?;
        validate_hex64(&self.prereg_manifest_sha256, "prereg_manifest_sha256")?;
        validate_hex64(&self.projection_sha256, "projection_sha256")?;
        validate_hex64(&self.projection_meta_sha256, "projection_meta_sha256")?;
        validate_hex64(&self.safetensors_sha256, "safetensors_sha256")?;
        validate_hex64(&self.residual_state_sha256, "residual_state_sha256")?;
        validate_hex64(&self.manifest_sha256, "manifest_sha256")?;

        if self.rank == 0 || self.rank > MAX_COMPILED_SKILL_RANK {
            return Err(CompilerError::refused(format!(
                "derive_world_manifest: rank {} out of allowed range 1..={MAX_COMPILED_SKILL_RANK}",
                self.rank
            )));
        }
        if self.tensor_names.is_empty() {
            return Err(CompilerError::refused(
                "derive_world_manifest: tensor_names must be non-empty",
            ));
        }

        let mut seen = BTreeSet::new();
        let mut prev: Option<&str> = None;
        for name in &self.tensor_names {
            validate_text(name, "tensor_name")?;
            if !seen.insert(name.as_str()) {
                return Err(CompilerError::refused(format!(
                    "derive_world_manifest: duplicate tensor name `{name}`"
                )));
            }
            if let Some(p) = prev
                && p >= name.as_str()
            {
                return Err(CompilerError::refused(
                    "derive_world_manifest: tensor_names must be strictly sorted",
                ));
            }
            prev = Some(name.as_str());
        }

        let expected = self.compute_manifest_sha256();
        if self.manifest_sha256 != expected {
            return Err(CompilerError::refused(format!(
                "derive_world_manifest: manifest_sha256 mismatch (expected `{expected}`, got `{}`)",
                self.manifest_sha256
            )));
        }
        Ok(())
    }

    /// Verify both manifest integrity and live `.safetensors` byte & tensor-inventory parity.
    pub fn verify_against_safetensors_bytes(&self, safetensors_bytes: &[u8]) -> Result<()> {
        self.verify()?;
        let observed_sha = sha256_bytes(safetensors_bytes);
        if observed_sha != self.safetensors_sha256 {
            return Err(CompilerError::refused(format!(
                "derive_world_manifest: safetensors bytes SHA-256 `{observed_sha}` != manifest `{}`",
                self.safetensors_sha256
            )));
        }
        let parsed = SafeTensorsFile::from_bytes(safetensors_bytes)?;
        let actual_names: Vec<String> = parsed.tensors.keys().cloned().collect();
        if actual_names != self.tensor_names {
            return Err(CompilerError::refused(format!(
                "derive_world_manifest: safetensors tensor inventory {:?} != manifest {:?}",
                actual_names, self.tensor_names
            )));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::projection::HeadCfg;
    use crate::safetensors::TensorData;
    use std::collections::BTreeMap;

    fn hex64(ch: char) -> String {
        std::iter::repeat_n(ch, 64).collect()
    }

    fn sample_projection_meta() -> ProjectionMeta {
        ProjectionMeta {
            projection_sha256: hex64('a'),
            action_space_revision: Some(serde_json::json!("v11")),
            head_cfg: Some(HeadCfg {
                feature_dim: 64,
                proj_dim: 32,
                width: 128,
                depth: 2,
            }),
        }
    }

    fn sample_safetensors_bytes() -> Vec<u8> {
        let mut tensors = BTreeMap::new();
        tensors.insert(
            "coordinator.down".to_owned(),
            TensorData::from_f32(vec![2, 2], &[0.1_f32, -0.2, 0.3, 0.4]).expect("tensor"),
        );
        tensors.insert(
            "coordinator.up".to_owned(),
            TensorData::from_f32(vec![2, 2], &[0.5_f32, 0.6, -0.7, 0.8]).expect("tensor"),
        );
        SafeTensorsFile::to_bytes(&tensors).expect("encode safetensors")
    }

    #[test]
    fn manifest_from_projection_and_safetensors_seals_and_verifies() {
        let bytes = sample_safetensors_bytes();
        let manifest = CompiledSkillDeriveWorldManifestV1::from_projection_and_safetensors(
            "qwen4-rsi-v11-cand-01",
            "coordinator",
            hex64('1'),
            hex64('2'),
            &sample_projection_meta(),
            8,
            ResidualRoutingMode::RoleOnly,
            &bytes,
            hex64('3'),
        )
        .expect("seal manifest");

        assert_eq!(manifest.schema_version, COMPILED_SKILL_MANIFEST_SCHEMA_V1);
        assert_eq!(
            manifest.tensor_names,
            vec!["coordinator.down".to_owned(), "coordinator.up".to_owned()]
        );
        manifest
            .verify_against_safetensors_bytes(&bytes)
            .expect("verify against bytes");

        // Tampered safetensors bytes fail closed.
        let mut mutated = bytes;
        if let Some(last) = mutated.last_mut() {
            *last ^= 0x01;
        }
        assert!(manifest.verify_against_safetensors_bytes(&mutated).is_err());
    }

    #[test]
    fn manifest_rejects_invalid_rank_tampered_digest_and_unsorted_tensors() {
        let bytes = sample_safetensors_bytes();
        let bad_rank = CompiledSkillDeriveWorldManifestV1::from_projection_and_safetensors(
            "qwen4-rsi-v11-cand-01",
            "coordinator",
            hex64('1'),
            hex64('2'),
            &sample_projection_meta(),
            65,
            ResidualRoutingMode::RoleOnly,
            &bytes,
            hex64('3'),
        );
        assert!(bad_rank.is_err());

        let mut manifest = CompiledSkillDeriveWorldManifestV1::from_projection_and_safetensors(
            "qwen4-rsi-v11-cand-01",
            "coordinator",
            hex64('1'),
            hex64('2'),
            &sample_projection_meta(),
            8,
            ResidualRoutingMode::RoleOnly,
            &bytes,
            hex64('3'),
        )
        .expect("seal manifest");

        let mut tampered = manifest.clone();
        tampered.safetensors_sha256 = hex64('f');
        assert!(tampered.verify().is_err());

        manifest.tensor_names.reverse();
        manifest.manifest_sha256 = manifest.compute_manifest_sha256();
        assert!(manifest.verify().is_err());
    }
}
