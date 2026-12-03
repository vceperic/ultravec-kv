//! Normative KV record and GPU-resident byte accounting.

use serde::{Deserialize, Serialize};

use crate::bitpack::packed_bytes;

pub const FORMAT_VERSION: u32 = 1;

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ArithmeticOrder {
    /// Norms use a left-to-right f64 sum and f64 square root before one f32
    /// rounding. Transforms and Viterbi use declared-order f32 operations.
    DeterministicV1,
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum KeyDomain {
    PreRope,
    PostRope,
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum NormFormat {
    Fp16,
}

impl NormFormat {
    pub const fn bytes(self) -> usize {
        match self {
            Self::Fp16 => 2,
        }
    }
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct TrellisSpec {
    pub dimensions: usize,
    pub bits: u8,
    pub memory: u8,
    #[serde(default)]
    pub beam_width: usize,
}

impl TrellisSpec {
    pub fn validate(&self) -> Result<(), String> {
        if self.dimensions == 0 || !self.dimensions.is_power_of_two() {
            return Err("trellis dimensions must be a non-zero power of two".into());
        }
        if !(1..=4).contains(&self.bits) {
            return Err("trellis bits must be in 1..=4".into());
        }
        if self.memory < self.bits || self.memory > 16 {
            return Err("trellis memory must be in bits..=16".into());
        }
        Ok(())
    }

    pub fn payload_bytes(&self) -> usize {
        packed_bytes(self.dimensions, self.bits)
    }

    pub fn start_bytes(&self) -> usize {
        (self.memory as usize).div_ceil(8)
    }

    pub fn code_bytes(&self) -> usize {
        self.payload_bytes() + self.start_bytes()
    }
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct KSpec {
    pub head_dim: usize,
    pub protected_rank: usize,
    pub head_bits: u8,
    pub residual: TrellisSpec,
    /// Gain applied to protected coefficients after their affine decode.
    pub row_gain: NormFormat,
    /// Composed gain `row_gain * residual_norm / trellis_code_norm`.
    pub residual_gain: NormFormat,
}

impl KSpec {
    pub fn validate(&self) -> Result<(), String> {
        if self.head_dim == 0 || self.protected_rank >= self.head_dim {
            return Err("protected rank must be smaller than a non-zero head dimension".into());
        }
        if !(1..=8).contains(&self.head_bits) {
            return Err("head coefficient bits must be in 1..=8".into());
        }
        self.residual.validate()?;
        let expected = (self.head_dim - self.protected_rank).next_power_of_two();
        if self.residual.dimensions != expected {
            return Err(format!(
                "K residual trellis has {} dimensions, expected {expected}",
                self.residual.dimensions
            ));
        }
        Ok(())
    }

    pub fn row_bytes(&self) -> usize {
        packed_bytes(self.protected_rank, self.head_bits)
            + self.residual.code_bytes()
            + self.row_gain.bytes()
            + self.residual_gain.bytes()
    }

    /// Serialized per-(layer, KV head) metadata: bf16 basis plus fp16 minimum
    /// and scale for every protected coefficient. Householder reflectors are
    /// deterministically rebuilt from the basis at load time.
    pub fn shared_metadata_bytes(&self) -> usize {
        self.protected_rank * self.head_dim * 2 + self.protected_rank * 2 * 2
    }

    /// Persistent device representation rebuilt from serialized metadata:
    /// f32 Householder vectors plus f32 beta, sign, minimum, and scale arrays.
    /// The basis itself need not remain resident after this expansion.
    pub fn runtime_metadata_bytes(&self) -> usize {
        self.protected_rank * (self.head_dim + 4) * size_of::<f32>()
    }
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct VSpec {
    pub head_dim: usize,
    pub trellis: TrellisSpec,
    /// Composed gain `row_norm / trellis_code_norm`.
    pub direction_gain: NormFormat,
}

impl VSpec {
    pub fn validate(&self) -> Result<(), String> {
        if self.head_dim == 0 {
            return Err("V head dimension must be non-zero".into());
        }
        self.trellis.validate()?;
        if self.trellis.dimensions != self.head_dim.next_power_of_two() {
            return Err(
                "V trellis dimensions must equal head_dim rounded up to a power of two".into(),
            );
        }
        Ok(())
    }

    pub fn row_bytes(&self) -> usize {
        self.trellis.code_bytes() + self.direction_gain.bytes()
    }
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct KvRecordLayout {
    pub format_version: u32,
    pub arithmetic_order: ArithmeticOrder,
    pub key_domain: KeyDomain,
    pub k: KSpec,
    pub v: VSpec,
    pub layers: usize,
    pub kv_heads: usize,
    pub page_tokens: usize,
    pub page_alignment: usize,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct MemoryReport {
    pub tokens: usize,
    pub k_row_bytes: usize,
    pub v_row_bytes: usize,
    pub logical_slot_bytes: usize,
    pub physical_page_bytes: usize,
    pub serialized_code_bytes: usize,
    /// Compact per-(layer, KV head) metadata, serialized once and transferred at load time.
    /// It is not counted as GPU resident after runtime expansion.
    pub serialized_metadata_bytes: usize,
    /// Expanded metadata that remains allocated on the GPU while serving.
    pub runtime_metadata_bytes: usize,
    pub page_padding_bytes: usize,
    pub total_resident_bytes: usize,
    /// Fixed point with six decimal places.
    pub effective_bits_per_element_micros: u64,
}

impl KvRecordLayout {
    pub fn validate(&self) -> Result<(), String> {
        if self.format_version != FORMAT_VERSION {
            return Err(format!(
                "unsupported format_version {}, expected {FORMAT_VERSION}",
                self.format_version
            ));
        }
        self.k.validate()?;
        self.v.validate()?;
        if self.k.head_dim != self.v.head_dim {
            return Err("K and V head dimensions differ".into());
        }
        if self.layers == 0 || self.kv_heads == 0 || self.page_tokens == 0 {
            return Err("layers, KV heads, and page tokens must be non-zero".into());
        }
        if self.page_alignment == 0 || !self.page_alignment.is_power_of_two() {
            return Err("page alignment must be a non-zero power of two".into());
        }
        Ok(())
    }

    pub fn report(&self, tokens: usize) -> Result<MemoryReport, String> {
        self.validate()?;
        let groups = self.layers * self.kv_heads;
        let rows = tokens * groups;
        let k_row_bytes = self.k.row_bytes();
        let v_row_bytes = self.v.row_bytes();
        let logical_slot_bytes = k_row_bytes + v_row_bytes;
        let k_rows = rows * k_row_bytes;
        let v_rows = rows * v_row_bytes;
        let serialized_code_bytes = k_rows + v_rows;
        let serialized_metadata_bytes = groups * self.k.shared_metadata_bytes();
        let runtime_metadata_bytes = groups * self.k.runtime_metadata_bytes();
        let pages = tokens.div_ceil(self.page_tokens);
        // Serving allocates one interleaved [K | V] slot tensor per page (the
        // shape integrations/vllm/allocation_contract.py checks). Price that
        // physical object rather than two independently aligned K/V tensors.
        let physical_page_bytes =
            align_up(self.page_tokens * logical_slot_bytes, self.page_alignment);
        let resident_codes = pages * groups * physical_page_bytes;
        let page_padding_bytes = resident_codes.saturating_sub(serialized_code_bytes);
        let total_resident_bytes = resident_codes + runtime_metadata_bytes;
        let denominator = tokens
            .saturating_mul(groups)
            .saturating_mul(2)
            .saturating_mul(self.k.head_dim)
            .max(1);
        let effective_bits_per_element_micros =
            ((total_resident_bytes as u128 * 8_000_000) / denominator as u128) as u64;
        Ok(MemoryReport {
            tokens,
            k_row_bytes,
            v_row_bytes,
            logical_slot_bytes,
            physical_page_bytes,
            serialized_code_bytes,
            serialized_metadata_bytes,
            runtime_metadata_bytes,
            page_padding_bytes,
            total_resident_bytes,
            effective_bits_per_element_micros,
        })
    }
}

pub fn align_up(value: usize, alignment: usize) -> usize {
    value.div_ceil(alignment) * alignment
}

#[cfg(test)]
mod tests {
    use super::*;

    fn layout(memory: u8) -> KvRecordLayout {
        KvRecordLayout {
            format_version: FORMAT_VERSION,
            arithmetic_order: ArithmeticOrder::DeterministicV1,
            key_domain: KeyDomain::PostRope,
            k: KSpec {
                head_dim: 64,
                protected_rank: 32,
                head_bits: 4,
                residual: TrellisSpec {
                    dimensions: 32,
                    bits: 2,
                    memory,
                    beam_width: 0,
                },
                row_gain: NormFormat::Fp16,
                residual_gain: NormFormat::Fp16,
            },
            v: VSpec {
                head_dim: 64,
                trellis: TrellisSpec {
                    dimensions: 64,
                    bits: 2,
                    memory,
                    beam_width: 0,
                },
                direction_gain: NormFormat::Fp16,
            },
            layers: 24,
            kv_heads: 2,
            page_tokens: 16,
            page_alignment: 128,
        }
    }

    #[test]
    fn prices_norms_and_variable_start_width() {
        let m6 = layout(6);
        let m10 = layout(10);
        assert_eq!(m6.k.row_bytes(), 16 + 8 + 1 + 4);
        assert_eq!(m6.v.row_bytes(), 16 + 1 + 2);
        assert_eq!(m10.k.row_bytes(), m6.k.row_bytes() + 1);
        assert_eq!(m10.v.row_bytes(), m6.v.row_bytes() + 1);
    }

    #[test]
    fn resident_report_includes_metadata_and_page_slack() {
        let report = layout(6).report(17).unwrap();
        assert!(report.total_resident_bytes > report.serialized_code_bytes);
        assert!(report.serialized_metadata_bytes > 0);
        assert!(report.runtime_metadata_bytes > report.serialized_metadata_bytes);
        assert!(report.page_padding_bytes > 0);
        assert_eq!(report.logical_slot_bytes, 48);
        assert_eq!(report.physical_page_bytes, 768);
    }

    #[test]
    fn combined_page_is_not_two_independently_aligned_pages() {
        let report = layout(6).report(16).unwrap();
        assert_eq!(report.serialized_code_bytes, 16 * 48 * 48);
        assert_eq!(report.page_padding_bytes, 0);
    }
}
