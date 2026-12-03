//! Data-oblivious trellis direction codec.
//!
//! This is a thin wrapper over the trellis codec of the pinned `ultravec` crate
//! (`ultravec::trellis`, companion vector-search work). The wire format below is this
//! artifact's; the code table, rotation, encoder and decoder are the crate's, at the operating point
//! `TrellisSpec` declares, with no environment read.
//!
//! The reconstruction table is indexed by the `(M + bits)`-bit *window*
//! `(state << bits) | emission`, so it holds `2^(M+bits)` values: `2^bits` distinct
//! reconstructions reachable from each state rather than one per state. A table indexed
//! by the next state alone (`2^M` values) has the same Viterbi cost and the same
//! `ceil(M/8)` start bytes and equals the `ultravec` codec at memory `M - bits`. Measured on
//! Mistral-7B post-RoPE rows (16 layer/head cells, `results/generated/codec-diag`),
//! value direction MSE, state-indexed vs window-indexed: two bits at memory 6, .1307 vs .0893;
//! four bits at memory 8, .0099 vs .0050. A kernel embeds [`TrellisCodec::codebook_bits`] and [`TrellisCodec::sign_bits`]
//! and is byte-exact against this codec by construction.

use serde::{Deserialize, Serialize};
use ultravec::trellis::{TrellisConfig, TrellisQuantizer};

use crate::{l2_norm, layout::TrellisSpec};

/// Rounds of seeded sign flip + Walsh–Hadamard in the direction rotation. Three is the
/// operating point evaluated here and in the companion vector-search work.
pub const ROTATION_ROUNDS: usize = 3;

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct TrellisRecord {
    pub codes: Vec<u8>,
    pub start_state: u16,
}

impl TrellisRecord {
    pub fn serialize(&self, spec: &TrellisSpec) -> Result<Vec<u8>, String> {
        spec.validate()?;
        if self.codes.len() != spec.payload_bytes() {
            return Err("trellis payload length does not match its specification".into());
        }
        if self.start_state as usize >= (1usize << spec.memory) {
            return Err("start state does not fit trellis memory".into());
        }
        let mut out = self.codes.clone();
        let state = self.start_state.to_le_bytes();
        out.extend_from_slice(&state[..spec.start_bytes()]);
        Ok(out)
    }

    pub fn deserialize(data: &[u8], spec: &TrellisSpec) -> Result<Self, String> {
        spec.validate()?;
        if data.len() != spec.code_bytes() {
            return Err(format!(
                "trellis record has {} bytes, expected {}",
                data.len(),
                spec.code_bytes()
            ));
        }
        let payload = spec.payload_bytes();
        let mut state = [0u8; 2];
        state[..spec.start_bytes()].copy_from_slice(&data[payload..]);
        let start_state = u16::from_le_bytes(state);
        if start_state as usize >= (1usize << spec.memory) {
            return Err("serialized start state exceeds trellis memory".into());
        }
        Ok(Self {
            codes: data[..payload].to_vec(),
            start_state,
        })
    }
}

/// A codec is immutable after construction, so clones share one quantizer.
#[derive(Clone)]
pub struct TrellisCodec {
    spec: TrellisSpec,
    inner: std::sync::Arc<TrellisQuantizer>,
    /// The window-indexed table as f32 values, `2^(M+bits)` entries.
    table: std::sync::Arc<Vec<f32>>,
}

impl std::fmt::Debug for TrellisCodec {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TrellisCodec")
            .field("spec", &self.spec)
            .field("table_entries", &self.table.len())
            .finish()
    }
}

impl TrellisCodec {
    pub fn new(spec: TrellisSpec, seed: u64) -> Result<Self, String> {
        spec.validate()?;
        if spec.beam_width != 0 {
            return Err(
                "beam_width is reserved; the codec encodes with exact Viterbi (beam_width = 0)"
                    .into(),
            );
        }
        let config = TrellisConfig {
            rotation_seed: seed,
            rotation_rounds: ROTATION_ROUNDS,
            ..TrellisConfig::new(spec.dimensions, spec.bits, spec.memory)
        };
        let inner = TrellisQuantizer::from_config(&config);
        let table: Vec<f32> = inner
            .code_table_bits()
            .into_iter()
            .map(f32::from_bits)
            .collect();
        Ok(Self {
            spec,
            inner: std::sync::Arc::new(inner),
            table: std::sync::Arc::new(table),
        })
    }

    pub fn spec(&self) -> &TrellisSpec {
        &self.spec
    }

    /// Exact f32 bit patterns embedded by specialized GPU kernels: `2^(M+bits)`
    /// entries indexed by the `(M+bits)`-bit window `(state << bits) | emission`.
    pub fn codebook_bits(&self) -> Vec<u32> {
        self.inner.code_table_bits()
    }

    /// The deterministic randomized-Hadamard sign vectors, one per round, encoded as
    /// `0` for -1 and `1` for +1 to keep generated kernel inputs compact.
    pub fn sign_bits(&self) -> Vec<Vec<u8>> {
        self.inner
            .rotation_sign_rounds()
            .iter()
            .map(|stage| stage.iter().map(|value| u8::from(*value > 0.0)).collect())
            .collect()
    }

    /// Exact free-start Viterbi encoding of a direction. The input is zero-padded to
    /// the trellis dimension and normalized inside the codec; a zero row encodes as
    /// the codeword nearest zero. `beam_width` is reserved in the wire specification
    /// and rejected at construction.
    pub fn encode_unit(&self, unit: &[f32]) -> Result<TrellisRecord, String> {
        if unit.len() > self.spec.dimensions {
            return Err("input exceeds the trellis dimension".into());
        }
        if unit.iter().any(|value| !value.is_finite()) {
            return Err("trellis input contains a non-finite value".into());
        }
        let mut padded = vec![0.0f32; self.spec.dimensions];
        padded[..unit.len()].copy_from_slice(unit);
        // Normalization is this artifact's wire contract (`arithmetic_order =
        // deterministic_v1`: f64 left-to-right sum, f64 square root, one f32
        // rounding, `l2_norm`), reproduced by the kernels; rotation, standardization
        // and the Viterbi are the `ultravec` crate's.
        let norm = l2_norm(&padded);
        if norm > f32::EPSILON {
            for value in &mut padded {
                *value /= norm;
            }
        } else {
            padded.iter_mut().for_each(|value| *value = 0.0);
        }
        let rotated = self.inner.rotate(&padded);
        let (codes, start) = self.inner.encode_rotated(&rotated);
        Ok(TrellisRecord {
            codes,
            start_state: start as u16,
        })
    }

    pub fn decode_unit(
        &self,
        record: &TrellisRecord,
        output_dim: usize,
    ) -> Result<Vec<f32>, String> {
        if output_dim > self.spec.dimensions {
            return Err("output dimension exceeds trellis dimension".into());
        }
        let mut decoded = self.decode_raw(record)?;
        let norm = l2_norm(&decoded).max(f32::EPSILON);
        for value in &mut decoded {
            *value /= norm;
        }
        decoded.truncate(output_dim);
        Ok(decoded)
    }

    /// The table values a record selects, in code (rotated) space: `values[i]` is the
    /// entry at coordinate `i`'s window. This is what a kernel gathers, and what
    /// [`TrellisCodec::code_norm`] sums.
    pub fn code_values(&self, record: &TrellisRecord) -> Result<Vec<f32>, String> {
        self.check(record)?;
        let start = record.start_state as u32;
        Ok((0..self.spec.dimensions)
            .map(|i| self.table[self.inner.window_at(&record.codes, start, i) as usize])
            .collect())
    }

    /// Norm of the trellis codeword before inverse rotation. The transform is
    /// orthogonal, so storing its reciprocal in the record makes decode-time
    /// renormalization unnecessary. Summed left to right in f64 with one f32
    /// rounding (`arithmetic_order=deterministic_v1`), as the kernels do.
    pub fn code_norm(&self, record: &TrellisRecord) -> Result<f32, String> {
        let values = self.code_values(record)?;
        let mut sum = 0.0f64;
        for value in values {
            let widened = f64::from(value);
            sum += widened * widened;
        }
        Ok((sum.sqrt() as f32).max(f32::EPSILON))
    }

    /// Decode the unnormalized codeword and apply a precomposed scalar gain.
    pub fn decode_with_gain(
        &self,
        record: &TrellisRecord,
        output_dim: usize,
        gain: f32,
    ) -> Result<Vec<f32>, String> {
        if output_dim > self.spec.dimensions {
            return Err("output dimension exceeds trellis dimension".into());
        }
        let mut decoded = self.decode_raw(record)?;
        for value in &mut decoded {
            *value *= gain;
        }
        decoded.truncate(output_dim);
        Ok(decoded)
    }

    fn check(&self, record: &TrellisRecord) -> Result<(), String> {
        if record.codes.len() != self.spec.payload_bytes() {
            return Err("trellis payload length does not match its specification".into());
        }
        if record.start_state as usize >= (1usize << self.spec.memory) {
            return Err("start state exceeds trellis memory".into());
        }
        Ok(())
    }

    fn decode_raw(&self, record: &TrellisRecord) -> Result<Vec<f32>, String> {
        self.check(record)?;
        Ok(self
            .inner
            .decode_codes(&record.codes, record.start_state as u32))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn codec(memory: u8) -> TrellisCodec {
        TrellisCodec::new(
            TrellisSpec {
                dimensions: 16,
                bits: 2,
                memory,
                beam_width: 0,
            },
            17,
        )
        .unwrap()
    }

    #[test]
    fn record_size_follows_memory_tiers() {
        for (memory, start_bytes) in [(6, 1), (10, 2)] {
            let codec = codec(memory);
            let input: Vec<f32> = (0..16).map(|i| (i as f32 * 0.3).sin()).collect();
            let record = codec.encode_unit(&input).unwrap();
            let bytes = record.serialize(codec.spec()).unwrap();
            assert_eq!(bytes.len(), 4 + start_bytes);
            assert_eq!(
                TrellisRecord::deserialize(&bytes, codec.spec()).unwrap(),
                record
            );
        }
    }

    #[test]
    fn reconstruction_is_unit_length_and_deterministic() {
        let codec = codec(6);
        let input: Vec<f32> = (0..16).map(|i| (i as f32 - 7.0) / 5.0).collect();
        let first = codec.encode_unit(&input).unwrap();
        let second = codec.encode_unit(&input).unwrap();
        assert_eq!(first, second);
        let decoded = codec.decode_unit(&first, 16).unwrap();
        assert!((l2_norm(&decoded) - 1.0).abs() < 1e-5);
    }

    /// The table a kernel embeds has one entry per `(M+bits)`-bit window.
    #[test]
    fn codebook_is_indexed_by_the_window() {
        for (bits, memory) in [(2u8, 4u8), (2, 6), (3, 6)] {
            let codec = TrellisCodec::new(
                TrellisSpec {
                    dimensions: 128,
                    bits,
                    memory,
                    beam_width: 0,
                },
                42,
            )
            .unwrap();
            assert_eq!(codec.codebook_bits().len(), 1usize << (memory + bits));
            assert_eq!(codec.sign_bits().len(), ROTATION_ROUNDS);
            assert!(codec.sign_bits().iter().all(|s| s.len() == 128));
        }
    }

    /// A kernel decodes by gathering `table[window_at(i)]` and inverse-rotating with
    /// the embedded signs. That path must reproduce the codec's own decode exactly,
    /// and the code norm must be the norm of exactly those gathered values.
    #[test]
    fn window_gather_reproduces_decode_and_norm() {
        let codec = TrellisCodec::new(
            TrellisSpec {
                dimensions: 128,
                bits: 2,
                memory: 6,
                beam_width: 0,
            },
            42,
        )
        .unwrap();
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        for _ in 0..8 {
            let row: Vec<f32> = (0..128)
                .map(|_| {
                    state ^= state << 13;
                    state ^= state >> 7;
                    state ^= state << 17;
                    ((state >> 11) as f64 / (1u64 << 53) as f64) as f32 - 0.5
                })
                .collect();
            let record = codec.encode_unit(&row).unwrap();
            let values = codec.code_values(&record).unwrap();
            // Inverse rotation as the kernel applies it: rounds in reverse, FWHT then signs.
            let signs = codec.sign_bits();
            let mut y = values.clone();
            for stage in signs.iter().rev() {
                ultravec::fwht(&mut y);
                for (v, s) in y.iter_mut().zip(stage) {
                    *v *= if *s == 1 { 1.0 } else { -1.0 };
                }
            }
            let decoded = codec.decode_raw(&record).unwrap();
            assert_eq!(y, decoded, "kernel gather path must be bit-identical");
            let norm = codec.code_norm(&record).unwrap();
            let expected = {
                let mut sum = 0.0f64;
                for v in &values {
                    sum += f64::from(*v) * f64::from(*v);
                }
                sum.sqrt() as f32
            };
            assert_eq!(norm, expected);
        }
    }

    #[test]
    fn beam_is_rejected_and_bad_input_fails_closed() {
        let bad = TrellisCodec::new(
            TrellisSpec {
                dimensions: 16,
                bits: 2,
                memory: 6,
                beam_width: 4,
            },
            17,
        );
        assert!(bad.is_err());
        let codec = codec(6);
        assert!(codec.encode_unit(&[f32::NAN; 16]).is_err());
        assert!(codec.encode_unit(&[0.0; 17]).is_err());
        let zero = codec.encode_unit(&[0.0; 16]).unwrap();
        assert_eq!(zero.codes.len(), 4);
    }
}
