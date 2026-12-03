//! Key and value record codecs: the key row's stored-basis decoder (rank zero for the
//! records of this release) and the data-oblivious trellis value codec.

use serde::{Deserialize, Serialize};

use crate::{
    bitpack, f16, l2_norm,
    layout::{KSpec, VSpec},
    normalized,
    trellis::{TrellisCodec, TrellisRecord},
};

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct KeyRecord {
    pub protected_codes: Vec<u8>,
    pub residual: TrellisRecord,
    pub row_gain_f16: u16,
    pub residual_gain_f16: u16,
}

impl KeyRecord {
    pub fn serialize(&self, spec: &KSpec) -> Result<Vec<u8>, String> {
        spec.validate()?;
        let head_bytes = bitpack::packed_bytes(spec.protected_rank, spec.head_bits);
        if self.protected_codes.len() != head_bytes {
            return Err("protected coefficient payload has the wrong length".into());
        }
        let mut out = self.protected_codes.clone();
        out.extend_from_slice(&self.residual.serialize(&spec.residual)?);
        out.extend_from_slice(&self.row_gain_f16.to_le_bytes());
        out.extend_from_slice(&self.residual_gain_f16.to_le_bytes());
        if out.len() != spec.row_bytes() {
            return Err("serialized K row disagrees with KvRecordLayout".into());
        }
        Ok(out)
    }

    pub fn deserialize(data: &[u8], spec: &KSpec) -> Result<Self, String> {
        spec.validate()?;
        if data.len() != spec.row_bytes() {
            return Err(format!(
                "K row has {} bytes, expected {}",
                data.len(),
                spec.row_bytes()
            ));
        }
        let head_bytes = bitpack::packed_bytes(spec.protected_rank, spec.head_bits);
        let residual_end = head_bytes + spec.residual.code_bytes();
        Ok(Self {
            protected_codes: data[..head_bytes].to_vec(),
            residual: TrellisRecord::deserialize(&data[head_bytes..residual_end], &spec.residual)?,
            row_gain_f16: u16::from_le_bytes(
                data[residual_end..residual_end + 2].try_into().unwrap(),
            ),
            residual_gain_f16: u16::from_le_bytes(
                data[residual_end + 2..residual_end + 4].try_into().unwrap(),
            ),
        })
    }
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct ValueRecord {
    pub direction: TrellisRecord,
    pub direction_gain_f16: u16,
}

impl ValueRecord {
    pub fn serialize(&self, spec: &VSpec) -> Result<Vec<u8>, String> {
        spec.validate()?;
        let mut out = self.direction.serialize(&spec.trellis)?;
        out.extend_from_slice(&self.direction_gain_f16.to_le_bytes());
        if out.len() != spec.row_bytes() {
            return Err("serialized V row disagrees with KvRecordLayout".into());
        }
        Ok(out)
    }

    pub fn deserialize(data: &[u8], spec: &VSpec) -> Result<Self, String> {
        spec.validate()?;
        if data.len() != spec.row_bytes() {
            return Err(format!(
                "V row has {} bytes, expected {}",
                data.len(),
                spec.row_bytes()
            ));
        }
        let code_bytes = spec.trellis.code_bytes();
        Ok(Self {
            direction: TrellisRecord::deserialize(&data[..code_bytes], &spec.trellis)?,
            direction_gain_f16: u16::from_le_bytes(data[code_bytes..].try_into().unwrap()),
        })
    }
}

#[derive(Clone, Debug)]
pub struct ProtectedKeyCodec {
    spec: KSpec,
    basis: Vec<f32>,
    coefficient_min: Vec<f32>,
    coefficient_scale: Vec<f32>,
    householder: Householder,
    residual: TrellisCodec,
}

impl ProtectedKeyCodec {
    pub fn from_metadata(spec: KSpec, data: &[u8], seed: u64) -> Result<Self, String> {
        spec.validate()?;
        if data.len() != spec.shared_metadata_bytes() {
            return Err(format!(
                "K metadata has {} bytes, expected {}",
                data.len(),
                spec.shared_metadata_bytes()
            ));
        }
        let basis_values = spec.protected_rank * spec.head_dim;
        let mut offset = 0usize;
        let mut read_u16 = || {
            let value = u16::from_le_bytes(data[offset..offset + 2].try_into().unwrap());
            offset += 2;
            value
        };
        let basis = (0..basis_values)
            .map(|_| f16::from_bf16(read_u16()))
            .collect();
        let coefficient_min = (0..spec.protected_rank)
            .map(|_| f16::to_f32(read_u16()))
            .collect();
        let coefficient_scale = (0..spec.protected_rank)
            .map(|_| f16::to_f32(read_u16()))
            .collect();
        Self::from_parts(spec, basis, coefficient_min, coefficient_scale, seed)
    }

    fn from_parts(
        spec: KSpec,
        basis: Vec<f32>,
        coefficient_min: Vec<f32>,
        coefficient_scale: Vec<f32>,
        seed: u64,
    ) -> Result<Self, String> {
        let householder = Householder::build(&basis, spec.head_dim, spec.protected_rank);
        let residual = TrellisCodec::new(spec.residual.clone(), seed)?;
        Ok(Self {
            spec,
            basis,
            coefficient_min,
            coefficient_scale,
            householder,
            residual,
        })
    }

    pub fn metadata_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.spec.shared_metadata_bytes());
        for value in &self.basis {
            out.extend_from_slice(&f16::to_bf16(*value).to_le_bytes());
        }
        for value in &self.coefficient_min {
            out.extend_from_slice(&f16::from_f32(*value).to_le_bytes());
        }
        for value in &self.coefficient_scale {
            out.extend_from_slice(&f16::from_f32(*value).to_le_bytes());
        }
        out
    }

    /// Expanded persistent GPU metadata, grouped by reflector. Each group is
    /// `[vector[head_dim], beta, sign, coefficient_min, coefficient_scale]`.
    /// Values are returned as exact f32 bit patterns after rebuilding from the
    /// compact bf16/fp16 representation.
    pub fn runtime_metadata_f32(&self) -> Vec<f32> {
        let stride = self.spec.head_dim + 4;
        let mut out = Vec::with_capacity(self.spec.protected_rank * stride);
        for index in 0..self.spec.protected_rank {
            let begin = index * self.spec.head_dim;
            out.extend_from_slice(&self.householder.vectors[begin..begin + self.spec.head_dim]);
            out.push(self.householder.beta[index]);
            out.push(self.householder.sign[index]);
            out.push(self.coefficient_min[index]);
            out.push(self.coefficient_scale[index]);
        }
        out
    }

    pub fn encode(&self, row: &[f32]) -> Result<KeyRecord, String> {
        if row.len() != self.spec.head_dim {
            return Err("K row dimension does not match the codec".into());
        }
        let (unit, row_norm) = normalized(row);
        let rotated = self.householder.qt(&unit);
        let levels = (1u16 << self.spec.head_bits) - 1;
        let mut quantized = Vec::with_capacity(self.spec.protected_rank);
        for (index, rotated_value) in rotated
            .iter()
            .copied()
            .enumerate()
            .take(self.spec.protected_rank)
        {
            let coefficient = self.householder.sign[index] * rotated_value;
            let code = ((coefficient - self.coefficient_min[index]) / self.coefficient_scale[index])
                .round()
                .clamp(0.0, levels as f32) as u16;
            quantized.push(code);
        }
        let residual_values = &rotated[self.spec.protected_rank..];
        let residual_norm = l2_norm(residual_values);
        let residual_unit: Vec<f32> = if residual_norm <= f32::EPSILON {
            vec![0.0; residual_values.len()]
        } else {
            residual_values
                .iter()
                .map(|value| value / residual_norm)
                .collect()
        };
        let residual = self.residual.encode_unit(&residual_unit)?;
        let row_gain_f16 = f16::from_f32(row_norm);
        let row_gain = f16::to_f32(row_gain_f16);
        let residual_gain = row_gain * residual_norm / self.residual.code_norm(&residual)?;
        Ok(KeyRecord {
            protected_codes: bitpack::pack(&quantized, self.spec.head_bits)?,
            residual,
            row_gain_f16,
            residual_gain_f16: f16::from_f32(residual_gain),
        })
    }

    pub fn decode(&self, record: &KeyRecord) -> Result<Vec<f32>, String> {
        let codes = bitpack::unpack(
            &record.protected_codes,
            self.spec.protected_rank,
            self.spec.head_bits,
        )?;
        let mut rotated = vec![0.0f32; self.spec.head_dim];
        for (index, code) in codes.iter().enumerate() {
            let coefficient =
                self.coefficient_min[index] + *code as f32 * self.coefficient_scale[index];
            rotated[index] = self.householder.sign[index] * coefficient;
        }
        let residual = self.residual.decode_with_gain(
            &record.residual,
            self.spec.head_dim - self.spec.protected_rank,
            f16::to_f32(record.residual_gain_f16),
        )?;
        for (slot, value) in rotated[self.spec.protected_rank..].iter_mut().zip(residual) {
            *slot = value;
        }
        let row_gain = f16::to_f32(record.row_gain_f16);
        for value in rotated.iter_mut().take(self.spec.protected_rank) {
            *value *= row_gain;
        }
        Ok(self.householder.q(&rotated))
    }

    pub fn spec(&self) -> &KSpec {
        &self.spec
    }
}

#[derive(Clone, Debug)]
pub struct ValueCodec {
    spec: VSpec,
    direction: TrellisCodec,
}

impl ValueCodec {
    pub fn new(spec: VSpec, seed: u64) -> Result<Self, String> {
        spec.validate()?;
        let direction = TrellisCodec::new(spec.trellis.clone(), seed)?;
        Ok(Self { spec, direction })
    }

    pub fn encode(&self, row: &[f32]) -> Result<ValueRecord, String> {
        if row.len() != self.spec.head_dim {
            return Err("V row dimension does not match the codec".into());
        }
        let (unit, norm) = normalized(row);
        let direction = self.direction.encode_unit(&unit)?;
        let gain = norm / self.direction.code_norm(&direction)?;
        Ok(ValueRecord {
            direction,
            direction_gain_f16: f16::from_f32(gain),
        })
    }

    pub fn decode(&self, record: &ValueRecord) -> Result<Vec<f32>, String> {
        self.direction.decode_with_gain(
            &record.direction,
            self.spec.head_dim,
            f16::to_f32(record.direction_gain_f16),
        )
    }
}

#[derive(Clone, Debug)]
struct Householder {
    vectors: Vec<f32>,
    beta: Vec<f32>,
    sign: Vec<f32>,
    dim: usize,
    rank: usize,
}

impl Householder {
    fn build(basis: &[f32], dim: usize, rank: usize) -> Self {
        let mut matrix = vec![0.0f32; dim * rank];
        for column in 0..rank {
            for row in 0..dim {
                matrix[row * rank + column] = basis[column * dim + row];
            }
        }
        let mut vectors = vec![0.0f32; rank * dim];
        let mut beta = vec![0.0f32; rank];
        for column in 0..rank {
            let norm = (column..dim)
                .map(|row| matrix[row * rank + column].powi(2))
                .sum::<f32>()
                .sqrt();
            if norm < 1e-20 {
                continue;
            }
            let alpha = if matrix[column * rank + column] >= 0.0 {
                -norm
            } else {
                norm
            };
            let vector = &mut vectors[column * dim..(column + 1) * dim];
            for row in column..dim {
                vector[row] = matrix[row * rank + column];
            }
            vector[column] -= alpha;
            let squared = (column..dim).map(|row| vector[row].powi(2)).sum::<f32>();
            if squared < 1e-30 {
                continue;
            }
            beta[column] = 2.0 / squared;
            for later in column + 1..rank {
                let dot = (column..dim)
                    .map(|row| vector[row] * matrix[row * rank + later])
                    .sum::<f32>();
                let factor = beta[column] * dot;
                for row in column..dim {
                    matrix[row * rank + later] -= factor * vector[row];
                }
            }
        }
        let mut result = Self {
            vectors,
            beta,
            sign: vec![1.0; rank],
            dim,
            rank,
        };
        for index in 0..rank {
            let projected = result.qt(&basis[index * dim..(index + 1) * dim]);
            result.sign[index] = if projected[index] >= 0.0 { 1.0 } else { -1.0 };
        }
        result
    }

    fn qt(&self, values: &[f32]) -> Vec<f32> {
        let mut out = values.to_vec();
        for index in 0..self.rank {
            self.reflect(index, &mut out);
        }
        out
    }

    fn q(&self, values: &[f32]) -> Vec<f32> {
        let mut out = values.to_vec();
        for index in (0..self.rank).rev() {
            self.reflect(index, &mut out);
        }
        out
    }

    fn reflect(&self, index: usize, values: &mut [f32]) {
        if self.beta[index] == 0.0 {
            return;
        }
        let vector = &self.vectors[index * self.dim..(index + 1) * self.dim];
        let dot = (index..self.dim)
            .map(|column| vector[column] * values[column])
            .sum::<f32>();
        let factor = self.beta[index] * dot;
        for column in index..self.dim {
            values[column] -= factor * vector[column];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::layout::{NormFormat, TrellisSpec};

    fn key_spec() -> KSpec {
        KSpec {
            head_dim: 16,
            protected_rank: 0,
            head_bits: 4,
            residual: TrellisSpec {
                dimensions: 16,
                bits: 2,
                memory: 6,
                beam_width: 0,
            },
            row_gain: NormFormat::Fp16,
            residual_gain: NormFormat::Fp16,
        }
    }

    fn rows() -> Vec<Vec<f32>> {
        (0..48)
            .map(|row| {
                (0..16)
                    .map(|column| {
                        ((row * 17 + column * 7) as f32 * 0.11).sin()
                            + if column < 2 { row as f32 * 0.03 } else { 0.0 }
                    })
                    .collect()
            })
            .collect()
    }

    #[test]
    fn key_record_round_trip_matches_layout() {
        let codec = ProtectedKeyCodec::from_metadata(key_spec(), &[], 7).unwrap();
        let record = codec.encode(&rows()[40]).unwrap();
        let serialized = record.serialize(codec.spec()).unwrap();
        assert_eq!(serialized.len(), codec.spec().row_bytes());
        assert_eq!(
            KeyRecord::deserialize(&serialized, codec.spec()).unwrap(),
            record
        );
        let decoded = codec.decode(&record).unwrap();
        assert_eq!(decoded.len(), 16);
        assert!(decoded.iter().all(|value| value.is_finite()));
    }

    #[test]
    fn value_record_round_trip_matches_layout() {
        let spec = VSpec {
            head_dim: 16,
            trellis: TrellisSpec {
                dimensions: 16,
                bits: 2,
                memory: 6,
                beam_width: 0,
            },
            direction_gain: NormFormat::Fp16,
        };
        let codec = ValueCodec::new(spec.clone(), 8).unwrap();
        let record = codec.encode(&rows()[0]).unwrap();
        let bytes = record.serialize(&spec).unwrap();
        assert_eq!(bytes.len(), spec.row_bytes());
        assert_eq!(ValueRecord::deserialize(&bytes, &spec).unwrap(), record);
        assert_eq!(codec.decode(&record).unwrap().len(), 16);
    }
}
