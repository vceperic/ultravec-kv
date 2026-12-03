//! UltraVec-KV reference codec.
//!
//! The records pair the H128 int8 key row with a choice of value row, beside the
//! rank-zero all-trellis record and two controls; each is priced as a complete
//! sixteen-token page:
//!
//! * [`layout`] is the normative serialized/resident byte ledger of the trellis-coded
//!   records; the int-page modules below fix their own page bytes.
//! * [`k8v4h128`] is the H128 int8 key row and the row-scaled int4 value row;
//!   [`k8v4h128s8`] adds the eight-value sparse-FP8 tail rescue (and
//!   [`k8v4h128s8i5`] its compact variant).
//! * [`k8v4`] is the un-rotated int8-key/int4-value control and [`k8v4g16`] its
//!   group-16 value variant (also un-rotated keys); [`k8v4h128k`] and
//!   [`k8v4sh128k`] rotate the key row only.
//! * [`trellis`] is the trellis direction codec (value rows and the key residual of
//!   the rank-zero record), a thin wrapper over the pinned `ultravec` crate that
//!   keeps this artifact's wire format and f64 row norms.
//!
//! [`protected`] holds the key and value record codecs the trellis records are
//! encoded with.

pub mod bitpack;
pub mod f16;
pub mod k8v4;
pub mod k8v4g16;
pub mod k8v4h128;
pub mod k8v4h128k;
pub mod k8v4h128s8;
pub mod k8v4h128s8i5;
pub mod k8v4sh128k;
pub mod layout;
pub mod protected;
pub mod trellis;

pub fn l2_norm(values: &[f32]) -> f32 {
    let mut sum = 0.0f64;
    for value in values {
        let widened = f64::from(*value);
        sum += widened * widened;
    }
    sum.sqrt() as f32
}

pub fn normalized(values: &[f32]) -> (Vec<f32>, f32) {
    let norm = l2_norm(values);
    if norm <= f32::EPSILON {
        (vec![0.0; values.len()], 0.0)
    } else {
        (values.iter().map(|value| value / norm).collect(), norm)
    }
}

pub fn mse(left: &[f32], right: &[f32]) -> f64 {
    assert_eq!(left.len(), right.len());
    left.iter()
        .zip(right)
        .map(|(l, r)| {
            let delta = (*l - *r) as f64;
            delta * delta
        })
        .sum::<f64>()
        / left.len().max(1) as f64
}
