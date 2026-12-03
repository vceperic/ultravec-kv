//! Signed-H128 key-preconditioned K8V4 pages for d=128 attention.
//!
//! Format v7 applies `H128 D` after RoPE to Q and K only, where `D` is a
//! deterministic Rademacher diagonal selected on held-out WikiText validation
//! data. Values and outputs remain in the model basis. The physical v3 page is
//! unchanged at 196 logical bytes per token.

use crate::k8v4h128;

pub const FORMAT_VERSION: u32 = 7;
pub const TRANSFORM: &str = "signed_sylvester_h128_qk_seed65537_v1";
pub const SIGN_SEED: u64 = 65_537;
pub const SIGN_WORDS: [u32; 4] = [0x282d_656f, 0x9f75_5c0e, 0xadc3_d279, 0x18d5_977f];
pub use k8v4h128::{
    HEAD_DIM, KEY_BYTES_PER_ROW, KEY_PAYLOAD_OFFSET, K_SCALE_OFFSET, LOGICAL_SLOT_BYTES,
    PAGE_ALIGNMENT, PAGE_BYTES, PAGE_TOKENS, PAYLOAD_BYTES_PER_ROW, VALUE_BYTES_PER_ROW,
    VALUE_PAYLOAD_OFFSET, V_SCALE_OFFSET,
};

fn apply_signs(values: &mut [f32]) -> Result<(), String> {
    if values.len() != HEAD_DIM {
        return Err(format!(
            "signed H128 input has {} values, expected {HEAD_DIM}",
            values.len()
        ));
    }
    for (dimension, value) in values.iter_mut().enumerate() {
        if (SIGN_WORDS[dimension / 32] >> (dimension & 31)) & 1 != 0 {
            *value = -*value;
        }
    }
    Ok(())
}

/// Apply the serving forward transform `H128 D` in place.
pub fn signed_hadamard_128(values: &mut [f32]) -> Result<(), String> {
    apply_signs(values)?;
    k8v4h128::hadamard_128(values)
}

/// Apply the serving inverse transform `D H128` in place.
pub fn inverse_signed_hadamard_128(values: &mut [f32]) -> Result<(), String> {
    k8v4h128::hadamard_128(values)?;
    apply_signs(values)
}

/// Encode original-basis K/V, transforming only the post-RoPE key.
pub fn encode_pages_bf16(input: &[u16], tokens: usize, kv_heads: usize) -> Result<Vec<u8>, String> {
    k8v4h128::encode_key_only_pages_bf16_with(input, tokens, kv_heads, signed_hadamard_128)
}

/// Decode original-basis K/V with the asymmetric signed-H128 inverse.
pub fn decode_pages_f32(pages: &[u8], tokens: usize, kv_heads: usize) -> Result<Vec<f32>, String> {
    k8v4h128::decode_key_only_pages_f32_with(pages, tokens, kv_heads, inverse_signed_hadamard_128)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::f16;

    #[test]
    fn selected_sign_identity_is_frozen() {
        assert_eq!(FORMAT_VERSION, 7);
        assert_eq!(SIGN_SEED, 65_537);
        assert_eq!(SIGN_WORDS[0], 0x282d_656f);
        assert_eq!(PAGE_BYTES, 3136);
        assert_eq!(LOGICAL_SLOT_BYTES, 196);
    }

    #[test]
    fn signed_transform_round_trips() {
        let original: Vec<f32> = (0..HEAD_DIM)
            .map(|index| (index as f32 - 63.0) / 19.0)
            .collect();
        let mut transformed = original.clone();
        signed_hadamard_128(&mut transformed).unwrap();
        inverse_signed_hadamard_128(&mut transformed).unwrap();
        for (actual, expected) in transformed.iter().zip(original) {
            assert!((actual - expected).abs() < 2e-5, "{actual} != {expected}");
        }
    }

    #[test]
    fn value_payload_remains_unrotated() {
        let mut input = vec![0u16; HEAD_DIM * 2];
        for dimension in 0..HEAD_DIM {
            input[dimension] = f16::to_bf16((dimension as f32 - 64.0) / 7.0);
            input[HEAD_DIM + dimension] = f16::to_bf16(((dimension * 11 % 29) as f32 - 14.0) / 3.0);
        }
        let signed = encode_pages_bf16(&input, 1, 1).unwrap();
        let unsigned = crate::k8v4h128k::encode_pages_bf16(&input, 1, 1).unwrap();
        assert_eq!(
            &signed[V_SCALE_OFFSET..KEY_PAYLOAD_OFFSET],
            &unsigned[V_SCALE_OFFSET..KEY_PAYLOAD_OFFSET],
        );
        assert_eq!(
            &signed[VALUE_PAYLOAD_OFFSET..],
            &unsigned[VALUE_PAYLOAD_OFFSET..],
        );
        assert_ne!(
            &signed[KEY_PAYLOAD_OFFSET..KEY_PAYLOAD_OFFSET + KEY_BYTES_PER_ROW],
            &unsigned[KEY_PAYLOAD_OFFSET..KEY_PAYLOAD_OFFSET + KEY_BYTES_PER_ROW],
        );
    }
}
