//! Key-only orthogonally preconditioned K8V4 pages for d=128 attention.
//!
//! Format v6 applies normalized Sylvester H128 after RoPE to Q and K only.
//! Values and attention outputs stay in the model's original basis. This keeps
//! the v3 196-byte slot and needs no model-weight mutation and no inverse on the
//! attention output; stored keys are rotated back only when decoded or materialized
//! for prefill.

use crate::k8v4h128;

pub const FORMAT_VERSION: u32 = 6;
pub const TRANSFORM: &str = "normalized_sylvester_h128_qk_only_v1";
pub use k8v4h128::{
    hadamard_128, HEAD_DIM, KEY_BYTES_PER_ROW, KEY_PAYLOAD_OFFSET, K_SCALE_OFFSET,
    LOGICAL_SLOT_BYTES, PAGE_ALIGNMENT, PAGE_BYTES, PAGE_TOKENS, PAYLOAD_BYTES_PER_ROW,
    VALUE_BYTES_PER_ROW, VALUE_PAYLOAD_OFFSET, V_SCALE_OFFSET,
};

/// Encode original-basis K/V, transforming only the post-RoPE key.
pub fn encode_pages_bf16(input: &[u16], tokens: usize, kv_heads: usize) -> Result<Vec<u8>, String> {
    k8v4h128::encode_serving_pages_bf16(input, tokens, kv_heads)
}

/// Decode original-basis K/V; H128 is its own inverse for the stored key.
pub fn decode_pages_f32(pages: &[u8], tokens: usize, kv_heads: usize) -> Result<Vec<f32>, String> {
    k8v4h128::materialize_serving_f32(pages, tokens, kv_heads)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::f16;

    #[test]
    fn key_only_layout_preserves_g128_capacity() {
        assert_eq!(FORMAT_VERSION, 6);
        assert_eq!(LOGICAL_SLOT_BYTES, 196);
        assert_eq!(PAGE_BYTES, 3136);
        assert_eq!(512.0 / LOGICAL_SLOT_BYTES as f32, 2.612_244_8);
    }

    #[test]
    fn value_codes_do_not_cross_a_transform_seam() {
        let mut input = vec![0u16; HEAD_DIM * 2];
        for dimension in 0..HEAD_DIM {
            input[dimension] = f16::to_bf16((dimension as f32 - 64.0) / 7.0);
            input[HEAD_DIM + dimension] = f16::to_bf16(((dimension * 11 % 29) as f32 - 14.0) / 3.0);
        }
        let pages = encode_pages_bf16(&input, 1, 1).unwrap();
        let serving = k8v4h128::encode_serving_pages_bf16(&input, 1, 1).unwrap();
        assert_eq!(pages, serving);
        let decoded = decode_pages_f32(&pages, 1, 1).unwrap();
        assert!(decoded.iter().all(|value| value.is_finite()));
    }
}
