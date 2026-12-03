//! Orthogonally preconditioned K8V4 pages for d=128 decoder attention.
//!
//! Format v5 retains the v3 physical page exactly (196 logical bytes/token)
//! while changing its semantic basis. Post-RoPE keys and queries use the
//! normalized Sylvester H128 basis before row-wise INT8 quantization. Values
//! use the same basis before INT4 quantization; the vLLM serving path folds that
//! value rotation and its inverse into the value rows of the fused `qkv_proj` and
//! into `o_proj`, respectively.
//!
//! The distinction between the logical and serving APIs is deliberate:
//! serving receives an already-rotated value from the folded projection and
//! materializes original-basis keys but rotated-basis values for FlashAttention.

use crate::f16;

pub const FORMAT_VERSION: u32 = 5;
pub const TRANSFORM: &str = "normalized_sylvester_h128_v1";
pub const HEAD_DIM: usize = 128;
pub const PAGE_TOKENS: usize = 16;
pub const K_SCALE_OFFSET: usize = 0;
pub const V_SCALE_OFFSET: usize = 32;
pub const KEY_BYTES_PER_ROW: usize = 128;
pub const VALUE_BYTES_PER_ROW: usize = 64;
pub const PAYLOAD_BYTES_PER_ROW: usize = KEY_BYTES_PER_ROW + VALUE_BYTES_PER_ROW;
pub const LOGICAL_SLOT_BYTES: usize = PAYLOAD_BYTES_PER_ROW + 4;
pub const KEY_PAYLOAD_OFFSET: usize = 64;
pub const VALUE_PAYLOAD_OFFSET: usize = KEY_PAYLOAD_OFFSET + PAGE_TOKENS * KEY_BYTES_PER_ROW;
pub const PAGE_BYTES: usize = VALUE_PAYLOAD_OFFSET + PAGE_TOKENS * VALUE_BYTES_PER_ROW;
pub const PAGE_ALIGNMENT: usize = 64;

const H128_NORMALIZER: f32 = 0.088_388_346; // 1 / sqrt(128)

/// Apply the normalized Sylvester H128 transform in place.
///
/// The transform is symmetric and involutory, so this is also its inverse.
pub fn hadamard_128(values: &mut [f32]) -> Result<(), String> {
    if values.len() != HEAD_DIM {
        return Err(format!(
            "H128 input has {} values, expected {HEAD_DIM}",
            values.len()
        ));
    }
    if values.iter().any(|value| !value.is_finite()) {
        return Err("H128 input contains a non-finite value".into());
    }
    let mut stride = 1;
    while stride < HEAD_DIM {
        for begin in (0..HEAD_DIM).step_by(stride * 2) {
            for offset in 0..stride {
                let left = values[begin + offset];
                let right = values[begin + offset + stride];
                values[begin + offset] = left + right;
                values[begin + offset + stride] = left - right;
            }
        }
        stride *= 2;
    }
    for value in values {
        *value *= H128_NORMALIZER;
    }
    Ok(())
}

fn quantize_scale(values: &[f32], limit: f32) -> Result<u16, String> {
    let mut maximum = 0.0f32;
    for &value in values {
        if !value.is_finite() {
            return Err("K8V4-H128 input contains a non-finite value".into());
        }
        maximum = maximum.max(value.abs());
    }
    Ok(if maximum == 0.0 {
        0
    } else {
        f16::from_f32(maximum / limit)
    })
}

fn quantize(value: f32, scale: f32, limit: f32) -> i8 {
    if scale == 0.0 {
        0
    } else {
        (value / scale).round_ties_even().clamp(-limit, limit) as i8
    }
}

fn unpack_nibble(value: u8) -> i8 {
    ((value ^ 8) as i8) - 8
}

fn validate_input(input: &[u16], tokens: usize, kv_heads: usize) -> Result<(), String> {
    let expected = tokens
        .checked_mul(kv_heads)
        .and_then(|value| value.checked_mul(HEAD_DIM * 2))
        .ok_or("K8V4-H128 input size overflow")?;
    if input.len() != expected {
        return Err(format!(
            "K8V4-H128 input has {} BF16 values, expected {expected}",
            input.len()
        ));
    }
    Ok(())
}

fn encode_pages_impl(
    input: &[u16],
    tokens: usize,
    kv_heads: usize,
    value_is_transformed: bool,
    key_transform: fn(&mut [f32]) -> Result<(), String>,
) -> Result<Vec<u8>, String> {
    validate_input(input, tokens, kv_heads)?;
    let blocks = tokens.div_ceil(PAGE_TOKENS);
    let mut pages = vec![0u8; blocks * kv_heads * PAGE_BYTES];
    for token in 0..tokens {
        let block = token / PAGE_TOKENS;
        let offset = token % PAGE_TOKENS;
        for head in 0..kv_heads {
            let source = (token * kv_heads + head) * HEAD_DIM * 2;
            let mut key: Vec<f32> = input[source..source + HEAD_DIM]
                .iter()
                .map(|&value| f16::from_bf16(value))
                .collect();
            let mut value: Vec<f32> = input[source + HEAD_DIM..source + HEAD_DIM * 2]
                .iter()
                .map(|&item| f16::from_bf16(item))
                .collect();
            key_transform(&mut key)?;
            if !value_is_transformed {
                hadamard_128(&mut value)?;
            }
            let key_scale_bits = quantize_scale(&key, 127.0)?;
            let value_scale_bits = quantize_scale(&value, 7.0)?;
            let key_scale = f16::to_f32(key_scale_bits);
            let value_scale = f16::to_f32(value_scale_bits);
            let page = &mut pages[(block * kv_heads + head) * PAGE_BYTES
                ..(block * kv_heads + head + 1) * PAGE_BYTES];
            page[K_SCALE_OFFSET + offset * 2..K_SCALE_OFFSET + offset * 2 + 2]
                .copy_from_slice(&key_scale_bits.to_le_bytes());
            page[V_SCALE_OFFSET + offset * 2..V_SCALE_OFFSET + offset * 2 + 2]
                .copy_from_slice(&value_scale_bits.to_le_bytes());
            let key_payload = KEY_PAYLOAD_OFFSET + offset * KEY_BYTES_PER_ROW;
            let value_payload = VALUE_PAYLOAD_OFFSET + offset * VALUE_BYTES_PER_ROW;
            for dimension in 0..HEAD_DIM {
                page[key_payload + dimension] = quantize(key[dimension], key_scale, 127.0) as u8;
            }
            for pair in 0..VALUE_BYTES_PER_ROW {
                let dimension = pair * 2;
                let low = quantize(value[dimension], value_scale, 7.0) as u8 & 15;
                let high = quantize(value[dimension + 1], value_scale, 7.0) as u8 & 15;
                page[value_payload + pair] = low | (high << 4);
            }
        }
    }
    Ok(pages)
}

/// Encode logical `[tokens, kv_heads, K|V]` BF16 rows.
pub fn encode_pages_bf16(input: &[u16], tokens: usize, kv_heads: usize) -> Result<Vec<u8>, String> {
    encode_pages_impl(input, tokens, kv_heads, false, hadamard_128)
}

/// Encode serving rows where K is post-RoPE and V is already in H128 basis.
pub fn encode_serving_pages_bf16(
    input: &[u16],
    tokens: usize,
    kv_heads: usize,
) -> Result<Vec<u8>, String> {
    encode_pages_impl(input, tokens, kv_heads, true, hadamard_128)
}

pub(crate) fn encode_key_only_pages_bf16_with(
    input: &[u16],
    tokens: usize,
    kv_heads: usize,
    key_transform: fn(&mut [f32]) -> Result<(), String>,
) -> Result<Vec<u8>, String> {
    encode_pages_impl(input, tokens, kv_heads, true, key_transform)
}

fn decode_pages_impl(
    pages: &[u8],
    tokens: usize,
    kv_heads: usize,
    keep_value_transformed: bool,
    key_inverse: fn(&mut [f32]) -> Result<(), String>,
) -> Result<Vec<f32>, String> {
    let expected = tokens
        .div_ceil(PAGE_TOKENS)
        .checked_mul(kv_heads)
        .and_then(|value| value.checked_mul(PAGE_BYTES))
        .ok_or("K8V4-H128 page size overflow")?;
    if pages.len() != expected {
        return Err(format!(
            "K8V4-H128 page buffer has {} bytes, expected {expected}",
            pages.len()
        ));
    }
    let mut output = vec![0.0; tokens * kv_heads * HEAD_DIM * 2];
    for token in 0..tokens {
        let block = token / PAGE_TOKENS;
        let offset = token % PAGE_TOKENS;
        for head in 0..kv_heads {
            let page = &pages[(block * kv_heads + head) * PAGE_BYTES
                ..(block * kv_heads + head + 1) * PAGE_BYTES];
            let key_scale = f16::to_f32(u16::from_le_bytes([
                page[K_SCALE_OFFSET + offset * 2],
                page[K_SCALE_OFFSET + offset * 2 + 1],
            ]));
            let value_scale = f16::to_f32(u16::from_le_bytes([
                page[V_SCALE_OFFSET + offset * 2],
                page[V_SCALE_OFFSET + offset * 2 + 1],
            ]));
            let key_payload = KEY_PAYLOAD_OFFSET + offset * KEY_BYTES_PER_ROW;
            let value_payload = VALUE_PAYLOAD_OFFSET + offset * VALUE_BYTES_PER_ROW;
            let destination = (token * kv_heads + head) * HEAD_DIM * 2;
            let (key, value) =
                output[destination..destination + HEAD_DIM * 2].split_at_mut(HEAD_DIM);
            for dimension in 0..HEAD_DIM {
                key[dimension] = f32::from(page[key_payload + dimension] as i8) * key_scale;
            }
            for pair in 0..VALUE_BYTES_PER_ROW {
                let codes = page[value_payload + pair];
                value[pair * 2] = f32::from(unpack_nibble(codes & 15)) * value_scale;
                value[pair * 2 + 1] = f32::from(unpack_nibble(codes >> 4)) * value_scale;
            }
            key_inverse(key)?;
            if !keep_value_transformed {
                hadamard_128(value)?;
            }
        }
    }
    Ok(output)
}

/// Decode pages back into logical original-basis K/V rows.
pub fn decode_pages_f32(pages: &[u8], tokens: usize, kv_heads: usize) -> Result<Vec<f32>, String> {
    decode_pages_impl(pages, tokens, kv_heads, false, hadamard_128)
}

/// Materialize original-basis K and rotated-basis V for serving prefill.
pub fn materialize_serving_f32(
    pages: &[u8],
    tokens: usize,
    kv_heads: usize,
) -> Result<Vec<f32>, String> {
    decode_pages_impl(pages, tokens, kv_heads, true, hadamard_128)
}

pub(crate) fn decode_key_only_pages_f32_with(
    pages: &[u8],
    tokens: usize,
    kv_heads: usize,
    key_inverse: fn(&mut [f32]) -> Result<(), String>,
) -> Result<Vec<f32>, String> {
    decode_pages_impl(pages, tokens, kv_heads, true, key_inverse)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layout_preserves_the_g128_systems_advantage() {
        assert_eq!(FORMAT_VERSION, 5);
        assert_eq!(LOGICAL_SLOT_BYTES, 196);
        assert_eq!(PAGE_BYTES, 3136);
        assert_eq!(PAGE_BYTES % PAGE_ALIGNMENT, 0);
        assert_eq!(512.0 / LOGICAL_SLOT_BYTES as f32, 2.612_244_8);
    }

    #[test]
    fn normalized_h128_is_an_involution() {
        let original: Vec<f32> = (0..HEAD_DIM)
            .map(|index| (index as f32 - 61.0) / 17.0)
            .collect();
        let mut transformed = original.clone();
        hadamard_128(&mut transformed).unwrap();
        hadamard_128(&mut transformed).unwrap();
        for (actual, expected) in transformed.iter().zip(original) {
            assert!((actual - expected).abs() < 2e-5, "{actual} != {expected}");
        }
    }

    #[test]
    fn logical_and_serving_apis_share_exact_page_bytes() {
        let mut logical = vec![0u16; HEAD_DIM * 2];
        for dimension in 0..HEAD_DIM {
            logical[dimension] = f16::to_bf16((dimension as f32 - 64.0) / 5.0);
            logical[HEAD_DIM + dimension] =
                f16::to_bf16(((dimension * 7 % 31) as f32 - 15.0) / 3.0);
        }
        let logical_pages = encode_pages_bf16(&logical, 1, 1).unwrap();
        let mut serving = logical.clone();
        let mut value: Vec<f32> = serving[HEAD_DIM..]
            .iter()
            .map(|&bits| f16::from_bf16(bits))
            .collect();
        hadamard_128(&mut value).unwrap();
        for (destination, value) in serving[HEAD_DIM..].iter_mut().zip(value) {
            *destination = f16::to_bf16(value);
        }
        let serving_pages = encode_serving_pages_bf16(&serving, 1, 1).unwrap();
        // Serving folds H into the BF16 weights, so values cross a different
        // rounding seam. Keys and the physical page contract remain exact.
        assert_eq!(&logical_pages[..2], &serving_pages[..2]);
        assert_eq!(
            &logical_pages[KEY_PAYLOAD_OFFSET..KEY_PAYLOAD_OFFSET + KEY_BYTES_PER_ROW],
            &serving_pages[KEY_PAYLOAD_OFFSET..KEY_PAYLOAD_OFFSET + KEY_BYTES_PER_ROW]
        );
        assert_eq!(logical_pages.len(), serving_pages.len());
        let materialized = materialize_serving_f32(&serving_pages, 1, 1).unwrap();
        let logical_decoded = decode_pages_f32(&serving_pages, 1, 1).unwrap();
        assert_ne!(
            &materialized[HEAD_DIM..],
            &logical_decoded[HEAD_DIM..],
            "serving materialization must retain the rotated value basis"
        );
    }

    #[test]
    fn partial_pages_remain_zero_filled() {
        let input = vec![f16::to_bf16(1.0); 17 * HEAD_DIM * 2];
        let pages = encode_pages_bf16(&input, 17, 1).unwrap();
        assert_eq!(pages.len(), PAGE_BYTES * 2);
        let second = &pages[PAGE_BYTES..];
        assert!(
            second[KEY_PAYLOAD_OFFSET + KEY_BYTES_PER_ROW..VALUE_PAYLOAD_OFFSET]
                .iter()
                .all(|&byte| byte == 0)
        );
        assert!(second[VALUE_PAYLOAD_OFFSET + VALUE_BYTES_PER_ROW..]
            .iter()
            .all(|&byte| byte == 0));
    }
}
