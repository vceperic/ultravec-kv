//! Group-16 control K8V4 pages (un-rotated int8 keys) with one fp16 value scale per
//! 16 dimensions.
//!
//! The v4 layout preserves aligned, token-major INT8 key and packed INT4
//! value planes. Eight value scales per token improve value fidelity while a
//! 32-byte alignment hole keeps both payloads and every 3,392-byte page on a
//! 64-byte boundary.

use crate::f16;

pub const FORMAT_VERSION: u32 = 4;
pub const HEAD_DIM: usize = 128;
pub const PAGE_TOKENS: usize = 16;
pub const VALUE_GROUP_SIZE: usize = 16;
pub const VALUE_GROUPS: usize = HEAD_DIM / VALUE_GROUP_SIZE;
pub const K_SCALE_OFFSET: usize = 0;
pub const V_SCALE_OFFSET: usize = 32;
pub const V_SCALE_STRIDE: usize = VALUE_GROUPS * 2;
pub const KEY_BYTES_PER_ROW: usize = HEAD_DIM;
pub const VALUE_BYTES_PER_ROW: usize = HEAD_DIM / 2;
pub const KEY_PAYLOAD_OFFSET: usize = 320;
pub const VALUE_PAYLOAD_OFFSET: usize = KEY_PAYLOAD_OFFSET + PAGE_TOKENS * KEY_BYTES_PER_ROW;
pub const PAGE_BYTES: usize = VALUE_PAYLOAD_OFFSET + PAGE_TOKENS * VALUE_BYTES_PER_ROW;
pub const LOGICAL_SLOT_BYTES: usize = PAGE_BYTES / PAGE_TOKENS;
pub const PAGE_ALIGNMENT: usize = 64;

fn quantize_scale(values: &[f32], limit: f32) -> Result<u16, String> {
    let mut maximum = 0.0f32;
    for &value in values {
        if !value.is_finite() {
            return Err("K8V4G16 input contains a non-finite value".into());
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

/// Encode `[tokens, kv_heads, K|V]` BF16 bits into aligned K8V4G16 pages.
pub fn encode_pages_bf16(input: &[u16], tokens: usize, kv_heads: usize) -> Result<Vec<u8>, String> {
    let expected = tokens
        .checked_mul(kv_heads)
        .and_then(|value| value.checked_mul(HEAD_DIM * 2))
        .ok_or("K8V4G16 input size overflow")?;
    if input.len() != expected {
        return Err(format!(
            "K8V4G16 input has {} BF16 values, expected {expected}",
            input.len()
        ));
    }
    let blocks = tokens.div_ceil(PAGE_TOKENS);
    let mut pages = vec![0u8; blocks * kv_heads * PAGE_BYTES];
    for token in 0..tokens {
        let block = token / PAGE_TOKENS;
        let offset = token % PAGE_TOKENS;
        for head in 0..kv_heads {
            let source = (token * kv_heads + head) * HEAD_DIM * 2;
            let key: Vec<f32> = input[source..source + HEAD_DIM]
                .iter()
                .map(|&value| f16::from_bf16(value))
                .collect();
            let value: Vec<f32> = input[source + HEAD_DIM..source + HEAD_DIM * 2]
                .iter()
                .map(|&item| f16::from_bf16(item))
                .collect();
            let key_scale_bits = quantize_scale(&key, 127.0)?;
            let key_scale = f16::to_f32(key_scale_bits);
            let page = &mut pages[(block * kv_heads + head) * PAGE_BYTES
                ..(block * kv_heads + head + 1) * PAGE_BYTES];
            page[K_SCALE_OFFSET + offset * 2..K_SCALE_OFFSET + offset * 2 + 2]
                .copy_from_slice(&key_scale_bits.to_le_bytes());
            let mut value_scales = [0.0f32; VALUE_GROUPS];
            for (group, value_scale) in value_scales.iter_mut().enumerate() {
                let begin = group * VALUE_GROUP_SIZE;
                let scale_bits = quantize_scale(&value[begin..begin + VALUE_GROUP_SIZE], 7.0)?;
                *value_scale = f16::to_f32(scale_bits);
                let scale_offset = V_SCALE_OFFSET + offset * V_SCALE_STRIDE + group * 2;
                page[scale_offset..scale_offset + 2].copy_from_slice(&scale_bits.to_le_bytes());
            }
            let key_payload = KEY_PAYLOAD_OFFSET + offset * KEY_BYTES_PER_ROW;
            let value_payload = VALUE_PAYLOAD_OFFSET + offset * VALUE_BYTES_PER_ROW;
            for dimension in 0..HEAD_DIM {
                page[key_payload + dimension] = quantize(key[dimension], key_scale, 127.0) as u8;
            }
            for pair in 0..VALUE_BYTES_PER_ROW {
                let dimension = pair * 2;
                let scale = value_scales[dimension / VALUE_GROUP_SIZE];
                let low = quantize(value[dimension], scale, 7.0) as u8 & 15;
                let high = quantize(value[dimension + 1], scale, 7.0) as u8 & 15;
                page[value_payload + pair] = low | (high << 4);
            }
        }
    }
    Ok(pages)
}

/// Decode K8V4G16 pages to `[tokens, kv_heads, K|V]` f32 values.
pub fn decode_pages_f32(pages: &[u8], tokens: usize, kv_heads: usize) -> Result<Vec<f32>, String> {
    let expected = tokens
        .div_ceil(PAGE_TOKENS)
        .checked_mul(kv_heads)
        .and_then(|value| value.checked_mul(PAGE_BYTES))
        .ok_or("K8V4G16 page size overflow")?;
    if pages.len() != expected {
        return Err(format!(
            "K8V4G16 page buffer has {} bytes, expected {expected}",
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
            let key_payload = KEY_PAYLOAD_OFFSET + offset * KEY_BYTES_PER_ROW;
            let value_payload = VALUE_PAYLOAD_OFFSET + offset * VALUE_BYTES_PER_ROW;
            let destination = (token * kv_heads + head) * HEAD_DIM * 2;
            for dimension in 0..HEAD_DIM {
                output[destination + dimension] =
                    f32::from(page[key_payload + dimension] as i8) * key_scale;
                let group = dimension / VALUE_GROUP_SIZE;
                let scale_offset = V_SCALE_OFFSET + offset * V_SCALE_STRIDE + group * 2;
                let value_scale = f16::to_f32(u16::from_le_bytes([
                    page[scale_offset],
                    page[scale_offset + 1],
                ]));
                let codes = page[value_payload + dimension / 2];
                let code = if dimension & 1 == 0 {
                    unpack_nibble(codes & 15)
                } else {
                    unpack_nibble(codes >> 4)
                };
                output[destination + HEAD_DIM + dimension] = f32::from(code) * value_scale;
            }
        }
    }
    Ok(output)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layout_is_aligned_and_keeps_payload_planes_aligned() {
        assert_eq!(KEY_PAYLOAD_OFFSET, 320);
        assert_eq!(VALUE_PAYLOAD_OFFSET, 2368);
        assert_eq!(PAGE_BYTES, 3392);
        assert_eq!(LOGICAL_SLOT_BYTES, 212);
        assert_eq!(PAGE_BYTES % PAGE_ALIGNMENT, 0);
        assert_eq!(512.0 / LOGICAL_SLOT_BYTES as f32, 2.415_094_4);
    }

    #[test]
    fn groups_get_independent_value_scales() {
        let mut input = vec![f16::to_bf16(1.0); HEAD_DIM * 2];
        input[HEAD_DIM + VALUE_GROUP_SIZE] = f16::to_bf16(64.0);
        let pages = encode_pages_bf16(&input, 1, 1).unwrap();
        let first = u16::from_le_bytes([pages[V_SCALE_OFFSET], pages[V_SCALE_OFFSET + 1]]);
        let second = u16::from_le_bytes([pages[V_SCALE_OFFSET + 2], pages[V_SCALE_OFFSET + 3]]);
        assert!(f16::to_f32(second) > f16::to_f32(first));
        let decoded = decode_pages_f32(&pages, 1, 1).unwrap();
        assert!((decoded[HEAD_DIM] - 1.0).abs() < 0.001);
        assert!((decoded[HEAD_DIM + VALUE_GROUP_SIZE] - 64.0).abs() < 0.05);
    }
}
