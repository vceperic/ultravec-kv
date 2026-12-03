//! Decoder-native asymmetric INT8-key / INT4-value KV pages.
//!
//! Each logical d=128 K/V row occupies 196 bytes: two fp16 row scales,
//! 128 signed key bytes, and 64 packed signed-value bytes. The v3 page groups
//! all sixteen K rows before all sixteen V rows so tiled kernels can consume
//! either operand without striding through the other.

use crate::f16;

pub const FORMAT_VERSION: u32 = 3;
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

fn quantize_scale(values: &[f32], limit: f32) -> Result<u16, String> {
    let mut maximum = 0.0f32;
    for &value in values {
        if !value.is_finite() {
            return Err("K8V4 input contains a non-finite value".into());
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

/// Encode `[tokens, kv_heads, K|V]` BF16 bits into aligned K8V4 pages.
pub fn encode_pages_bf16(input: &[u16], tokens: usize, kv_heads: usize) -> Result<Vec<u8>, String> {
    let expected = tokens
        .checked_mul(kv_heads)
        .and_then(|value| value.checked_mul(HEAD_DIM * 2))
        .ok_or("K8V4 input size overflow")?;
    if input.len() != expected {
        return Err(format!(
            "K8V4 input has {} BF16 values, expected {expected}",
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

/// Decode K8V4 pages to `[tokens, kv_heads, K|V]` f32 values.
pub fn decode_pages_f32(pages: &[u8], tokens: usize, kv_heads: usize) -> Result<Vec<f32>, String> {
    let expected = tokens
        .div_ceil(PAGE_TOKENS)
        .checked_mul(kv_heads)
        .and_then(|value| value.checked_mul(PAGE_BYTES))
        .ok_or("K8V4 page size overflow")?;
    if pages.len() != expected {
        return Err(format!(
            "K8V4 page buffer has {} bytes, expected {expected}",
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
            for dimension in 0..HEAD_DIM {
                output[destination + dimension] =
                    f32::from(page[key_payload + dimension] as i8) * key_scale;
            }
            for pair in 0..VALUE_BYTES_PER_ROW {
                let codes = page[value_payload + pair];
                output[destination + HEAD_DIM + pair * 2] =
                    f32::from(unpack_nibble(codes & 15)) * value_scale;
                output[destination + HEAD_DIM + pair * 2 + 1] =
                    f32::from(unpack_nibble(codes >> 4)) * value_scale;
            }
        }
    }
    Ok(output)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layout_is_aligned_and_matches_the_serving_abi() {
        assert_eq!(LOGICAL_SLOT_BYTES, 196);
        assert_eq!(PAGE_BYTES, 3136);
        assert_eq!(PAGE_BYTES % PAGE_ALIGNMENT, 0);
        assert_eq!(512.0 / LOGICAL_SLOT_BYTES as f32, 2.612_244_8);
    }

    #[test]
    fn keys_keep_int8_precision_and_values_pack_nibbles() {
        let mut input = vec![0u16; HEAD_DIM * 2];
        for dimension in 0..HEAD_DIM {
            input[dimension] = f16::to_bf16(dimension as f32 - 64.0);
            input[HEAD_DIM + dimension] = f16::to_bf16((dimension % 15) as f32 - 7.0);
        }
        let pages = encode_pages_bf16(&input, 1, 1).unwrap();
        assert_eq!(pages.len(), PAGE_BYTES);
        assert!(
            pages[KEY_PAYLOAD_OFFSET..KEY_PAYLOAD_OFFSET + KEY_BYTES_PER_ROW]
                .iter()
                .any(|&code| code > 7 && code < 249)
        );
        let decoded = decode_pages_f32(&pages, 1, 1).unwrap();
        assert_eq!(decoded.len(), HEAD_DIM * 2);
        assert_eq!(decoded[HEAD_DIM], -7.0);
    }

    #[test]
    fn partial_pages_are_zero_filled() {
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
