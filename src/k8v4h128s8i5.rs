//! Compact H128 K8V4 pages with eight block-I5 value rescues.
//!
//! Format v10 retains v8's pair-constrained escape placement but makes the
//! escape nibbles carry their own positions. Each row trailer contains one
//! E4M3FN scale and eight signed five-bit values in pair order. The resulting
//! six-byte trailer yields a 202-byte logical slot and a 3,232-byte page.

use crate::{
    f16,
    k8v4h128::hadamard_128,
    k8v4h128s8::{
        fp8_e4m3_decode, fp8_e4m3_encode, quantize, quantize_key_scale, quantize_scale,
        select_protected, unpack_nibble,
    },
};

pub const FORMAT_VERSION: u32 = 10;
pub const TRANSFORM: &str = "normalized_sylvester_h128_sparse8_pair_i5f8_nearest_v3";
pub const HEAD_DIM: usize = 128;
pub const PAGE_TOKENS: usize = 16;
pub const K_SCALE_OFFSET: usize = 0;
pub const V_SCALE_OFFSET: usize = 32;
pub const KEY_BYTES_PER_ROW: usize = 128;
pub const VALUE_BYTES_PER_ROW: usize = 64;
pub const PROTECTED_VALUES: usize = 8;
pub const PROTECTED_BYTES_PER_ROW: usize = 6;
pub const PAYLOAD_BYTES_PER_ROW: usize =
    KEY_BYTES_PER_ROW + VALUE_BYTES_PER_ROW + PROTECTED_BYTES_PER_ROW;
pub const LOGICAL_SLOT_BYTES: usize = PAYLOAD_BYTES_PER_ROW + 4;
pub const KEY_PAYLOAD_OFFSET: usize = 64;
pub const VALUE_PAYLOAD_OFFSET: usize = KEY_PAYLOAD_OFFSET + PAGE_TOKENS * KEY_BYTES_PER_ROW;
pub const PROTECTED_PAYLOAD_OFFSET: usize =
    VALUE_PAYLOAD_OFFSET + PAGE_TOKENS * VALUE_BYTES_PER_ROW;
pub const PAGE_BYTES: usize = PROTECTED_PAYLOAD_OFFSET + PAGE_TOKENS * PROTECTED_BYTES_PER_ROW;
pub const PAGE_ALIGNMENT: usize = 32;
pub const PROTECTED_ESCAPE: i8 = -8;

fn validate_input(input: &[u16], tokens: usize, kv_heads: usize) -> Result<(), String> {
    let expected = tokens
        .checked_mul(kv_heads)
        .and_then(|value| value.checked_mul(HEAD_DIM * 2))
        .ok_or("K8V4-H128-S8I5 input size overflow")?;
    if input.len() != expected {
        return Err(format!(
            "K8V4-H128-S8I5 input has {} BF16 values, expected {expected}",
            input.len()
        ));
    }
    Ok(())
}

fn pack_i5(values: &[i8; PROTECTED_VALUES]) -> [u8; 5] {
    let mut packed = 0u64;
    for (rank, &value) in values.iter().enumerate() {
        packed |= u64::from((value as u8) & 31) << (rank * 5);
    }
    let bytes = packed.to_le_bytes();
    [bytes[0], bytes[1], bytes[2], bytes[3], bytes[4]]
}

fn unpack_i5(bytes: &[u8], rank: usize) -> i8 {
    let mut packed = [0u8; 8];
    packed[..5].copy_from_slice(&bytes[..5]);
    let code = ((u64::from_le_bytes(packed) >> (rank * 5)) & 31) as u8;
    ((code ^ 16) as i8) - 16
}

fn encode_pages_impl(
    input: &[u16],
    tokens: usize,
    kv_heads: usize,
    value_is_transformed: bool,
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
                .map(|&bits| f16::from_bf16(bits))
                .collect();
            let mut value: Vec<f32> = input[source + HEAD_DIM..source + HEAD_DIM * 2]
                .iter()
                .map(|&bits| f16::from_bf16(bits))
                .collect();
            hadamard_128(&mut key)?;
            if !value_is_transformed {
                hadamard_128(&mut value)?;
            }
            let protected = select_protected(&value);
            let key_scale_bits = quantize_key_scale(&key)?;
            let value_scale_bits = quantize_scale(&value, &protected)?;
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
            let protected_payload = PROTECTED_PAYLOAD_OFFSET + offset * PROTECTED_BYTES_PER_ROW;
            for dimension in 0..HEAD_DIM {
                page[key_payload + dimension] = quantize(key[dimension], key_scale, 127.0) as u8;
            }
            for pair in 0..VALUE_BYTES_PER_ROW {
                let dimension = pair * 2;
                let low = if protected.contains(&dimension) {
                    PROTECTED_ESCAPE
                } else {
                    quantize(value[dimension], value_scale, 7.0)
                } as u8
                    & 15;
                let high = if protected.contains(&(dimension + 1)) {
                    PROTECTED_ESCAPE
                } else {
                    quantize(value[dimension + 1], value_scale, 7.0)
                } as u8
                    & 15;
                page[value_payload + pair] = low | (high << 4);
            }
            let rescue_max = protected
                .iter()
                .map(|&dimension| value[dimension].abs())
                .fold(0.0f32, f32::max);
            let rescue_scale_bits = fp8_e4m3_encode(rescue_max / 15.0);
            let rescue_scale = fp8_e4m3_decode(rescue_scale_bits);
            let mut rescue_codes = [0i8; PROTECTED_VALUES];
            for (rank, &dimension) in protected.iter().enumerate() {
                rescue_codes[rank] = quantize(value[dimension], rescue_scale, 15.0);
            }
            page[protected_payload] = rescue_scale_bits;
            page[protected_payload + 1..protected_payload + 6]
                .copy_from_slice(&pack_i5(&rescue_codes));
        }
    }
    Ok(pages)
}

pub fn encode_pages_bf16(input: &[u16], tokens: usize, kv_heads: usize) -> Result<Vec<u8>, String> {
    encode_pages_impl(input, tokens, kv_heads, false)
}

pub fn encode_serving_pages_bf16(
    input: &[u16],
    tokens: usize,
    kv_heads: usize,
) -> Result<Vec<u8>, String> {
    encode_pages_impl(input, tokens, kv_heads, true)
}

fn protected_value(
    page: &[u8],
    offset: usize,
    value_payload: usize,
    dimension: usize,
) -> Result<f32, String> {
    let packed = page[value_payload + (dimension >> 1)];
    let nibble = if dimension & 1 == 0 {
        packed & 15
    } else {
        packed >> 4
    };
    if unpack_nibble(nibble) != PROTECTED_ESCAPE {
        return Err(format!(
            "K8V4-H128-S8I5 protected lookup at non-escape dimension {dimension}"
        ));
    }
    let pair = dimension >> 1;
    let rank = page[value_payload..value_payload + pair]
        .iter()
        .filter(|&&byte| byte & 15 == 8 || byte >> 4 == 8)
        .count();
    if rank >= PROTECTED_VALUES {
        return Err("K8V4-H128-S8I5 escape rank exceeds trailer".into());
    }
    let payload = PROTECTED_PAYLOAD_OFFSET + offset * PROTECTED_BYTES_PER_ROW;
    let scale = fp8_e4m3_decode(page[payload]);
    let code = unpack_i5(&page[payload + 1..payload + 6], rank);
    let value = f32::from(code) * scale;
    value
        .is_finite()
        .then_some(value)
        .ok_or_else(|| "K8V4-H128-S8I5 protected value is NaN".into())
}

fn decode_pages_impl(
    pages: &[u8],
    tokens: usize,
    kv_heads: usize,
    keep_value_transformed: bool,
) -> Result<Vec<f32>, String> {
    let expected = tokens
        .div_ceil(PAGE_TOKENS)
        .checked_mul(kv_heads)
        .and_then(|value| value.checked_mul(PAGE_BYTES))
        .ok_or("K8V4-H128-S8I5 page size overflow")?;
    if pages.len() != expected {
        return Err(format!(
            "K8V4-H128-S8I5 page buffer has {} bytes, expected {expected}",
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
                let packed = page[value_payload + (dimension >> 1)];
                let code = unpack_nibble(if dimension & 1 == 0 {
                    packed & 15
                } else {
                    packed >> 4
                });
                value[dimension] = if code == PROTECTED_ESCAPE {
                    protected_value(page, offset, value_payload, dimension)?
                } else {
                    f32::from(code) * value_scale
                };
            }
            hadamard_128(key)?;
            if !keep_value_transformed {
                hadamard_128(value)?;
            }
        }
    }
    Ok(output)
}

pub fn decode_pages_f32(pages: &[u8], tokens: usize, kv_heads: usize) -> Result<Vec<f32>, String> {
    decode_pages_impl(pages, tokens, kv_heads, false)
}

pub fn materialize_serving_f32(
    pages: &[u8],
    tokens: usize,
    kv_heads: usize,
) -> Result<Vec<f32>, String> {
    decode_pages_impl(pages, tokens, kv_heads, true)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compact_layout_clears_the_native_capacity_target() {
        assert_eq!(FORMAT_VERSION, 10);
        assert_eq!(LOGICAL_SLOT_BYTES, 202);
        assert_eq!(PAGE_BYTES, 3232);
        assert_eq!(PAGE_BYTES % PAGE_ALIGNMENT, 0);
        assert_eq!(512.0 / LOGICAL_SLOT_BYTES as f32, 2.534_653_4);
    }

    #[test]
    fn serving_rows_restore_eight_pair_ordered_i5_rescues() {
        let mut input = vec![f16::to_bf16(0.0); HEAD_DIM * 2];
        for dimension in 0..HEAD_DIM {
            input[dimension] = f16::to_bf16((dimension as f32 - 64.0) / 11.0);
            input[HEAD_DIM + dimension] = f16::to_bf16(dimension as f32);
        }
        let pages = encode_serving_pages_bf16(&input, 1, 1).unwrap();
        let decoded = materialize_serving_f32(&pages, 1, 1).unwrap();
        for dimension in (113..128).step_by(2) {
            let packed = pages[VALUE_PAYLOAD_OFFSET + dimension / 2];
            assert_eq!(unpack_nibble(packed >> 4), PROTECTED_ESCAPE);
            let expected = protected_value(&pages, 0, VALUE_PAYLOAD_OFFSET, dimension).unwrap();
            assert_eq!(decoded[HEAD_DIM + dimension], expected);
            assert!((expected - dimension as f32).abs() <= 8.0);
        }
    }

    #[test]
    fn partial_pages_leave_compact_trailers_zero_filled() {
        let input = vec![f16::to_bf16(1.0); 17 * HEAD_DIM * 2];
        let pages = encode_pages_bf16(&input, 17, 1).unwrap();
        assert_eq!(pages.len(), PAGE_BYTES * 2);
        let second = &pages[PAGE_BYTES..];
        assert!(second[PROTECTED_PAYLOAD_OFFSET + PROTECTED_BYTES_PER_ROW..]
            .iter()
            .all(|&byte| byte == 0));
    }
}
