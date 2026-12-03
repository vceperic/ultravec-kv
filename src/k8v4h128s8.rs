//! H128 K8V4 pages with eight per-row FP8-protected value coordinates.
//!
//! Format v8 keeps row-wise INT8 keys and INT4 values, but removes eight
//! transformed values from the INT4 scale calculation: the larger coordinate
//! of each of the eight adjacent pairs with the largest such coordinate.
//! Their payload nibbles use the otherwise-unused `-8` code as an escape and
//! a 16-byte row trailer stores a 64-bit protected-pair mask followed by eight
//! E4M3FN values. At most one coordinate is protected per adjacent pair, so
//! popcount maps an escape to its value in constant time.
//! The 3,392-byte page is exactly the size of the group-16 K8V4 page while retaining
//! one dense value scale and the H128 weight-fold serving contract.

use crate::{f16, k8v4h128::hadamard_128};

pub const FORMAT_VERSION: u32 = 8;
pub const TRANSFORM: &str = "normalized_sylvester_h128_sparse8_pair_fp8_v1";
pub const HEAD_DIM: usize = 128;
pub const PAGE_TOKENS: usize = 16;
pub const K_SCALE_OFFSET: usize = 0;
pub const V_SCALE_OFFSET: usize = 32;
pub const KEY_BYTES_PER_ROW: usize = 128;
pub const VALUE_BYTES_PER_ROW: usize = 64;
pub const PROTECTED_VALUES: usize = 8;
pub const PROTECTED_BYTES_PER_ROW: usize = PROTECTED_VALUES * 2;
pub const PAYLOAD_BYTES_PER_ROW: usize =
    KEY_BYTES_PER_ROW + VALUE_BYTES_PER_ROW + PROTECTED_BYTES_PER_ROW;
pub const LOGICAL_SLOT_BYTES: usize = PAYLOAD_BYTES_PER_ROW + 4;
pub const KEY_PAYLOAD_OFFSET: usize = 64;
pub const VALUE_PAYLOAD_OFFSET: usize = KEY_PAYLOAD_OFFSET + PAGE_TOKENS * KEY_BYTES_PER_ROW;
pub const PROTECTED_PAYLOAD_OFFSET: usize =
    VALUE_PAYLOAD_OFFSET + PAGE_TOKENS * VALUE_BYTES_PER_ROW;
pub const PAGE_BYTES: usize = PROTECTED_PAYLOAD_OFFSET + PAGE_TOKENS * PROTECTED_BYTES_PER_ROW;
pub const PAGE_ALIGNMENT: usize = 64;
pub const PROTECTED_ESCAPE: i8 = -8;

pub(crate) fn fp8_e4m3_decode(bits: u8) -> f32 {
    let sign = if bits & 0x80 == 0 { 1.0 } else { -1.0 };
    let magnitude = bits & 0x7f;
    let exponent = (magnitude >> 3) & 0x0f;
    let mantissa = magnitude & 7;
    if exponent == 0 {
        sign * f32::from(mantissa) * (1.0 / 512.0)
    } else if magnitude == 0x7f {
        f32::NAN
    } else {
        let significand = 1.0 + f32::from(mantissa) / 8.0;
        sign * significand * 2.0f32.powi(i32::from(exponent) - 7)
    }
}

pub(crate) fn fp8_e4m3_encode(value: f32) -> u8 {
    debug_assert!(value.is_finite());
    let sign = if value.is_sign_negative() { 0x80 } else { 0 };
    let target = value.abs().min(448.0);
    let mut best = 0u8;
    let mut best_error = f32::INFINITY;
    // Positive finite E4M3FN codes are monotonic from 0x00 through 0x7e.
    // Resolve exact midpoints to an even significand, matching CUDA RNE.
    for code in 0u8..=0x7e {
        let error = (fp8_e4m3_decode(code) - target).abs();
        if error < best_error || (error == best_error && code & 1 == 0 && best & 1 != 0) {
            best = code;
            best_error = error;
        }
    }
    sign | best
}

pub(crate) fn quantize_scale(values: &[f32], protected: &[usize]) -> Result<u16, String> {
    let mut maximum = 0.0f32;
    for (dimension, &value) in values.iter().enumerate() {
        if !value.is_finite() {
            return Err("K8V4-H128-S8 input contains a non-finite value".into());
        }
        if !protected.contains(&dimension) {
            maximum = maximum.max(value.abs());
        }
    }
    Ok(if maximum == 0.0 {
        0
    } else {
        f16::from_f32(maximum / 7.0)
    })
}

pub(crate) fn quantize_key_scale(values: &[f32]) -> Result<u16, String> {
    let mut maximum = 0.0f32;
    for &value in values {
        if !value.is_finite() {
            return Err("K8V4-H128-S8 input contains a non-finite value".into());
        }
        maximum = maximum.max(value.abs());
    }
    Ok(if maximum == 0.0 {
        0
    } else {
        f16::from_f32(maximum / 127.0)
    })
}

pub(crate) fn quantize(value: f32, scale: f32, limit: f32) -> i8 {
    if scale == 0.0 {
        0
    } else {
        (value / scale).round_ties_even().clamp(-limit, limit) as i8
    }
}

pub(crate) fn unpack_nibble(value: u8) -> i8 {
    ((value ^ 8) as i8) - 8
}

pub(crate) fn select_protected(values: &[f32]) -> [usize; PROTECTED_VALUES] {
    let mut selected = [usize::MAX; PROTECTED_VALUES];
    for pair in 0..HEAD_DIM / 2 {
        let low = pair * 2;
        let high = low + 1;
        let dimension = if values[high].abs() > values[low].abs() {
            high
        } else {
            low
        };
        let magnitude = values[dimension].abs();
        let mut insertion = PROTECTED_VALUES;
        for (rank, &current) in selected.iter().enumerate() {
            if current == usize::MAX
                || magnitude > values[current].abs()
                || (magnitude == values[current].abs() && dimension < current)
            {
                insertion = rank;
                break;
            }
        }
        if insertion < PROTECTED_VALUES {
            for rank in (insertion + 1..PROTECTED_VALUES).rev() {
                selected[rank] = selected[rank - 1];
            }
            selected[insertion] = dimension;
        }
    }
    selected.sort_unstable_by_key(|dimension| dimension / 2);
    selected
}

fn validate_input(input: &[u16], tokens: usize, kv_heads: usize) -> Result<(), String> {
    let expected = tokens
        .checked_mul(kv_heads)
        .and_then(|value| value.checked_mul(HEAD_DIM * 2))
        .ok_or("K8V4-H128-S8 input size overflow")?;
    if input.len() != expected {
        return Err(format!(
            "K8V4-H128-S8 input has {} BF16 values, expected {expected}",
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
            let mut pair_mask = 0u64;
            for &dimension in &protected {
                pair_mask |= 1u64 << (dimension / 2);
            }
            page[protected_payload..protected_payload + 8]
                .copy_from_slice(&pair_mask.to_le_bytes());
            for (rank, &dimension) in protected.iter().enumerate() {
                page[protected_payload + 8 + rank] = fp8_e4m3_encode(value[dimension]);
            }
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

fn protected_value(page: &[u8], offset: usize, dimension: usize) -> Result<f32, String> {
    let payload = PROTECTED_PAYLOAD_OFFSET + offset * PROTECTED_BYTES_PER_ROW;
    let pair_mask = u64::from_le_bytes(page[payload..payload + 8].try_into().unwrap());
    let pair = dimension / 2;
    let pair_bit = 1u64 << pair;
    if pair_mask & pair_bit == 0 {
        return Err(format!(
            "K8V4-H128-S8 escape at dimension {dimension} has no protected pair"
        ));
    }
    let rank = (pair_mask & (pair_bit - 1)).count_ones() as usize;
    let value = fp8_e4m3_decode(page[payload + 8 + rank]);
    value
        .is_finite()
        .then_some(value)
        .ok_or_else(|| "K8V4-H128-S8 protected value is NaN".into())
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
        .ok_or("K8V4-H128-S8 page size overflow")?;
    if pages.len() != expected {
        return Err(format!(
            "K8V4-H128-S8 page buffer has {} bytes, expected {expected}",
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
                    protected_value(page, offset, dimension)?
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
    fn layout_matches_the_g16_fallback_footprint() {
        assert_eq!(FORMAT_VERSION, 8);
        assert_eq!(LOGICAL_SLOT_BYTES, 212);
        assert_eq!(PAGE_BYTES, 3392);
        assert_eq!(PAGE_BYTES % PAGE_ALIGNMENT, 0);
        assert_eq!(512.0 / LOGICAL_SLOT_BYTES as f32, 2.415_094_4);
    }

    #[test]
    fn e4m3fn_known_values_and_saturation_round_trip() {
        for (value, bits) in [
            (0.0, 0x00),
            (1.0, 0x38),
            (-1.0, 0xb8),
            (448.0, 0x7e),
            (500.0, 0x7e),
        ] {
            assert_eq!(fp8_e4m3_encode(value), bits);
            assert_eq!(fp8_e4m3_decode(bits), value.clamp(-448.0, 448.0));
        }
    }

    #[test]
    fn serving_rows_mark_and_restore_the_eight_largest_values() {
        let mut input = vec![f16::to_bf16(0.0); HEAD_DIM * 2];
        for dimension in 0..HEAD_DIM {
            input[dimension] = f16::to_bf16((dimension as f32 - 64.0) / 11.0);
            input[HEAD_DIM + dimension] = f16::to_bf16(dimension as f32);
        }
        let pages = encode_serving_pages_bf16(&input, 1, 1).unwrap();
        let metadata =
            &pages[PROTECTED_PAYLOAD_OFFSET..PROTECTED_PAYLOAD_OFFSET + PROTECTED_BYTES_PER_ROW];
        let pair_mask = u64::from_le_bytes(metadata[..8].try_into().unwrap());
        assert_eq!(pair_mask, 0xffu64 << 56);
        for dimension in (113u8..128).step_by(2) {
            let packed = pages[VALUE_PAYLOAD_OFFSET + usize::from(dimension) / 2];
            let nibble = if dimension & 1 == 0 {
                packed & 15
            } else {
                packed >> 4
            };
            assert_eq!(unpack_nibble(nibble), PROTECTED_ESCAPE);
        }
        let decoded = materialize_serving_f32(&pages, 1, 1).unwrap();
        for dimension in (113..128).step_by(2) {
            let expected = fp8_e4m3_decode(fp8_e4m3_encode(dimension as f32));
            assert_eq!(decoded[HEAD_DIM + dimension], expected);
        }
    }

    #[test]
    fn partial_pages_leave_payload_and_trailer_zero_filled() {
        let input = vec![f16::to_bf16(1.0); 17 * HEAD_DIM * 2];
        let pages = encode_pages_bf16(&input, 17, 1).unwrap();
        assert_eq!(pages.len(), PAGE_BYTES * 2);
        let second = &pages[PAGE_BYTES..];
        assert!(
            second[KEY_PAYLOAD_OFFSET + KEY_BYTES_PER_ROW..VALUE_PAYLOAD_OFFSET]
                .iter()
                .all(|&byte| byte == 0)
        );
        assert!(
            second[VALUE_PAYLOAD_OFFSET + VALUE_BYTES_PER_ROW..PROTECTED_PAYLOAD_OFFSET]
                .iter()
                .all(|&byte| byte == 0)
        );
        assert!(second[PROTECTED_PAYLOAD_OFFSET + PROTECTED_BYTES_PER_ROW..]
            .iter()
            .all(|&byte| byte == 0));
    }
}
