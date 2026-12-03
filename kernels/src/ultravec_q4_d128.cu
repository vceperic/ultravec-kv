#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <mma.h>
#include <stdint.h>

// Integer-record attention kernels for d=128. The K8V4 page family (formats v3
// to v8 and v10, kernels/ABI.md) keeps INT8 keys and four-bit values. This file also
// holds the format-v2 symmetric INT4 page: one fp16 scale per d=128 row,
// sixteen-token pages, payload bytes lane-interleaved [K-pair | V-pair] so each
// 16-lane attention group fetches eight K and eight V coordinates in one aligned
// 64-bit load per lane. Its split reductions are shared by the K8V4 pages; this
// release builds no format-v2 profile (kernels/build.py).
constexpr int UV_Q4_HEAD_DIM = 128;
constexpr int UV_Q4_PAGE_TOKENS = 16;
constexpr int UV_Q4_K_SCALE_OFFSET = 0;
constexpr int UV_Q4_V_SCALE_OFFSET = 32;
constexpr int UV_Q4_PAYLOAD_OFFSET = 64;
constexpr int UV_Q4_ROW_PAYLOAD_BYTES = 128;
constexpr int UV_Q4_PAGE_BYTES = 2112;
#ifndef UV_K8V4_VALUE_GROUP_SIZE
#define UV_K8V4_VALUE_GROUP_SIZE 128
#endif
#ifndef UV_K8V4_H128
#define UV_K8V4_H128 0
#endif
#ifndef UV_K8V4_H128_SIGNED
#define UV_K8V4_H128_SIGNED 0
#endif
#ifndef UV_K8V4_SPARSE8_FP8
#define UV_K8V4_SPARSE8_FP8 0
#endif
#ifndef UV_K8V4_SPARSE8_I5F8
#define UV_K8V4_SPARSE8_I5F8 0
#endif
#define UV_K8V4_SPARSE8 (UV_K8V4_SPARSE8_FP8 || UV_K8V4_SPARSE8_I5F8)
static_assert(UV_K8V4_VALUE_GROUP_SIZE == 16 ||
                  UV_K8V4_VALUE_GROUP_SIZE == 128,
              "K8V4 value groups must be 16 or 128 dimensions");
static_assert(UV_K8V4_H128 == 0 || UV_K8V4_H128 == 1,
              "K8V4 H128 switch must be zero or one");
static_assert(UV_K8V4_H128_SIGNED == 0 || UV_K8V4_H128_SIGNED == 1,
              "K8V4 signed-H128 switch must be zero or one");
static_assert(!UV_K8V4_H128_SIGNED || UV_K8V4_H128,
              "signed-H128 requires the H128 transform");
static_assert(UV_K8V4_SPARSE8_FP8 == 0 || UV_K8V4_SPARSE8_FP8 == 1,
              "sparse8-FP8 switch must be zero or one");
static_assert(UV_K8V4_SPARSE8_I5F8 == 0 || UV_K8V4_SPARSE8_I5F8 == 1,
              "sparse8-I5F8 switch must be zero or one");
static_assert(!(UV_K8V4_SPARSE8_FP8 && UV_K8V4_SPARSE8_I5F8),
              "sparse rescue formats are mutually exclusive");
static_assert(!UV_K8V4_SPARSE8 ||
                  (UV_K8V4_H128 && UV_K8V4_VALUE_GROUP_SIZE == 128),
              "sparse8 rescue requires H128 and one dense value scale");
constexpr int UV_K8V4_VALUE_GROUPS =
    UV_Q4_HEAD_DIM / UV_K8V4_VALUE_GROUP_SIZE;
constexpr int UV_K8V4_VALUE_SCALE_STRIDE = UV_K8V4_VALUE_GROUPS * 2;
constexpr int UV_K8V4_VALUE_SCALE_OFFSET = 32;
// Keep both tensor payload planes on a 64-byte offset within the page; every page
// except the 3,232-byte I5 page (32-byte aligned) is a multiple of 64 bytes. The
// G16 format therefore has a 32-byte hole between its scale plane and keys.
constexpr int UV_K8V4_KEY_PAYLOAD_OFFSET =
    ((UV_K8V4_VALUE_SCALE_OFFSET +
      UV_Q4_PAGE_TOKENS * UV_K8V4_VALUE_SCALE_STRIDE + 63) /
     64) * 64;
constexpr int UV_K8V4_VALUE_PAYLOAD_OFFSET =
    UV_K8V4_KEY_PAYLOAD_OFFSET + UV_Q4_PAGE_TOKENS * UV_Q4_HEAD_DIM;
constexpr int UV_K8V4_PROTECTED_VALUES = 8;
constexpr int UV_K8V4_PROTECTED_ROW_BYTES =
    UV_K8V4_SPARSE8_FP8 ? UV_K8V4_PROTECTED_VALUES * 2
                        : UV_K8V4_SPARSE8_I5F8 ? 6 : 0;
constexpr int UV_K8V4_PROTECTED_RECORD_WORDS =
    (UV_K8V4_PROTECTED_ROW_BYTES + 1) / 2;
constexpr int UV_K8V4_PROTECTED_PAYLOAD_OFFSET =
    UV_K8V4_VALUE_PAYLOAD_OFFSET +
    UV_Q4_PAGE_TOKENS * (UV_Q4_HEAD_DIM / 2);
constexpr int UV_K8V4_PAGE_BYTES =
    UV_K8V4_PROTECTED_PAYLOAD_OFFSET +
    UV_Q4_PAGE_TOKENS * UV_K8V4_PROTECTED_ROW_BYTES;
#ifndef UV_Q4_SPLITS
#define UV_Q4_SPLITS 16
#endif

__device__ __forceinline__ float uv_bits_float(uint32_t bits) {
  return __uint_as_float(bits);
}

__device__ __forceinline__ float uv_bf16_to_f32(uint16_t value) {
  return uv_bits_float(static_cast<uint32_t>(value) << 16);
}

__device__ __forceinline__ uint16_t uv_f32_to_bf16(float value) {
  const uint32_t bits = __float_as_uint(value);
  const uint32_t rounded = bits + 0x7fffu + ((bits >> 16) & 1u);
  return static_cast<uint16_t>(rounded >> 16);
}

__device__ __forceinline__ uint16_t uv_f32_to_f16(float value) {
  const uint32_t bits = __float_as_uint(value);
  const uint16_t sign = static_cast<uint16_t>((bits >> 16) & 0x8000u);
  const int exponent = static_cast<int>((bits >> 23) & 0xffu);
  const uint32_t mantissa = bits & 0x7fffffu;
  if (exponent == 0xff) {
    return mantissa == 0 ? static_cast<uint16_t>(sign | 0x7c00u)
                         : static_cast<uint16_t>(sign | 0x7e00u);
  }
  const int half_exp = exponent - 127 + 15;
  if (half_exp >= 31) return static_cast<uint16_t>(sign | 0x7c00u);
  if (half_exp <= 0) {
    if (half_exp < -10) return sign;
    const uint32_t significand = mantissa | 0x800000u;
    const uint32_t shift = static_cast<uint32_t>(14 - half_exp);
    uint16_t half_mant = static_cast<uint16_t>(significand >> shift);
    const uint32_t remainder = significand & ((1u << shift) - 1u);
    const uint32_t halfway = 1u << (shift - 1u);
    if (remainder > halfway || (remainder == halfway && (half_mant & 1u))) {
      half_mant = static_cast<uint16_t>(half_mant + 1u);
    }
    return static_cast<uint16_t>(sign | half_mant);
  }
  uint16_t half_exp_bits = static_cast<uint16_t>(half_exp << 10);
  uint16_t half_mant = static_cast<uint16_t>(mantissa >> 13);
  const uint32_t remainder = mantissa & 0x1fffu;
  if (remainder > 0x1000u || (remainder == 0x1000u && (half_mant & 1u))) {
    half_mant = static_cast<uint16_t>(half_mant + 1u);
    if (half_mant == 0x400u) {
      half_mant = 0;
      half_exp_bits = static_cast<uint16_t>(half_exp_bits + 0x400u);
      if (half_exp_bits >= 0x7c00u) return static_cast<uint16_t>(sign | 0x7c00u);
    }
  }
  return static_cast<uint16_t>(sign | half_exp_bits | half_mant);
}

__device__ __forceinline__ float uv_f16_to_f32(uint16_t value) {
  const uint32_t sign = static_cast<uint32_t>(value & 0x8000u) << 16;
  const uint32_t exponent = (value >> 10) & 0x1fu;
  uint32_t mantissa = value & 0x03ffu;
  uint32_t bits;
  if (exponent == 0 && mantissa == 0) {
    bits = sign;
  } else if (exponent == 0) {
    int exp = -14;
    while ((mantissa & 0x400u) == 0) {
      mantissa <<= 1;
      --exp;
    }
    mantissa &= 0x3ffu;
    bits = sign | (static_cast<uint32_t>(exp + 127) << 23) | (mantissa << 13);
  } else if (exponent == 0x1f) {
    bits = sign | 0x7f800000u | (mantissa << 13);
  } else {
    bits = sign | ((exponent + 112u) << 23) | (mantissa << 13);
  }
  return uv_bits_float(bits);
}

__device__ __forceinline__ uint8_t uv_f32_to_fp8_e4m3(float value) {
  const __nv_fp8_e4m3 encoded(value);
  return encoded.__x;
}

__device__ __forceinline__ float uv_fp8_e4m3_to_f32(uint8_t value) {
  const uint32_t sign = static_cast<uint32_t>(value & 0x80u) << 24;
  const uint32_t magnitude = value & 0x7fu;
  const uint32_t exponent = magnitude >> 3;
  const uint32_t mantissa = magnitude & 7u;
  if (exponent == 0) {
    const float decoded = static_cast<float>(mantissa) * 0x1.0p-9f;
    return value & 0x80u ? -decoded : decoded;
  }
  // The encoder saturates finite input at 0x7e, so the E4M3FN NaN code 0x7f
  // cannot occur in a valid page.
  return uv_bits_float(sign | ((exponent + 120u) << 23) | (mantissa << 20));
}

__device__ __forceinline__ uint8_t uv_f32_to_fp8_e4m3_ceil_positive(
    float value) {
  uint8_t encoded = uv_f32_to_fp8_e4m3(value);
  if (uv_fp8_e4m3_to_f32(encoded) < value && encoded < 0x7eu) ++encoded;
  return encoded;
}

__device__ __forceinline__ float uv_k8v4_value_scale(
    const uint8_t *page, int offset, int dimension) {
  const int group = dimension / UV_K8V4_VALUE_GROUP_SIZE;
  return uv_f16_to_f32(*reinterpret_cast<const uint16_t *>(
      page + UV_K8V4_VALUE_SCALE_OFFSET +
      offset * UV_K8V4_VALUE_SCALE_STRIDE + group * 2));
}

__device__ __forceinline__ int uv_q4_quantize(float value, float scale) {
  if (scale == 0.0f) return 0;
  return max(-7, min(7, __float2int_rn(value / scale)));
}

__device__ __forceinline__ int uv_q8_quantize(float value, float scale) {
  if (scale == 0.0f) return 0;
  return max(-127, min(127, __float2int_rn(value / scale)));
}

__device__ __forceinline__ uint8_t uv_q4_pack(float low, float high,
                                               float scale) {
  const int q0 = uv_q4_quantize(low, scale);
  const int q1 = uv_q4_quantize(high, scale);
  return static_cast<uint8_t>((q0 & 15) | ((q1 & 15) << 4));
}

__device__ __forceinline__ int uv_q4_unpack(uint8_t value) {
  return static_cast<int>(static_cast<int8_t>((value ^ 8u) - 8u));
}

__device__ __forceinline__ uint64_t uv_k8v4_implicit_pair_mask(
    const uint8_t *packed_values) {
  uint64_t mask = 0ull;
#pragma unroll 1
  for (int pair = 0; pair < UV_Q4_HEAD_DIM / 2; ++pair) {
    const uint8_t packed = packed_values[pair];
    if ((packed & 15u) == 8u || (packed >> 4) == 8u) {
      mask |= 1ull << pair;
    }
  }
  return mask;
}

__device__ __forceinline__ float uv_k8v4_dequantize_value_records(
    const uint16_t *records, const uint8_t *packed_values,
    uint64_t implicit_pair_mask, int dimension, int code, float scale) {
#if UV_K8V4_SPARSE8_FP8
  if (code == -8) {
    const uint64_t pair_mask =
        *reinterpret_cast<const uint64_t *>(records);
    const uint64_t pair_bit = 1ull << (dimension >> 1);
    const int rank = __popcll(pair_mask & (pair_bit - 1ull));
    const uint8_t value =
        reinterpret_cast<const uint8_t *>(records)[8 + rank];
    return uv_fp8_e4m3_to_f32(value);
  }
#elif UV_K8V4_SPARSE8_I5F8
  if (code == -8) {
    const uint64_t pair_mask = implicit_pair_mask != 0ull
        ? implicit_pair_mask : uv_k8v4_implicit_pair_mask(packed_values);
    const uint64_t pair_bit = 1ull << (dimension >> 1);
    const int rank = __popcll(pair_mask & (pair_bit - 1ull));
    const uint8_t *payload = reinterpret_cast<const uint8_t *>(records);
    uint64_t packed_codes = 0ull;
#pragma unroll
    for (int byte = 0; byte < 5; ++byte) {
      packed_codes |= static_cast<uint64_t>(payload[1 + byte]) << (byte * 8);
    }
    const int bits = static_cast<int>((packed_codes >> (rank * 5)) & 31ull);
    const int rescue_code = (bits ^ 16) - 16;
    return static_cast<float>(rescue_code) * uv_fp8_e4m3_to_f32(payload[0]);
  }
#endif
  return static_cast<float>(code) * scale;
}

__device__ __forceinline__ void uv_k8v4_load_protected_words(
    const uint8_t *page, int offset, int lane, uint32_t (&words)[2]) {
#if UV_K8V4_SPARSE8_FP8
  const uint32_t owned = lane < 2
      ? reinterpret_cast<const uint32_t *>(
            page + UV_K8V4_PROTECTED_PAYLOAD_OFFSET +
            offset * UV_K8V4_PROTECTED_ROW_BYTES)[lane]
      : 0u;
#pragma unroll
  for (int word = 0; word < 2; ++word) {
    words[word] = __shfl_sync(0xffffffffu, owned, word);
  }
#else
#pragma unroll
  for (int word = 0; word < 2; ++word) words[word] = 0u;
#endif
}

__device__ __forceinline__ float uv_k8v4_dequantize_value_words(
    const uint8_t *page, int offset, const uint32_t (&words)[2],
    int dimension, int code, float scale) {
#if UV_K8V4_SPARSE8_FP8
  if (code == -8) {
    const uint64_t pair_mask = static_cast<uint64_t>(words[0]) |
                               (static_cast<uint64_t>(words[1]) << 32);
    const uint64_t pair_bit = 1ull << (dimension >> 1);
    const int rank = __popcll(pair_mask & (pair_bit - 1ull));
    const uint8_t value = page[UV_K8V4_PROTECTED_PAYLOAD_OFFSET +
                               offset * UV_K8V4_PROTECTED_ROW_BYTES +
                               8 + rank];
    return uv_fp8_e4m3_to_f32(value);
  }
#elif UV_K8V4_SPARSE8_I5F8
  if (code == -8) {
    const uint16_t *records = reinterpret_cast<const uint16_t *>(
        page + UV_K8V4_PROTECTED_PAYLOAD_OFFSET +
        offset * UV_K8V4_PROTECTED_ROW_BYTES);
    const uint8_t *packed_values =
        page + UV_K8V4_VALUE_PAYLOAD_OFFSET + offset * 64;
    return uv_k8v4_dequantize_value_records(
        records, packed_values, 0ull, dimension, code, scale);
  }
#endif
  return static_cast<float>(code) * scale;
}

__device__ __forceinline__ float2 uv_k8v4_dequantize_value_pair_words(
    const uint8_t *page, int offset, const uint32_t (&words)[2],
    int pair, uint8_t packed, float scale) {
  const int code0 = uv_q4_unpack(packed & 15u);
  const int code1 = uv_q4_unpack(packed >> 4);
  float2 values = make_float2(
      static_cast<float>(code0) * scale,
      static_cast<float>(code1) * scale);
#if UV_K8V4_SPARSE8_FP8
  const uint64_t pair_mask = static_cast<uint64_t>(words[0]) |
                             (static_cast<uint64_t>(words[1]) << 32);
  const uint64_t pair_bit = 1ull << pair;
  if ((pair_mask & pair_bit) != 0) {
    const int rank = __popcll(pair_mask & (pair_bit - 1ull));
    const uint8_t value = page[UV_K8V4_PROTECTED_PAYLOAD_OFFSET +
                               offset * UV_K8V4_PROTECTED_ROW_BYTES +
                               8 + rank];
    const float protected_value = uv_fp8_e4m3_to_f32(value);
    if (code0 == -8) {
      values.x = protected_value;
    } else {
      values.y = protected_value;
    }
  }
#elif UV_K8V4_SPARSE8_I5F8
  if (code0 == -8 || code1 == -8) {
    const uint16_t *records = reinterpret_cast<const uint16_t *>(
        page + UV_K8V4_PROTECTED_PAYLOAD_OFFSET +
        offset * UV_K8V4_PROTECTED_ROW_BYTES);
    const uint8_t *packed_values =
        page + UV_K8V4_VALUE_PAYLOAD_OFFSET + offset * 64;
    values.x = uv_k8v4_dequantize_value_records(
        records, packed_values, 0ull, pair * 2, code0, scale);
    values.y = uv_k8v4_dequantize_value_records(
        records, packed_values, 0ull, pair * 2 + 1, code1, scale);
  }
#endif
  return values;
}

__device__ __forceinline__ float uv_k8v4_dequantize_value(
    const uint8_t *page, int offset, int dimension, int code, float scale) {
#if UV_K8V4_SPARSE8
  const uint16_t *records = reinterpret_cast<const uint16_t *>(
      page + UV_K8V4_PROTECTED_PAYLOAD_OFFSET +
      offset * UV_K8V4_PROTECTED_ROW_BYTES);
  const uint8_t *packed_values =
      page + UV_K8V4_VALUE_PAYLOAD_OFFSET + offset * 64;
  return uv_k8v4_dequantize_value_records(
      records, packed_values, 0ull, dimension, code, scale);
#else
  return static_cast<float>(code) * scale;
#endif
}

__device__ __forceinline__ uint16_t uv_q4_tile_bf16(
    const uint8_t *packed_values, int token, int dimension, float scale) {
  const uint8_t packed =
      packed_values[token * (UV_Q4_HEAD_DIM / 2) + (dimension >> 1)];
  const uint8_t nibble = static_cast<uint8_t>(
      packed >> ((dimension & 1) * 4)) & 15u;
  return uv_f32_to_bf16(static_cast<float>(uv_q4_unpack(nibble)) * scale);
}

__device__ __forceinline__ uint16_t uv_k8v4_tile_bf16(
    const uint8_t *packed_values, const uint16_t *protected_records,
    const uint16_t *decoded_i5_rescues,
    const uint64_t *implicit_pair_masks, int token, int dimension, float scale) {
  const uint8_t packed =
      packed_values[token * (UV_Q4_HEAD_DIM / 2) + (dimension >> 1)];
  const uint8_t nibble = static_cast<uint8_t>(
      packed >> ((dimension & 1) * 4)) & 15u;
  const int code = uv_q4_unpack(nibble);
#if UV_K8V4_SPARSE8_I5F8
  if (code == -8) {
    const uint64_t pair_bit = 1ull << (dimension >> 1);
    const int rank = __popcll(
        implicit_pair_masks[token] & (pair_bit - 1ull));
    return decoded_i5_rescues[token * UV_K8V4_PROTECTED_VALUES + rank];
  }
  return uv_f32_to_bf16(static_cast<float>(code) * scale);
#else
  return uv_f32_to_bf16(uv_k8v4_dequantize_value_records(
      protected_records + token * UV_K8V4_PROTECTED_RECORD_WORDS,
      packed_values + token * (UV_Q4_HEAD_DIM / 2),
      UV_K8V4_SPARSE8_I5F8 ? implicit_pair_masks[token] : 0ull,
      dimension, code, scale));
#endif
}

__device__ __forceinline__ float uv_warp_max(float value) {
#pragma unroll
  for (int delta = 16; delta > 0; delta >>= 1) {
    value = fmaxf(value, __shfl_down_sync(0xffffffffu, value, delta));
  }
  return value;
}

__device__ __forceinline__ float uv_subgroup_max_8(float value) {
  const int warp_lane = static_cast<int>(threadIdx.x) & 31;
  const unsigned mask = 0xffu << ((warp_lane >> 3) * 8);
#pragma unroll
  for (int delta = 4; delta > 0; delta >>= 1) {
    value = fmaxf(value, __shfl_xor_sync(mask, value, delta, 8));
  }
  return value;
}

__device__ __forceinline__ float uv_subgroup_sum_16(float value) {
  const int warp_lane = static_cast<int>(threadIdx.x) & 31;
  const unsigned mask = warp_lane < 16 ? 0x0000ffffu : 0xffff0000u;
#pragma unroll
  for (int delta = 8; delta > 0; delta >>= 1) {
    value += __shfl_xor_sync(mask, value, delta, 16);
  }
  return value;
}

__device__ __forceinline__ float uv_warp_sum(float value) {
#pragma unroll
  for (int delta = 16; delta > 0; delta >>= 1) {
    value += __shfl_xor_sync(0xffffffffu, value, delta);
  }
  return value;
}

#if UV_K8V4_H128
// One 64-thread group owns one d=128 row. Each stage maps the 64 lanes to the
// 64 independent butterflies, so the helper is also valid for four concurrent
// rows in a 256-thread materialization CTA. H128 is normalized, symmetric, and
// involutory. Signed-H128 v7 composes H with a fixed Rademacher diagonal,
// which requires distinct forward (H D) and inverse (D H) entry points.
__device__ __forceinline__ float uv_h128_sign(int dimension) {
#if UV_K8V4_H128_SIGNED
  // SplitMix64 seed 65537, selected on disjoint WikiText validation windows.
  const uint32_t word = dimension < 32 ? 0x282d656fu
      : dimension < 64 ? 0x9f755c0eu
      : dimension < 96 ? 0xadc3d279u
      : 0x18d5977fu;
  return ((word >> (dimension & 31)) & 1u) ? -1.0f : 1.0f;
#else
  return 1.0f;
#endif
}

__device__ __forceinline__ void uv_h128_butterfly_pair(
    float &x0, float &x1, float *scratch, int lane) {
  scratch[lane * 2] = x0;
  scratch[lane * 2 + 1] = x1;
  __syncthreads();
#pragma unroll
  for (int stride = 1; stride < UV_Q4_HEAD_DIM; stride <<= 1) {
    const int group = lane / stride;
    const int offset = lane - group * stride;
    const int left = group * stride * 2 + offset;
    const int right = left + stride;
    const float a = scratch[left];
    const float b = scratch[right];
    scratch[left] = a + b;
    scratch[right] = a - b;
    __syncthreads();
  }
  constexpr float kNormalizer = 0.0883883461356163f;
  x0 = scratch[lane * 2] * kNormalizer;
  x1 = scratch[lane * 2 + 1] * kNormalizer;
}

__device__ __forceinline__ void uv_h128_forward_pair(
    float &x0, float &x1, float *scratch, int lane) {
  x0 *= uv_h128_sign(lane * 2);
  x1 *= uv_h128_sign(lane * 2 + 1);
  uv_h128_butterfly_pair(x0, x1, scratch, lane);
}

__device__ __forceinline__ void uv_h128_inverse_pair(
    float &x0, float &x1, float *scratch, int lane) {
  uv_h128_butterfly_pair(x0, x1, scratch, lane);
  x0 *= uv_h128_sign(lane * 2);
  x1 *= uv_h128_sign(lane * 2 + 1);
}
#endif

__device__ void uv_q4_encode_row(const float k0, const float k1,
                                 const float v0, const float v1,
                                 uint8_t *page, int offset) {
  const int lane = static_cast<int>(threadIdx.x);
  __shared__ float warp_maxima[4];
  __shared__ float scales[2];
  __shared__ uint16_t scale_bits[2];
  float key_maximum = uv_warp_max(fmaxf(fabsf(k0), fabsf(k1)));
  float value_maximum = uv_warp_max(fmaxf(fabsf(v0), fabsf(v1)));
  if ((lane & 31) == 0) {
    warp_maxima[(lane >> 5) * 2] = key_maximum;
    warp_maxima[(lane >> 5) * 2 + 1] = value_maximum;
  }
  __syncthreads();
  if (lane == 0) {
    const float key_max = fmaxf(warp_maxima[0], warp_maxima[2]);
    const float value_max = fmaxf(warp_maxima[1], warp_maxima[3]);
    scale_bits[0] = key_max == 0.0f ? 0 : uv_f32_to_f16(key_max / 7.0f);
    scale_bits[1] = value_max == 0.0f ? 0 : uv_f32_to_f16(value_max / 7.0f);
    scales[0] = uv_f16_to_f32(scale_bits[0]);
    scales[1] = uv_f16_to_f32(scale_bits[1]);
    *reinterpret_cast<uint16_t *>(page + UV_Q4_K_SCALE_OFFSET + offset * 2) =
        scale_bits[0];
    *reinterpret_cast<uint16_t *>(page + UV_Q4_V_SCALE_OFFSET + offset * 2) =
        scale_bits[1];
  }
  __syncthreads();
  const uint8_t key = uv_q4_pack(k0, k1, scales[0]);
  const uint8_t value = uv_q4_pack(v0, v1, scales[1]);
  uint8_t *payload = page + UV_Q4_PAYLOAD_OFFSET +
                     offset * UV_Q4_ROW_PAYLOAD_BYTES + lane * 2;
  *reinterpret_cast<uint16_t *>(payload) =
      static_cast<uint16_t>(key) | (static_cast<uint16_t>(value) << 8);
}

// Asymmetric K8V4 row: keys keep INT8 precision while values use
// signed INT4. G128 uses one value scale per row; G16 uses eight scales and
// expands the aligned page from 49 to 53 64-byte sectors.
__device__ void uv_k8v4_encode_row(const float k0, const float k1,
                                   const float v0, const float v1,
                                   uint8_t *page, int offset) {
  const int lane = static_cast<int>(threadIdx.x);
  float key0 = k0;
  float key1 = k1;
#if UV_K8V4_H128
  __shared__ float h128_key[UV_Q4_HEAD_DIM];
  uv_h128_forward_pair(key0, key1, h128_key, lane);
#endif
  __shared__ float key_warp_maxima[2];
  __shared__ float value_warp_maxima[2];
  __shared__ float key_scale;
  __shared__ float value_scales[UV_K8V4_VALUE_GROUPS];
#if UV_K8V4_SPARSE8
  __shared__ float value_row[UV_Q4_HEAD_DIM];
  __shared__ uint8_t protected_indices[UV_K8V4_PROTECTED_VALUES];
  value_row[lane * 2] = v0;
  value_row[lane * 2 + 1] = v1;
#endif
  float key_maximum = uv_warp_max(fmaxf(fabsf(key0), fabsf(key1)));
  float value_maximum = uv_warp_max(fmaxf(fabsf(v0), fabsf(v1)));
  if ((lane & 31) == 0) {
    key_warp_maxima[lane >> 5] = key_maximum;
    value_warp_maxima[lane >> 5] = value_maximum;
  }
  __syncthreads();
  if (lane == 0) {
    const float key_max = fmaxf(key_warp_maxima[0], key_warp_maxima[1]);
    const uint16_t scale_bits =
        key_max == 0.0f ? 0 : uv_f32_to_f16(key_max / 127.0f);
    key_scale = uv_f16_to_f32(scale_bits);
    *reinterpret_cast<uint16_t *>(page + UV_Q4_K_SCALE_OFFSET + offset * 2) =
        scale_bits;
  }
  if constexpr (UV_K8V4_VALUE_GROUP_SIZE == 128) {
    if (lane == 0) {
#if UV_K8V4_SPARSE8
      float protected_magnitude[UV_K8V4_PROTECTED_VALUES];
#pragma unroll
      for (int rank = 0; rank < UV_K8V4_PROTECTED_VALUES; ++rank) {
        protected_magnitude[rank] = -1.0f;
        protected_indices[rank] = 0xffu;
      }
#pragma unroll 1
      for (int pair = 0; pair < UV_Q4_HEAD_DIM / 2; ++pair) {
        const int low = pair * 2;
        const int high = low + 1;
        const int dimension = fabsf(value_row[high]) > fabsf(value_row[low])
                                  ? high : low;
        const float magnitude = fabsf(value_row[dimension]);
        int insertion = UV_K8V4_PROTECTED_VALUES;
#pragma unroll
        for (int rank = 0; rank < UV_K8V4_PROTECTED_VALUES; ++rank) {
          if (magnitude > protected_magnitude[rank] ||
              (magnitude == protected_magnitude[rank] &&
               dimension < protected_indices[rank])) {
            insertion = rank;
            break;
          }
        }
        if (insertion < UV_K8V4_PROTECTED_VALUES) {
#pragma unroll
          for (int rank = UV_K8V4_PROTECTED_VALUES - 1; rank > 0; --rank) {
            if (rank > insertion) {
              protected_magnitude[rank] = protected_magnitude[rank - 1];
              protected_indices[rank] = protected_indices[rank - 1];
            }
          }
          protected_magnitude[insertion] = magnitude;
          protected_indices[insertion] = static_cast<uint8_t>(dimension);
        }
      }
      // Metadata values follow pair order, so a decoder's lookup rank is the
      // popcount of the pair mask below the pair (stored in the S8 trailer,
      // rebuilt from the escape nibbles for I5).
#pragma unroll
      for (int right = 1; right < UV_K8V4_PROTECTED_VALUES; ++right) {
        const uint8_t value = protected_indices[right];
        int left = right - 1;
        while (left >= 0 &&
               (protected_indices[left] >> 1) > (value >> 1)) {
          protected_indices[left + 1] = protected_indices[left];
          --left;
        }
        protected_indices[left + 1] = value;
      }
      float value_max = 0.0f;
#pragma unroll 1
      for (int dimension = 0; dimension < UV_Q4_HEAD_DIM; ++dimension) {
        bool is_protected = false;
#pragma unroll
        for (int rank = 0; rank < UV_K8V4_PROTECTED_VALUES; ++rank) {
          is_protected |= protected_indices[rank] == dimension;
        }
        if (!is_protected) value_max = fmaxf(value_max, fabsf(value_row[dimension]));
      }
      uint8_t *metadata = page + UV_K8V4_PROTECTED_PAYLOAD_OFFSET +
                          offset * UV_K8V4_PROTECTED_ROW_BYTES;
#if UV_K8V4_SPARSE8_FP8
      uint64_t pair_mask = 0ull;
#pragma unroll
      for (int rank = 0; rank < UV_K8V4_PROTECTED_VALUES; ++rank) {
        const int dimension = protected_indices[rank];
        pair_mask |= 1ull << (dimension >> 1);
        metadata[8 + rank] = uv_f32_to_fp8_e4m3(value_row[dimension]);
      }
      *reinterpret_cast<uint64_t *>(metadata) = pair_mask;
#elif UV_K8V4_SPARSE8_I5F8
      float rescue_max = 0.0f;
#pragma unroll
      for (int rank = 0; rank < UV_K8V4_PROTECTED_VALUES; ++rank) {
        rescue_max = fmaxf(
            rescue_max, fabsf(value_row[protected_indices[rank]]));
      }
      const uint8_t rescue_scale_bits =
          uv_f32_to_fp8_e4m3(rescue_max / 15.0f);
      const float rescue_scale = uv_fp8_e4m3_to_f32(rescue_scale_bits);
      uint64_t packed_rescues = 0ull;
#pragma unroll
      for (int rank = 0; rank < UV_K8V4_PROTECTED_VALUES; ++rank) {
        const int dimension = protected_indices[rank];
        const int rescue_code = rescue_scale == 0.0f
            ? 0
            : max(-15, min(15, __float2int_rn(
                value_row[dimension] / rescue_scale)));
        packed_rescues |=
            static_cast<uint64_t>(rescue_code & 31) << (rank * 5);
      }
      metadata[0] = rescue_scale_bits;
#pragma unroll
      for (int byte = 0; byte < 5; ++byte) {
        metadata[1 + byte] =
            static_cast<uint8_t>(packed_rescues >> (byte * 8));
      }
#endif
#else
      const float value_max =
          fmaxf(value_warp_maxima[0], value_warp_maxima[1]);
#endif
      const uint16_t scale_bits =
          value_max == 0.0f ? 0 : uv_f32_to_f16(value_max / 7.0f);
      value_scales[0] = uv_f16_to_f32(scale_bits);
      *reinterpret_cast<uint16_t *>(
          page + UV_K8V4_VALUE_SCALE_OFFSET +
          offset * UV_K8V4_VALUE_SCALE_STRIDE) = scale_bits;
    }
  } else {
    // Eight lanes own one 16-dimensional value group. XOR shuffles keep the
    // reduction inside those lanes and let all eight quantizers reuse the
    // exact fp16-rounded scale written to the page.
    const float group_maximum =
        uv_subgroup_max_8(fmaxf(fabsf(v0), fabsf(v1)));
    if ((lane & 7) == 0) {
      const int group = lane >> 3;
      const uint16_t scale_bits = group_maximum == 0.0f
                                      ? 0
                                      : uv_f32_to_f16(group_maximum / 7.0f);
      value_scales[group] = uv_f16_to_f32(scale_bits);
      *reinterpret_cast<uint16_t *>(
          page + UV_K8V4_VALUE_SCALE_OFFSET +
          offset * UV_K8V4_VALUE_SCALE_STRIDE + group * 2) = scale_bits;
    }
  }
  __syncthreads();
  uint8_t *key_payload = page + UV_K8V4_KEY_PAYLOAD_OFFSET + offset * 128;
  uint8_t *value_payload = page + UV_K8V4_VALUE_PAYLOAD_OFFSET + offset * 64;
  const uint8_t key_code0 =
      static_cast<uint8_t>(uv_q8_quantize(key0, key_scale));
  const uint8_t key_code1 =
      static_cast<uint8_t>(uv_q8_quantize(key1, key_scale));
  *reinterpret_cast<uint16_t *>(key_payload + lane * 2) =
      static_cast<uint16_t>(key_code0) |
      (static_cast<uint16_t>(key_code1) << 8);
#if UV_K8V4_SPARSE8
  bool protect0 = false;
  bool protect1 = false;
#pragma unroll
  for (int rank = 0; rank < UV_K8V4_PROTECTED_VALUES; ++rank) {
    protect0 |= protected_indices[rank] == lane * 2;
    protect1 |= protected_indices[rank] == lane * 2 + 1;
  }
  const float value_scale = value_scales[0];
  const uint8_t value_code0 = protect0
      ? 8u : static_cast<uint8_t>(uv_q4_quantize(v0, value_scale)) & 15u;
  const uint8_t value_code1 = protect1
      ? 8u : static_cast<uint8_t>(uv_q4_quantize(v1, value_scale)) & 15u;
  value_payload[lane] = value_code0 | (value_code1 << 4);
#else
  value_payload[lane] = uv_q4_pack(
      v0, v1, value_scales[(lane * 2) / UV_K8V4_VALUE_GROUP_SIZE]);
#endif
}

__device__ void uv_q8_encode_row(const float x0, const float x1,
                                 int8_t *output, uint16_t *scale_output) {
  const int lane = static_cast<int>(threadIdx.x);
  float transformed0 = x0;
  float transformed1 = x1;
#if UV_K8V4_H128
  __shared__ float h128_query[UV_Q4_HEAD_DIM];
  uv_h128_forward_pair(transformed0, transformed1, h128_query, lane);
#endif
  __shared__ float warp_maxima[2];
  __shared__ float scale;
  float maximum =
      uv_warp_max(fmaxf(fabsf(transformed0), fabsf(transformed1)));
  if ((lane & 31) == 0) warp_maxima[lane >> 5] = maximum;
  __syncthreads();
  if (lane == 0) {
    const float row_maximum = fmaxf(warp_maxima[0], warp_maxima[1]);
    const uint16_t scale_bits =
        row_maximum == 0.0f ? 0 : uv_f32_to_f16(row_maximum / 127.0f);
    *scale_output = scale_bits;
    scale = uv_f16_to_f32(scale_bits);
  }
  __syncthreads();
  const uint8_t low =
      static_cast<uint8_t>(uv_q8_quantize(transformed0, scale));
  const uint8_t high =
      static_cast<uint8_t>(uv_q8_quantize(transformed1, scale));
  *reinterpret_cast<uint16_t *>(output + lane * 2) =
      static_cast<uint16_t>(low) | (static_cast<uint16_t>(high) << 8);
}

extern "C" __global__ void ultravec_q8_encode_query_d128(
    const uint16_t *__restrict__ query_bf16,
    int8_t *__restrict__ query_q8, uint16_t *__restrict__ query_scales,
    int q_heads) {
  const int q_head = static_cast<int>(blockIdx.x);
  const int lane = static_cast<int>(threadIdx.x);
  if (q_head >= q_heads || lane >= 64 || blockDim.x != 64) return;
  const int source = q_head * UV_Q4_HEAD_DIM + lane * 2;
  uv_q8_encode_row(
      uv_bf16_to_f32(query_bf16[source]),
      uv_bf16_to_f32(query_bf16[source + 1]),
      query_q8 + q_head * UV_Q4_HEAD_DIM,
      query_scales + q_head);
}

extern "C" __global__ void ultravec_q4_encode_paged_d128(
    const uint16_t *__restrict__ kv_bf16, uint8_t *__restrict__ cache,
    const int64_t *__restrict__ slot_mapping, int tokens, int kv_heads) {
  const int row = static_cast<int>(blockIdx.x);
  const int lane = static_cast<int>(threadIdx.x);
  if (lane >= 64 || blockDim.x != 64 || row >= tokens * kv_heads) return;
  const int token = row / kv_heads;
  const int kv_head = row - token * kv_heads;
  const int64_t slot = slot_mapping[token];
  if (slot < 0) return;
  const int64_t block = slot / UV_Q4_PAGE_TOKENS;
  const int offset = static_cast<int>(slot - block * UV_Q4_PAGE_TOKENS);
  uint8_t *page = cache + (block * kv_heads + kv_head) * UV_Q4_PAGE_BYTES;
  const uint16_t *source = kv_bf16 +
      (static_cast<int64_t>(token) * kv_heads + kv_head) * 256;
  const int dimension = lane * 2;
  uv_q4_encode_row(
      uv_bf16_to_f32(source[dimension]),
      uv_bf16_to_f32(source[dimension + 1]),
      uv_bf16_to_f32(source[128 + dimension]),
      uv_bf16_to_f32(source[128 + dimension + 1]), page, offset);
}

// Allocation-free store kernels (this format-v2 kernel and the K8V4 store kernel
// below, which the vLLM runtime launches). vLLM exposes K and V as separate [tokens, kv_heads, 128]
// tensors, so joining them on the host would add a graph-visible allocation and
// memory pass.
extern "C" __global__ void ultravec_q4_store_paged_d128(
    const uint16_t *__restrict__ key_bf16,
    const uint16_t *__restrict__ value_bf16,
    uint8_t *__restrict__ cache,
    const int64_t *__restrict__ slot_mapping, int key_token_stride,
    int key_head_stride, int value_token_stride, int value_head_stride,
    int tokens, int kv_heads) {
  const int row = static_cast<int>(blockIdx.x);
  const int lane = static_cast<int>(threadIdx.x);
  if (lane >= 64 || blockDim.x != 64 || row >= tokens * kv_heads) return;
  const int token = row / kv_heads;
  const int kv_head = row - token * kv_heads;
  const int64_t slot = slot_mapping[token];
  if (slot < 0) return;
  const int64_t block = slot / UV_Q4_PAGE_TOKENS;
  const int offset = static_cast<int>(slot - block * UV_Q4_PAGE_TOKENS);
  uint8_t *page = cache + (block * kv_heads + kv_head) * UV_Q4_PAGE_BYTES;
  const int64_t key_source = static_cast<int64_t>(token) * key_token_stride +
                             kv_head * key_head_stride;
  const int64_t value_source =
      static_cast<int64_t>(token) * value_token_stride +
      kv_head * value_head_stride;
  const int dimension = lane * 2;
  uv_q4_encode_row(
      uv_bf16_to_f32(key_bf16[key_source + dimension]),
      uv_bf16_to_f32(key_bf16[key_source + dimension + 1]),
      uv_bf16_to_f32(value_bf16[value_source + dimension]),
      uv_bf16_to_f32(value_bf16[value_source + dimension + 1]), page, offset);
}

extern "C" __global__ void ultravec_q4_decode_paged_d128(
    const uint8_t *__restrict__ cache,
    const int64_t *__restrict__ slot_mapping, float *__restrict__ output,
    int tokens, int kv_heads) {
  const int row = static_cast<int>(blockIdx.x);
  const int lane = static_cast<int>(threadIdx.x);
  if (lane >= 64 || blockDim.x != 64 || row >= tokens * kv_heads) return;
  const int token = row / kv_heads;
  const int kv_head = row - token * kv_heads;
  const int64_t slot = slot_mapping[token];
  if (slot < 0) return;
  const int64_t block = slot / UV_Q4_PAGE_TOKENS;
  const int offset = static_cast<int>(slot - block * UV_Q4_PAGE_TOKENS);
  const uint8_t *page = cache + (block * kv_heads + kv_head) * UV_Q4_PAGE_BYTES;
  const float key_scale = uv_f16_to_f32(*reinterpret_cast<const uint16_t *>(
      page + UV_Q4_K_SCALE_OFFSET + offset * 2));
  const float value_scale = uv_f16_to_f32(*reinterpret_cast<const uint16_t *>(
      page + UV_Q4_V_SCALE_OFFSET + offset * 2));
  const uint16_t packed = *reinterpret_cast<const uint16_t *>(
      page + UV_Q4_PAYLOAD_OFFSET + offset * UV_Q4_ROW_PAYLOAD_BYTES + lane * 2);
  const uint8_t key = static_cast<uint8_t>(packed);
  const uint8_t value = static_cast<uint8_t>(packed >> 8);
  float *destination = output + static_cast<int64_t>(row) * 256;
  const int dimension = lane * 2;
  destination[dimension] = uv_q4_unpack(key & 15u) * key_scale;
  destination[dimension + 1] = uv_q4_unpack(key >> 4) * key_scale;
  destination[128 + dimension] = uv_q4_unpack(value & 15u) * value_scale;
  destination[128 + dimension + 1] = uv_q4_unpack(value >> 4) * value_scale;
}

extern "C" __global__ void ultravec_k8v4_store_paged_d128(
    const uint16_t *__restrict__ key_bf16,
    const uint16_t *__restrict__ value_bf16,
    uint8_t *__restrict__ cache,
    const int64_t *__restrict__ slot_mapping, int key_token_stride,
    int key_head_stride, int value_token_stride, int value_head_stride,
    int tokens, int kv_heads) {
  const int row = static_cast<int>(blockIdx.x);
  const int lane = static_cast<int>(threadIdx.x);
  if (lane >= 64 || blockDim.x != 64 || row >= tokens * kv_heads) return;
  const int token = row / kv_heads;
  const int kv_head = row - token * kv_heads;
  const int64_t slot = slot_mapping[token];
  if (slot < 0) return;
  const int64_t block = slot / UV_Q4_PAGE_TOKENS;
  const int offset = static_cast<int>(slot - block * UV_Q4_PAGE_TOKENS);
  uint8_t *page = cache + (block * kv_heads + kv_head) * UV_K8V4_PAGE_BYTES;
  const int64_t key_source = static_cast<int64_t>(token) * key_token_stride +
                             kv_head * key_head_stride;
  const int64_t value_source =
      static_cast<int64_t>(token) * value_token_stride +
      kv_head * value_head_stride;
  const int dimension = lane * 2;
  uv_k8v4_encode_row(
      uv_bf16_to_f32(key_bf16[key_source + dimension]),
      uv_bf16_to_f32(key_bf16[key_source + dimension + 1]),
      uv_bf16_to_f32(value_bf16[value_source + dimension]),
      uv_bf16_to_f32(value_bf16[value_source + dimension + 1]), page, offset);
}

// Find the common full-page run on device when the caller supplies no prefix
// scalar (an explicit `tensor_twopass_dynamic` without a prefix override; the
// vLLM backend passes the scheduler's own graph-stable value), so a captured
// graph can specialize at replay time without a device-to-host synchronization
// or graph break.
extern "C" __global__ void ultravec_k8v4_detect_shared_prefix_d128(
    const int32_t *__restrict__ block_table,
    const int32_t *__restrict__ seq_lens, int max_blocks, int batch_size,
    int minimum_prefix_tokens, int maximum_tail_tokens,
    int32_t *__restrict__ shared_prefix_tokens) {
  const int tid = static_cast<int>(threadIdx.x);
  if (blockIdx.x != 0 || blockDim.x != 128) return;
  __shared__ int candidate_blocks;
  __shared__ int first_mismatch;
  __shared__ int maximum_tokens;
  if (tid == 0) {
    int minimum_tokens = batch_size > 0 ? seq_lens[0] : 0;
    int local_maximum = minimum_tokens;
    for (int request = 1; request < batch_size; ++request) {
      minimum_tokens = min(minimum_tokens, seq_lens[request]);
      local_maximum = max(local_maximum, seq_lens[request]);
    }
    candidate_blocks = min(max_blocks, max(0, minimum_tokens) /
                                           UV_Q4_PAGE_TOKENS);
    first_mismatch = candidate_blocks;
    maximum_tokens = local_maximum;
  }
  __syncthreads();
  const int limit = candidate_blocks;
  for (int logical_block = tid; logical_block < limit;
       logical_block += blockDim.x) {
    const int reference = block_table[logical_block];
    bool shared = true;
    for (int request = 1; request < batch_size; ++request) {
      if (block_table[request * max_blocks + logical_block] != reference) {
        shared = false;
        break;
      }
    }
    if (!shared) atomicMin(&first_mismatch, logical_block);
  }
  __syncthreads();
  if (tid == 0) {
    const int prefix = first_mismatch * UV_Q4_PAGE_TOKENS;
    const int tail = maximum_tokens - prefix;
    shared_prefix_tokens[0] =
        batch_size >= 2 && prefix >= minimum_prefix_tokens &&
                tail >= 0 && tail <= maximum_tail_tokens
            ? prefix
            : 0;
  }
}

extern "C" __global__ void ultravec_k8v4_decode_paged_d128(
    const uint8_t *__restrict__ cache,
    const int64_t *__restrict__ slot_mapping, float *__restrict__ output,
    int tokens, int kv_heads) {
  const int row = static_cast<int>(blockIdx.x);
  const int lane = static_cast<int>(threadIdx.x);
  if (lane >= 64 || blockDim.x != 64 || row >= tokens * kv_heads) return;
  const int token = row / kv_heads;
  const int kv_head = row - token * kv_heads;
  const int64_t slot = slot_mapping[token];
  if (slot < 0) return;
  const int64_t block = slot / UV_Q4_PAGE_TOKENS;
  const int offset = static_cast<int>(slot - block * UV_Q4_PAGE_TOKENS);
  const uint8_t *page =
      cache + (block * kv_heads + kv_head) * UV_K8V4_PAGE_BYTES;
  const float key_scale = uv_f16_to_f32(*reinterpret_cast<const uint16_t *>(
      page + UV_Q4_K_SCALE_OFFSET + offset * 2));
  const int dimension = lane * 2;
  const float value_scale = uv_k8v4_value_scale(page, offset, dimension);
  const uint8_t *key_payload =
      page + UV_K8V4_KEY_PAYLOAD_OFFSET + offset * 128;
  const uint8_t *value_payload =
      page + UV_K8V4_VALUE_PAYLOAD_OFFSET + offset * 64;
  const uint16_t keys =
      *reinterpret_cast<const uint16_t *>(key_payload + lane * 2);
  const uint8_t values = value_payload[lane];
  float *destination = output + static_cast<int64_t>(row) * 256;
  float key0 = static_cast<float>(static_cast<int8_t>(keys)) * key_scale;
  float key1 = static_cast<float>(static_cast<int8_t>(keys >> 8)) * key_scale;
#if UV_K8V4_H128
  __shared__ float h128_key[UV_Q4_HEAD_DIM];
  uv_h128_inverse_pair(key0, key1, h128_key, lane);
#endif
  destination[dimension] = key0;
  destination[dimension + 1] = key1;
  destination[128 + dimension] = uv_k8v4_dequantize_value(
      page, offset, dimension, uv_q4_unpack(values & 15u), value_scale);
  destination[128 + dimension + 1] = uv_k8v4_dequantize_value(
      page, offset, dimension + 1, uv_q4_unpack(values >> 4), value_scale);
}

// Materialize one paged request into dense token-major BF16 K/V scratch for
// continuation prefill. The scratch is shared across layers and holds a bounded
// batch of max-context requests (ULTRAVEC_KV_PREFILL_BATCH), so serving pays one
// bounded allocation instead of one decode-row workspace per scheduled prefill token.
extern "C" __global__ void ultravec_k8v4_materialize_bf16_d128(
    const uint8_t *__restrict__ cache,
    const int32_t *__restrict__ block_table,
    uint16_t *__restrict__ key_bf16,
    uint16_t *__restrict__ value_bf16,
    int seq_len, int max_blocks, int kv_heads) {
  const int page_head = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int logical_block = page_head / kv_heads;
  const int kv_head = page_head - logical_block * kv_heads;
  if (blockDim.x != 256 || logical_block >= max_blocks || kv_heads <= 0) {
    return;
  }
  const int physical_block = block_table[logical_block];
  const uint8_t *page =
      cache + (static_cast<int64_t>(physical_block) * kv_heads + kv_head) *
                  UV_K8V4_PAGE_BYTES;
#if UV_K8V4_H128
  __shared__ float h128_keys[4][UV_Q4_HEAD_DIM];
#endif
#pragma unroll
  for (int item = 0; item < 8; ++item) {
    const int flat = tid + item * 256;
    const int offset = flat >> 7;
    const int dimension = flat & 127;
    const int token = logical_block * UV_Q4_PAGE_TOKENS + offset;
    if (token >= seq_len) continue;
    const float key_scale = uv_f16_to_f32(*reinterpret_cast<const uint16_t *>(
        page + UV_Q4_K_SCALE_OFFSET + offset * 2));
    const float value_scale =
        uv_k8v4_value_scale(page, offset, dimension);
    const uint8_t *key_payload =
        page + UV_K8V4_KEY_PAYLOAD_OFFSET + offset * 128;
    const uint8_t *value_payload =
        page + UV_K8V4_VALUE_PAYLOAD_OFFSET + offset * 64;
    const uint8_t key = key_payload[dimension];
    const uint8_t values = value_payload[dimension >> 1];
    const int value_code = uv_q4_unpack(
        dimension & 1 ? values >> 4 : values & 15u);
    const int64_t destination =
        (static_cast<int64_t>(token) * kv_heads + kv_head) * UV_Q4_HEAD_DIM +
        dimension;
    key_bf16[destination] = uv_f32_to_bf16(
        static_cast<float>(static_cast<int8_t>(key)) * key_scale);
    value_bf16[destination] = uv_f32_to_bf16(uv_k8v4_dequantize_value(
        page, offset, dimension, value_code, value_scale));
  }
#if UV_K8V4_H128
  const int h_group = tid >> 6;
  const int h_lane = tid & 63;
#pragma unroll
  for (int batch = 0; batch < 4; ++batch) {
    const int offset = batch * 4 + h_group;
    const int token = logical_block * UV_Q4_PAGE_TOKENS + offset;
    const int dimension = h_lane * 2;
    float key0 = 0.0f;
    float key1 = 0.0f;
    if (token < seq_len) {
      const float key_scale = uv_f16_to_f32(
          *reinterpret_cast<const uint16_t *>(
              page + UV_Q4_K_SCALE_OFFSET + offset * 2));
      const uint8_t *key_payload =
          page + UV_K8V4_KEY_PAYLOAD_OFFSET + offset * 128;
      key0 = static_cast<float>(static_cast<int8_t>(key_payload[dimension])) *
             key_scale;
      key1 = static_cast<float>(
                 static_cast<int8_t>(key_payload[dimension + 1])) * key_scale;
    }
    uv_h128_inverse_pair(key0, key1, h128_keys[h_group], h_lane);
    if (token < seq_len) {
      const int64_t destination =
          (static_cast<int64_t>(token) * kv_heads + kv_head) *
              UV_Q4_HEAD_DIM +
          dimension;
      key_bf16[destination] = uv_f32_to_bf16(key0);
      key_bf16[destination + 1] = uv_f32_to_bf16(key1);
    }
  }
#endif
}

// A bounded BF16 execution shadow is keyed by the physical compressed page
// and a generation incremented whenever vLLM starts writing a reused page.
// The shadow is not allocator-visible KV state: it only promotes the common
// prefix selected by the scheduler, while private pages remain K8V4.
extern "C" __global__ void ultravec_k8v4_touch_generations_d128(
    const int64_t *__restrict__ slot_mapping, int tokens,
    int32_t *__restrict__ generations, int max_physical_blocks) {
  const int token = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (token >= tokens) return;
  const int64_t slot = slot_mapping[token];
  if (slot < 0 || slot % UV_Q4_PAGE_TOKENS != 0) return;
  const int64_t block = slot / UV_Q4_PAGE_TOKENS;
  if (block >= max_physical_blocks) return;
  atomicAdd(generations + block, 1);
}

extern "C" __global__ void ultravec_k8v4_promote_prefix_bf16_d128(
    const uint8_t *__restrict__ cache,
    const int32_t *__restrict__ block_table,
    const int32_t *__restrict__ generations,
    int64_t *__restrict__ page_head_tags,
    uint16_t *__restrict__ key_bf16,
    uint16_t *__restrict__ value_bf16,
    int32_t *__restrict__ active_cu,
    int32_t *__restrict__ active_seq_lens,
    const int32_t *__restrict__ shared_prefix_tokens,
    int max_prefix_tokens, int max_blocks, int kv_heads,
    int max_physical_blocks, int min_prefix_tokens, int batch_size) {
  const int tid = static_cast<int>(threadIdx.x);
  if (blockDim.x != 256 || max_prefix_tokens <= 0 || kv_heads <= 0) return;
  int active_tokens = min(max(0, shared_prefix_tokens[0]), max_prefix_tokens);
  active_tokens = active_tokens / UV_Q4_PAGE_TOKENS * UV_Q4_PAGE_TOKENS;
  if (active_tokens < min_prefix_tokens) active_tokens = 0;
  if (blockIdx.x == 0 && tid == 0) {
    active_cu[0] = 0;
    active_cu[1] = active_tokens;
  }
  if (blockIdx.x == 0 && tid < batch_size) {
    active_seq_lens[tid] = active_tokens;
  }
#if UV_K8V4_H128
  __shared__ float h128_keys[4][UV_Q4_HEAD_DIM];
#endif
  const int active_page_heads =
      (active_tokens / UV_Q4_PAGE_TOKENS) * kv_heads;
  for (int page_head = static_cast<int>(blockIdx.x);
       page_head < active_page_heads; page_head += gridDim.x) {
    const int logical_block = page_head / kv_heads;
    const int kv_head = page_head - logical_block * kv_heads;
    if (logical_block >= max_blocks) continue;
    const int physical_block = block_table[logical_block];
    if (physical_block < 0 || physical_block >= max_physical_blocks) {
      if (blockIdx.x == 0 && tid == 0) active_cu[1] = 0;
      continue;
    }
    const uint64_t expected_tag =
        (static_cast<uint64_t>(static_cast<uint32_t>(
             generations[physical_block])) << 32) |
        static_cast<uint32_t>(physical_block);
    if (static_cast<uint64_t>(page_head_tags[page_head]) == expected_tag) {
      continue;
    }
    const uint8_t *page =
        cache + (static_cast<int64_t>(physical_block) * kv_heads + kv_head) *
                    UV_K8V4_PAGE_BYTES;
#pragma unroll
    for (int item = 0; item < 8; ++item) {
      const int flat = tid + item * 256;
      const int offset = flat >> 7;
      const int dimension = flat & 127;
      const int token = logical_block * UV_Q4_PAGE_TOKENS + offset;
      const float key_scale = uv_f16_to_f32(
          *reinterpret_cast<const uint16_t *>(
              page + UV_Q4_K_SCALE_OFFSET + offset * 2));
      const float value_scale =
          uv_k8v4_value_scale(page, offset, dimension);
      const uint8_t key =
          page[UV_K8V4_KEY_PAYLOAD_OFFSET + offset * 128 + dimension];
      const uint8_t values =
          page[UV_K8V4_VALUE_PAYLOAD_OFFSET + offset * 64 +
               (dimension >> 1)];
      const int value_code =
          uv_q4_unpack(dimension & 1 ? values >> 4 : values & 15u);
      const int64_t destination =
          (static_cast<int64_t>(token) * kv_heads + kv_head) *
              UV_Q4_HEAD_DIM +
          dimension;
      key_bf16[destination] = uv_f32_to_bf16(
          static_cast<float>(static_cast<int8_t>(key)) * key_scale);
      value_bf16[destination] = uv_f32_to_bf16(
          uv_k8v4_dequantize_value(
              page, offset, dimension, value_code, value_scale));
    }
    __syncthreads();
#if UV_K8V4_H128
    const int h_group = tid >> 6;
    const int h_lane = tid & 63;
#pragma unroll
    for (int batch = 0; batch < 4; ++batch) {
      const int offset = batch * 4 + h_group;
      const int token = logical_block * UV_Q4_PAGE_TOKENS + offset;
      const int dimension = h_lane * 2;
      const float key_scale = uv_f16_to_f32(
          *reinterpret_cast<const uint16_t *>(
              page + UV_Q4_K_SCALE_OFFSET + offset * 2));
      const uint8_t *key_payload =
          page + UV_K8V4_KEY_PAYLOAD_OFFSET + offset * 128;
      float key0 =
          static_cast<float>(static_cast<int8_t>(key_payload[dimension])) *
          key_scale;
      float key1 = static_cast<float>(
                       static_cast<int8_t>(key_payload[dimension + 1])) *
                   key_scale;
      uv_h128_inverse_pair(key0, key1, h128_keys[h_group], h_lane);
      const int64_t destination =
          (static_cast<int64_t>(token) * kv_heads + kv_head) *
              UV_Q4_HEAD_DIM +
          dimension;
      key_bf16[destination] = uv_f32_to_bf16(key0);
      key_bf16[destination + 1] = uv_f32_to_bf16(key1);
    }
#endif
    if (tid == 0) page_head_tags[page_head] = expected_tag;
    __syncthreads();
  }
}

extern "C" __global__ void ultravec_q4_rope_store_d128(
    const uint16_t *__restrict__ query_in_bf16,
    int8_t *__restrict__ query_out_q8,
    uint16_t *__restrict__ query_scales,
    const uint16_t *__restrict__ key_in_bf16,
    const uint16_t *__restrict__ value_in_bf16,
    uint8_t *__restrict__ cache,
    const int64_t *__restrict__ cache_position,
    const float *__restrict__ cosine, const float *__restrict__ sine,
    int q_heads, int kv_heads) {
  const int head = static_cast<int>(blockIdx.x);
  const int lane = static_cast<int>(threadIdx.x);
  if (head >= q_heads + kv_heads || lane >= 64 || blockDim.x != 64 ||
      q_heads <= 0 || kv_heads <= 0 || q_heads % kv_heads != 0) return;
  const int dimension = lane * 2;
  const int partner = dimension ^ 64;
  const int64_t position = *cache_position;
  const float c0 = cosine[position * 128 + dimension];
  const float c1 = cosine[position * 128 + dimension + 1];
  const float s0 = sine[position * 128 + dimension];
  const float s1 = sine[position * 128 + dimension + 1];
  const float sign = dimension < 64 ? -1.0f : 1.0f;
  if (head < q_heads) {
    const int source = head * 128;
    const float x0 = uv_bf16_to_f32(query_in_bf16[source + dimension]);
    const float x1 = uv_bf16_to_f32(query_in_bf16[source + dimension + 1]);
    const float p0 = uv_bf16_to_f32(query_in_bf16[source + partner]);
    const float p1 = uv_bf16_to_f32(query_in_bf16[source + partner + 1]);
    const float q0 =
        uv_bf16_to_f32(uv_f32_to_bf16(x0 * c0 + sign * p0 * s0));
    const float q1 =
        uv_bf16_to_f32(uv_f32_to_bf16(x1 * c1 + sign * p1 * s1));
    uv_q8_encode_row(q0, q1, query_out_q8 + source, query_scales + head);
    return;
  }
  const int kv_head = head - q_heads;
  const int source = kv_head * 128;
  const float x0 = uv_bf16_to_f32(key_in_bf16[source + dimension]);
  const float x1 = uv_bf16_to_f32(key_in_bf16[source + dimension + 1]);
  const float p0 = uv_bf16_to_f32(key_in_bf16[source + partner]);
  const float p1 = uv_bf16_to_f32(key_in_bf16[source + partner + 1]);
  // Quantize the BF16-rounded post-RoPE key, matching the public cache seam.
  const float k0 = uv_bf16_to_f32(uv_f32_to_bf16(x0 * c0 + sign * p0 * s0));
  const float k1 = uv_bf16_to_f32(uv_f32_to_bf16(x1 * c1 + sign * p1 * s1));
  const int64_t block = position / UV_Q4_PAGE_TOKENS;
  const int offset = static_cast<int>(position - block * UV_Q4_PAGE_TOKENS);
  uint8_t *page = cache + (block * kv_heads + kv_head) * UV_Q4_PAGE_BYTES;
  uv_q4_encode_row(
      k0, k1, uv_bf16_to_f32(value_in_bf16[source + dimension]),
      uv_bf16_to_f32(value_in_bf16[source + dimension + 1]), page, offset);
}

extern "C" __global__ void ultravec_q4_attention_d128_gqa4_halfwarp(
    const int8_t *__restrict__ query_q8,
    const uint16_t *__restrict__ query_scales,
    const uint8_t *__restrict__ cache,
    const int32_t *__restrict__ block_table,
    const int32_t *__restrict__ seq_len, int max_blocks, int kv_heads,
    int q_heads, float *__restrict__ partials, int splits,
    uint32_t *__restrict__ counters, uint16_t *__restrict__ output_bf16) {
  const bool staged_reduce = splits < 0;
  splits = staged_reduce ? -splits : splits;
  const int cta = static_cast<int>(blockIdx.x);
  const int kv_head = cta / UV_Q4_SPLITS;
  const int split = cta - kv_head * UV_Q4_SPLITS;
  const int tid = static_cast<int>(threadIdx.x);
  const int group = tid >> 4;
  const int lane = tid & 15;
  if (kv_head >= kv_heads || blockDim.x != 256 || q_heads != kv_heads * 4 ||
      splits != UV_Q4_SPLITS) {
    return;
  }

  const int tokens = static_cast<int>(*seq_len);
  const int tokens_per_split =
      (tokens + UV_Q4_SPLITS - 1) / UV_Q4_SPLITS;
  const int token_begin = split * tokens_per_split;
  const int token_end = min(tokens, token_begin + tokens_per_split);
  const int iterations = token_end > token_begin
                             ? (token_end - token_begin + 15) / 16
                             : 0;

  __shared__ float merge_ml[4][8][2];
  __shared__ float merge_factor[4][32];
  __shared__ float merge_global[4][2];
  __shared__ float merge_acc[4][8][128];
  __shared__ uint32_t arrival_ticket;

  int32_t query_packed[4][2];
  float query_scale[4];
#pragma unroll
  for (int qi = 0; qi < 4; ++qi) {
    const int q_head = kv_head * 4 + qi;
    const uint64_t packed = *reinterpret_cast<const uint64_t *>(
        query_q8 + q_head * 128 + lane * 8);
    query_packed[qi][0] = static_cast<int32_t>(packed);
    query_packed[qi][1] = static_cast<int32_t>(packed >> 32);
    query_scale[qi] = uv_f16_to_f32(query_scales[q_head]);
  }

  float accumulator[4][8];
  float maximum[4];
  float denominator[4];
#pragma unroll
  for (int qi = 0; qi < 4; ++qi) {
#pragma unroll
    for (int item = 0; item < 8; ++item) accumulator[qi][item] = 0.0f;
    maximum[qi] = -uv_bits_float(0x7f7fffffu);
    denominator[qi] = 0.0f;
  }

#pragma unroll 1
  for (int iteration = 0; iteration < iterations; ++iteration) {
    const int token = token_begin + group + iteration * 16;
    const bool active = token < token_end;
    const int safe_token = active ? token : token_end - 1;
    const int logical_block = safe_token / UV_Q4_PAGE_TOKENS;
    const int physical_block = logical_block < max_blocks
                                   ? block_table[logical_block]
                                   : block_table[max_blocks - 1];
    const int offset = safe_token - logical_block * UV_Q4_PAGE_TOKENS;
    const uint8_t *page = cache +
        (static_cast<int64_t>(physical_block) * kv_heads + kv_head) *
            UV_Q4_PAGE_BYTES;
    const uint8_t *payload = page + UV_Q4_PAYLOAD_OFFSET +
                             offset * UV_Q4_ROW_PAYLOAD_BYTES + lane * 8;
    const uint64_t packed = *reinterpret_cast<const uint64_t *>(payload);
    int key_code[8];
    float value_code[8];
#pragma unroll
    for (int pair = 0; pair < 4; ++pair) {
      const uint16_t pair_bits = static_cast<uint16_t>(packed >> (pair * 16));
      const uint8_t key = static_cast<uint8_t>(pair_bits);
      const uint8_t value = static_cast<uint8_t>(pair_bits >> 8);
      key_code[pair * 2] = uv_q4_unpack(key & 15u);
      key_code[pair * 2 + 1] = uv_q4_unpack(key >> 4);
      value_code[pair * 2] = static_cast<float>(uv_q4_unpack(value & 15u));
      value_code[pair * 2 + 1] = static_cast<float>(uv_q4_unpack(value >> 4));
    }
    const int warp_lane = tid & 31;
    const unsigned subgroup_mask =
        warp_lane < 16 ? 0x0000ffffu : 0xffff0000u;
    const float key_scale_lane = lane == 0
        ? uv_f16_to_f32(*reinterpret_cast<const uint16_t *>(
              page + UV_Q4_K_SCALE_OFFSET + offset * 2))
        : 0.0f;
    const float value_scale_lane = lane == 0
        ? uv_f16_to_f32(*reinterpret_cast<const uint16_t *>(
              page + UV_Q4_V_SCALE_OFFSET + offset * 2))
        : 0.0f;
    const float key_scale =
        __shfl_sync(subgroup_mask, key_scale_lane, 0, 16);
    const float value_scale =
        __shfl_sync(subgroup_mask, value_scale_lane, 0, 16);
    if (active) {
      const uint32_t key_bits0 =
          static_cast<uint32_t>(key_code[0] & 255) |
          (static_cast<uint32_t>(key_code[1] & 255) << 8) |
          (static_cast<uint32_t>(key_code[2] & 255) << 16) |
          (static_cast<uint32_t>(key_code[3] & 255) << 24);
      const uint32_t key_bits1 =
          static_cast<uint32_t>(key_code[4] & 255) |
          (static_cast<uint32_t>(key_code[5] & 255) << 8) |
          (static_cast<uint32_t>(key_code[6] & 255) << 16) |
          (static_cast<uint32_t>(key_code[7] & 255) << 24);
      const int32_t key_packed0 = static_cast<int32_t>(key_bits0);
      const int32_t key_packed1 = static_cast<int32_t>(key_bits1);
#pragma unroll
      for (int qi = 0; qi < 4; ++qi) {
        int dot_integer = __dp4a(query_packed[qi][0], key_packed0, 0);
        dot_integer = __dp4a(
            query_packed[qi][1], key_packed1, dot_integer);
        float dot = uv_subgroup_sum_16(static_cast<float>(dot_integer));
        dot *= query_scale[qi] * key_scale * 0x1.6a09e6p-4f;
        const float next_maximum = fmaxf(maximum[qi], dot);
        const float old_scale = denominator[qi] == 0.0f
                                    ? 0.0f
                                    : __expf(maximum[qi] - next_maximum);
        const float new_scale = __expf(dot - next_maximum);
        denominator[qi] = denominator[qi] * old_scale + new_scale;
#pragma unroll
        for (int item = 0; item < 8; ++item) {
          accumulator[qi][item] = accumulator[qi][item] * old_scale +
                                  value_code[item] * value_scale * new_scale;
        }
        maximum[qi] = next_maximum;
      }
    }
  }

#pragma unroll
  for (int qi = 0; qi < 4; ++qi) {
    const float peer_maximum =
        __shfl_xor_sync(0xffffffffu, maximum[qi], 16);
    const float peer_denominator =
        __shfl_xor_sync(0xffffffffu, denominator[qi], 16);
    const float paired_maximum = fmaxf(maximum[qi], peer_maximum);
    const float self_factor = denominator[qi] == 0.0f
                                  ? 0.0f
                                  : __expf(maximum[qi] - paired_maximum);
    const float peer_factor = peer_denominator == 0.0f
                                  ? 0.0f
                                  : __expf(peer_maximum - paired_maximum);
#pragma unroll
    for (int item = 0; item < 8; ++item) {
      const float peer =
          __shfl_xor_sync(0xffffffffu, accumulator[qi][item], 16);
      if ((tid & 31) < 16) {
        accumulator[qi][item] =
            accumulator[qi][item] * self_factor + peer * peer_factor;
      }
    }
    if ((tid & 31) < 16) {
      maximum[qi] = paired_maximum;
      denominator[qi] = denominator[qi] * self_factor +
                        peer_denominator * peer_factor;
    }
  }

  const int pair_group = tid >> 5;
#pragma unroll
  for (int qi = 0; qi < 4; ++qi) {
    if ((tid & 31) == 0) {
      merge_ml[qi][pair_group][0] = maximum[qi];
      merge_ml[qi][pair_group][1] = denominator[qi];
    }
  }
  __syncthreads();

  if (tid < 32) {
    const int qi = tid >> 3;
    const int source_group = tid & 7;
    float merged_maximum = merge_ml[qi][source_group][0];
    merged_maximum = fmaxf(
        merged_maximum,
        __shfl_xor_sync(0xffffffffu, merged_maximum, 4, 8));
    merged_maximum = fmaxf(
        merged_maximum,
        __shfl_xor_sync(0xffffffffu, merged_maximum, 2, 8));
    merged_maximum = fmaxf(
        merged_maximum,
        __shfl_xor_sync(0xffffffffu, merged_maximum, 1, 8));
    const float factor = merge_ml[qi][source_group][1] == 0.0f
                             ? 0.0f
                             : __expf(merge_ml[qi][source_group][0] -
                                      merged_maximum);
    merge_factor[qi][source_group] = factor;
    float merged_denominator = merge_ml[qi][source_group][1] * factor;
    merged_denominator +=
        __shfl_xor_sync(0xffffffffu, merged_denominator, 4, 8);
    merged_denominator +=
        __shfl_xor_sync(0xffffffffu, merged_denominator, 2, 8);
    merged_denominator +=
        __shfl_xor_sync(0xffffffffu, merged_denominator, 1, 8);
    if (source_group == 0) {
      merge_global[qi][0] = merged_maximum;
      merge_global[qi][1] = merged_denominator;
    }
  }
  __syncthreads();

#pragma unroll
  for (int qi = 0; qi < 4; ++qi) {
    const float factor = merge_factor[qi][pair_group];
#pragma unroll
    for (int item = 0; item < 8; ++item) {
      if ((tid & 31) < 16) {
        merge_acc[qi][pair_group][lane * 8 + item] =
            accumulator[qi][item] * factor;
      }
    }
  }
  __syncthreads();

  for (int item = 0; item < 2; ++item) {
    const int flat = tid * 2 + item;
    const int qi = flat >> 7;
    const int dimension = flat & 127;
    float sum = 0.0f;
#pragma unroll
    for (int source_group = 0; source_group < 8; ++source_group) {
      sum += merge_acc[qi][source_group][dimension];
    }
    const int q_head = kv_head * 4 + qi;
    partials[(q_head * UV_Q4_SPLITS + split) * 130 + dimension] = sum;
  }
  if (tid < 4) {
    const int q_head = kv_head * 4 + tid;
    float *partial = partials + (q_head * UV_Q4_SPLITS + split) * 130;
    partial[128] = merge_global[tid][0];
    partial[129] = merge_global[tid][1];
  }
  if (staged_reduce) return;
  __syncthreads();
  __threadfence();
  if (tid == 0) arrival_ticket = atomicAdd(counters + kv_head, 1u);
  __syncthreads();
  if (arrival_ticket + 1u != UV_Q4_SPLITS) return;

  // All split CTAs published their partials before incrementing the arrival
  // counter.  Compute the four sets of split weights cooperatively: one
  // thread owns one (query, split), and power-of-two subgroups reduce each
  // query's maximum and denominator.  This pays only 4*splits exponentials;
  // the output threads then reuse those weights.
  __threadfence();
  if (tid < 4 * UV_Q4_SPLITS) {
    const int qi = tid / UV_Q4_SPLITS;
    const int source_split = tid - qi * UV_Q4_SPLITS;
    const int q_head = kv_head * 4 + qi;
    const float *partial =
        partials + (q_head * UV_Q4_SPLITS + source_split) * 130;
    float merged_maximum = partial[128];
    const unsigned mask = __activemask();
    for (int delta = UV_Q4_SPLITS >> 1; delta > 0; delta >>= 1) {
      merged_maximum = fmaxf(
          merged_maximum,
          __shfl_xor_sync(mask, merged_maximum, delta, UV_Q4_SPLITS));
    }
    const float factor = partial[129] == 0.0f
                             ? 0.0f
                             : __expf(partial[128] - merged_maximum);
    merge_factor[qi][source_split] = factor;
    float merged_denominator = partial[129] * factor;
    for (int delta = UV_Q4_SPLITS >> 1; delta > 0; delta >>= 1) {
      merged_denominator +=
          __shfl_xor_sync(mask, merged_denominator, delta, UV_Q4_SPLITS);
    }
    if (source_split == 0) merge_global[qi][1] = merged_denominator;
  }
  __syncthreads();

  for (int item = 0; item < 2; ++item) {
    const int flat = tid * 2 + item;
    const int qi = flat >> 7;
    const int dimension = flat & 127;
    const int q_head = kv_head * 4 + qi;
    float accumulated = 0.0f;
#pragma unroll
    for (int source_split = 0; source_split < UV_Q4_SPLITS; ++source_split) {
      accumulated +=
          partials[(q_head * UV_Q4_SPLITS + source_split) * 130 + dimension] *
          merge_factor[qi][source_split];
    }
    output_bf16[q_head * 128 + dimension] =
        uv_f32_to_bf16(accumulated / merge_global[qi][1]);
  }
  if (tid == 0) counters[kv_head] = 0u;
}


template <int GQA, bool K8V4 = false, int QUERY_CHUNK = GQA,
          bool CONDITIONAL_RESCALE = false, int TOKEN_TILE = 1,
          int WARPS = 8, bool INLINE_REDUCE = (UV_Q4_SPLITS <= 32)>
__device__ __forceinline__ void uv_q4_attention_d128(
    const int8_t *__restrict__ query_q8,
    const uint16_t *__restrict__ query_scales,
    const uint8_t *__restrict__ cache,
    const int32_t *__restrict__ block_table,
    const int32_t *__restrict__ seq_lens, int max_blocks, int batch_size,
    int kv_heads, int q_heads, float *__restrict__ partials, int splits,
    uint32_t *__restrict__ counters, uint16_t *__restrict__ output_bf16,
    int range_begin = 0) {
  const bool staged_reduce = splits < 0;
  splits = staged_reduce ? -splits : splits;
  const int cta = static_cast<int>(blockIdx.x);
  constexpr int kQueryGroups = (GQA + QUERY_CHUNK - 1) / QUERY_CHUNK;
  const int request_head_group = cta / UV_Q4_SPLITS;
  const int split = cta - request_head_group * UV_Q4_SPLITS;
  const int request = request_head_group / (kv_heads * kQueryGroups);
  const int request_remainder =
      request_head_group - request * kv_heads * kQueryGroups;
  const int kv_head = request_remainder / kQueryGroups;
  const int query_group = request_remainder - kv_head * kQueryGroups;
  const int request_head = request * kv_heads + kv_head;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  if (request >= batch_size || kv_head >= kv_heads ||
      blockDim.x != 32 * WARPS ||
      q_heads != kv_heads * GQA || splits != UV_Q4_SPLITS) {
    return;
  }

  const int tokens = seq_lens[request];
  const int attention_begin = max(0, min(range_begin, tokens));
  const int attention_tokens = tokens - attention_begin;
  const int tokens_per_split =
      (attention_tokens + UV_Q4_SPLITS - 1) / UV_Q4_SPLITS;
  const int token_begin = attention_begin + split * tokens_per_split;
  const int token_end = min(tokens, token_begin + tokens_per_split);
  constexpr int kTokensPerIteration = WARPS * TOKEN_TILE;
  const int iterations = token_end > token_begin
                             ? (token_end - token_begin +
                                kTokensPerIteration - 1) /
                                   kTokensPerIteration
                             : 0;

  // The same scratch first holds one factor per scanning warp and is then
  // reused by the optional inline split reduction, so it is sized
  // max(splits, warps): profiles with fewer splits than scanning warps
  // (S1/S2/S4) would otherwise overrun the adjacent shared state before a
  // staged reduction.
  constexpr int kMergeFactorCount =
      UV_Q4_SPLITS > WARPS ? UV_Q4_SPLITS : WARPS;
  static_assert(kMergeFactorCount >= WARPS,
                "warp merge scratch must cover every scanning warp");
  __shared__ float merge_ml[QUERY_CHUNK][WARPS][2];
  __shared__ float merge_factor[QUERY_CHUNK][kMergeFactorCount];
  __shared__ float merge_global[QUERY_CHUNK][2];
  __shared__ float merge_acc[QUERY_CHUNK][WARPS][128];
  __shared__ uint32_t arrival_ticket;

  int32_t query_packed[QUERY_CHUNK];
  float query_scale[QUERY_CHUNK];
#pragma unroll
  for (int qi = 0; qi < QUERY_CHUNK; ++qi) {
    const int global_qi = query_group * QUERY_CHUNK + qi;
    if (global_qi < GQA) {
      const int q_head = kv_head * GQA + global_qi;
      const int q_row = request * q_heads + q_head;
      query_packed[qi] = *reinterpret_cast<const int32_t *>(
          query_q8 + static_cast<int64_t>(q_row) * 128 + lane * 4);
      query_scale[qi] = uv_f16_to_f32(query_scales[q_row]);
    } else {
      query_packed[qi] = 0;
      query_scale[qi] = 0.0f;
    }
  }

  float accumulator[QUERY_CHUNK][4];
  float maximum[QUERY_CHUNK];
  float denominator[QUERY_CHUNK];
#pragma unroll
  for (int qi = 0; qi < QUERY_CHUNK; ++qi) {
#pragma unroll
    for (int item = 0; item < 4; ++item) accumulator[qi][item] = 0.0f;
    maximum[qi] = -uv_bits_float(0x7f7fffffu);
    denominator[qi] = 0.0f;
  }

  if constexpr (TOKEN_TILE == 1) {
#pragma unroll 1
    for (int iteration = 0; iteration < iterations; ++iteration) {
    const int token = token_begin + warp + iteration * WARPS;
    const bool active = token < token_end;
    const int safe_token = active ? token : max(0, token_end - 1);
    const int logical_block = safe_token / UV_Q4_PAGE_TOKENS;
    const int table_index = request * max_blocks +
                            min(logical_block, max_blocks - 1);
    const int physical_block = block_table[table_index];
    const int offset = safe_token - logical_block * UV_Q4_PAGE_TOKENS;
    constexpr int page_bytes = K8V4 ? UV_K8V4_PAGE_BYTES : UV_Q4_PAGE_BYTES;
    const uint8_t *page = cache +
        (static_cast<int64_t>(physical_block) * kv_heads + kv_head) *
            page_bytes;
    uint32_t key_bits;
    float value_code[4];
#if UV_K8V4_SPARSE8
    uint32_t protected_words[2];
    uint16_t sparse_value_packed;
#endif
    if constexpr (K8V4) {
      const uint8_t *key_payload =
          page + UV_K8V4_KEY_PAYLOAD_OFFSET + offset * 128;
      const uint8_t *value_payload =
          page + UV_K8V4_VALUE_PAYLOAD_OFFSET + offset * 64;
      key_bits =
          *reinterpret_cast<const uint32_t *>(key_payload + lane * 4);
      const uint16_t value_packed =
          *reinterpret_cast<const uint16_t *>(value_payload + lane * 2);
#if UV_K8V4_SPARSE8
      sparse_value_packed = value_packed;
      uv_k8v4_load_protected_words(page, offset, lane, protected_words);
#else
#pragma unroll
      for (int pair = 0; pair < 2; ++pair) {
        const uint8_t value =
            static_cast<uint8_t>(value_packed >> (pair * 8));
        value_code[pair * 2] = static_cast<float>(uv_q4_unpack(value & 15u));
        value_code[pair * 2 + 1] = static_cast<float>(uv_q4_unpack(value >> 4));
      }
#endif
    } else {
      const uint8_t *payload = page + UV_Q4_PAYLOAD_OFFSET +
                               offset * UV_Q4_ROW_PAYLOAD_BYTES;
      const uint32_t packed =
          *reinterpret_cast<const uint32_t *>(payload + lane * 4);
      int key_code[4];
#pragma unroll
      for (int pair = 0; pair < 2; ++pair) {
        const uint16_t pair_bits = static_cast<uint16_t>(packed >> (pair * 16));
        const uint8_t key = static_cast<uint8_t>(pair_bits);
        const uint8_t value = static_cast<uint8_t>(pair_bits >> 8);
        key_code[pair * 2] = uv_q4_unpack(key & 15u);
        key_code[pair * 2 + 1] = uv_q4_unpack(key >> 4);
        value_code[pair * 2] = static_cast<float>(uv_q4_unpack(value & 15u));
        value_code[pair * 2 + 1] = static_cast<float>(uv_q4_unpack(value >> 4));
      }
      key_bits = static_cast<uint32_t>(key_code[0] & 255) |
                 (static_cast<uint32_t>(key_code[1] & 255) << 8) |
                 (static_cast<uint32_t>(key_code[2] & 255) << 16) |
                 (static_cast<uint32_t>(key_code[3] & 255) << 24);
    }
    const float key_scale_lane = lane == 0
        ? uv_f16_to_f32(*reinterpret_cast<const uint16_t *>(
              page + UV_Q4_K_SCALE_OFFSET + offset * 2))
        : 0.0f;
    const float key_scale = __shfl_sync(0xffffffffu, key_scale_lane, 0);
    float value_scale;
    if constexpr (K8V4) {
      value_scale = uv_k8v4_value_scale(page, offset, lane * 4);
#if UV_K8V4_SPARSE8
#pragma unroll
      for (int pair = 0; pair < 2; ++pair) {
        const float2 values = uv_k8v4_dequantize_value_pair_words(
            page, offset, protected_words, lane * 2 + pair,
            static_cast<uint8_t>(sparse_value_packed >> (pair * 8)),
            value_scale);
        value_code[pair * 2] = values.x;
        value_code[pair * 2 + 1] = values.y;
      }
      value_scale = 1.0f;
#endif
    } else {
      const float value_scale_lane = lane == 0
          ? uv_f16_to_f32(*reinterpret_cast<const uint16_t *>(
                page + UV_Q4_V_SCALE_OFFSET + offset * 2))
          : 0.0f;
      value_scale = __shfl_sync(0xffffffffu, value_scale_lane, 0);
    }
    if (active) {
      const int32_t key_packed = static_cast<int32_t>(key_bits);
#pragma unroll
      for (int qi = 0; qi < QUERY_CHUNK; ++qi) {
        const int dot_integer = __dp4a(query_packed[qi], key_packed, 0);
        float dot = uv_warp_sum(static_cast<float>(dot_integer));
        dot *= query_scale[qi] * key_scale * 0x1.6a09e6p-4f;
        float old_scale;
        float new_scale;
        float next_maximum;
        if constexpr (CONDITIONAL_RESCALE) {
          // Exact online softmax with one exponential per score: a score below
          // the running maximum needs only exp(score - max), and a new maximum
          // needs only exp(old_max - score).
          if (denominator[qi] == 0.0f) {
            next_maximum = dot;
            old_scale = 0.0f;
            new_scale = 1.0f;
          } else if (dot > maximum[qi]) {
            next_maximum = dot;
            old_scale = __expf(maximum[qi] - dot);
            new_scale = 1.0f;
          } else {
            next_maximum = maximum[qi];
            old_scale = 1.0f;
            new_scale = __expf(dot - maximum[qi]);
          }
        } else {
          next_maximum = fmaxf(maximum[qi], dot);
          old_scale = denominator[qi] == 0.0f
                          ? 0.0f
                          : __expf(maximum[qi] - next_maximum);
          new_scale = __expf(dot - next_maximum);
        }
        denominator[qi] = denominator[qi] * old_scale + new_scale;
#pragma unroll
        for (int item = 0; item < 4; ++item) {
          accumulator[qi][item] = accumulator[qi][item] * old_scale +
                                  value_code[item] * value_scale * new_scale;
        }
        maximum[qi] = next_maximum;
      }
    }
    }
  } else {
    static_assert(K8V4 &&
                      (TOKEN_TILE == 2 || TOKEN_TILE == 3 || TOKEN_TILE == 4),
                  "token tiling is specialized for K8V4 micro-tiles");
#pragma unroll 1
    for (int iteration = 0; iteration < iterations; ++iteration) {
      bool active[TOKEN_TILE];
      uint32_t key_bits[TOKEN_TILE];
      float value_code[TOKEN_TILE][4];
#if UV_K8V4_SPARSE8
      uint32_t protected_words[TOKEN_TILE][2];
      uint16_t sparse_value_packed[TOKEN_TILE];
#endif
      float key_scale[TOKEN_TILE];
      float value_scale[TOKEN_TILE];
      const uint8_t *token_page[TOKEN_TILE];
      int token_offset[TOKEN_TILE];
      const int iteration_first =
          token_begin + iteration * kTokensPerIteration;
      const int iteration_first_block =
          iteration_first / UV_Q4_PAGE_TOKENS;
      const bool iteration_in_one_page =
          (iteration_first & (UV_Q4_PAGE_TOKENS - 1)) +
                  kTokensPerIteration <=
              UV_Q4_PAGE_TOKENS;
      const int iteration_table_index =
          request * max_blocks + min(iteration_first_block, max_blocks - 1);
      const int iteration_physical_block = iteration_in_one_page
          ? block_table[iteration_table_index]
          : 0;
#pragma unroll
      for (int token_item = 0; token_item < TOKEN_TILE; ++token_item) {
        const int token = iteration_first + warp + token_item * WARPS;
        active[token_item] = token < token_end;
        const int safe_token =
            active[token_item] ? token : max(0, token_end - 1);
        const int logical_block = iteration_in_one_page
            ? iteration_first_block
            : safe_token / UV_Q4_PAGE_TOKENS;
        const int physical_block = iteration_in_one_page
            ? iteration_physical_block
            : block_table[request * max_blocks +
                          min(logical_block, max_blocks - 1)];
        token_offset[token_item] =
            safe_token - logical_block * UV_Q4_PAGE_TOKENS;
        token_page[token_item] =
            cache +
            (static_cast<int64_t>(physical_block) * kv_heads + kv_head) *
                UV_K8V4_PAGE_BYTES;
        key_bits[token_item] = *reinterpret_cast<const uint32_t *>(
            token_page[token_item] + UV_K8V4_KEY_PAYLOAD_OFFSET +
            token_offset[token_item] * 128 + lane * 4);
        const uint16_t value_packed =
            *reinterpret_cast<const uint16_t *>(
                token_page[token_item] + UV_K8V4_VALUE_PAYLOAD_OFFSET +
                token_offset[token_item] * 64 + lane * 2);
#if UV_K8V4_SPARSE8
        sparse_value_packed[token_item] = value_packed;
        uv_k8v4_load_protected_words(
            token_page[token_item], token_offset[token_item], lane,
            protected_words[token_item]);
#else
#pragma unroll
        for (int pair = 0; pair < 2; ++pair) {
          const uint8_t value =
              static_cast<uint8_t>(value_packed >> (pair * 8));
          value_code[token_item][pair * 2] =
              static_cast<float>(uv_q4_unpack(value & 15u));
          value_code[token_item][pair * 2 + 1] =
              static_cast<float>(uv_q4_unpack(value >> 4));
        }
#endif
      }
      // Distribute the per-token scale loads across the first TOKEN_TILE
      // lanes. This issues the independent metadata loads together instead
      // of serializing all of them through lane zero.
      float owned_key_scale = 0.0f;
      float owned_value_scale = 0.0f;
#pragma unroll
      for (int token_item = 0; token_item < TOKEN_TILE; ++token_item) {
        if (lane == token_item) {
          owned_key_scale = uv_f16_to_f32(
              *reinterpret_cast<const uint16_t *>(
                  token_page[token_item] + UV_Q4_K_SCALE_OFFSET +
                  token_offset[token_item] * 2));
          if constexpr (UV_K8V4_VALUE_GROUP_SIZE == 128) {
            owned_value_scale = uv_k8v4_value_scale(
                token_page[token_item], token_offset[token_item], 0);
          }
        }
      }
#pragma unroll
      for (int token_item = 0; token_item < TOKEN_TILE; ++token_item) {
        key_scale[token_item] =
            __shfl_sync(0xffffffffu, owned_key_scale, token_item);
        if constexpr (UV_K8V4_VALUE_GROUP_SIZE == 128) {
          value_scale[token_item] =
              __shfl_sync(0xffffffffu, owned_value_scale, token_item);
        } else {
          value_scale[token_item] = uv_k8v4_value_scale(
              token_page[token_item], token_offset[token_item], lane * 4);
        }
#if UV_K8V4_SPARSE8
#pragma unroll
        for (int pair = 0; pair < 2; ++pair) {
          const float2 values = uv_k8v4_dequantize_value_pair_words(
              token_page[token_item], token_offset[token_item],
              protected_words[token_item], lane * 2 + pair,
              static_cast<uint8_t>(
                  sparse_value_packed[token_item] >> (pair * 8)),
              value_scale[token_item]);
          value_code[token_item][pair * 2] = values.x;
          value_code[token_item][pair * 2 + 1] = values.y;
        }
        value_scale[token_item] = 1.0f;
#endif
      }

#pragma unroll
      for (int qi = 0; qi < QUERY_CHUNK; ++qi) {
        float dot[TOKEN_TILE];
        float next_maximum = maximum[qi];
#pragma unroll
        for (int token_item = 0; token_item < TOKEN_TILE; ++token_item) {
          const int dot_integer = __dp4a(
              query_packed[qi], static_cast<int32_t>(key_bits[token_item]), 0);
          dot[token_item] = uv_warp_sum(static_cast<float>(dot_integer));
          dot[token_item] *=
              query_scale[qi] * key_scale[token_item] * 0x1.6a09e6p-4f;
          if (active[token_item]) {
            next_maximum = fmaxf(next_maximum, dot[token_item]);
          }
        }
        const float old_scale = denominator[qi] == 0.0f
                                    ? 0.0f
                                    : __expf(maximum[qi] - next_maximum);
        float new_scale[TOKEN_TILE];
#pragma unroll
        for (int token_item = 0; token_item < TOKEN_TILE; ++token_item) {
          new_scale[token_item] = active[token_item]
                                      ? __expf(dot[token_item] - next_maximum)
                                      : 0.0f;
        }
        denominator[qi] *= old_scale;
#pragma unroll
        for (int token_item = 0; token_item < TOKEN_TILE; ++token_item) {
          denominator[qi] += new_scale[token_item];
        }
#pragma unroll
        for (int item = 0; item < 4; ++item) {
          accumulator[qi][item] *= old_scale;
#pragma unroll
          for (int token_item = 0; token_item < TOKEN_TILE; ++token_item) {
            accumulator[qi][item] += value_code[token_item][item] *
                                     value_scale[token_item] *
                                     new_scale[token_item];
          }
        }
        maximum[qi] = next_maximum;
      }
    }
  }

#pragma unroll
  for (int qi = 0; qi < QUERY_CHUNK; ++qi) {
    if (lane == 0) {
      merge_ml[qi][warp][0] = maximum[qi];
      merge_ml[qi][warp][1] = denominator[qi];
    }
  }
  __syncthreads();

  if (tid < QUERY_CHUNK * WARPS) {
    const int qi = tid / WARPS;
    const int source_group = tid - qi * WARPS;
    float merged_maximum = merge_ml[qi][source_group][0];
    const unsigned group_mask = __activemask();
#pragma unroll
    for (int delta = WARPS >> 1; delta > 0; delta >>= 1) {
      merged_maximum = fmaxf(
          merged_maximum,
          __shfl_xor_sync(group_mask, merged_maximum, delta, WARPS));
    }
    const float factor = merge_ml[qi][source_group][1] == 0.0f
                             ? 0.0f
                             : __expf(merge_ml[qi][source_group][0] -
                                      merged_maximum);
    merge_factor[qi][source_group] = factor;
    float merged_denominator = merge_ml[qi][source_group][1] * factor;
#pragma unroll
    for (int delta = WARPS >> 1; delta > 0; delta >>= 1) {
      merged_denominator +=
          __shfl_xor_sync(group_mask, merged_denominator, delta, WARPS);
    }
    if (source_group == 0) {
      merge_global[qi][0] = merged_maximum;
      merge_global[qi][1] = merged_denominator;
    }
  }
  __syncthreads();

#pragma unroll
  for (int qi = 0; qi < QUERY_CHUNK; ++qi) {
    const float factor = merge_factor[qi][warp];
#pragma unroll
    for (int item = 0; item < 4; ++item) {
      merge_acc[qi][warp][lane * 4 + item] =
          accumulator[qi][item] * factor;
    }
  }
  __syncthreads();

  for (int flat = tid; flat < QUERY_CHUNK * 128; flat += 32 * WARPS) {
    const int qi = flat / 128;
    const int dimension = flat & 127;
    float sum = 0.0f;
#pragma unroll
    for (int source_group = 0; source_group < WARPS; ++source_group) {
      sum += merge_acc[qi][source_group][dimension];
    }
    const int global_qi = query_group * QUERY_CHUNK + qi;
    if (global_qi < GQA) {
      const int q_head = kv_head * GQA + global_qi;
      const int q_row = request * q_heads + q_head;
      partials[(q_row * UV_Q4_SPLITS + split) * 130 + dimension] = sum;
    }
  }
  if (tid < QUERY_CHUNK) {
    const int global_qi = query_group * QUERY_CHUNK + tid;
    if (global_qi < GQA) {
      const int q_head = kv_head * GQA + global_qi;
      const int q_row = request * q_heads + q_head;
      float *partial = partials + (q_row * UV_Q4_SPLITS + split) * 130;
      partial[128] = merge_global[tid][0];
      partial[129] = merge_global[tid][1];
    }
  }
  if constexpr (!INLINE_REDUCE) {
    return;
  } else {
    if (staged_reduce || QUERY_CHUNK < GQA) return;
    __syncthreads();
    __threadfence();
    if (tid == 0) arrival_ticket = atomicAdd(counters + request_head, 1u);
    __syncthreads();
    if (arrival_ticket + 1u != UV_Q4_SPLITS) return;

  // All split CTAs published their partials before incrementing the arrival
  // counter. Compute each query's split weights cooperatively: one
  // thread owns one (query, split), and power-of-two subgroups reduce each
  // query's maximum and denominator.  This pays only QUERY_CHUNK*splits exponentials;
  // the output loop then reuses those weights.
    __threadfence();
    if (tid < QUERY_CHUNK * UV_Q4_SPLITS) {
    const int qi = tid / UV_Q4_SPLITS;
    const int source_split = tid - qi * UV_Q4_SPLITS;
    const int q_head = kv_head * GQA + query_group * QUERY_CHUNK + qi;
    const int q_row = request * q_heads + q_head;
    const float *partial =
        partials + (q_row * UV_Q4_SPLITS + source_split) * 130;
    float merged_maximum = partial[128];
    const unsigned mask = __activemask();
    for (int delta = UV_Q4_SPLITS >> 1; delta > 0; delta >>= 1) {
      merged_maximum = fmaxf(
          merged_maximum,
          __shfl_xor_sync(mask, merged_maximum, delta, UV_Q4_SPLITS));
    }
    const float factor = partial[129] == 0.0f
                             ? 0.0f
                             : __expf(partial[128] - merged_maximum);
    merge_factor[qi][source_split] = factor;
    float merged_denominator = partial[129] * factor;
    for (int delta = UV_Q4_SPLITS >> 1; delta > 0; delta >>= 1) {
      merged_denominator +=
          __shfl_xor_sync(mask, merged_denominator, delta, UV_Q4_SPLITS);
    }
    if (source_split == 0) merge_global[qi][1] = merged_denominator;
    }
    __syncthreads();

    for (int flat = tid; flat < QUERY_CHUNK * 128; flat += 32 * WARPS) {
    const int qi = flat / 128;
    const int dimension = flat & 127;
    const int q_head = kv_head * GQA + query_group * QUERY_CHUNK + qi;
    const int q_row = request * q_heads + q_head;
    float accumulated = 0.0f;
#pragma unroll
    for (int source_split = 0; source_split < UV_Q4_SPLITS; ++source_split) {
      accumulated +=
          partials[(q_row * UV_Q4_SPLITS + source_split) * 130 + dimension] *
          merge_factor[qi][source_split];
    }
    output_bf16[q_row * 128 + dimension] =
        uv_f32_to_bf16(accumulated / merge_global[qi][1]);
    }
    if (tid == 0) counters[request_head] = 0u;
  }
}

// GQA7 decode topology (the explicit `tile16` selector). Four warps first scan
// four tokens apiece, then the same warps own disjoint 32-dimension output
// slices. Reusing a 128-thread CTA avoids reserving registers for four idle
// warps in each phase. Online-softmax state is updated once per 16-token tile
// instead of once per token, and no GQA x warp x dimension merge buffer is
// required.
__device__ __forceinline__ void uv_k8v4_attention_tile16_d128_gqa7(
    const int8_t *__restrict__ query_q8,
    const uint16_t *__restrict__ query_scales,
    const uint8_t *__restrict__ cache,
    const int32_t *__restrict__ block_table,
    const int32_t *__restrict__ seq_lens, int max_blocks, int batch_size,
    int kv_heads, int q_heads, float *__restrict__ partials, int splits) {
  constexpr int kGqa = 7;
  constexpr int kTile = UV_Q4_PAGE_TOKENS;
  constexpr float kSoftmaxScale = 0x1.6a09e6p-4f;
  const int cta = static_cast<int>(blockIdx.x);
  const int request_head = cta / UV_Q4_SPLITS;
  const int split = cta - request_head * UV_Q4_SPLITS;
  const int request = request_head / kv_heads;
  const int kv_head = request_head - request * kv_heads;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  if (request >= batch_size || kv_head >= kv_heads || blockDim.x != 128 ||
      q_heads != kv_heads * kGqa || splits != UV_Q4_SPLITS ||
      max_blocks <= 0) {
    return;
  }

  __shared__ float scores[kGqa][kTile];
  __shared__ float weights[kGqa][kTile];
  __shared__ float query_scale[kGqa];
  __shared__ float key_scale[kTile];
  __shared__ float running_maximum[kGqa];
  __shared__ float running_denominator[kGqa];
  __shared__ float old_accumulator_scale[kGqa];
  __shared__ int32_t physical_block[kTile];

  int32_t query_packed[kGqa];
#pragma unroll
  for (int qi = 0; qi < kGqa; ++qi) {
    const int q_head = kv_head * kGqa + qi;
    const int q_row = request * q_heads + q_head;
    query_packed[qi] = *reinterpret_cast<const int32_t *>(
        query_q8 + static_cast<int64_t>(q_row) * UV_Q4_HEAD_DIM + lane * 4);
  }
  if (tid < kGqa) {
    const int q_head = kv_head * kGqa + tid;
    const int q_row = request * q_heads + q_head;
    query_scale[tid] = uv_f16_to_f32(query_scales[q_row]);
    running_maximum[tid] = -uv_bits_float(0x7f7fffffu);
    running_denominator[tid] = 0.0f;
  }

  float accumulator[kGqa];
#pragma unroll
  for (int qi = 0; qi < kGqa; ++qi) accumulator[qi] = 0.0f;
  __syncthreads();

  const int tokens = seq_lens[request];
  const int tokens_per_split =
      (tokens + UV_Q4_SPLITS - 1) / UV_Q4_SPLITS;
  const int token_begin = split * tokens_per_split;
  const int token_end = min(tokens, token_begin + tokens_per_split);
  const int tiles = token_end > token_begin
                        ? (token_end - token_begin + kTile - 1) / kTile
                        : 0;

#pragma unroll 1
  for (int tile = 0; tile < tiles; ++tile) {
    const int tile_begin = token_begin + tile * kTile;
    const int active_columns = min(kTile, token_end - tile_begin);
    if (tid < kTile) {
      const int token = tile_begin + tid;
      if (tid < active_columns) {
        const int logical_block = token / UV_Q4_PAGE_TOKENS;
        const int block = block_table[
            request * max_blocks + min(logical_block, max_blocks - 1)];
        const int offset = token - logical_block * UV_Q4_PAGE_TOKENS;
        const uint8_t *page =
            cache + (static_cast<int64_t>(block) * kv_heads + kv_head) *
                        UV_K8V4_PAGE_BYTES;
        physical_block[tid] = block;
        key_scale[tid] = uv_f16_to_f32(
            *reinterpret_cast<const uint16_t *>(
                page + UV_Q4_K_SCALE_OFFSET + offset * 2));
      } else {
        physical_block[tid] = 0;
        key_scale[tid] = 0.0f;
      }
    }
    __syncthreads();

#pragma unroll
    for (int token_item = 0; token_item < 4; ++token_item) {
      const int column = warp + token_item * 4;
      if (column < active_columns) {
        const int token = tile_begin + column;
        const int offset = token & (UV_Q4_PAGE_TOKENS - 1);
        const uint8_t *page =
            cache +
            (static_cast<int64_t>(physical_block[column]) * kv_heads +
             kv_head) * UV_K8V4_PAGE_BYTES;
        const int32_t key_packed =
            *reinterpret_cast<const int32_t *>(
                page + UV_K8V4_KEY_PAYLOAD_OFFSET + offset * 128 + lane * 4);
#pragma unroll
        for (int qi = 0; qi < kGqa; ++qi) {
          const int dot_integer = __dp4a(query_packed[qi], key_packed, 0);
          float dot = uv_warp_sum(static_cast<float>(dot_integer));
          dot *= query_scale[qi] * key_scale[column] * kSoftmaxScale;
          if (lane == 0) scores[qi][column] = dot;
        }
      }
    }
    __syncthreads();

    if (lane < kTile) {
#pragma unroll
      for (int query_item = 0; query_item < 2; ++query_item) {
        const int qi = warp + query_item * 4;
        if (qi < kGqa) {
          const float logit = lane < active_columns
                                  ? scores[qi][lane]
                                  : -uv_bits_float(0x7f7fffffu);
          float tile_maximum = logit;
#pragma unroll
          for (int delta = 8; delta > 0; delta >>= 1) {
            tile_maximum = fmaxf(
                tile_maximum,
                __shfl_xor_sync(0x0000ffffu, tile_maximum, delta, kTile));
          }
          const float next_maximum =
              fmaxf(running_maximum[qi], tile_maximum);
          const float weight = lane < active_columns
                                   ? __expf(logit - next_maximum)
                                   : 0.0f;
          weights[qi][lane] = weight;
          float tile_denominator = weight;
#pragma unroll
          for (int delta = 8; delta > 0; delta >>= 1) {
            tile_denominator += __shfl_xor_sync(
                0x0000ffffu, tile_denominator, delta, kTile);
          }
          if (lane == 0) {
            const float old_scale = running_denominator[qi] == 0.0f
                                        ? 0.0f
                                        : __expf(running_maximum[qi] -
                                                 next_maximum);
            old_accumulator_scale[qi] = old_scale;
            running_denominator[qi] =
                running_denominator[qi] * old_scale + tile_denominator;
            running_maximum[qi] = next_maximum;
          }
        }
      }
    }
    __syncthreads();

    const int dimension = warp * 32 + lane;
    float tile_sum[kGqa];
#pragma unroll
    for (int qi = 0; qi < kGqa; ++qi) tile_sum[qi] = 0.0f;
#pragma unroll
    for (int column = 0; column < kTile; ++column) {
      if (column < active_columns) {
        const int token = tile_begin + column;
        const int offset = token & (UV_Q4_PAGE_TOKENS - 1);
        const uint8_t *page =
            cache +
            (static_cast<int64_t>(physical_block[column]) * kv_heads +
             kv_head) * UV_K8V4_PAGE_BYTES;
        unsigned packed = 0;
        if ((lane & 1) == 0) {
          packed = page[UV_K8V4_VALUE_PAYLOAD_OFFSET + offset * 64 +
                        (dimension >> 1)];
        }
        packed = __shfl_sync(0xffffffffu, packed, lane & ~1);
        const int value_code = uv_q4_unpack(
            static_cast<uint8_t>(dimension & 1 ? packed >> 4
                                               : packed & 15u));
        const float value = uv_k8v4_dequantize_value(
            page, offset, dimension, value_code,
            uv_k8v4_value_scale(page, offset, dimension));
#pragma unroll
        for (int qi = 0; qi < kGqa; ++qi) {
          tile_sum[qi] += weights[qi][column] * value;
        }
      }
    }
#pragma unroll
    for (int qi = 0; qi < kGqa; ++qi) {
      accumulator[qi] = accumulator[qi] * old_accumulator_scale[qi] +
                        tile_sum[qi];
    }
    __syncthreads();
  }

  {
    const int dimension = warp * 32 + lane;
#pragma unroll
    for (int qi = 0; qi < kGqa; ++qi) {
      const int q_head = kv_head * kGqa + qi;
      const int q_row = request * q_heads + q_head;
      partials[(q_row * UV_Q4_SPLITS + split) * 130 + dimension] =
          accumulator[qi];
    }
  }
  if (tid < kGqa) {
    const int q_head = kv_head * kGqa + tid;
    const int q_row = request * q_heads + q_head;
    float *partial = partials + (q_row * UV_Q4_SPLITS + split) * 130;
    partial[128] = running_maximum[tid];
    partial[129] = running_denominator[tid];
  }
}

// Page-tiled tensor-core attention for the un-rotated pages (the explicit `tensor16`
// selector). One CTA owns one (request, KV head, split), pads
// the GQA rows to 16, and applies tensor cores to both QK and probability*V.
// Partials are always reduced by a separate kernel; there is no arrival
// counter or last-CTA serialization in this path.
template <int GQA>
__device__ __forceinline__ void uv_k8v4_attention_tc_d128(
    const uint16_t *__restrict__ query_bf16,
    const uint8_t *__restrict__ cache,
    const int32_t *__restrict__ block_table,
    const int32_t *__restrict__ seq_lens, int max_blocks, int batch_size,
    int kv_heads, int q_heads, float softmax_scale,
    float *__restrict__ partials, int splits) {
  constexpr int kTile = 16;
  constexpr int kAccumulatorItems = (GQA * UV_Q4_HEAD_DIM + 255) / 256;
  const int cta = static_cast<int>(blockIdx.x);
  const int request_head = cta / UV_Q4_SPLITS;
  const int split = cta - request_head * UV_Q4_SPLITS;
  const int request = request_head / kv_heads;
  const int kv_head = request_head - request * kv_heads;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  if (request >= batch_size || kv_head >= kv_heads || blockDim.x != 256 ||
      q_heads != kv_heads * GQA || splits != UV_Q4_SPLITS ||
      max_blocks <= 0) {
    return;
  }

  __shared__ __align__(16) __nv_bfloat16 query_tile[kTile * UV_Q4_HEAD_DIM];
  __shared__ __align__(16) __nv_bfloat16 key_tile[kTile * UV_Q4_HEAD_DIM];
  // Column-major [token, output dimension].
  __shared__ __align__(16) __nv_bfloat16 value_tile[UV_Q4_HEAD_DIM * kTile];
  __shared__ __align__(16) float scores[kTile * kTile];
  __shared__ __align__(16) __nv_bfloat16 weights[kTile * kTile];
  __shared__ __align__(16) float page_values[kTile * UV_Q4_HEAD_DIM];
  __shared__ float running_maximum[GQA];
  __shared__ float running_denominator[GQA];
  __shared__ float old_accumulator_scale[GQA];

  for (int flat = tid; flat < kTile * UV_Q4_HEAD_DIM; flat += 256) {
    const int qi = flat >> 7;
    const int dimension = flat & 127;
    uint16_t value = 0;
    if (qi < GQA) {
      const int q_head = kv_head * GQA + qi;
      const int q_row = request * q_heads + q_head;
      value = query_bf16[static_cast<int64_t>(q_row) * UV_Q4_HEAD_DIM +
                         dimension];
    }
    reinterpret_cast<uint16_t *>(query_tile)[flat] = value;
  }
  if (tid < GQA) {
    running_maximum[tid] = -uv_bits_float(0x7f7fffffu);
    running_denominator[tid] = 0.0f;
  }
  float accumulator[kAccumulatorItems];
#pragma unroll
  for (int item = 0; item < kAccumulatorItems; ++item) {
    accumulator[item] = 0.0f;
  }
  __syncthreads();

  const int tokens = seq_lens[request];
  const int tokens_per_split =
      (tokens + UV_Q4_SPLITS - 1) / UV_Q4_SPLITS;
  const int token_begin = split * tokens_per_split;
  const int token_end = min(tokens, token_begin + tokens_per_split);
  const int tiles = token_end > token_begin
                        ? (token_end - token_begin + kTile - 1) / kTile
                        : 0;

#pragma unroll 1
  for (int tile = 0; tile < tiles; ++tile) {
    const int tile_begin = token_begin + tile * kTile;
    for (int flat = tid; flat < kTile * UV_Q4_HEAD_DIM; flat += 256) {
      const int column = flat >> 7;
      const int dimension = flat & 127;
      const int token = tile_begin + column;
      uint16_t key_bf16 = 0;
      uint16_t value_bf16 = 0;
      if (token < token_end) {
        const int logical_block = token / UV_Q4_PAGE_TOKENS;
        const int physical_block = block_table[
            request * max_blocks + min(logical_block, max_blocks - 1)];
        const int offset = token - logical_block * UV_Q4_PAGE_TOKENS;
        const uint8_t *page =
            cache + (static_cast<int64_t>(physical_block) * kv_heads + kv_head) *
                        UV_K8V4_PAGE_BYTES;
        const float key_scale = uv_f16_to_f32(
            *reinterpret_cast<const uint16_t *>(
                page + UV_Q4_K_SCALE_OFFSET + offset * 2));
        const float value_scale =
            uv_k8v4_value_scale(page, offset, dimension);
        const int8_t key_code = static_cast<int8_t>(
            page[UV_K8V4_KEY_PAYLOAD_OFFSET + offset * 128 + dimension]);
        const uint8_t packed = page[
            UV_K8V4_VALUE_PAYLOAD_OFFSET + offset * 64 + (dimension >> 1)];
        const int value_code = uv_q4_unpack(
            dimension & 1 ? packed >> 4 : packed & 15u);
        key_bf16 = uv_f32_to_bf16(static_cast<float>(key_code) * key_scale);
        value_bf16 = uv_f32_to_bf16(uv_k8v4_dequantize_value(
            page, offset, dimension, value_code, value_scale));
      }
      reinterpret_cast<uint16_t *>(key_tile)[column * UV_Q4_HEAD_DIM +
                                               dimension] = key_bf16;
      reinterpret_cast<uint16_t *>(value_tile)[dimension * kTile + column] =
          value_bf16;
    }
    for (int flat = tid; flat < kTile * kTile; flat += 256) {
      reinterpret_cast<uint16_t *>(weights)[flat] = 0;
    }
    __syncthreads();

    if (warp == 0) {
      using namespace nvcuda;
      wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16,
                     wmma::row_major> query_fragment;
      wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16,
                     wmma::col_major> key_fragment;
      wmma::fragment<wmma::accumulator, 16, 16, 16, float> score_fragment;
      wmma::fill_fragment(score_fragment, 0.0f);
#pragma unroll
      for (int dimension = 0; dimension < UV_Q4_HEAD_DIM; dimension += 16) {
        wmma::load_matrix_sync(
            query_fragment, query_tile + dimension, UV_Q4_HEAD_DIM);
        wmma::load_matrix_sync(
            key_fragment, key_tile + dimension, UV_Q4_HEAD_DIM);
        wmma::mma_sync(
            score_fragment, query_fragment, key_fragment, score_fragment);
      }
      wmma::store_matrix_sync(scores, score_fragment, kTile,
                              wmma::mem_row_major);
    }
    __syncthreads();

    if (warp < GQA && lane < kTile) {
      const int active_columns = min(kTile, token_end - tile_begin);
      const float logit = lane < active_columns
                              ? scores[warp * kTile + lane] * softmax_scale
                              : -uv_bits_float(0x7f7fffffu);
      float tile_maximum = logit;
#pragma unroll
      for (int delta = 8; delta > 0; delta >>= 1) {
        tile_maximum = fmaxf(
            tile_maximum,
            __shfl_xor_sync(0x0000ffffu, tile_maximum, delta, 16));
      }
      const float next_maximum =
          fmaxf(running_maximum[warp], tile_maximum);
      const float weight = lane < active_columns
                               ? __expf(logit - next_maximum)
                               : 0.0f;
      float tile_denominator = weight;
#pragma unroll
      for (int delta = 8; delta > 0; delta >>= 1) {
        tile_denominator += __shfl_xor_sync(
            0x0000ffffu, tile_denominator, delta, 16);
      }
      reinterpret_cast<uint16_t *>(weights)[warp * kTile + lane] =
          uv_f32_to_bf16(weight);
      if (lane == 0) {
        const float old_scale = running_denominator[warp] == 0.0f
                                    ? 0.0f
                                    : __expf(running_maximum[warp] -
                                             next_maximum);
        old_accumulator_scale[warp] = old_scale;
        running_denominator[warp] =
            running_denominator[warp] * old_scale + tile_denominator;
        running_maximum[warp] = next_maximum;
      }
    }
    __syncthreads();

    {
      using namespace nvcuda;
      wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16,
                     wmma::row_major> weight_fragment;
      wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16,
                     wmma::col_major> value_fragment;
      wmma::fragment<wmma::accumulator, 16, 16, 16, float> value_accumulator;
      wmma::load_matrix_sync(weight_fragment, weights, kTile);
      wmma::load_matrix_sync(
          value_fragment, value_tile + warp * kTile * kTile, kTile);
      wmma::fill_fragment(value_accumulator, 0.0f);
      wmma::mma_sync(
          value_accumulator, weight_fragment, value_fragment,
          value_accumulator);
      wmma::store_matrix_sync(
          page_values + warp * kTile, value_accumulator, UV_Q4_HEAD_DIM,
          wmma::mem_row_major);
    }
    __syncthreads();

#pragma unroll
    for (int item = 0; item < kAccumulatorItems; ++item) {
      const int flat = tid + item * 256;
      if (flat < GQA * UV_Q4_HEAD_DIM) {
        const int qi = flat >> 7;
        const int dimension = flat & 127;
        accumulator[item] =
            accumulator[item] * old_accumulator_scale[qi] +
            page_values[qi * UV_Q4_HEAD_DIM + dimension];
      }
    }
    __syncthreads();
  }

#pragma unroll
  for (int item = 0; item < kAccumulatorItems; ++item) {
    const int flat = tid + item * 256;
    if (flat < GQA * UV_Q4_HEAD_DIM) {
      const int qi = flat >> 7;
      const int dimension = flat & 127;
      const int q_head = kv_head * GQA + qi;
      const int q_row = request * q_heads + q_head;
      partials[(q_row * UV_Q4_SPLITS + split) * 130 + dimension] =
          accumulator[item];
    }
  }
  if (tid < GQA) {
    const int q_head = kv_head * GQA + tid;
    const int q_row = request * q_heads + q_head;
    float *partial = partials + (q_row * UV_Q4_SPLITS + split) * 130;
    partial[128] = running_maximum[tid];
    partial[129] = running_denominator[tid];
  }
}

// The tensor64 diagnostic kernel keeps Q/K in their exact INT8 domains and
// amortizes synchronization over 64-token tiles. Four warps compute the four
// 16-column QK panels while all eight warps compute 16 output dimensions each.
template <int GQA>
__device__ __forceinline__ void uv_k8v4_attention_tc64_d128(
    const int8_t *__restrict__ query_q8,
    const uint16_t *__restrict__ query_scales,
    const uint8_t *__restrict__ cache,
    const int32_t *__restrict__ block_table,
    const int32_t *__restrict__ seq_lens, int max_blocks, int batch_size,
    int kv_heads, int q_heads, float softmax_scale,
    float *__restrict__ partials, int splits) {
  constexpr int kTile = 64;
  constexpr int kAccumulatorItems = (GQA * UV_Q4_HEAD_DIM + 255) / 256;
  const int cta = static_cast<int>(blockIdx.x);
  const int request_head = cta / UV_Q4_SPLITS;
  const int split = cta - request_head * UV_Q4_SPLITS;
  const int request = request_head / kv_heads;
  const int kv_head = request_head - request * kv_heads;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  if (request >= batch_size || kv_head >= kv_heads || blockDim.x != 256 ||
      q_heads != kv_heads * GQA || splits != UV_Q4_SPLITS ||
      max_blocks <= 0) {
    return;
  }

  __shared__ __align__(16) int8_t query_tile[16 * UV_Q4_HEAD_DIM];
  __shared__ __align__(16) int8_t key_tile[kTile * UV_Q4_HEAD_DIM];
  __shared__ __align__(16) __nv_bfloat16 value_tile[UV_Q4_HEAD_DIM * kTile];
  __shared__ __align__(16) int32_t scores[16 * kTile];
  __shared__ __align__(16) __nv_bfloat16 weights[16 * kTile];
  __shared__ __align__(16) float page_values[16 * UV_Q4_HEAD_DIM];
  __shared__ float q_scale[16];
  __shared__ float key_scale[kTile];
  __shared__ int physical_block[kTile];
  __shared__ float running_maximum[GQA];
  __shared__ float running_denominator[GQA];
  __shared__ float old_accumulator_scale[GQA];

  for (int flat = tid; flat < 16 * UV_Q4_HEAD_DIM; flat += 256) {
    const int qi = flat >> 7;
    const int dimension = flat & 127;
    int8_t value = 0;
    if (qi < GQA) {
      const int q_head = kv_head * GQA + qi;
      const int q_row = request * q_heads + q_head;
      value = query_q8[static_cast<int64_t>(q_row) * UV_Q4_HEAD_DIM +
                       dimension];
    }
    query_tile[flat] = value;
  }
  if (tid < 16) {
    if (tid < GQA) {
      const int q_head = kv_head * GQA + tid;
      const int q_row = request * q_heads + q_head;
      q_scale[tid] = uv_f16_to_f32(query_scales[q_row]);
      running_maximum[tid] = -uv_bits_float(0x7f7fffffu);
      running_denominator[tid] = 0.0f;
    } else {
      q_scale[tid] = 0.0f;
    }
  }
  float accumulator[kAccumulatorItems];
#pragma unroll
  for (int item = 0; item < kAccumulatorItems; ++item) {
    accumulator[item] = 0.0f;
  }
  __syncthreads();

  const int tokens = seq_lens[request];
  const int tokens_per_split =
      (tokens + UV_Q4_SPLITS - 1) / UV_Q4_SPLITS;
  const int token_begin = split * tokens_per_split;
  const int token_end = min(tokens, token_begin + tokens_per_split);
  const int tiles = token_end > token_begin
                        ? (token_end - token_begin + kTile - 1) / kTile
                        : 0;

#pragma unroll 1
  for (int tile = 0; tile < tiles; ++tile) {
    const int tile_begin = token_begin + tile * kTile;
    if (tid < kTile) {
      const int token = tile_begin + tid;
      if (token < token_end) {
        const int logical_block = token / UV_Q4_PAGE_TOKENS;
        const int block = block_table[
            request * max_blocks + min(logical_block, max_blocks - 1)];
        const int offset = token - logical_block * UV_Q4_PAGE_TOKENS;
        const uint8_t *page =
            cache + (static_cast<int64_t>(block) * kv_heads + kv_head) *
                        UV_K8V4_PAGE_BYTES;
        physical_block[tid] = block;
        key_scale[tid] = uv_f16_to_f32(
            *reinterpret_cast<const uint16_t *>(
                page + UV_Q4_K_SCALE_OFFSET + offset * 2));
      } else {
        physical_block[tid] = 0;
        key_scale[tid] = 0.0f;
      }
    }
    __syncthreads();

    for (int flat = tid; flat < kTile * UV_Q4_HEAD_DIM; flat += 256) {
      const int column = flat >> 7;
      const int dimension = flat & 127;
      const int token = tile_begin + column;
      int8_t key_code = 0;
      uint16_t value_bf16 = 0;
      if (token < token_end) {
        const int offset = token & (UV_Q4_PAGE_TOKENS - 1);
        const uint8_t *page =
            cache + (static_cast<int64_t>(physical_block[column]) * kv_heads +
                     kv_head) * UV_K8V4_PAGE_BYTES;
        key_code = static_cast<int8_t>(
            page[UV_K8V4_KEY_PAYLOAD_OFFSET + offset * 128 + dimension]);
        const uint8_t packed = page[
            UV_K8V4_VALUE_PAYLOAD_OFFSET + offset * 64 + (dimension >> 1)];
        const int value_code = uv_q4_unpack(
            dimension & 1 ? packed >> 4 : packed & 15u);
        value_bf16 = uv_f32_to_bf16(uv_k8v4_dequantize_value(
            page, offset, dimension, value_code,
            uv_k8v4_value_scale(page, offset, dimension)));
      }
      key_tile[column * UV_Q4_HEAD_DIM + dimension] = key_code;
      reinterpret_cast<uint16_t *>(value_tile)[dimension * kTile + column] =
          value_bf16;
    }
    for (int flat = tid; flat < 16 * kTile; flat += 256) {
      reinterpret_cast<uint16_t *>(weights)[flat] = 0;
    }
    __syncthreads();

    if (warp < 4) {
      using namespace nvcuda;
      wmma::fragment<wmma::matrix_a, 16, 16, 16, signed char,
                     wmma::row_major> query_fragment;
      wmma::fragment<wmma::matrix_b, 16, 16, 16, signed char,
                     wmma::col_major> key_fragment;
      wmma::fragment<wmma::accumulator, 16, 16, 16, int32_t> score_fragment;
      wmma::fill_fragment(score_fragment, 0);
#pragma unroll
      for (int dimension = 0; dimension < UV_Q4_HEAD_DIM; dimension += 16) {
        wmma::load_matrix_sync(
            query_fragment, query_tile + dimension, UV_Q4_HEAD_DIM);
        wmma::load_matrix_sync(
            key_fragment,
            key_tile + warp * 16 * UV_Q4_HEAD_DIM + dimension,
            UV_Q4_HEAD_DIM);
        wmma::mma_sync(
            score_fragment, query_fragment, key_fragment, score_fragment);
      }
      wmma::store_matrix_sync(
          scores + warp * 16, score_fragment, kTile, wmma::mem_row_major);
    }
    __syncthreads();

    if (warp < GQA) {
      const int column0 = lane;
      const int column1 = lane + 32;
      const int active_columns = min(kTile, token_end - tile_begin);
      const float row_scale = q_scale[warp] * softmax_scale;
      const float logit0 = column0 < active_columns
          ? static_cast<float>(scores[warp * kTile + column0]) * row_scale *
                key_scale[column0]
          : -uv_bits_float(0x7f7fffffu);
      const float logit1 = column1 < active_columns
          ? static_cast<float>(scores[warp * kTile + column1]) * row_scale *
                key_scale[column1]
          : -uv_bits_float(0x7f7fffffu);
      float tile_maximum = fmaxf(logit0, logit1);
#pragma unroll
      for (int delta = 16; delta > 0; delta >>= 1) {
        tile_maximum = fmaxf(
            tile_maximum,
            __shfl_xor_sync(0xffffffffu, tile_maximum, delta));
      }
      const float next_maximum =
          fmaxf(running_maximum[warp], tile_maximum);
      const float weight0 = column0 < active_columns
                                ? __expf(logit0 - next_maximum)
                                : 0.0f;
      const float weight1 = column1 < active_columns
                                ? __expf(logit1 - next_maximum)
                                : 0.0f;
      float tile_denominator = weight0 + weight1;
#pragma unroll
      for (int delta = 16; delta > 0; delta >>= 1) {
        tile_denominator += __shfl_xor_sync(
            0xffffffffu, tile_denominator, delta);
      }
      reinterpret_cast<uint16_t *>(weights)[warp * kTile + column0] =
          uv_f32_to_bf16(weight0);
      reinterpret_cast<uint16_t *>(weights)[warp * kTile + column1] =
          uv_f32_to_bf16(weight1);
      if (lane == 0) {
        const float old_scale = running_denominator[warp] == 0.0f
                                    ? 0.0f
                                    : __expf(running_maximum[warp] -
                                             next_maximum);
        old_accumulator_scale[warp] = old_scale;
        running_denominator[warp] =
            running_denominator[warp] * old_scale + tile_denominator;
        running_maximum[warp] = next_maximum;
      }
    }
    __syncthreads();

    {
      using namespace nvcuda;
      wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16,
                     wmma::row_major> weight_fragment;
      wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16,
                     wmma::col_major> value_fragment;
      wmma::fragment<wmma::accumulator, 16, 16, 16, float> value_accumulator;
      wmma::fill_fragment(value_accumulator, 0.0f);
#pragma unroll
      for (int column = 0; column < kTile; column += 16) {
        wmma::load_matrix_sync(
            weight_fragment, weights + column, kTile);
        wmma::load_matrix_sync(
            value_fragment,
            value_tile + warp * 16 * kTile + column,
            kTile);
        wmma::mma_sync(
            value_accumulator, weight_fragment, value_fragment,
            value_accumulator);
      }
      wmma::store_matrix_sync(
          page_values + warp * 16, value_accumulator, UV_Q4_HEAD_DIM,
          wmma::mem_row_major);
    }
    __syncthreads();

#pragma unroll
    for (int item = 0; item < kAccumulatorItems; ++item) {
      const int flat = tid + item * 256;
      if (flat < GQA * UV_Q4_HEAD_DIM) {
        const int qi = flat >> 7;
        const int dimension = flat & 127;
        accumulator[item] =
            accumulator[item] * old_accumulator_scale[qi] +
            page_values[qi * UV_Q4_HEAD_DIM + dimension];
      }
    }
    __syncthreads();
  }

#pragma unroll
  for (int item = 0; item < kAccumulatorItems; ++item) {
    const int flat = tid + item * 256;
    if (flat < GQA * UV_Q4_HEAD_DIM) {
      const int qi = flat >> 7;
      const int dimension = flat & 127;
      const int q_head = kv_head * GQA + qi;
      const int q_row = request * q_heads + q_head;
      partials[(q_row * UV_Q4_SPLITS + split) * 130 + dimension] =
          accumulator[item];
    }
  }
  if (tid < GQA) {
    const int q_head = kv_head * GQA + tid;
    const int q_row = request * q_heads + q_head;
    float *partial = partials + (q_row * UV_Q4_SPLITS + split) * 130;
    partial[128] = running_maximum[tid];
    partial[129] = running_denominator[tid];
  }
}

// Four-warp tensor-core attention over 16-token tiles. Unlike the tensor16
// diagnostic kernel, this keeps Q/K in INT8, loads four K coordinates and four
// packed V coordinates per transaction, and gives each half-warp one GQA softmax
// row. A 16-token tile (one page when the split is page-aligned) is the compute
// tile, so no decompressed K/V tile is ever written to global memory.
template <int GQA>
__device__ __forceinline__ void uv_k8v4_attention_tc_page16_d128(
    const int8_t *__restrict__ query_q8,
    const uint16_t *__restrict__ query_scales,
    const uint8_t *__restrict__ cache,
    const int32_t *__restrict__ block_table,
    const int32_t *__restrict__ seq_lens, int max_blocks, int batch_size,
    int kv_heads, int q_heads, float softmax_scale,
    float *__restrict__ partials, int splits) {
  constexpr int kTile = UV_Q4_PAGE_TOKENS;
  constexpr int kThreads = 128;
  constexpr int kQueryRows = 16;
  constexpr int kChunks = kTile * UV_Q4_HEAD_DIM / 4;
  constexpr int kAccumulatorItems =
      (GQA * UV_Q4_HEAD_DIM + kThreads - 1) / kThreads;
  const int cta = static_cast<int>(blockIdx.x);
  const int request_head = cta / UV_Q4_SPLITS;
  const int split = cta - request_head * UV_Q4_SPLITS;
  const int request = request_head / kv_heads;
  const int kv_head = request_head - request * kv_heads;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  if (request >= batch_size || kv_head >= kv_heads ||
      blockDim.x != kThreads || q_heads != kv_heads * GQA ||
      splits != UV_Q4_SPLITS || max_blocks <= 0) {
    return;
  }

  __shared__ __align__(16) int8_t query_tile[kQueryRows * UV_Q4_HEAD_DIM];
  __shared__ __align__(16) int8_t key_tile[kTile * UV_Q4_HEAD_DIM];
  __shared__ __align__(16) __nv_bfloat16 value_tile[UV_Q4_HEAD_DIM * kTile];
  __shared__ __align__(16) int32_t scores[kQueryRows * kTile];
  __shared__ __align__(16) __nv_bfloat16 weights[kQueryRows * kTile];
  __shared__ __align__(16) float page_values[kQueryRows * UV_Q4_HEAD_DIM];
  __shared__ float query_scale[kQueryRows];
  __shared__ float key_scale[kTile];
  __shared__ int physical_block[kTile];
  __shared__ float running_maximum[GQA];
  __shared__ float running_denominator[GQA];
  __shared__ float old_accumulator_scale[GQA];

#pragma unroll
  for (int item = 0; item < kQueryRows * UV_Q4_HEAD_DIM / 4 / kThreads;
       ++item) {
    const int chunk = tid + item * kThreads;
    const int qi = chunk >> 5;
    const int dimension = (chunk & 31) * 4;
    uint32_t packed = 0;
    if (qi < GQA) {
      const int q_head = kv_head * GQA + qi;
      const int q_row = request * q_heads + q_head;
      packed = *reinterpret_cast<const uint32_t *>(
          query_q8 + static_cast<int64_t>(q_row) * UV_Q4_HEAD_DIM +
          dimension);
    }
    *reinterpret_cast<uint32_t *>(
        query_tile + qi * UV_Q4_HEAD_DIM + dimension) = packed;
  }
  if (tid < kQueryRows) {
    if (tid < GQA) {
      const int q_head = kv_head * GQA + tid;
      const int q_row = request * q_heads + q_head;
      query_scale[tid] = uv_f16_to_f32(query_scales[q_row]);
      running_maximum[tid] = -uv_bits_float(0x7f7fffffu);
      running_denominator[tid] = 0.0f;
    } else {
      query_scale[tid] = 0.0f;
    }
  }
  float accumulator[kAccumulatorItems];
#pragma unroll
  for (int item = 0; item < kAccumulatorItems; ++item) {
    accumulator[item] = 0.0f;
  }
  __syncthreads();

  const int tokens = seq_lens[request];
  const int tokens_per_split =
      (tokens + UV_Q4_SPLITS - 1) / UV_Q4_SPLITS;
  const int token_begin = split * tokens_per_split;
  const int token_end = min(tokens, token_begin + tokens_per_split);
  const int tiles = token_end > token_begin
                        ? (token_end - token_begin + kTile - 1) / kTile
                        : 0;

#pragma unroll 1
  for (int tile = 0; tile < tiles; ++tile) {
    const int tile_begin = token_begin + tile * kTile;
    if (tid < kTile) {
      const int token = tile_begin + tid;
      if (token < token_end) {
        const int logical_block = token / UV_Q4_PAGE_TOKENS;
        const int block = block_table[
            request * max_blocks + min(logical_block, max_blocks - 1)];
        const int offset = token - logical_block * UV_Q4_PAGE_TOKENS;
        const uint8_t *page =
            cache + (static_cast<int64_t>(block) * kv_heads + kv_head) *
                        UV_K8V4_PAGE_BYTES;
        physical_block[tid] = block;
        key_scale[tid] = uv_f16_to_f32(
            *reinterpret_cast<const uint16_t *>(
                page + UV_Q4_K_SCALE_OFFSET + offset * 2));
      } else {
        physical_block[tid] = 0;
        key_scale[tid] = 0.0f;
      }
    }
    // Payload workers consume the per-token page and scale records populated
    // by the first half-warp. This barrier is required when a split starts in
    // the middle of a physical page as well as for page-aligned tiles.
    __syncthreads();

#pragma unroll
    for (int item = 0; item < kChunks / kThreads; ++item) {
      const int chunk = tid + item * kThreads;
      const int column = chunk >> 5;
      const int dimension = (chunk & 31) * 4;
      const int token = tile_begin + column;
      uint32_t key_packed = 0;
      uint16_t value_packed = 0;
      float value_scale = 0.0f;
      int offset = 0;
      const uint8_t *page = nullptr;
      if (token < token_end) {
        offset = token & (UV_Q4_PAGE_TOKENS - 1);
        page = cache +
               (static_cast<int64_t>(physical_block[column]) * kv_heads +
                kv_head) * UV_K8V4_PAGE_BYTES;
        key_packed = *reinterpret_cast<const uint32_t *>(
            page + UV_K8V4_KEY_PAYLOAD_OFFSET + offset * 128 + dimension);
        value_packed = *reinterpret_cast<const uint16_t *>(
            page + UV_K8V4_VALUE_PAYLOAD_OFFSET + offset * 64 +
            (dimension >> 1));
        value_scale = uv_k8v4_value_scale(page, offset, dimension);
      }
      *reinterpret_cast<uint32_t *>(
          key_tile + column * UV_Q4_HEAD_DIM + dimension) = key_packed;
#pragma unroll
      for (int coordinate = 0; coordinate < 4; ++coordinate) {
        const int code = uv_q4_unpack(static_cast<uint8_t>(
            value_packed >> (coordinate * 4)) & 15u);
        reinterpret_cast<uint16_t *>(value_tile)
            [(dimension + coordinate) * kTile + column] =
                uv_f32_to_bf16(uv_k8v4_dequantize_value(
                    page, offset, dimension + coordinate, code, value_scale));
      }
    }
    for (int flat = tid; flat < kQueryRows * kTile; flat += kThreads) {
      reinterpret_cast<uint16_t *>(weights)[flat] = 0;
    }
    __syncthreads();

    if (warp == 0) {
      using namespace nvcuda;
      wmma::fragment<wmma::matrix_a, 16, 16, 16, signed char,
                     wmma::row_major> query_fragment;
      wmma::fragment<wmma::matrix_b, 16, 16, 16, signed char,
                     wmma::col_major> key_fragment;
      wmma::fragment<wmma::accumulator, 16, 16, 16, int32_t>
          score_fragment;
      wmma::fill_fragment(score_fragment, 0);
#pragma unroll
      for (int dimension = 0; dimension < UV_Q4_HEAD_DIM; dimension += 16) {
        wmma::load_matrix_sync(
            query_fragment, query_tile + dimension, UV_Q4_HEAD_DIM);
        wmma::load_matrix_sync(
            key_fragment, key_tile + dimension, UV_Q4_HEAD_DIM);
        wmma::mma_sync(
            score_fragment, query_fragment, key_fragment, score_fragment);
      }
      wmma::store_matrix_sync(
          scores, score_fragment, kTile, wmma::mem_row_major);
    }
    __syncthreads();

    const int half = lane >> 4;
    const int column = lane & 15;
    const int qi = warp + half * 4;
    if (qi < GQA) {
      const int active_columns = min(kTile, token_end - tile_begin);
      const float logit = column < active_columns
          ? static_cast<float>(scores[qi * kTile + column]) *
                query_scale[qi] * key_scale[column] * softmax_scale
          : -uv_bits_float(0x7f7fffffu);
      float tile_maximum = logit;
      const unsigned half_mask = half == 0 ? 0x0000ffffu : 0xffff0000u;
#pragma unroll
      for (int delta = 8; delta > 0; delta >>= 1) {
        tile_maximum = fmaxf(
            tile_maximum,
            __shfl_xor_sync(half_mask, tile_maximum, delta, 16));
      }
      const float next_maximum =
          fmaxf(running_maximum[qi], tile_maximum);
      const float weight = column < active_columns
                               ? __expf(logit - next_maximum)
                               : 0.0f;
      float tile_denominator = weight;
#pragma unroll
      for (int delta = 8; delta > 0; delta >>= 1) {
        tile_denominator += __shfl_xor_sync(
            half_mask, tile_denominator, delta, 16);
      }
      reinterpret_cast<uint16_t *>(weights)[qi * kTile + column] =
          uv_f32_to_bf16(weight);
      if (column == 0) {
        const float old_scale = running_denominator[qi] == 0.0f
                                    ? 0.0f
                                    : __expf(running_maximum[qi] -
                                             next_maximum);
        old_accumulator_scale[qi] = old_scale;
        running_denominator[qi] =
            running_denominator[qi] * old_scale + tile_denominator;
        running_maximum[qi] = next_maximum;
      }
    }
    __syncthreads();

    using namespace nvcuda;
#pragma unroll
    for (int panel = 0; panel < 2; ++panel) {
      const int dimension = (warp * 2 + panel) * 16;
      wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16,
                     wmma::row_major> weight_fragment;
      wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16,
                     wmma::col_major> value_fragment;
      wmma::fragment<wmma::accumulator, 16, 16, 16, float>
          value_accumulator;
      wmma::load_matrix_sync(weight_fragment, weights, kTile);
      wmma::load_matrix_sync(
          value_fragment, value_tile + dimension * kTile, kTile);
      wmma::fill_fragment(value_accumulator, 0.0f);
      wmma::mma_sync(
          value_accumulator, weight_fragment, value_fragment,
          value_accumulator);
      wmma::store_matrix_sync(
          page_values + dimension, value_accumulator, UV_Q4_HEAD_DIM,
          wmma::mem_row_major);
    }
    __syncthreads();

#pragma unroll
    for (int item = 0; item < kAccumulatorItems; ++item) {
      const int flat = tid + item * kThreads;
      if (flat < GQA * UV_Q4_HEAD_DIM) {
        const int row = flat >> 7;
        const int dimension = flat & 127;
        accumulator[item] =
            accumulator[item] * old_accumulator_scale[row] +
            page_values[row * UV_Q4_HEAD_DIM + dimension];
      }
    }
    __syncthreads();
  }

#pragma unroll
  for (int item = 0; item < kAccumulatorItems; ++item) {
    const int flat = tid + item * kThreads;
    if (flat < GQA * UV_Q4_HEAD_DIM) {
      const int qi = flat >> 7;
      const int dimension = flat & 127;
      const int q_head = kv_head * GQA + qi;
      const int q_row = request * q_heads + q_head;
      partials[(q_row * UV_Q4_SPLITS + split) * 130 + dimension] =
          accumulator[item];
    }
  }
  if (tid < GQA) {
    const int q_head = kv_head * GQA + tid;
    const int q_row = request * q_heads + q_head;
    float *partial = partials + (q_row * UV_Q4_SPLITS + split) * 130;
    partial[128] = running_maximum[tid];
    partial[129] = running_denominator[tid];
  }
}

// Exact two-pass attention, which auto dispatch selects at GQA7 for batch four or
// larger and 8K or longer. The score pass uses INT8 tensor cores over a
// 64-token tile, writes one fp32 logit per query/token, and records the online
// softmax state for each split. Keeping V out of this pass removes the BF16
// value fragments and page-value synchronization from the tensor path.
template <int GQA, int REQUESTS = 1>
__device__ __forceinline__ void uv_k8v4_attention_twopass_score_d128(
    const int8_t *__restrict__ query_q8,
    const uint16_t *__restrict__ query_scales,
    const uint8_t *__restrict__ cache,
    const int32_t *__restrict__ block_table,
    const int32_t *__restrict__ seq_lens, int max_blocks, int batch_size,
    int kv_heads, int q_heads, float softmax_scale,
    float *__restrict__ logits, int logit_stride,
    float *__restrict__ partials, int splits, int range_begin,
    int range_end) {
  constexpr int kTile = 64;
  constexpr int kThreads = 128;
  constexpr int kRows = GQA * REQUESTS;
  constexpr int kQueryRows = ((kRows + 15) / 16) * 16;
  constexpr int kKeyChunks = kTile * UV_Q4_HEAD_DIM / 4;
  static_assert(kRows <= 32, "shared query rows must fit two WMMA panels");
  const int cta = static_cast<int>(blockIdx.x);
  const int request_head = cta / UV_Q4_SPLITS;
  const int split = cta - request_head * UV_Q4_SPLITS;
  const int request_group = request_head / kv_heads;
  const int request = request_group * REQUESTS;
  const int kv_head = request_head - request_group * kv_heads;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  if (request >= batch_size || kv_head >= kv_heads ||
      blockDim.x != kThreads || q_heads != kv_heads * GQA ||
      splits != UV_Q4_SPLITS || max_blocks <= 0 || logit_stride <= 0) {
    return;
  }

  __shared__ __align__(16) int8_t query_tile[kQueryRows * UV_Q4_HEAD_DIM];
  __shared__ __align__(16) int8_t key_tile[kTile * UV_Q4_HEAD_DIM];
  __shared__ __align__(16) int32_t scores[kQueryRows * kTile];
  __shared__ float query_scale[kQueryRows];
  __shared__ float key_scale[kTile];
  __shared__ float running_maximum[kRows];
  __shared__ float running_denominator[kRows];

#pragma unroll
  for (int item = 0; item < kQueryRows * UV_Q4_HEAD_DIM / 4 / kThreads;
       ++item) {
    const int chunk = tid + item * kThreads;
    const int row = chunk >> 5;
    const int dimension = (chunk & 31) * 4;
    uint32_t packed = 0;
    const int request_offset = row / GQA;
    const int qi = row - request_offset * GQA;
    if (row < kRows && request + request_offset < batch_size) {
      const int q_head = kv_head * GQA + qi;
      const int q_row = (request + request_offset) * q_heads + q_head;
      packed = *reinterpret_cast<const uint32_t *>(
          query_q8 + static_cast<int64_t>(q_row) * UV_Q4_HEAD_DIM +
          dimension);
    }
    *reinterpret_cast<uint32_t *>(
        query_tile + row * UV_Q4_HEAD_DIM + dimension) = packed;
  }
  if (tid < kQueryRows) {
    const int request_offset = tid / GQA;
    const int qi = tid - request_offset * GQA;
    if (tid < kRows && request + request_offset < batch_size) {
      const int q_head = kv_head * GQA + qi;
      const int q_row = (request + request_offset) * q_heads + q_head;
      query_scale[tid] = uv_f16_to_f32(query_scales[q_row]);
      running_maximum[tid] = -uv_bits_float(0x7f7fffffu);
      running_denominator[tid] = 0.0f;
    } else {
      query_scale[tid] = 0.0f;
    }
  }
  __syncthreads();

  const int tokens = seq_lens[request];
  const int attention_begin = max(0, min(range_begin, tokens));
  const int attention_end = range_end < 0
                                ? tokens
                                : max(attention_begin, min(range_end, tokens));
  const int attention_tokens = attention_end - attention_begin;
  const int tokens_per_split =
      (attention_tokens + UV_Q4_SPLITS - 1) / UV_Q4_SPLITS;
  const int token_begin = attention_begin + split * tokens_per_split;
  const int token_end = min(attention_end, token_begin + tokens_per_split);
  const int tiles = token_end > token_begin
                        ? (token_end - token_begin + kTile - 1) / kTile
                        : 0;

#pragma unroll 1
  for (int tile = 0; tile < tiles; ++tile) {
    const int tile_begin = token_begin + tile * kTile;
    if (tid < kTile) {
      const int token = tile_begin + tid;
      float scale = 0.0f;
      if (token < token_end) {
        const int logical_block = token / UV_Q4_PAGE_TOKENS;
        const int block = block_table[
            request * max_blocks + min(logical_block, max_blocks - 1)];
        const int offset = token - logical_block * UV_Q4_PAGE_TOKENS;
        const uint8_t *page =
            cache + (static_cast<int64_t>(block) * kv_heads + kv_head) *
                        UV_K8V4_PAGE_BYTES;
        scale = uv_f16_to_f32(*reinterpret_cast<const uint16_t *>(
            page + UV_Q4_K_SCALE_OFFSET + offset * 2));
      }
      key_scale[tid] = scale;
    }
#pragma unroll
    for (int item = 0; item < kKeyChunks / kThreads; ++item) {
      const int chunk = tid + item * kThreads;
      const int column = chunk >> 5;
      const int dimension = (chunk & 31) * 4;
      const int token = tile_begin + column;
      uint32_t packed = 0;
      if (token < token_end) {
        const int logical_block = token / UV_Q4_PAGE_TOKENS;
        const int block = block_table[
            request * max_blocks + min(logical_block, max_blocks - 1)];
        const int offset = token - logical_block * UV_Q4_PAGE_TOKENS;
        const uint8_t *page =
            cache + (static_cast<int64_t>(block) * kv_heads + kv_head) *
                        UV_K8V4_PAGE_BYTES;
        packed = *reinterpret_cast<const uint32_t *>(
            page + UV_K8V4_KEY_PAYLOAD_OFFSET + offset * 128 + dimension);
      }
      *reinterpret_cast<uint32_t *>(
          key_tile + column * UV_Q4_HEAD_DIM + dimension) = packed;
    }
    __syncthreads();

    // Four independent warps own the four 16-token panels. Each warp walks
    // one or two 16-row query panels so a four-request shared prefix still
    // loads every K tile only once.
    if (warp < kTile / 16) {
      using namespace nvcuda;
      const int panel = warp;
      wmma::fragment<wmma::matrix_a, 16, 16, 16, signed char,
                     wmma::row_major> query_fragment;
      wmma::fragment<wmma::matrix_b, 16, 16, 16, signed char,
                     wmma::col_major> key_fragment;
      wmma::fragment<wmma::accumulator, 16, 16, 16, int32_t>
          score_fragment;
      for (int row_panel = 0; row_panel < kQueryRows / 16; ++row_panel) {
        wmma::fill_fragment(score_fragment, 0);
#pragma unroll
        for (int dimension = 0; dimension < UV_Q4_HEAD_DIM;
             dimension += 16) {
          wmma::load_matrix_sync(
              query_fragment,
              query_tile + row_panel * 16 * UV_Q4_HEAD_DIM + dimension,
              UV_Q4_HEAD_DIM);
          wmma::load_matrix_sync(
              key_fragment,
              key_tile + panel * 16 * UV_Q4_HEAD_DIM + dimension,
              UV_Q4_HEAD_DIM);
          wmma::mma_sync(
              score_fragment, query_fragment, key_fragment, score_fragment);
        }
        wmma::store_matrix_sync(
            scores + row_panel * 16 * kTile + panel * 16,
            score_fragment, kTile, wmma::mem_row_major);
      }
    }
    __syncthreads();

    const int half = lane >> 4;
    const int lane_in_half = lane & 15;
    const int first_row = warp + half * 4;
#pragma unroll
    for (int row = first_row; row < kRows; row += 8) {
      const int request_offset = row / GQA;
      if (request + request_offset >= batch_size) continue;
      const int active_columns = min(kTile, token_end - tile_begin);
      float local_logits[kTile / 16];
      float local_maximum = -uv_bits_float(0x7f7fffffu);
#pragma unroll
      for (int item = 0; item < kTile / 16; ++item) {
        const int column = lane_in_half + item * 16;
        const float logit = column < active_columns
            ? static_cast<float>(scores[row * kTile + column]) *
                  query_scale[row] * key_scale[column] * softmax_scale
            : -uv_bits_float(0x7f7fffffu);
        local_logits[item] = logit;
        local_maximum = fmaxf(local_maximum, logit);
        if (column < active_columns) {
          const int qi = row - request_offset * GQA;
          const int q_head = kv_head * GQA + qi;
          const int q_row = (request + request_offset) * q_heads + q_head;
          logits[static_cast<int64_t>(q_row) * logit_stride +
                 tile_begin + column] = logit;
        }
      }
      const unsigned half_mask = half == 0 ? 0x0000ffffu : 0xffff0000u;
#pragma unroll
      for (int delta = 8; delta > 0; delta >>= 1) {
        local_maximum = fmaxf(
            local_maximum,
            __shfl_xor_sync(half_mask, local_maximum, delta, 16));
      }
      // Only the half-warp leader touches the persistent softmax state.  A
      // collective load here is tempting, but it races the leader's update
      // under independent thread scheduling even though the following
      // shuffles keep the numerical result stable.  Broadcast both previous
      // values explicitly so the shared-memory ownership is unambiguous.
      float previous_maximum = -uv_bits_float(0x7f7fffffu);
      float previous_denominator = 0.0f;
      if (lane_in_half == 0) {
        previous_maximum = running_maximum[row];
        previous_denominator = running_denominator[row];
      }
      previous_maximum = __shfl_sync(
          half_mask, previous_maximum, 0, 16);
      previous_denominator = __shfl_sync(
          half_mask, previous_denominator, 0, 16);
      const float next_maximum =
          fmaxf(previous_maximum, local_maximum);
      float local_denominator = 0.0f;
#pragma unroll
      for (int item = 0; item < kTile / 16; ++item) {
        const int column = lane_in_half + item * 16;
        if (column < active_columns) {
          local_denominator += __expf(local_logits[item] - next_maximum);
        }
      }
#pragma unroll
      for (int delta = 8; delta > 0; delta >>= 1) {
        local_denominator += __shfl_xor_sync(
            half_mask, local_denominator, delta, 16);
      }
      if (lane_in_half == 0) {
        const float old_scale = previous_denominator == 0.0f
                                    ? 0.0f
                                    : __expf(previous_maximum -
                                             next_maximum);
        running_denominator[row] =
            previous_denominator * old_scale + local_denominator;
        running_maximum[row] = next_maximum;
      }
    }
    __syncthreads();
  }

  if (tid < kRows) {
    const int request_offset = tid / GQA;
    const int qi = tid - request_offset * GQA;
    if (request + request_offset >= batch_size) return;
    const int q_head = kv_head * GQA + qi;
    const int q_row = (request + request_offset) * q_heads + q_head;
    float *partial = partials + (q_row * UV_Q4_SPLITS + split) * 130;
    partial[128] = running_maximum[tid];
    partial[129] = running_denominator[tid];
  }
}

// Transposed fixed-maximum value product for one request, or two or four requests
// sharing physical V pages. PTX m16n8k16 maps each seven-row GQA group onto 7/8 N
// columns instead of 7/16 WMMA M rows. Each warp owns 16 output dimensions and
// keeps four FP32 accumulator elements per eight-row panel live for the full
// split. The PTX fragment coordinates below follow the published m16n8k16
// row/col BF16 layout.
template <int GQA, int REQUESTS = 1>
__device__ __forceinline__ void uv_k8v4_attention_twopass_value_n8_d128(
    const uint8_t *__restrict__ cache,
    const int32_t *__restrict__ block_table,
    const int32_t *__restrict__ seq_lens, int max_blocks, int batch_size,
    int kv_heads, int q_heads, const float *__restrict__ logits,
    int logit_stride, float *__restrict__ partials, int splits,
    int range_begin, int range_end) {
  constexpr int kTile = 64;
  constexpr int kThreads = 256;
  constexpr int kRows = GQA * REQUESTS;
  constexpr int kPanels = (kRows + 7) / 8;
  constexpr int kQueryColumns = kPanels * 8;
  constexpr int kPackedChunks = kTile * (UV_Q4_HEAD_DIM / 2) / 4;
  constexpr int kWeightItems = kQueryColumns * kTile / kThreads;
  constexpr int kValueItems = kPackedChunks / kThreads;
  static_assert(kRows <= 32, "shared GQA rows must fit four MMA N panels");
  const int cta = static_cast<int>(blockIdx.x);
  const int request_head = cta / UV_Q4_SPLITS;
  const int split = cta - request_head * UV_Q4_SPLITS;
  const int request_group = request_head / kv_heads;
  const int request = request_group * REQUESTS;
  const int kv_head = request_head - request_group * kv_heads;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  if (request >= batch_size || kv_head >= kv_heads ||
      blockDim.x != kThreads || q_heads != kv_heads * GQA ||
      splits != UV_Q4_SPLITS || max_blocks <= 0 || logit_stride <= 0) {
    return;
  }

  __shared__ __align__(16) __nv_bfloat16 weights[kQueryColumns * kTile];
  __shared__ __align__(16) uint8_t packed_values[
      kTile * (UV_Q4_HEAD_DIM / 2)];
  __shared__ __align__(16) uint16_t protected_records[
      UV_K8V4_SPARSE8 ? kTile * UV_K8V4_PROTECTED_RECORD_WORDS : 1];
  __shared__ uint64_t implicit_pair_masks[
      UV_K8V4_SPARSE8_I5F8 ? kTile : 1];
  __shared__ uint16_t decoded_i5_rescues[
      UV_K8V4_SPARSE8_I5F8 ? kTile * UV_K8V4_PROTECTED_VALUES : 1];
  __shared__ float value_scale[kTile][UV_K8V4_VALUE_GROUPS];
  __shared__ float row_maximum[kQueryColumns];
  __shared__ int physical_block[kTile];

  float accumulators[kPanels][4];
#pragma unroll
  for (int panel = 0; panel < kPanels; ++panel) {
#pragma unroll
    for (int item = 0; item < 4; ++item) accumulators[panel][item] = 0.0f;
  }

  const int tokens = seq_lens[request];
  const int attention_begin = max(0, min(range_begin, tokens));
  const int attention_end = range_end < 0
                                ? tokens
                                : max(attention_begin, min(range_end, tokens));
  const int attention_tokens = attention_end - attention_begin;
  const int tokens_per_split =
      (attention_tokens + UV_Q4_SPLITS - 1) / UV_Q4_SPLITS;
  const int token_begin = attention_begin + split * tokens_per_split;
  const int token_end = min(attention_end, token_begin + tokens_per_split);
  const int tiles = token_end > token_begin
                        ? (token_end - token_begin + kTile - 1) / kTile
                        : 0;

  if (tid < kQueryColumns) {
    const int request_offset = tid / GQA;
    const int qi = tid - request_offset * GQA;
    float maximum = -uv_bits_float(0x7f7fffffu);
    if (tid < kRows && request + request_offset < batch_size) {
      const int q_head = kv_head * GQA + qi;
      const int q_row = (request + request_offset) * q_heads + q_head;
      maximum = partials[(q_row * UV_Q4_SPLITS + split) * 130 + 128];
    }
    row_maximum[tid] = maximum;
  }
  __syncthreads();

#pragma unroll 1
  for (int tile = 0; tile < tiles; ++tile) {
    const int tile_begin = token_begin + tile * kTile;
    const int active_columns = min(kTile, token_end - tile_begin);
    if (tid < kTile) {
      const int token = tile_begin + tid;
      int block = 0;
      if (token < token_end) {
        const int logical_block = token / UV_Q4_PAGE_TOKENS;
        block = block_table[
            request * max_blocks + min(logical_block, max_blocks - 1)];
      }
      physical_block[tid] = block;
    }
    __syncthreads();

    for (int flat = tid; flat < kTile * UV_K8V4_VALUE_GROUPS;
         flat += kThreads) {
      const int column = flat / UV_K8V4_VALUE_GROUPS;
      const int group = flat - column * UV_K8V4_VALUE_GROUPS;
      const int token = tile_begin + column;
      float scale = 0.0f;
      if (token < token_end) {
        const int offset = token & (UV_Q4_PAGE_TOKENS - 1);
        const uint8_t *page =
            cache + (static_cast<int64_t>(physical_block[column]) * kv_heads +
                     kv_head) * UV_K8V4_PAGE_BYTES;
        scale = uv_k8v4_value_scale(
            page, offset, group * UV_K8V4_VALUE_GROUP_SIZE);
      }
      value_scale[column][group] = scale;
    }
#if UV_K8V4_SPARSE8
    for (int flat = tid; flat < kTile * UV_K8V4_PROTECTED_RECORD_WORDS;
         flat += kThreads) {
      const int column = flat / UV_K8V4_PROTECTED_RECORD_WORDS;
      const int word = flat - column * UV_K8V4_PROTECTED_RECORD_WORDS;
      const int token = tile_begin + column;
      uint16_t record = 0;
      if (token < token_end) {
        const int offset = token & (UV_Q4_PAGE_TOKENS - 1);
        const uint8_t *page =
            cache + (static_cast<int64_t>(physical_block[column]) * kv_heads +
                     kv_head) * UV_K8V4_PAGE_BYTES;
        record = *reinterpret_cast<const uint16_t *>(
            page + UV_K8V4_PROTECTED_PAYLOAD_OFFSET +
            offset * UV_K8V4_PROTECTED_ROW_BYTES + word * 2);
      }
      protected_records[flat] = record;
    }
#endif
    __syncthreads();

#pragma unroll
    for (int item = 0; item < kValueItems; ++item) {
      const int chunk = tid + item * kThreads;
      const int column = chunk >> 4;
      const int byte_offset = (chunk & 15) * 4;
      const int token = tile_begin + column;
      uint32_t packed = 0;
      if (token < token_end) {
        const int offset = token & (UV_Q4_PAGE_TOKENS - 1);
        const uint8_t *page =
            cache +
            (static_cast<int64_t>(physical_block[column]) * kv_heads +
             kv_head) * UV_K8V4_PAGE_BYTES;
        packed = *reinterpret_cast<const uint32_t *>(
            page + UV_K8V4_VALUE_PAYLOAD_OFFSET + offset * 64 + byte_offset);
      }
      *reinterpret_cast<uint32_t *>(
          packed_values + column * (UV_Q4_HEAD_DIM / 2) + byte_offset) =
              packed;
    }
#pragma unroll
    for (int item = 0; item < kWeightItems; ++item) {
      const int flat = tid + item * kThreads;
      const int row = flat / kTile;
      const int column = flat - row * kTile;
      const int request_offset = row / GQA;
      const int qi = row - request_offset * GQA;
      float weight = 0.0f;
      if (row < kRows && column < active_columns &&
          request + request_offset < batch_size) {
        const int q_head = kv_head * GQA + qi;
        const int q_row = (request + request_offset) * q_heads + q_head;
        const float logit =
            logits[static_cast<int64_t>(q_row) * logit_stride +
                   tile_begin + column];
        weight = __expf(logit - row_maximum[row]);
      }
      reinterpret_cast<uint16_t *>(weights)[flat] = uv_f32_to_bf16(weight);
    }
    __syncthreads();
#if UV_K8V4_SPARSE8_I5F8
    for (int flat = tid; flat < kTile * UV_K8V4_PROTECTED_VALUES;
         flat += kThreads) {
      const int column = flat / UV_K8V4_PROTECTED_VALUES;
      const int rank = flat - column * UV_K8V4_PROTECTED_VALUES;
      const uint8_t *payload = reinterpret_cast<const uint8_t *>(
          protected_records + column * UV_K8V4_PROTECTED_RECORD_WORDS);
      uint64_t packed_codes = 0ull;
#pragma unroll
      for (int byte = 0; byte < 5; ++byte) {
        packed_codes |=
            static_cast<uint64_t>(payload[1 + byte]) << (byte * 8);
      }
      const int bits =
          static_cast<int>((packed_codes >> (rank * 5)) & 31ull);
      const int rescue_code = (bits ^ 16) - 16;
      decoded_i5_rescues[flat] = uv_f32_to_bf16(
          static_cast<float>(rescue_code) * uv_fp8_e4m3_to_f32(payload[0]));
    }
    // Eight warps reconstruct eight token masks apiece. Two ballots cover
    // all 64 adjacent pairs, replacing 64 serial byte tests per token.
#pragma unroll
    for (int item = 0; item < kTile / 8; ++item) {
      const int column = warp + item * 8;
      const uint8_t low_pair =
          packed_values[column * (UV_Q4_HEAD_DIM / 2) + lane];
      const uint8_t high_pair =
          packed_values[column * (UV_Q4_HEAD_DIM / 2) + lane + 32];
      const uint32_t low_mask = __ballot_sync(
          0xffffffffu, (low_pair & 15u) == 8u || (low_pair >> 4) == 8u);
      const uint32_t high_mask = __ballot_sync(
          0xffffffffu, (high_pair & 15u) == 8u || (high_pair >> 4) == 8u);
      if (lane == 0) {
        implicit_pair_masks[column] = static_cast<uint64_t>(low_mask) |
            (static_cast<uint64_t>(high_mask) << 32);
      }
    }
    __syncthreads();
#endif

    const int group = lane >> 2;
    const int thread_in_group = lane & 3;
    const int dimension0 = warp * 16 + group;
    const int dimension1 = dimension0 + 8;
    const int query0 = thread_in_group * 2;
    const uint16_t *weight_bits = reinterpret_cast<const uint16_t *>(
        weights);
#pragma unroll
    for (int column = 0; column < kTile; column += 16) {
      const int k0 = column + thread_in_group * 2;
      const int k1 = k0 + 1;
      const int k8 = k0 + 8;
      const int k9 = k1 + 8;
      const uint32_t a0 =
          static_cast<uint32_t>(
              uv_k8v4_tile_bf16(
                  packed_values, protected_records, decoded_i5_rescues,
                  implicit_pair_masks,
                  k0, dimension0,
                  value_scale[k0][dimension0 / UV_K8V4_VALUE_GROUP_SIZE])) |
          (static_cast<uint32_t>(
              uv_k8v4_tile_bf16(
                  packed_values, protected_records, decoded_i5_rescues,
                  implicit_pair_masks,
                  k1, dimension0,
                  value_scale[k1][dimension0 / UV_K8V4_VALUE_GROUP_SIZE])) << 16);
      const uint32_t a1 =
          static_cast<uint32_t>(
              uv_k8v4_tile_bf16(
                  packed_values, protected_records, decoded_i5_rescues,
                  implicit_pair_masks,
                  k0, dimension1,
                  value_scale[k0][dimension1 / UV_K8V4_VALUE_GROUP_SIZE])) |
          (static_cast<uint32_t>(
              uv_k8v4_tile_bf16(
                  packed_values, protected_records, decoded_i5_rescues,
                  implicit_pair_masks,
                  k1, dimension1,
                  value_scale[k1][dimension1 / UV_K8V4_VALUE_GROUP_SIZE])) << 16);
      const uint32_t a2 =
          static_cast<uint32_t>(
              uv_k8v4_tile_bf16(
                  packed_values, protected_records, decoded_i5_rescues,
                  implicit_pair_masks,
                  k8, dimension0,
                  value_scale[k8][dimension0 / UV_K8V4_VALUE_GROUP_SIZE])) |
          (static_cast<uint32_t>(
              uv_k8v4_tile_bf16(
                  packed_values, protected_records, decoded_i5_rescues,
                  implicit_pair_masks,
                  k9, dimension0,
                  value_scale[k9][dimension0 / UV_K8V4_VALUE_GROUP_SIZE])) << 16);
      const uint32_t a3 =
          static_cast<uint32_t>(
              uv_k8v4_tile_bf16(
                  packed_values, protected_records, decoded_i5_rescues,
                  implicit_pair_masks,
                  k8, dimension1,
                  value_scale[k8][dimension1 / UV_K8V4_VALUE_GROUP_SIZE])) |
          (static_cast<uint32_t>(
              uv_k8v4_tile_bf16(
                  packed_values, protected_records, decoded_i5_rescues,
                  implicit_pair_masks,
                  k9, dimension1,
                  value_scale[k9][dimension1 / UV_K8V4_VALUE_GROUP_SIZE])) << 16);
#pragma unroll
      for (int panel = 0; panel < kPanels; ++panel) {
        const int query_group = panel * 8 + group;
        const uint32_t b0 =
            static_cast<uint32_t>(
                weight_bits[query_group * kTile + k0]) |
            (static_cast<uint32_t>(
                weight_bits[query_group * kTile + k1]) << 16);
        const uint32_t b1 =
            static_cast<uint32_t>(
                weight_bits[query_group * kTile + k8]) |
            (static_cast<uint32_t>(
                weight_bits[query_group * kTile + k9]) << 16);
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
            "{%0, %1, %2, %3};\n"
            : "+f"(accumulators[panel][0]),
              "+f"(accumulators[panel][1]),
              "+f"(accumulators[panel][2]),
              "+f"(accumulators[panel][3])
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
      }
    }
    __syncthreads();
  }

  const int group = lane >> 2;
  const int thread_in_group = lane & 3;
  const int query0 = thread_in_group * 2;
  const int dimension0 = warp * 16 + group;
  const int dimension1 = dimension0 + 8;
#pragma unroll
  for (int panel = 0; panel < kPanels; ++panel) {
    const int row0 = panel * 8 + query0;
    if (row0 < kRows) {
      const int request_offset = row0 / GQA;
      const int qi = row0 - request_offset * GQA;
      if (request + request_offset < batch_size) {
        const int q_head = kv_head * GQA + qi;
        const int q_row = (request + request_offset) * q_heads + q_head;
        partials[(q_row * UV_Q4_SPLITS + split) * 130 + dimension0] =
            accumulators[panel][0];
        partials[(q_row * UV_Q4_SPLITS + split) * 130 + dimension1] =
            accumulators[panel][2];
      }
    }
    if (row0 + 1 < kRows) {
      const int request_offset = (row0 + 1) / GQA;
      const int qi = row0 + 1 - request_offset * GQA;
      if (request + request_offset < batch_size) {
        const int q_head = kv_head * GQA + qi;
        const int q_row = (request + request_offset) * q_heads + q_head;
        partials[(q_row * UV_Q4_SPLITS + split) * 130 + dimension0] =
            accumulators[panel][1];
        partials[(q_row * UV_Q4_SPLITS + split) * 130 + dimension1] =
            accumulators[panel][3];
      }
    }
  }
}

// Scalar value pass for the explicit two-pass selectors that do not use the
// m16n8k16 value pass (`tensor_twopass`): each thread owns one output coordinate
// and applies all active query rows. Auto dispatch, private tails and the
// shared-prefix groups use the m16n8k16 value pass above.
template <int GQA, int REQUESTS = 1>
__device__ __forceinline__ void uv_k8v4_attention_twopass_value_d128(
    const uint8_t *__restrict__ cache,
    const int32_t *__restrict__ block_table,
    const int32_t *__restrict__ seq_lens, int max_blocks, int batch_size,
    int kv_heads, int q_heads, const float *__restrict__ logits,
    int logit_stride, float *__restrict__ partials, int splits,
    int range_begin, int range_end) {
  constexpr int kTile = 64;
  constexpr int kThreads = 128;
  constexpr int kRows = GQA * REQUESTS;
  constexpr int kPackedChunks = kTile * (UV_Q4_HEAD_DIM / 2) / 4;
  constexpr int kWeightItems = (kRows * kTile + kThreads - 1) / kThreads;
  static_assert(kRows <= 16, "paired query rows must fit one value tile");
  const int cta = static_cast<int>(blockIdx.x);
  const int request_head = cta / UV_Q4_SPLITS;
  const int split = cta - request_head * UV_Q4_SPLITS;
  const int request_group = request_head / kv_heads;
  const int request = request_group * REQUESTS;
  const int kv_head = request_head - request_group * kv_heads;
  const int tid = static_cast<int>(threadIdx.x);
  if (request >= batch_size || kv_head >= kv_heads ||
      blockDim.x != kThreads || q_heads != kv_heads * GQA ||
      splits != UV_Q4_SPLITS || max_blocks <= 0 || logit_stride <= 0) {
    return;
  }

  __shared__ __align__(16) uint8_t packed_values[
      kTile * (UV_Q4_HEAD_DIM / 2)];
  __shared__ __align__(16) uint16_t protected_records[
      UV_K8V4_SPARSE8 ? kTile * UV_K8V4_PROTECTED_RECORD_WORDS : 1];
  __shared__ float value_scale[kTile][UV_K8V4_VALUE_GROUPS];
  __shared__ float weights[kRows * kTile];

  float accumulator[kRows];
#pragma unroll
  for (int row = 0; row < kRows; ++row) accumulator[row] = 0.0f;

  const int tokens = seq_lens[request];
  const int attention_begin = max(0, min(range_begin, tokens));
  const int attention_end = range_end < 0
                                ? tokens
                                : max(attention_begin, min(range_end, tokens));
  const int attention_tokens = attention_end - attention_begin;
  const int tokens_per_split =
      (attention_tokens + UV_Q4_SPLITS - 1) / UV_Q4_SPLITS;
  const int token_begin = attention_begin + split * tokens_per_split;
  const int token_end = min(attention_end, token_begin + tokens_per_split);
  const int tiles = token_end > token_begin
                        ? (token_end - token_begin + kTile - 1) / kTile
                        : 0;

#pragma unroll 1
  for (int tile = 0; tile < tiles; ++tile) {
    const int tile_begin = token_begin + tile * kTile;
    const int active_columns = min(kTile, token_end - tile_begin);
    for (int flat = tid; flat < kTile * UV_K8V4_VALUE_GROUPS;
         flat += kThreads) {
      const int column = flat / UV_K8V4_VALUE_GROUPS;
      const int group = flat - column * UV_K8V4_VALUE_GROUPS;
      const int token = tile_begin + column;
      float scale = 0.0f;
      if (token < token_end) {
        const int logical_block = token / UV_Q4_PAGE_TOKENS;
        const int block = block_table[
            request * max_blocks + min(logical_block, max_blocks - 1)];
        const int offset = token - logical_block * UV_Q4_PAGE_TOKENS;
        const uint8_t *page =
            cache + (static_cast<int64_t>(block) * kv_heads + kv_head) *
                        UV_K8V4_PAGE_BYTES;
        scale = uv_k8v4_value_scale(
            page, offset, group * UV_K8V4_VALUE_GROUP_SIZE);
      }
      value_scale[column][group] = scale;
    }
#if UV_K8V4_SPARSE8
    for (int flat = tid; flat < kTile * UV_K8V4_PROTECTED_RECORD_WORDS;
         flat += kThreads) {
      const int column = flat / UV_K8V4_PROTECTED_RECORD_WORDS;
      const int word = flat - column * UV_K8V4_PROTECTED_RECORD_WORDS;
      const int token = tile_begin + column;
      uint16_t record = 0;
      if (token < token_end) {
        const int logical_block = token / UV_Q4_PAGE_TOKENS;
        const int block = block_table[
            request * max_blocks + min(logical_block, max_blocks - 1)];
        const int offset = token - logical_block * UV_Q4_PAGE_TOKENS;
        const uint8_t *page =
            cache + (static_cast<int64_t>(block) * kv_heads + kv_head) *
                        UV_K8V4_PAGE_BYTES;
        record = *reinterpret_cast<const uint16_t *>(
            page + UV_K8V4_PROTECTED_PAYLOAD_OFFSET +
            offset * UV_K8V4_PROTECTED_ROW_BYTES + word * 2);
      }
      protected_records[flat] = record;
    }
#endif
#pragma unroll
    for (int item = 0; item < kPackedChunks / kThreads; ++item) {
      const int chunk = tid + item * kThreads;
      const int column = chunk >> 4;
      const int byte_offset = (chunk & 15) * 4;
      const int token = tile_begin + column;
      uint32_t packed = 0;
      if (token < token_end) {
        const int logical_block = token / UV_Q4_PAGE_TOKENS;
        const int block = block_table[
            request * max_blocks + min(logical_block, max_blocks - 1)];
        const int offset = token - logical_block * UV_Q4_PAGE_TOKENS;
        const uint8_t *page =
            cache + (static_cast<int64_t>(block) * kv_heads + kv_head) *
                        UV_K8V4_PAGE_BYTES;
        packed = *reinterpret_cast<const uint32_t *>(
            page + UV_K8V4_VALUE_PAYLOAD_OFFSET + offset * 64 + byte_offset);
      }
      *reinterpret_cast<uint32_t *>(
          packed_values + column * 64 + byte_offset) = packed;
    }
#pragma unroll
    for (int item = 0; item < kWeightItems; ++item) {
      const int flat = tid + item * kThreads;
      if (flat < kRows * kTile) {
        const int row = flat / kTile;
        const int column = flat - row * kTile;
        const int request_offset = row / GQA;
        const int qi = row - request_offset * GQA;
        float weight = 0.0f;
        if (column < active_columns &&
            request + request_offset < batch_size) {
          const int q_head = kv_head * GQA + qi;
          const int q_row = (request + request_offset) * q_heads + q_head;
          const float maximum =
              partials[(q_row * UV_Q4_SPLITS + split) * 130 + 128];
          const float logit =
              logits[static_cast<int64_t>(q_row) * logit_stride +
                     tile_begin + column];
          weight = __expf(logit - maximum);
        }
        weights[flat] = weight;
      }
    }
    __syncthreads();

    const int byte_in_row = tid >> 1;
    const int nibble_shift = (tid & 1) * 4;
#pragma unroll 1
    for (int column = 0; column < active_columns; ++column) {
      const int code = uv_q4_unpack(
          (packed_values[column * 64 + byte_in_row] >> nibble_shift) & 15u);
      const float value = uv_k8v4_dequantize_value_records(
          protected_records + column * UV_K8V4_PROTECTED_RECORD_WORDS,
          packed_values + column * 64, 0ull, tid, code,
          value_scale[column][tid / UV_K8V4_VALUE_GROUP_SIZE]);
#pragma unroll
      for (int row = 0; row < kRows; ++row) {
        accumulator[row] += weights[row * kTile + column] * value;
      }
    }
    __syncthreads();
  }

#pragma unroll
  for (int row = 0; row < kRows; ++row) {
    const int request_offset = row / GQA;
    if (request + request_offset >= batch_size) continue;
    const int qi = row - request_offset * GQA;
    const int q_head = kv_head * GQA + qi;
    const int q_row = (request + request_offset) * q_heads + q_head;
    partials[(q_row * UV_Q4_SPLITS + split) * 130 + tid] = accumulator[row];
  }
}

// Exact fused split (an explicit diagnostic, kernels/ABI.md).  At S64 a 32K context gives
// each CTA at most 512 tokens, so all logits fit in shared memory.  The CTA
// scans K, establishes the exact split maximum/denominator, then scans packed
// V without a global logit round trip or a second kernel launch.
template <int GQA>
__device__ __forceinline__ void uv_k8v4_attention_twopass_fused_d128(
    const int8_t *__restrict__ query_q8,
    const uint16_t *__restrict__ query_scales,
    const uint8_t *__restrict__ cache,
    const int32_t *__restrict__ block_table,
    const int32_t *__restrict__ seq_lens, int max_blocks, int batch_size,
    int kv_heads, int q_heads, float softmax_scale,
    float *__restrict__ partials, int splits) {
  constexpr int kTile = 64;
  constexpr int kThreads = 128;
  constexpr int kQueryRows = 16;
  // S128 is the occupancy-oriented fused profile for <=32K contexts; halving
  // its logit window keeps the GQA7 CTA below 32 KiB of shared memory.
  constexpr int kMaxTokens = UV_Q4_SPLITS >= 128 ? 256 : 512;
  constexpr int kKeyChunks = kTile * UV_Q4_HEAD_DIM / 4;
  constexpr int kPackedChunks = kTile * (UV_Q4_HEAD_DIM / 2) / 4;
  constexpr int kWeightItems = (GQA * kTile + kThreads - 1) / kThreads;
  const int cta = static_cast<int>(blockIdx.x);
  const int request_head = cta / UV_Q4_SPLITS;
  const int split = cta - request_head * UV_Q4_SPLITS;
  const int request = request_head / kv_heads;
  const int kv_head = request_head - request * kv_heads;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  if (request >= batch_size || kv_head >= kv_heads ||
      blockDim.x != kThreads || q_heads != kv_heads * GQA ||
      splits != UV_Q4_SPLITS || max_blocks <= 0) {
    return;
  }

  const int tokens = seq_lens[request];
  const int tokens_per_split = (tokens + UV_Q4_SPLITS - 1) / UV_Q4_SPLITS;
  if (tokens_per_split > kMaxTokens) return;
  const int token_begin = split * tokens_per_split;
  const int token_end = min(tokens, token_begin + tokens_per_split);
  const int tiles = token_end > token_begin
                        ? (token_end - token_begin + kTile - 1) / kTile
                        : 0;

  __shared__ __align__(16) int8_t query_tile[
      kQueryRows * UV_Q4_HEAD_DIM];
  __shared__ __align__(16) int8_t key_tile[kTile * UV_Q4_HEAD_DIM];
  __shared__ __align__(16) int32_t scores[kQueryRows * kTile];
  __shared__ __align__(16) float split_logits[GQA * kMaxTokens];
  __shared__ __align__(16) uint8_t packed_values[
      kTile * (UV_Q4_HEAD_DIM / 2)];
  __shared__ __align__(16) uint16_t protected_records[
      UV_K8V4_SPARSE8 ? kTile * UV_K8V4_PROTECTED_RECORD_WORDS : 1];
  __shared__ float weights[GQA * kTile];
  __shared__ float query_scale[kQueryRows];
  __shared__ float key_scale[kTile];
  __shared__ float value_scale[kTile][UV_K8V4_VALUE_GROUPS];
  __shared__ float running_maximum[GQA];
  __shared__ float running_denominator[GQA];

#pragma unroll
  for (int item = 0; item < kQueryRows * UV_Q4_HEAD_DIM / 4 / kThreads;
       ++item) {
    const int chunk = tid + item * kThreads;
    const int row = chunk >> 5;
    const int dimension = (chunk & 31) * 4;
    uint32_t packed = 0;
    if (row < GQA) {
      const int q_head = kv_head * GQA + row;
      const int q_row = request * q_heads + q_head;
      packed = *reinterpret_cast<const uint32_t *>(
          query_q8 + static_cast<int64_t>(q_row) * UV_Q4_HEAD_DIM +
          dimension);
    }
    *reinterpret_cast<uint32_t *>(
        query_tile + row * UV_Q4_HEAD_DIM + dimension) = packed;
  }
  if (tid < kQueryRows) {
    if (tid < GQA) {
      const int q_head = kv_head * GQA + tid;
      const int q_row = request * q_heads + q_head;
      query_scale[tid] = uv_f16_to_f32(query_scales[q_row]);
      running_maximum[tid] = -uv_bits_float(0x7f7fffffu);
      running_denominator[tid] = 0.0f;
    } else {
      query_scale[tid] = 0.0f;
    }
  }
  __syncthreads();

#pragma unroll 1
  for (int tile = 0; tile < tiles; ++tile) {
    const int tile_begin = token_begin + tile * kTile;
    if (tid < kTile) {
      const int token = tile_begin + tid;
      float scale = 0.0f;
      if (token < token_end) {
        const int logical_block = token / UV_Q4_PAGE_TOKENS;
        const int block = block_table[
            request * max_blocks + min(logical_block, max_blocks - 1)];
        const int offset = token - logical_block * UV_Q4_PAGE_TOKENS;
        const uint8_t *page =
            cache + (static_cast<int64_t>(block) * kv_heads + kv_head) *
                        UV_K8V4_PAGE_BYTES;
        scale = uv_f16_to_f32(*reinterpret_cast<const uint16_t *>(
            page + UV_Q4_K_SCALE_OFFSET + offset * 2));
      }
      key_scale[tid] = scale;
    }
#pragma unroll
    for (int item = 0; item < kKeyChunks / kThreads; ++item) {
      const int chunk = tid + item * kThreads;
      const int column = chunk >> 5;
      const int dimension = (chunk & 31) * 4;
      const int token = tile_begin + column;
      uint32_t packed = 0;
      if (token < token_end) {
        const int logical_block = token / UV_Q4_PAGE_TOKENS;
        const int block = block_table[
            request * max_blocks + min(logical_block, max_blocks - 1)];
        const int offset = token - logical_block * UV_Q4_PAGE_TOKENS;
        const uint8_t *page =
            cache + (static_cast<int64_t>(block) * kv_heads + kv_head) *
                        UV_K8V4_PAGE_BYTES;
        packed = *reinterpret_cast<const uint32_t *>(
            page + UV_K8V4_KEY_PAYLOAD_OFFSET + offset * 128 + dimension);
      }
      *reinterpret_cast<uint32_t *>(
          key_tile + column * UV_Q4_HEAD_DIM + dimension) = packed;
    }
    __syncthreads();

    if (warp < kTile / 16) {
      using namespace nvcuda;
      const int panel = warp;
      wmma::fragment<wmma::matrix_a, 16, 16, 16, signed char,
                     wmma::row_major> query_fragment;
      wmma::fragment<wmma::matrix_b, 16, 16, 16, signed char,
                     wmma::col_major> key_fragment;
      wmma::fragment<wmma::accumulator, 16, 16, 16, int32_t>
          score_fragment;
      wmma::fill_fragment(score_fragment, 0);
#pragma unroll
      for (int dimension = 0; dimension < UV_Q4_HEAD_DIM;
           dimension += 16) {
        wmma::load_matrix_sync(
            query_fragment, query_tile + dimension, UV_Q4_HEAD_DIM);
        wmma::load_matrix_sync(
            key_fragment,
            key_tile + panel * 16 * UV_Q4_HEAD_DIM + dimension,
            UV_Q4_HEAD_DIM);
        wmma::mma_sync(
            score_fragment, query_fragment, key_fragment, score_fragment);
      }
      wmma::store_matrix_sync(
          scores + panel * 16, score_fragment, kTile,
          wmma::mem_row_major);
    }
    __syncthreads();

    const int half = lane >> 4;
    const int lane_in_half = lane & 15;
    const int first_row = warp + half * 4;
#pragma unroll
    for (int row = first_row; row < GQA; row += 8) {
      const int active_columns = min(kTile, token_end - tile_begin);
      float local_logits[kTile / 16];
      float local_maximum = -uv_bits_float(0x7f7fffffu);
#pragma unroll
      for (int item = 0; item < kTile / 16; ++item) {
        const int column = lane_in_half + item * 16;
        const float logit = column < active_columns
            ? static_cast<float>(scores[row * kTile + column]) *
                  query_scale[row] * key_scale[column] * softmax_scale
            : -uv_bits_float(0x7f7fffffu);
        local_logits[item] = logit;
        local_maximum = fmaxf(local_maximum, logit);
        if (column < active_columns) {
          split_logits[row * kMaxTokens + tile * kTile + column] = logit;
        }
      }
      const unsigned half_mask = half == 0 ? 0x0000ffffu : 0xffff0000u;
#pragma unroll
      for (int delta = 8; delta > 0; delta >>= 1) {
        local_maximum = fmaxf(
            local_maximum,
            __shfl_xor_sync(half_mask, local_maximum, delta, 16));
      }
      float previous_maximum = -uv_bits_float(0x7f7fffffu);
      float previous_denominator = 0.0f;
      if (lane_in_half == 0) {
        previous_maximum = running_maximum[row];
        previous_denominator = running_denominator[row];
      }
      previous_maximum = __shfl_sync(
          half_mask, previous_maximum, 0, 16);
      previous_denominator = __shfl_sync(
          half_mask, previous_denominator, 0, 16);
      const float next_maximum = fmaxf(previous_maximum, local_maximum);
      float local_denominator = 0.0f;
#pragma unroll
      for (int item = 0; item < kTile / 16; ++item) {
        const int column = lane_in_half + item * 16;
        if (column < active_columns) {
          local_denominator += __expf(local_logits[item] - next_maximum);
        }
      }
#pragma unroll
      for (int delta = 8; delta > 0; delta >>= 1) {
        local_denominator += __shfl_xor_sync(
            half_mask, local_denominator, delta, 16);
      }
      if (lane_in_half == 0) {
        const float old_scale = previous_denominator == 0.0f
                                    ? 0.0f
                                    : __expf(previous_maximum - next_maximum);
        running_denominator[row] =
            previous_denominator * old_scale + local_denominator;
        running_maximum[row] = next_maximum;
      }
    }
    __syncthreads();
  }

  if (tid < GQA) {
    const int q_head = kv_head * GQA + tid;
    const int q_row = request * q_heads + q_head;
    float *partial = partials + (q_row * UV_Q4_SPLITS + split) * 130;
    partial[128] = running_maximum[tid];
    partial[129] = running_denominator[tid];
  }
  float accumulator[GQA];
#pragma unroll
  for (int row = 0; row < GQA; ++row) accumulator[row] = 0.0f;
  __syncthreads();

#pragma unroll 1
  for (int tile = 0; tile < tiles; ++tile) {
    const int tile_begin = token_begin + tile * kTile;
    const int active_columns = min(kTile, token_end - tile_begin);
    for (int flat = tid; flat < kTile * UV_K8V4_VALUE_GROUPS;
         flat += kThreads) {
      const int column = flat / UV_K8V4_VALUE_GROUPS;
      const int group = flat - column * UV_K8V4_VALUE_GROUPS;
      const int token = tile_begin + column;
      float scale = 0.0f;
      if (token < token_end) {
        const int logical_block = token / UV_Q4_PAGE_TOKENS;
        const int block = block_table[
            request * max_blocks + min(logical_block, max_blocks - 1)];
        const int offset = token - logical_block * UV_Q4_PAGE_TOKENS;
        const uint8_t *page =
            cache + (static_cast<int64_t>(block) * kv_heads + kv_head) *
                        UV_K8V4_PAGE_BYTES;
        scale = uv_k8v4_value_scale(
            page, offset, group * UV_K8V4_VALUE_GROUP_SIZE);
      }
      value_scale[column][group] = scale;
    }
#if UV_K8V4_SPARSE8
    for (int flat = tid; flat < kTile * UV_K8V4_PROTECTED_RECORD_WORDS;
         flat += kThreads) {
      const int column = flat / UV_K8V4_PROTECTED_RECORD_WORDS;
      const int word = flat - column * UV_K8V4_PROTECTED_RECORD_WORDS;
      const int token = tile_begin + column;
      uint16_t record = 0;
      if (token < token_end) {
        const int logical_block = token / UV_Q4_PAGE_TOKENS;
        const int block = block_table[
            request * max_blocks + min(logical_block, max_blocks - 1)];
        const int offset = token - logical_block * UV_Q4_PAGE_TOKENS;
        const uint8_t *page =
            cache + (static_cast<int64_t>(block) * kv_heads + kv_head) *
                        UV_K8V4_PAGE_BYTES;
        record = *reinterpret_cast<const uint16_t *>(
            page + UV_K8V4_PROTECTED_PAYLOAD_OFFSET +
            offset * UV_K8V4_PROTECTED_ROW_BYTES + word * 2);
      }
      protected_records[flat] = record;
    }
#endif
#pragma unroll
    for (int item = 0; item < kPackedChunks / kThreads; ++item) {
      const int chunk = tid + item * kThreads;
      const int column = chunk >> 4;
      const int byte_offset = (chunk & 15) * 4;
      const int token = tile_begin + column;
      uint32_t packed = 0;
      if (token < token_end) {
        const int logical_block = token / UV_Q4_PAGE_TOKENS;
        const int block = block_table[
            request * max_blocks + min(logical_block, max_blocks - 1)];
        const int offset = token - logical_block * UV_Q4_PAGE_TOKENS;
        const uint8_t *page =
            cache + (static_cast<int64_t>(block) * kv_heads + kv_head) *
                        UV_K8V4_PAGE_BYTES;
        packed = *reinterpret_cast<const uint32_t *>(
            page + UV_K8V4_VALUE_PAYLOAD_OFFSET + offset * 64 + byte_offset);
      }
      *reinterpret_cast<uint32_t *>(
          packed_values + column * 64 + byte_offset) = packed;
    }
#pragma unroll
    for (int item = 0; item < kWeightItems; ++item) {
      const int flat = tid + item * kThreads;
      if (flat < GQA * kTile) {
        const int row = flat / kTile;
        const int column = flat - row * kTile;
        const float logit = column < active_columns
            ? split_logits[row * kMaxTokens + tile * kTile + column]
            : -uv_bits_float(0x7f7fffffu);
        weights[flat] = column < active_columns
            ? __expf(logit - running_maximum[row])
            : 0.0f;
      }
    }
    __syncthreads();

    const int byte_in_row = tid >> 1;
    const int nibble_shift = (tid & 1) * 4;
#pragma unroll 1
    for (int column = 0; column < active_columns; ++column) {
      const int code = uv_q4_unpack(
          (packed_values[column * 64 + byte_in_row] >> nibble_shift) & 15u);
      const float value = uv_k8v4_dequantize_value_records(
          protected_records + column * UV_K8V4_PROTECTED_RECORD_WORDS,
          packed_values + column * 64, 0ull, tid, code,
          value_scale[column][tid / UV_K8V4_VALUE_GROUP_SIZE]);
#pragma unroll
      for (int row = 0; row < GQA; ++row) {
        accumulator[row] += weights[row * kTile + column] * value;
      }
    }
    __syncthreads();
  }

#pragma unroll
  for (int row = 0; row < GQA; ++row) {
    const int q_head = kv_head * GQA + row;
    const int q_row = request * q_heads + q_head;
    partials[(q_row * UV_Q4_SPLITS + split) * 130 + tid] = accumulator[row];
  }
}

#define UV_Q4_ATTENTION_WRAPPER(GQA)                                           \
extern "C" __global__ void ultravec_q4_attention_d128_gqa##GQA(             \
    const int8_t *query_q8, const uint16_t *query_scales,                     \
    const uint8_t *cache, const int32_t *block_table,                         \
    const int32_t *seq_lens, int max_blocks, int batch_size, int kv_heads,    \
    int q_heads, float *partials, int splits, uint32_t *counters,             \
    uint16_t *output_bf16) {                                                   \
  uv_q4_attention_d128<GQA>(                                                   \
      query_q8, query_scales, cache, block_table, seq_lens, max_blocks,       \
      batch_size, kv_heads, q_heads, partials, splits, counters,              \
      output_bf16);                                                            \
}

UV_Q4_ATTENTION_WRAPPER(4)
UV_Q4_ATTENTION_WRAPPER(5)
UV_Q4_ATTENTION_WRAPPER(7)

#define UV_K8V4_ATTENTION_WRAPPER(GQA)                                        \
extern "C" __global__ void ultravec_k8v4_attention_d128_gqa##GQA(           \
    const int8_t *query_q8, const uint16_t *query_scales,                     \
    const uint8_t *cache, const int32_t *block_table,                         \
    const int32_t *seq_lens, int max_blocks, int batch_size, int kv_heads,    \
    int q_heads, float *partials, int splits, uint32_t *counters,             \
    uint16_t *output_bf16) {                                                   \
  uv_q4_attention_d128<GQA, true>(                                             \
      query_q8, query_scales, cache, block_table, seq_lens, max_blocks,       \
      batch_size, kv_heads, q_heads, partials, splits, counters,              \
      output_bf16);                                                            \
}

UV_K8V4_ATTENTION_WRAPPER(4)
UV_K8V4_ATTENTION_WRAPPER(5)
UV_K8V4_ATTENTION_WRAPPER(7)

#define UV_K8V4_CONDITIONAL_ATTENTION_WRAPPER(GQA)                            \
extern "C" __global__ void                                                   \
ultravec_k8v4_attention_conditional_d128_gqa##GQA(                            \
    const int8_t *query_q8, const uint16_t *query_scales,                     \
    const uint8_t *cache, const int32_t *block_table,                         \
    const int32_t *seq_lens, int max_blocks, int batch_size, int kv_heads,    \
    int q_heads, float *partials, int splits, uint32_t *counters,             \
    uint16_t *output_bf16) {                                                   \
  uv_q4_attention_d128<GQA, true, GQA, true>(                                 \
      query_q8, query_scales, cache, block_table, seq_lens, max_blocks,       \
      batch_size, kv_heads, q_heads, partials, splits, counters,              \
      output_bf16);                                                            \
}

UV_K8V4_CONDITIONAL_ATTENTION_WRAPPER(4)
UV_K8V4_CONDITIONAL_ATTENTION_WRAPPER(5)
UV_K8V4_CONDITIONAL_ATTENTION_WRAPPER(7)

#define UV_K8V4_PAIR2_ATTENTION_WRAPPER(GQA)                                  \
extern "C" __global__ void ultravec_k8v4_attention_pair2_d128_gqa##GQA(     \
    const int8_t *query_q8, const uint16_t *query_scales,                     \
    const uint8_t *cache, const int32_t *block_table,                         \
    const int32_t *seq_lens, int max_blocks, int batch_size, int kv_heads,    \
    int q_heads, float *partials, int splits, uint32_t *counters,             \
    uint16_t *output_bf16) {                                                   \
  uv_q4_attention_d128<GQA, true, GQA, false, 2>(                             \
      query_q8, query_scales, cache, block_table, seq_lens, max_blocks,       \
      batch_size, kv_heads, q_heads, partials, splits, counters,              \
      output_bf16);                                                            \
}

UV_K8V4_PAIR2_ATTENTION_WRAPPER(4)
UV_K8V4_PAIR2_ATTENTION_WRAPPER(5)
UV_K8V4_PAIR2_ATTENTION_WRAPPER(7)

#define UV_K8V4_PAIR3_ATTENTION_WRAPPER(GQA)                                  \
extern "C" __global__ void ultravec_k8v4_attention_pair3_d128_gqa##GQA(     \
    const int8_t *query_q8, const uint16_t *query_scales,                     \
    const uint8_t *cache, const int32_t *block_table,                         \
    const int32_t *seq_lens, int max_blocks, int batch_size, int kv_heads,    \
    int q_heads, float *partials, int splits, uint32_t *counters,             \
    uint16_t *output_bf16) {                                                   \
  uv_q4_attention_d128<GQA, true, GQA, false, 3>(                             \
      query_q8, query_scales, cache, block_table, seq_lens, max_blocks,       \
      batch_size, kv_heads, q_heads, partials, splits, counters,              \
      output_bf16);                                                            \
}

UV_K8V4_PAIR3_ATTENTION_WRAPPER(4)
UV_K8V4_PAIR3_ATTENTION_WRAPPER(5)
UV_K8V4_PAIR3_ATTENTION_WRAPPER(7)

#define UV_K8V4_PAIR4_ATTENTION_WRAPPER(GQA)                                  \
extern "C" __global__ void ultravec_k8v4_attention_pair4_d128_gqa##GQA(     \
    const int8_t *query_q8, const uint16_t *query_scales,                     \
    const uint8_t *cache, const int32_t *block_table,                         \
    const int32_t *seq_lens, int max_blocks, int batch_size, int kv_heads,    \
    int q_heads, float *partials, int splits, uint32_t *counters,             \
    uint16_t *output_bf16) {                                                   \
  uv_q4_attention_d128<GQA, true, GQA, false, 4>(                             \
      query_q8, query_scales, cache, block_table, seq_lens, max_blocks,       \
      batch_size, kv_heads, q_heads, partials, splits, counters,              \
      output_bf16);                                                            \
}

UV_K8V4_PAIR4_ATTENTION_WRAPPER(4)
UV_K8V4_PAIR4_ATTENTION_WRAPPER(5)
UV_K8V4_PAIR4_ATTENTION_WRAPPER(7)

#define UV_K8V4_PAIR_4W_ATTENTION_WRAPPER(GQA, TILE)                         \
extern "C" __global__ void                                                   \
ultravec_k8v4_attention_pair##TILE##_4w_d128_gqa##GQA(                      \
    const int8_t *query_q8, const uint16_t *query_scales,                    \
    const uint8_t *cache, const int32_t *block_table,                        \
    const int32_t *seq_lens, int max_blocks, int batch_size, int kv_heads,   \
    int q_heads, float *partials, int splits) {                              \
  uv_q4_attention_d128<GQA, true, GQA, false, TILE, 4, false>(              \
      query_q8, query_scales, cache, block_table, seq_lens, max_blocks,      \
      batch_size, kv_heads, q_heads, partials, -splits, nullptr, nullptr);   \
}

UV_K8V4_PAIR_4W_ATTENTION_WRAPPER(4, 2)
UV_K8V4_PAIR_4W_ATTENTION_WRAPPER(5, 2)
UV_K8V4_PAIR_4W_ATTENTION_WRAPPER(7, 2)
UV_K8V4_PAIR_4W_ATTENTION_WRAPPER(4, 4)
UV_K8V4_PAIR_4W_ATTENTION_WRAPPER(5, 4)
UV_K8V4_PAIR_4W_ATTENTION_WRAPPER(7, 4)

#define UV_K8V4_GROUPED_ATTENTION_WRAPPER(GQA, CHUNK)                         \
extern "C" __global__ void ultravec_k8v4_attention_group##CHUNK##_d128_gqa##GQA( \
    const int8_t *query_q8, const uint16_t *query_scales,                     \
    const uint8_t *cache, const int32_t *block_table,                         \
    const int32_t *seq_lens, int max_blocks, int batch_size, int kv_heads,    \
    int q_heads, float *partials, int splits) {                                \
  uv_q4_attention_d128<GQA, true, CHUNK>(                                     \
      query_q8, query_scales, cache, block_table, seq_lens, max_blocks,       \
      batch_size, kv_heads, q_heads, partials, -splits, nullptr, nullptr);     \
}

UV_K8V4_GROUPED_ATTENTION_WRAPPER(4, 2)
UV_K8V4_GROUPED_ATTENTION_WRAPPER(4, 4)
UV_K8V4_GROUPED_ATTENTION_WRAPPER(5, 2)
UV_K8V4_GROUPED_ATTENTION_WRAPPER(5, 4)
UV_K8V4_GROUPED_ATTENTION_WRAPPER(7, 2)
UV_K8V4_GROUPED_ATTENTION_WRAPPER(7, 4)

extern "C" __global__ void ultravec_k8v4_attention_tile16_d128_gqa7(
    const int8_t *query_q8, const uint16_t *query_scales,
    const uint8_t *cache, const int32_t *block_table,
    const int32_t *seq_lens, int max_blocks, int batch_size, int kv_heads,
    int q_heads, float *partials, int splits) {
  uv_k8v4_attention_tile16_d128_gqa7(
      query_q8, query_scales, cache, block_table, seq_lens, max_blocks,
      batch_size, kv_heads, q_heads, partials, splits);
}

#define UV_K8V4_ATTENTION_TC_WRAPPER(GQA)                                     \
extern "C" __global__ void ultravec_k8v4_attention_tc_d128_gqa##GQA(        \
    const uint16_t *query_bf16, const uint8_t *cache,                         \
    const int32_t *block_table, const int32_t *seq_lens, int max_blocks,      \
    int batch_size, int kv_heads, int q_heads, float softmax_scale,           \
    float *partials, int splits) {                                             \
  uv_k8v4_attention_tc_d128<GQA>(                                              \
      query_bf16, cache, block_table, seq_lens, max_blocks, batch_size,        \
      kv_heads, q_heads, softmax_scale, partials, splits);                     \
}

UV_K8V4_ATTENTION_TC_WRAPPER(4)
UV_K8V4_ATTENTION_TC_WRAPPER(5)
UV_K8V4_ATTENTION_TC_WRAPPER(7)

#define UV_K8V4_ATTENTION_TC64_WRAPPER(GQA)                                   \
extern "C" __global__ void ultravec_k8v4_attention_tc64_d128_gqa##GQA(      \
    const int8_t *query_q8, const uint16_t *query_scales,                     \
    const uint8_t *cache, const int32_t *block_table,                         \
    const int32_t *seq_lens, int max_blocks, int batch_size, int kv_heads,    \
    int q_heads, float softmax_scale, float *partials, int splits) {           \
  uv_k8v4_attention_tc64_d128<GQA>(                                            \
      query_q8, query_scales, cache, block_table, seq_lens, max_blocks,       \
      batch_size, kv_heads, q_heads, softmax_scale, partials, splits);         \
}

UV_K8V4_ATTENTION_TC64_WRAPPER(4)
UV_K8V4_ATTENTION_TC64_WRAPPER(5)
UV_K8V4_ATTENTION_TC64_WRAPPER(7)

#define UV_K8V4_ATTENTION_TC_PAGE16_WRAPPER(GQA)                              \
extern "C" __global__ void                                                   \
ultravec_k8v4_attention_tc_page16_d128_gqa##GQA(                             \
    const int8_t *query_q8, const uint16_t *query_scales,                    \
    const uint8_t *cache, const int32_t *block_table,                        \
    const int32_t *seq_lens, int max_blocks, int batch_size, int kv_heads,   \
    int q_heads, float softmax_scale, float *partials, int splits) {          \
  uv_k8v4_attention_tc_page16_d128<GQA>(                                     \
      query_q8, query_scales, cache, block_table, seq_lens, max_blocks,      \
      batch_size, kv_heads, q_heads, softmax_scale, partials, splits);        \
}

UV_K8V4_ATTENTION_TC_PAGE16_WRAPPER(4)
UV_K8V4_ATTENTION_TC_PAGE16_WRAPPER(5)
UV_K8V4_ATTENTION_TC_PAGE16_WRAPPER(7)

#define UV_K8V4_ATTENTION_TWOPASS_SCORE_WRAPPER(GQA)                          \
extern "C" __global__ void                                                   \
ultravec_k8v4_attention_twopass_score_d128_gqa##GQA(                         \
    const int8_t *query_q8, const uint16_t *query_scales,                    \
    const uint8_t *cache, const int32_t *block_table,                        \
    const int32_t *seq_lens, int max_blocks, int batch_size, int kv_heads,   \
    int q_heads, float softmax_scale, float *logits, int logit_stride,        \
    float *partials, int splits) {                                            \
  uv_k8v4_attention_twopass_score_d128<GQA>(                                 \
      query_q8, query_scales, cache, block_table, seq_lens, max_blocks,      \
      batch_size, kv_heads, q_heads, softmax_scale, logits, logit_stride,     \
      partials, splits, 0, -1);                                               \
}

#define UV_K8V4_ATTENTION_TWOPASS_VALUE_WRAPPER(GQA)                          \
extern "C" __global__ void                                                   \
ultravec_k8v4_attention_twopass_value_d128_gqa##GQA(                         \
    const uint8_t *cache, const int32_t *block_table,                        \
    const int32_t *seq_lens, int max_blocks, int batch_size, int kv_heads,   \
    int q_heads, const float *logits, int logit_stride, float *partials,      \
    int splits) {                                                             \
  uv_k8v4_attention_twopass_value_d128<GQA>(                                 \
      cache, block_table, seq_lens, max_blocks, batch_size, kv_heads,         \
      q_heads, logits, logit_stride, partials, splits, 0, -1);                \
}

#define UV_K8V4_ATTENTION_TWOPASS_FUSED_WRAPPER(GQA)                          \
extern "C" __global__ void                                                   \
ultravec_k8v4_attention_twopass_fused_d128_gqa##GQA(                         \
    const int8_t *query_q8, const uint16_t *query_scales,                    \
    const uint8_t *cache, const int32_t *block_table,                        \
    const int32_t *seq_lens, int max_blocks, int batch_size, int kv_heads,   \
    int q_heads, float softmax_scale, float *partials, int splits) {          \
  uv_k8v4_attention_twopass_fused_d128<GQA>(                                 \
      query_q8, query_scales, cache, block_table, seq_lens, max_blocks,      \
      batch_size, kv_heads, q_heads, softmax_scale, partials, splits);        \
}

#define UV_K8V4_ATTENTION_TWOPASS_N8_VALUE_WRAPPER(GQA)                       \
extern "C" __global__ void                                                   \
ultravec_k8v4_attention_twopass_n8_value_d128_gqa##GQA(                      \
    const uint8_t *cache, const int32_t *block_table,                        \
    const int32_t *seq_lens, int max_blocks, int batch_size, int kv_heads,   \
    int q_heads, const float *logits, int logit_stride, float *partials,      \
    int splits) {                                                             \
  uv_k8v4_attention_twopass_value_n8_d128<GQA>(                              \
      cache, block_table, seq_lens, max_blocks, batch_size, kv_heads,         \
      q_heads, logits, logit_stride, partials, splits, 0, -1);                \
}

#define UV_K8V4_ATTENTION_TWOPASS_PAIR_SCORE_WRAPPER(GQA)                     \
extern "C" __global__ void                                                   \
ultravec_k8v4_attention_twopass_pair2_score_d128_gqa##GQA(                   \
    const int8_t *query_q8, const uint16_t *query_scales,                    \
    const uint8_t *cache, const int32_t *block_table,                        \
    const int32_t *seq_lens, int max_blocks, int batch_size, int kv_heads,   \
    int q_heads, float softmax_scale, float *logits, int logit_stride,        \
    float *partials, int splits) {                                            \
  uv_k8v4_attention_twopass_score_d128<GQA, 2>(                              \
      query_q8, query_scales, cache, block_table, seq_lens, max_blocks,      \
      batch_size, kv_heads, q_heads, softmax_scale, logits, logit_stride,     \
      partials, splits, 0, -1);                                               \
}

#define UV_K8V4_ATTENTION_TWOPASS_PAIR_VALUE_WRAPPER(GQA)                     \
extern "C" __global__ void                                                   \
ultravec_k8v4_attention_twopass_pair2_value_d128_gqa##GQA(                   \
    const uint8_t *cache, const int32_t *block_table,                        \
    const int32_t *seq_lens, int max_blocks, int batch_size, int kv_heads,   \
    int q_heads, const float *logits, int logit_stride, float *partials,      \
    int splits) {                                                             \
  uv_k8v4_attention_twopass_value_n8_d128<GQA, 2>(                           \
      cache, block_table, seq_lens, max_blocks, batch_size, kv_heads,         \
      q_heads, logits, logit_stride, partials, splits, 0, -1);                \
}

#define UV_K8V4_ATTENTION_TWOPASS_GROUP4_SCORE_WRAPPER(GQA)                   \
extern "C" __global__ void                                                   \
ultravec_k8v4_attention_twopass_group4_score_d128_gqa##GQA(                  \
    const int8_t *query_q8, const uint16_t *query_scales,                    \
    const uint8_t *cache, const int32_t *block_table,                        \
    const int32_t *seq_lens, int max_blocks, int batch_size, int kv_heads,   \
    int q_heads, float softmax_scale, float *logits, int logit_stride,        \
    float *partials, int splits) {                                            \
  uv_k8v4_attention_twopass_score_d128<GQA, 4>(                              \
      query_q8, query_scales, cache, block_table, seq_lens, max_blocks,      \
      batch_size, kv_heads, q_heads, softmax_scale, logits, logit_stride,     \
      partials, splits, 0, -1);                                               \
}

#define UV_K8V4_ATTENTION_TWOPASS_GROUP4_VALUE_WRAPPER(GQA)                   \
extern "C" __global__ void                                                   \
ultravec_k8v4_attention_twopass_group4_value_d128_gqa##GQA(                  \
    const uint8_t *cache, const int32_t *block_table,                        \
    const int32_t *seq_lens, int max_blocks, int batch_size, int kv_heads,   \
    int q_heads, const float *logits, int logit_stride, float *partials,      \
    int splits) {                                                             \
  uv_k8v4_attention_twopass_value_n8_d128<GQA, 4>(                           \
      cache, block_table, seq_lens, max_blocks, batch_size, kv_heads,         \
      q_heads, logits, logit_stride, partials, splits, 0, -1);                \
}

#define UV_K8V4_ATTENTION_TWOPASS_PREFIX_SCORE_WRAPPER(GQA)                   \
extern "C" __global__ void                                                   \
ultravec_k8v4_attention_twopass_prefix_pair2_score_d128_gqa##GQA(            \
    const int8_t *query_q8, const uint16_t *query_scales,                    \
    const uint8_t *cache, const int32_t *block_table,                        \
    const int32_t *seq_lens, int max_blocks, int batch_size, int kv_heads,   \
    int q_heads, float softmax_scale, float *logits, int logit_stride,        \
    float *partials, int splits, int prefix_tokens) {                         \
  uv_k8v4_attention_twopass_score_d128<GQA, 2>(                              \
      query_q8, query_scales, cache, block_table, seq_lens, max_blocks,      \
      batch_size, kv_heads, q_heads, softmax_scale, logits, logit_stride,     \
      partials, splits, 0, prefix_tokens);                                    \
}

#define UV_K8V4_ATTENTION_TWOPASS_PREFIX_VALUE_WRAPPER(GQA)                   \
extern "C" __global__ void                                                   \
ultravec_k8v4_attention_twopass_prefix_pair2_value_d128_gqa##GQA(            \
    const uint8_t *cache, const int32_t *block_table,                        \
    const int32_t *seq_lens, int max_blocks, int batch_size, int kv_heads,   \
    int q_heads, const float *logits, int logit_stride, float *partials,      \
    int splits, int prefix_tokens) {                                          \
  uv_k8v4_attention_twopass_value_n8_d128<GQA, 2>(                           \
      cache, block_table, seq_lens, max_blocks, batch_size, kv_heads,         \
      q_heads, logits, logit_stride, partials, splits, 0, prefix_tokens);     \
}

#define UV_K8V4_ATTENTION_TWOPASS_PREFIX_GROUP4_SCORE_WRAPPER(GQA)            \
extern "C" __global__ void                                                   \
ultravec_k8v4_attention_twopass_prefix_group4_score_d128_gqa##GQA(           \
    const int8_t *query_q8, const uint16_t *query_scales,                    \
    const uint8_t *cache, const int32_t *block_table,                        \
    const int32_t *seq_lens, int max_blocks, int batch_size, int kv_heads,   \
    int q_heads, float softmax_scale, float *logits, int logit_stride,        \
    float *partials, int splits, int prefix_tokens) {                         \
  uv_k8v4_attention_twopass_score_d128<GQA, 4>(                              \
      query_q8, query_scales, cache, block_table, seq_lens, max_blocks,      \
      batch_size, kv_heads, q_heads, softmax_scale, logits, logit_stride,     \
      partials, splits, 0, prefix_tokens);                                    \
}

#define UV_K8V4_ATTENTION_TWOPASS_PREFIX_GROUP4_VALUE_WRAPPER(GQA)            \
extern "C" __global__ void                                                   \
ultravec_k8v4_attention_twopass_prefix_group4_value_d128_gqa##GQA(           \
    const uint8_t *cache, const int32_t *block_table,                        \
    const int32_t *seq_lens, int max_blocks, int batch_size, int kv_heads,   \
    int q_heads, const float *logits, int logit_stride, float *partials,      \
    int splits, int prefix_tokens) {                                          \
  uv_k8v4_attention_twopass_value_n8_d128<GQA, 4>(                           \
      cache, block_table, seq_lens, max_blocks, batch_size, kv_heads,         \
      q_heads, logits, logit_stride, partials, splits, 0, prefix_tokens);     \
}

#define UV_K8V4_ATTENTION_TWOPASS_TAIL_SCORE_WRAPPER(GQA)                     \
extern "C" __global__ void                                                   \
ultravec_k8v4_attention_twopass_tail_score_d128_gqa##GQA(                    \
    const int8_t *query_q8, const uint16_t *query_scales,                    \
    const uint8_t *cache, const int32_t *block_table,                        \
    const int32_t *seq_lens, int max_blocks, int batch_size, int kv_heads,   \
    int q_heads, float softmax_scale, float *logits, int logit_stride,        \
    float *partials, int splits, int prefix_tokens) {                         \
  uv_k8v4_attention_twopass_score_d128<GQA>(                                 \
      query_q8, query_scales, cache, block_table, seq_lens, max_blocks,      \
      batch_size, kv_heads, q_heads, softmax_scale, logits, logit_stride,     \
      partials, splits, prefix_tokens, -1);                                   \
}

#define UV_K8V4_ATTENTION_TWOPASS_TAIL_VALUE_WRAPPER(GQA)                     \
extern "C" __global__ void                                                   \
ultravec_k8v4_attention_twopass_tail_value_d128_gqa##GQA(                    \
    const uint8_t *cache, const int32_t *block_table,                        \
    const int32_t *seq_lens, int max_blocks, int batch_size, int kv_heads,   \
    int q_heads, const float *logits, int logit_stride, float *partials,      \
    int splits, int prefix_tokens) {                                          \
  uv_k8v4_attention_twopass_value_n8_d128<GQA>(                              \
      cache, block_table, seq_lens, max_blocks, batch_size, kv_heads,         \
      q_heads, logits, logit_stride, partials, splits, prefix_tokens, -1);    \
}

// The fused private tail (the explicit `tensor_twopass_cascade_fused_tail` selector)
// avoids the transient-logit score/value split for small tails. Four
// warps scan four tokens apiece, keep exact online-softmax state in registers,
// and publish the same unnormalized partial ABI consumed by reduce_two.
#define UV_K8V4_ATTENTION_TAIL_FUSED_WRAPPER(GQA)                             \
extern "C" __global__ void                                                   \
ultravec_k8v4_attention_tail_fused_d128_gqa##GQA(                            \
    const int8_t *query_q8, const uint16_t *query_scales,                    \
    const uint8_t *cache, const int32_t *block_table,                        \
    const int32_t *seq_lens, int max_blocks, int batch_size, int kv_heads,   \
    int q_heads, float *partials, int splits, int prefix_tokens) {            \
  uv_q4_attention_d128<GQA, true, GQA, false, 4, 4, false>(                  \
      query_q8, query_scales, cache, block_table, seq_lens, max_blocks,      \
      batch_size, kv_heads, q_heads, partials, splits, nullptr, nullptr,      \
      prefix_tokens);                                                         \
}

// Graph-resident adaptive path. The device prefix scalar (the vLLM backend's
// scheduler value, or the detector's when none is supplied) is zero for a unique
// or unsuitable batch and a page-aligned prefix for a long shared-prefix batch.
// The same captured launch topology then chooses either ordinary N8 two-pass
// attention or four-request prefix attention plus a bounded two-pass private
// tail (the dynamic tail score and value kernels).
#define UV_K8V4_ATTENTION_DYNAMIC_SCORE_WRAPPER(GQA)                          \
extern "C" __global__ void                                                   \
ultravec_k8v4_attention_twopass_dynamic_score_d128_gqa##GQA(                 \
    const int8_t *query_q8, const uint16_t *query_scales,                    \
    const uint8_t *cache, const int32_t *block_table,                        \
    const int32_t *seq_lens, int max_blocks, int batch_size, int kv_heads,   \
    int q_heads, float softmax_scale, float *logits, int logit_stride,       \
    float *partials, int splits,                                              \
    const int32_t *__restrict__ shared_prefix_tokens) {                       \
  const int prefix_tokens = shared_prefix_tokens[0];                          \
  if (prefix_tokens <= 0) return;                                             \
  uv_k8v4_attention_twopass_score_d128<GQA, 4>(                              \
      query_q8, query_scales, cache, block_table, seq_lens, max_blocks,      \
      batch_size, kv_heads, q_heads, softmax_scale, logits, logit_stride,    \
      partials, splits, 0, prefix_tokens);                                    \
}

#define UV_K8V4_ATTENTION_DYNAMIC_VALUE_WRAPPER(GQA)                          \
extern "C" __global__ void                                                   \
ultravec_k8v4_attention_twopass_dynamic_value_d128_gqa##GQA(                 \
    const uint8_t *cache, const int32_t *block_table,                        \
    const int32_t *seq_lens, int max_blocks, int batch_size, int kv_heads,   \
    int q_heads, const float *logits, int logit_stride, float *partials,     \
    int splits, const int32_t *__restrict__ shared_prefix_tokens) {           \
  const int prefix_tokens = shared_prefix_tokens[0];                          \
  if (prefix_tokens <= 0) return;                                             \
  uv_k8v4_attention_twopass_value_n8_d128<GQA, 4>(                           \
      cache, block_table, seq_lens, max_blocks, batch_size, kv_heads,        \
      q_heads, logits, logit_stride, partials, splits, 0, prefix_tokens);     \
}

#define UV_K8V4_ATTENTION_DYNAMIC_UNIQUE_SCORE_WRAPPER(GQA)                  \
extern "C" __global__ void                                                   \
ultravec_k8v4_attention_twopass_dynamic_unique_score_d128_gqa##GQA(         \
    const int8_t *query_q8, const uint16_t *query_scales,                    \
    const uint8_t *cache, const int32_t *block_table,                        \
    const int32_t *seq_lens, int max_blocks, int batch_size, int kv_heads,   \
    int q_heads, float softmax_scale, float *logits, int logit_stride,       \
    float *partials, int splits,                                              \
    const int32_t *__restrict__ shared_prefix_tokens) {                       \
  if (shared_prefix_tokens[0] > 0) return;                                    \
  uv_k8v4_attention_twopass_score_d128<GQA>(                                 \
      query_q8, query_scales, cache, block_table, seq_lens, max_blocks,      \
      batch_size, kv_heads, q_heads, softmax_scale, logits, logit_stride,    \
      partials, splits, 0, -1);                                               \
}

#define UV_K8V4_ATTENTION_DYNAMIC_UNIQUE_VALUE_WRAPPER(GQA)                 \
extern "C" __global__ void                                                   \
ultravec_k8v4_attention_twopass_dynamic_unique_value_d128_gqa##GQA(         \
    const uint8_t *cache, const int32_t *block_table,                        \
    const int32_t *seq_lens, int max_blocks, int batch_size, int kv_heads,   \
    int q_heads, const float *logits, int logit_stride, float *partials,     \
    int splits, const int32_t *__restrict__ shared_prefix_tokens) {           \
  if (shared_prefix_tokens[0] > 0) return;                                    \
  uv_k8v4_attention_twopass_value_n8_d128<GQA>(                              \
      cache, block_table, seq_lens, max_blocks, batch_size, kv_heads,        \
      q_heads, logits, logit_stride, partials, splits, 0, -1);                \
}

#define UV_K8V4_ATTENTION_DYNAMIC_TAIL_WRAPPER(GQA)                           \
extern "C" __global__ void                                                   \
ultravec_k8v4_attention_dynamic_tail_d128_gqa##GQA(                          \
    const int8_t *query_q8, const uint16_t *query_scales,                    \
    const uint8_t *cache, const int32_t *block_table,                        \
    const int32_t *seq_lens, int max_blocks, int batch_size, int kv_heads,   \
    int q_heads, float *partials, int splits,                                \
    const int32_t *__restrict__ shared_prefix_tokens) {                       \
  const int prefix_tokens = shared_prefix_tokens[0];                          \
  if (prefix_tokens <= 0) return;                                             \
  uv_q4_attention_d128<GQA, true, GQA, false, 4, 4, false>(                  \
      query_q8, query_scales, cache, block_table, seq_lens, max_blocks,      \
      batch_size, kv_heads, q_heads, partials, splits, nullptr, nullptr,     \
      max(0, prefix_tokens));                                                 \
}

#define UV_K8V4_ATTENTION_DYNAMIC_TAIL_SCORE_WRAPPER(GQA)                     \
extern "C" __global__ void                                                   \
ultravec_k8v4_attention_dynamic_tail_score_d128_gqa##GQA(                    \
    const int8_t *query_q8, const uint16_t *query_scales,                    \
    const uint8_t *cache, const int32_t *block_table,                        \
    const int32_t *seq_lens, int max_blocks, int batch_size, int kv_heads,   \
    int q_heads, float softmax_scale, float *logits, int logit_stride,        \
    float *partials, int splits,                                              \
    const int32_t *__restrict__ shared_prefix_tokens) {                       \
  const int prefix_tokens = shared_prefix_tokens[0];                          \
  if (prefix_tokens <= 0) return;                                             \
  uv_k8v4_attention_twopass_score_d128<GQA>(                                 \
      query_q8, query_scales, cache, block_table, seq_lens, max_blocks,      \
      batch_size, kv_heads, q_heads, softmax_scale, logits, logit_stride,     \
      partials, splits, prefix_tokens, -1);                                   \
}

#define UV_K8V4_ATTENTION_DYNAMIC_TAIL_VALUE_WRAPPER(GQA)                     \
extern "C" __global__ void                                                   \
ultravec_k8v4_attention_dynamic_tail_value_d128_gqa##GQA(                    \
    const uint8_t *cache, const int32_t *block_table,                        \
    const int32_t *seq_lens, int max_blocks, int batch_size, int kv_heads,   \
    int q_heads, const float *logits, int logit_stride, float *partials,      \
    int splits, const int32_t *__restrict__ shared_prefix_tokens) {           \
  const int prefix_tokens = shared_prefix_tokens[0];                          \
  if (prefix_tokens <= 0) return;                                             \
  uv_k8v4_attention_twopass_value_n8_d128<GQA>(                              \
      cache, block_table, seq_lens, max_blocks, batch_size, kv_heads,         \
      q_heads, logits, logit_stride, partials, splits, prefix_tokens, -1);    \
}

UV_K8V4_ATTENTION_TWOPASS_SCORE_WRAPPER(4)
UV_K8V4_ATTENTION_TWOPASS_SCORE_WRAPPER(5)
UV_K8V4_ATTENTION_TWOPASS_SCORE_WRAPPER(7)
UV_K8V4_ATTENTION_TWOPASS_VALUE_WRAPPER(4)
UV_K8V4_ATTENTION_TWOPASS_VALUE_WRAPPER(5)
UV_K8V4_ATTENTION_TWOPASS_VALUE_WRAPPER(7)
UV_K8V4_ATTENTION_TWOPASS_FUSED_WRAPPER(4)
UV_K8V4_ATTENTION_TWOPASS_FUSED_WRAPPER(5)
UV_K8V4_ATTENTION_TWOPASS_FUSED_WRAPPER(7)
UV_K8V4_ATTENTION_TWOPASS_N8_VALUE_WRAPPER(4)
UV_K8V4_ATTENTION_TWOPASS_N8_VALUE_WRAPPER(5)
UV_K8V4_ATTENTION_TWOPASS_N8_VALUE_WRAPPER(7)
UV_K8V4_ATTENTION_TWOPASS_PAIR_SCORE_WRAPPER(4)
UV_K8V4_ATTENTION_TWOPASS_PAIR_SCORE_WRAPPER(5)
UV_K8V4_ATTENTION_TWOPASS_PAIR_SCORE_WRAPPER(7)
UV_K8V4_ATTENTION_TWOPASS_PAIR_VALUE_WRAPPER(4)
UV_K8V4_ATTENTION_TWOPASS_PAIR_VALUE_WRAPPER(5)
UV_K8V4_ATTENTION_TWOPASS_PAIR_VALUE_WRAPPER(7)
UV_K8V4_ATTENTION_TWOPASS_GROUP4_SCORE_WRAPPER(4)
UV_K8V4_ATTENTION_TWOPASS_GROUP4_SCORE_WRAPPER(5)
UV_K8V4_ATTENTION_TWOPASS_GROUP4_SCORE_WRAPPER(7)
UV_K8V4_ATTENTION_TWOPASS_GROUP4_VALUE_WRAPPER(4)
UV_K8V4_ATTENTION_TWOPASS_GROUP4_VALUE_WRAPPER(5)
UV_K8V4_ATTENTION_TWOPASS_GROUP4_VALUE_WRAPPER(7)
UV_K8V4_ATTENTION_TWOPASS_PREFIX_SCORE_WRAPPER(4)
UV_K8V4_ATTENTION_TWOPASS_PREFIX_SCORE_WRAPPER(5)
UV_K8V4_ATTENTION_TWOPASS_PREFIX_SCORE_WRAPPER(7)
UV_K8V4_ATTENTION_TWOPASS_PREFIX_VALUE_WRAPPER(4)
UV_K8V4_ATTENTION_TWOPASS_PREFIX_VALUE_WRAPPER(5)
UV_K8V4_ATTENTION_TWOPASS_PREFIX_VALUE_WRAPPER(7)
UV_K8V4_ATTENTION_TWOPASS_PREFIX_GROUP4_SCORE_WRAPPER(4)
UV_K8V4_ATTENTION_TWOPASS_PREFIX_GROUP4_SCORE_WRAPPER(5)
UV_K8V4_ATTENTION_TWOPASS_PREFIX_GROUP4_SCORE_WRAPPER(7)
UV_K8V4_ATTENTION_TWOPASS_PREFIX_GROUP4_VALUE_WRAPPER(4)
UV_K8V4_ATTENTION_TWOPASS_PREFIX_GROUP4_VALUE_WRAPPER(5)
UV_K8V4_ATTENTION_TWOPASS_PREFIX_GROUP4_VALUE_WRAPPER(7)
UV_K8V4_ATTENTION_TWOPASS_TAIL_SCORE_WRAPPER(4)
UV_K8V4_ATTENTION_TWOPASS_TAIL_SCORE_WRAPPER(5)
UV_K8V4_ATTENTION_TWOPASS_TAIL_SCORE_WRAPPER(7)
UV_K8V4_ATTENTION_TWOPASS_TAIL_VALUE_WRAPPER(4)
UV_K8V4_ATTENTION_TWOPASS_TAIL_VALUE_WRAPPER(5)
UV_K8V4_ATTENTION_TWOPASS_TAIL_VALUE_WRAPPER(7)
UV_K8V4_ATTENTION_TAIL_FUSED_WRAPPER(4)
UV_K8V4_ATTENTION_TAIL_FUSED_WRAPPER(5)
UV_K8V4_ATTENTION_TAIL_FUSED_WRAPPER(7)
UV_K8V4_ATTENTION_DYNAMIC_SCORE_WRAPPER(4)
UV_K8V4_ATTENTION_DYNAMIC_SCORE_WRAPPER(5)
UV_K8V4_ATTENTION_DYNAMIC_SCORE_WRAPPER(7)
UV_K8V4_ATTENTION_DYNAMIC_VALUE_WRAPPER(4)
UV_K8V4_ATTENTION_DYNAMIC_VALUE_WRAPPER(5)
UV_K8V4_ATTENTION_DYNAMIC_VALUE_WRAPPER(7)
UV_K8V4_ATTENTION_DYNAMIC_UNIQUE_SCORE_WRAPPER(4)
UV_K8V4_ATTENTION_DYNAMIC_UNIQUE_SCORE_WRAPPER(5)
UV_K8V4_ATTENTION_DYNAMIC_UNIQUE_SCORE_WRAPPER(7)
UV_K8V4_ATTENTION_DYNAMIC_UNIQUE_VALUE_WRAPPER(4)
UV_K8V4_ATTENTION_DYNAMIC_UNIQUE_VALUE_WRAPPER(5)
UV_K8V4_ATTENTION_DYNAMIC_UNIQUE_VALUE_WRAPPER(7)
UV_K8V4_ATTENTION_DYNAMIC_TAIL_WRAPPER(4)
UV_K8V4_ATTENTION_DYNAMIC_TAIL_WRAPPER(5)
UV_K8V4_ATTENTION_DYNAMIC_TAIL_WRAPPER(7)
UV_K8V4_ATTENTION_DYNAMIC_TAIL_SCORE_WRAPPER(4)
UV_K8V4_ATTENTION_DYNAMIC_TAIL_SCORE_WRAPPER(5)
UV_K8V4_ATTENTION_DYNAMIC_TAIL_SCORE_WRAPPER(7)
UV_K8V4_ATTENTION_DYNAMIC_TAIL_VALUE_WRAPPER(4)
UV_K8V4_ATTENTION_DYNAMIC_TAIL_VALUE_WRAPPER(5)
UV_K8V4_ATTENTION_DYNAMIC_TAIL_VALUE_WRAPPER(7)

extern "C" __global__ void ultravec_q4_reduce_d128(
    const float *__restrict__ partials, int q_heads, int splits,
    uint16_t *__restrict__ output_bf16) {
  const int q_head = static_cast<int>(blockIdx.x);
  const int lane = static_cast<int>(threadIdx.x);
  if (q_head >= q_heads || blockDim.x != 128 || splits > 128) return;
  __shared__ float weights[128];
  __shared__ float denominator;
  if (lane == 0) {
    float maximum = -uv_bits_float(0x7f7fffffu);
#pragma unroll 1
    for (int split = 0; split < splits; ++split) {
      maximum = fmaxf(maximum, partials[(q_head * splits + split) * 130 + 128]);
    }
    float total = 0.0f;
#pragma unroll 1
    for (int split = 0; split < splits; ++split) {
      const float *partial = partials + (q_head * splits + split) * 130;
      const float weight = partial[129] == 0.0f
                               ? 0.0f
                               : __expf(partial[128] - maximum);
      weights[split] = weight;
      total += partial[129] * weight;
    }
    denominator = total;
  }
  __syncthreads();
  float accumulated = 0.0f;
#pragma unroll 1
  for (int split = 0; split < splits; ++split) {
    accumulated += partials[(q_head * splits + split) * 130 + lane] * weights[split];
  }
  output_bf16[q_head * 128 + lane] = uv_f32_to_bf16(accumulated / denominator);
}

extern "C" __global__ void ultravec_q4_reduce_two_d128(
    const float *__restrict__ prefix_partials, int prefix_splits,
    const float *__restrict__ tail_partials, int tail_splits, int q_heads,
    uint16_t *__restrict__ output_bf16) {
  const int q_head = static_cast<int>(blockIdx.x);
  const int lane = static_cast<int>(threadIdx.x);
  const int total_splits = prefix_splits + tail_splits;
  if (q_head >= q_heads || blockDim.x != 128 || total_splits > 128) return;
  __shared__ float weights[128];
  __shared__ float denominator;
  if (lane == 0) {
    float maximum = -uv_bits_float(0x7f7fffffu);
#pragma unroll 1
    for (int split = 0; split < prefix_splits; ++split) {
      maximum = fmaxf(
          maximum,
          prefix_partials[(q_head * prefix_splits + split) * 130 + 128]);
    }
#pragma unroll 1
    for (int split = 0; split < tail_splits; ++split) {
      maximum = fmaxf(
          maximum,
          tail_partials[(q_head * tail_splits + split) * 130 + 128]);
    }
    float total = 0.0f;
#pragma unroll 1
    for (int split = 0; split < prefix_splits; ++split) {
      const float *partial =
          prefix_partials + (q_head * prefix_splits + split) * 130;
      const float weight = partial[129] == 0.0f
                               ? 0.0f
                               : __expf(partial[128] - maximum);
      weights[split] = weight;
      total += partial[129] * weight;
    }
#pragma unroll 1
    for (int split = 0; split < tail_splits; ++split) {
      const float *partial =
          tail_partials + (q_head * tail_splits + split) * 130;
      const float weight = partial[129] == 0.0f
                               ? 0.0f
                               : __expf(partial[128] - maximum);
      weights[prefix_splits + split] = weight;
      total += partial[129] * weight;
    }
    denominator = total;
  }
  __syncthreads();
  float accumulated = 0.0f;
#pragma unroll 1
  for (int split = 0; split < prefix_splits; ++split) {
    accumulated +=
        prefix_partials[(q_head * prefix_splits + split) * 130 + lane] *
        weights[split];
  }
#pragma unroll 1
  for (int split = 0; split < tail_splits; ++split) {
    accumulated += tail_partials[
        (q_head * tail_splits + split) * 130 + lane] *
        weights[prefix_splits + split];
  }
  output_bf16[q_head * 128 + lane] =
      uv_f32_to_bf16(accumulated / denominator);
}

extern "C" __global__ void ultravec_q4_reduce_dynamic_d128(
    const float *__restrict__ prefix_partials, int prefix_splits,
    const float *__restrict__ tail_partials, int tail_splits, int q_heads,
    const int32_t *__restrict__ shared_prefix_tokens,
    uint16_t *__restrict__ output_bf16) {
  const int q_head = static_cast<int>(blockIdx.x);
  const int lane = static_cast<int>(threadIdx.x);
  const bool use_tail = shared_prefix_tokens[0] > 0;
  const int tail_offset = prefix_splits;
  const int total_splits = prefix_splits + (use_tail ? tail_splits : 0);
  if (q_head >= q_heads || blockDim.x != 128 || total_splits > 128) return;
  __shared__ float weights[128];
  __shared__ float denominator;
  if (lane == 0) {
    float maximum = -uv_bits_float(0x7f7fffffu);
#pragma unroll 1
    for (int split = 0; split < prefix_splits; ++split) {
      maximum = fmaxf(
          maximum,
          prefix_partials[(q_head * prefix_splits + split) * 130 + 128]);
    }
    if (use_tail) {
#pragma unroll 1
      for (int split = 0; split < tail_splits; ++split) {
        maximum = fmaxf(
            maximum,
            tail_partials[(q_head * tail_splits + split) * 130 + 128]);
      }
    }
    float total = 0.0f;
#pragma unroll 1
    for (int split = 0; split < prefix_splits; ++split) {
      const float *partial =
          prefix_partials + (q_head * prefix_splits + split) * 130;
      const float weight = partial[129] == 0.0f
                               ? 0.0f
                               : __expf(partial[128] - maximum);
      weights[split] = weight;
      total += partial[129] * weight;
    }
    if (use_tail) {
#pragma unroll 1
      for (int split = 0; split < tail_splits; ++split) {
        const float *partial =
            tail_partials + (q_head * tail_splits + split) * 130;
        const float weight = partial[129] == 0.0f
                                 ? 0.0f
                                 : __expf(partial[128] - maximum);
        weights[tail_offset + split] = weight;
        total += partial[129] * weight;
      }
    }
    denominator = total;
  }
  __syncthreads();
  float accumulated = 0.0f;
#pragma unroll 1
  for (int split = 0; split < prefix_splits; ++split) {
    accumulated +=
        prefix_partials[(q_head * prefix_splits + split) * 130 + lane] *
        weights[split];
  }
  if (use_tail) {
#pragma unroll 1
    for (int split = 0; split < tail_splits; ++split) {
      accumulated += tail_partials[
          (q_head * tail_splits + split) * 130 + lane] *
          weights[tail_offset + split];
    }
  }
  output_bf16[q_head * 128 + lane] =
      uv_f32_to_bf16(accumulated / denominator);
}

// Merge a normalized FlashAttention prefix with UltraVec's unnormalized tail
// state. When the device-side prefix policy selects zero tokens, reduce the
// ordinary full-context partials instead. This keeps one captured graph valid
// for both shared and unique batches.
extern "C" __global__ void ultravec_k8v4_merge_dense_prefix_d128(
    const uint16_t *__restrict__ dense_prefix_output,
    const float *__restrict__ dense_prefix_lse,
    const float *__restrict__ full_partials, int full_splits,
    const float *__restrict__ tail_partials, int tail_splits,
    int batch_size, int q_heads,
    const int32_t *__restrict__ active_cu,
    uint16_t *__restrict__ output_bf16) {
  const int q_row = static_cast<int>(blockIdx.x);
  const int lane = static_cast<int>(threadIdx.x);
  if (q_row >= batch_size * q_heads || blockDim.x != 128 ||
      full_splits > 128 || tail_splits > 128) {
    return;
  }
  const bool use_dense_prefix = active_cu[1] > 0;
  const float *partials = use_dense_prefix ? tail_partials : full_partials;
  const int splits = use_dense_prefix ? tail_splits : full_splits;
  __shared__ float weights[128];
  __shared__ float maximum;
  __shared__ float denominator;
  __shared__ float prefix_weight;
  if (lane == 0) {
    const int request = q_row / q_heads;
    const int q_head = q_row - request * q_heads;
    float row_maximum = use_dense_prefix
                            ? dense_prefix_lse[q_head * batch_size + request]
                            : -uv_bits_float(0x7f7fffffu);
#pragma unroll 1
    for (int split = 0; split < splits; ++split) {
      row_maximum = fmaxf(
          row_maximum, partials[(q_row * splits + split) * 130 + 128]);
    }
    float total = 0.0f;
    const float dense_weight =
        use_dense_prefix ? __expf(
            dense_prefix_lse[q_head * batch_size + request] - row_maximum)
                         : 0.0f;
    total += dense_weight;
#pragma unroll 1
    for (int split = 0; split < splits; ++split) {
      const float *partial = partials + (q_row * splits + split) * 130;
      const float weight = partial[129] == 0.0f
                               ? 0.0f
                               : __expf(partial[128] - row_maximum);
      weights[split] = weight;
      total += partial[129] * weight;
    }
    maximum = row_maximum;
    denominator = total;
    prefix_weight = dense_weight;
  }
  __syncthreads();
  float accumulated = use_dense_prefix
                          ? uv_bf16_to_f32(
                                dense_prefix_output[q_row * 128 + lane]) *
                                prefix_weight
                          : 0.0f;
#pragma unroll 1
  for (int split = 0; split < splits; ++split) {
    accumulated += partials[(q_row * splits + split) * 130 + lane] *
                   weights[split];
  }
  output_bf16[q_row * 128 + lane] =
      uv_f32_to_bf16(accumulated / denominator);
}
