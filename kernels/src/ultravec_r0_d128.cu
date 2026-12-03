#include <stdint.h>
#include <math.h>
#include <cuda_bf16.h>
#include <mma.h>

#include "generated_tables.cuh"

// The reconstruction table is indexed by the (M+bits)-bit window
// (state << bits) | emission, so it holds UV_STATES << bits entries: 2^bits distinct
// reconstructions reachable from each state. A predecessor of `next` is
// (high << (M-bits)) | (next >> bits) for the free high bits `high`, so the window of
// that transition is (high << M) | next.
#define UV_WINDOW(high, next) (((high) << UV_MEMORY) | (next))
#ifndef UV_MEMORY
#define UV_MEMORY 6
#endif
#ifndef UV_RANK
#define UV_RANK 0
#endif
#ifndef UV_HEAD_BITS
#define UV_HEAD_BITS 4
#endif
#if UV_RANK == 0 && UV_MEMORY == 4
#define UV_STATES 16
#define UV_STATE_MASK 15
#define UV_ENCODE_NAME ultravec_encode_r0_d128_k3_v2_m4
#define UV_ENCODE_PAGED_NAME ultravec_encode_paged_r0_d128_k3_v2_m4
#define UV_DECODE_NAME ultravec_decode_r0_d128_k3_v2_m4
#define UV_ATTENTION_SCALAR_NAME ultravec_attention_paged_scalar_r0_d128_k3_v2_m4
#define UV_DECODE_PARALLEL_NAME ultravec_decode_parallel_r0_d128_k3_v2_m4
#define UV_ATTENTION_MATERIALIZE_NAME ultravec_attention_paged_materialize_r0_d128_k3_v2_m4
#define UV_TRANSFORM_QUERY_NAME ultravec_transform_query_r0_d128_k3_v2_m4
#define UV_ATTENTION_PARTIAL_NAME ultravec_attention_partial_r0_d128_k3_v2_m4
#define UV_ATTENTION_REDUCE_NAME ultravec_attention_reduce_r0_d128_k3_v2_m4
#define UV_ATTENTION_REDUCE_TAIL_NAME ultravec_attention_reduce_tail_r0_d128_k3_v2_m4
#elif UV_RANK == 0 && UV_MEMORY == 6
#define UV_STATES 64
#define UV_STATE_MASK 63
#define UV_ENCODE_NAME ultravec_encode_r0_d128_k3_v2_m6
#define UV_ENCODE_PAGED_NAME ultravec_encode_paged_r0_d128_k3_v2_m6
#define UV_DECODE_NAME ultravec_decode_r0_d128_k3_v2_m6
#define UV_ATTENTION_SCALAR_NAME ultravec_attention_paged_scalar_r0_d128_k3_v2_m6
#define UV_DECODE_PARALLEL_NAME ultravec_decode_parallel_r0_d128_k3_v2_m6
#define UV_ATTENTION_MATERIALIZE_NAME ultravec_attention_paged_materialize_r0_d128_k3_v2_m6
#define UV_TRANSFORM_QUERY_NAME ultravec_transform_query_r0_d128_k3_v2_m6
#define UV_ATTENTION_PARTIAL_NAME ultravec_attention_partial_r0_d128_k3_v2_m6
#define UV_ATTENTION_REDUCE_NAME ultravec_attention_reduce_r0_d128_k3_v2_m6
#define UV_ATTENTION_REDUCE_TAIL_NAME ultravec_attention_reduce_tail_r0_d128_k3_v2_m6
#elif UV_RANK == 16 && UV_HEAD_BITS == 4 && UV_MEMORY == 4
#define UV_STATES 16
#define UV_STATE_MASK 15
#define UV_ENCODE_NAME ultravec_encode_r16_d128_h4_k3_v2_m4
#define UV_ENCODE_PAGED_NAME ultravec_encode_paged_r16_d128_h4_k3_v2_m4
#define UV_DECODE_NAME ultravec_decode_r16_d128_h4_k3_v2_m4
#define UV_TRANSFORM_QUERY_NAME ultravec_transform_query_r16_d128_h4_k3_v2_m4
#define UV_ATTENTION_PARTIAL_NAME ultravec_attention_partial_r16_d128_h4_k3_v2_m4
#define UV_ATTENTION_REDUCE_NAME ultravec_attention_reduce_r16_d128_h4_k3_v2_m4
#define UV_ATTENTION_REDUCE_TAIL_NAME ultravec_attention_reduce_tail_r16_d128_h4_k3_v2_m4
#define UV_ROPE_TAIL_NAME ultravec_rope_tail_r16_d128_h4_k3_v2_m4
#define UV_ENCODE_TAIL_PAGE_NAME ultravec_encode_tail_page_r16_d128_h4_k3_v2_m4
#define UV_ENCODE_TAIL_LAYERS_NAME ultravec_encode_tail_layers_r16_d128_h4_k3_v2_m4
#define UV_ATTENTION_REDUCE_TAIL_PAGE_NAME ultravec_attention_reduce_tail_page_r16_d128_h4_k3_v2_m4
#define UV_ROPE_TAIL_PAGE_NAME ultravec_rope_tail_page_r16_d128_h4_k3_v2_m4
#elif UV_RANK == 16 && UV_HEAD_BITS == 8 && UV_MEMORY == 4
#define UV_STATES 16
#define UV_STATE_MASK 15
#define UV_ENCODE_NAME ultravec_encode_r16_d128_h8_k3_v2_m4
#define UV_ENCODE_PAGED_NAME ultravec_encode_paged_r16_d128_h8_k3_v2_m4
#define UV_DECODE_NAME ultravec_decode_r16_d128_h8_k3_v2_m4
#define UV_TRANSFORM_QUERY_NAME ultravec_transform_query_r16_d128_h8_k3_v2_m4
#define UV_ATTENTION_PARTIAL_NAME ultravec_attention_partial_r16_d128_h8_k3_v2_m4
#define UV_ATTENTION_TC_NAME ultravec_attention_tc_r16_d128_h8_k3_v2_m4
#define UV_ATTENTION_REDUCE_NAME ultravec_attention_reduce_r16_d128_h8_k3_v2_m4
#define UV_ATTENTION_REDUCE_TAIL_NAME ultravec_attention_reduce_tail_r16_d128_h8_k3_v2_m4
#define UV_ROPE_TAIL_NAME ultravec_rope_tail_r16_d128_h8_k3_v2_m4
#define UV_ENCODE_TAIL_PAGE_NAME ultravec_encode_tail_page_r16_d128_h8_k3_v2_m4
#define UV_ENCODE_TAIL_LAYERS_NAME ultravec_encode_tail_layers_r16_d128_h8_k3_v2_m4
#define UV_ATTENTION_REDUCE_TAIL_PAGE_NAME ultravec_attention_reduce_tail_page_r16_d128_h8_k3_v2_m4
#define UV_ROPE_TAIL_PAGE_NAME ultravec_rope_tail_page_r16_d128_h8_k3_v2_m4
#elif UV_RANK == 32 && UV_HEAD_BITS == 4 && UV_MEMORY == 4
#define UV_STATES 16
#define UV_STATE_MASK 15
#define UV_ENCODE_NAME ultravec_encode_r32_d128_h4_k3_v2_m4
#define UV_ENCODE_PAGED_NAME ultravec_encode_paged_r32_d128_h4_k3_v2_m4
#define UV_DECODE_NAME ultravec_decode_r32_d128_h4_k3_v2_m4
#define UV_TRANSFORM_QUERY_NAME ultravec_transform_query_r32_d128_h4_k3_v2_m4
#define UV_ATTENTION_PARTIAL_NAME ultravec_attention_partial_r32_d128_h4_k3_v2_m4
#define UV_ATTENTION_REDUCE_NAME ultravec_attention_reduce_r32_d128_h4_k3_v2_m4
#define UV_ATTENTION_REDUCE_TAIL_NAME ultravec_attention_reduce_tail_r32_d128_h4_k3_v2_m4
#define UV_ROPE_TAIL_NAME ultravec_rope_tail_r32_d128_h4_k3_v2_m4
#define UV_ENCODE_TAIL_PAGE_NAME ultravec_encode_tail_page_r32_d128_h4_k3_v2_m4
#define UV_ENCODE_TAIL_LAYERS_NAME ultravec_encode_tail_layers_r32_d128_h4_k3_v2_m4
#define UV_ATTENTION_REDUCE_TAIL_PAGE_NAME ultravec_attention_reduce_tail_page_r32_d128_h4_k3_v2_m4
#define UV_ROPE_TAIL_PAGE_NAME ultravec_rope_tail_page_r32_d128_h4_k3_v2_m4
#elif UV_RANK == 32 && UV_HEAD_BITS == 8 && UV_MEMORY == 4
#define UV_STATES 16
#define UV_STATE_MASK 15
#define UV_ENCODE_NAME ultravec_encode_r32_d128_h8_k3_v2_m4
#define UV_ENCODE_PAGED_NAME ultravec_encode_paged_r32_d128_h8_k3_v2_m4
#define UV_DECODE_NAME ultravec_decode_r32_d128_h8_k3_v2_m4
#define UV_TRANSFORM_QUERY_NAME ultravec_transform_query_r32_d128_h8_k3_v2_m4
#define UV_ATTENTION_PARTIAL_NAME ultravec_attention_partial_r32_d128_h8_k3_v2_m4
#define UV_ATTENTION_REDUCE_NAME ultravec_attention_reduce_r32_d128_h8_k3_v2_m4
#define UV_ATTENTION_REDUCE_TAIL_NAME ultravec_attention_reduce_tail_r32_d128_h8_k3_v2_m4
#define UV_ROPE_TAIL_NAME ultravec_rope_tail_r32_d128_h8_k3_v2_m4
#define UV_ENCODE_TAIL_PAGE_NAME ultravec_encode_tail_page_r32_d128_h8_k3_v2_m4
#define UV_ENCODE_TAIL_LAYERS_NAME ultravec_encode_tail_layers_r32_d128_h8_k3_v2_m4
#define UV_ATTENTION_REDUCE_TAIL_PAGE_NAME ultravec_attention_reduce_tail_page_r32_d128_h8_k3_v2_m4
#define UV_ROPE_TAIL_PAGE_NAME ultravec_rope_tail_page_r32_d128_h8_k3_v2_m4
#else
#error "UltraVec-KV supports exact M=4 and M=6 specializations"
#endif

namespace {

constexpr int UV_HEAD_BYTES = UV_RANK * UV_HEAD_BITS / 8;
constexpr int UV_K_PAYLOAD = UV_HEAD_BYTES;
constexpr int UV_K_START = UV_K_PAYLOAD + 48;
constexpr int UV_K_ROW_GAIN = UV_K_START + 1;
constexpr int UV_K_RESIDUAL_GAIN = UV_K_ROW_GAIN + 2;
constexpr int UV_K_BYTES = UV_K_RESIDUAL_GAIN + 2;
constexpr int UV_V_PAYLOAD = UV_K_BYTES;
constexpr int UV_V_START = UV_V_PAYLOAD + 32;
constexpr int UV_V_GAIN = UV_V_START + 1;
constexpr int UV_SLOT_BYTES = UV_V_GAIN + 2;
constexpr int UV_PAGE_BYTES = UV_SLOT_BYTES * 16;
constexpr int UV_METADATA_STRIDE = 128 + 4;
constexpr int UV_METADATA_GROUP_FLOATS = UV_RANK * UV_METADATA_STRIDE;
constexpr int UV_QUERY_STRIDE = 128 + UV_RANK + (UV_RANK > 0 ? 1 : 0);
constexpr int UV_TAIL_ROWS = 8;

__device__ __forceinline__ float bits_float(uint32_t bits) {
  return __uint_as_float(bits);
}

__device__ __forceinline__ float bf16_to_f32(uint16_t value) {
  return bits_float(static_cast<uint32_t>(value) << 16);
}

__device__ __forceinline__ uint16_t f32_to_bf16(float value) {
  const uint32_t bits = __float_as_uint(value);
  const uint32_t rounded = bits + 0x7fffu + ((bits >> 16) & 1u);
  return static_cast<uint16_t>(rounded >> 16);
}

__device__ __forceinline__ uint16_t f32_to_f16(float value) {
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

__device__ __forceinline__ float f16_to_f32(uint16_t value) {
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
  return bits_float(bits);
}

__device__ float l2_norm(const float *values) {
  double sum = 0.0;
#pragma unroll 1
  for (int i = 0; i < 128; ++i) {
    const double widened = static_cast<double>(values[i]);
    sum = sum + widened * widened;
  }
  return static_cast<float>(sqrt(sum));
}

__device__ float l2_norm_count(const float *values, int count) {
  double sum = 0.0;
#pragma unroll 1
  for (int i = 0; i < count; ++i) {
    const double widened = static_cast<double>(values[i]);
    sum = sum + widened * widened;
  }
  return static_cast<float>(sqrt(sum));
}

__device__ void normalize(float *values, float *norm_out) {
  const float norm = l2_norm(values);
  *norm_out = norm;
  if (norm <= 1.1920928955078125e-7f) {
#pragma unroll 1
    for (int i = 0; i < 128; ++i) values[i] = 0.0f;
  } else {
#pragma unroll 1
    for (int i = 0; i < 128; ++i) values[i] = values[i] / norm;
  }
}

// The ANN codec's Viterbi target scale: `std_about_mean` of the rotated unit row,
// floored at f32::EPSILON. Sequential f32 sums in the codec's order (mean first,
// then the centered squares), no fused multiply-add (-ffp-contract=off), IEEE
// square root and division, so the target matches the Rust encoder bit for bit.
__device__ __forceinline__ float trellis_target_scale(const float *values) {
  float sum = 0.0f;
#pragma unroll 1
  for (int i = 0; i < 128; ++i) sum = sum + values[i];
  const float mean = sum / 128.0f;
  float var = 0.0f;
#pragma unroll 1
  for (int i = 0; i < 128; ++i) {
    const float centered = values[i] - mean;
    const float square = centered * centered;
    var = var + square;
  }
  // Correctly rounded: `sqrtf` lowers to `sqrt.approx.f32`, up to two ulp from
  // the crate's IEEE square root, which moves every standardized target by ~1e-7
  // and flips the Viterbi argmin on the rows where two paths tie in f32 (about one
  // row in ten thousand).
  return fmaxf(__fsqrt_rn(var / 128.0f), 1.1920928955078125e-7f);
}

__device__ void fwht(float *values) {
#pragma unroll 1
  for (int half = 1; half < 128; half <<= 1) {
#pragma unroll 1
    for (int offset = 0; offset < 128; offset += half * 2) {
#pragma unroll 1
      for (int lane = 0; lane < half; ++lane) {
        const float left = values[offset + lane];
        const float right = values[offset + half + lane];
        values[offset + lane] = left + right;
        values[offset + half + lane] = left - right;
      }
    }
  }
  const float scale = 0x1.6a09e6p-4f;
#pragma unroll 1
  for (int i = 0; i < 128; ++i) values[i] = values[i] * scale;
}

__device__ void rotate(float *values, const uint8_t signs[3][128]) {
#pragma unroll 1
  for (int stage = 0; stage < 3; ++stage) {
#pragma unroll 1
    for (int i = 0; i < 128; ++i) {
      values[i] = values[i] * (signs[stage][i] ? 1.0f : -1.0f);
    }
    fwht(values);
  }
}

__device__ void inverse_rotate(float *values, const uint8_t signs[3][128]) {
#pragma unroll 1
  for (int stage = 2; stage >= 0; --stage) {
    fwht(values);
#pragma unroll 1
    for (int i = 0; i < 128; ++i) {
      values[i] = values[i] * (signs[stage][i] ? 1.0f : -1.0f);
    }
  }
}

#if UV_RANK > 0
__device__ void householder_qt(float *values, const float *metadata) {
#pragma unroll 1
  for (int index = 0; index < UV_RANK; ++index) {
    const float *record = metadata + index * UV_METADATA_STRIDE;
    float dot = 0.0f;
#pragma unroll 1
    for (int column = index; column < 128; ++column) {
      dot = dot + record[column] * values[column];
    }
    const float factor = record[128] * dot;
#pragma unroll 1
    for (int column = index; column < 128; ++column) {
      values[column] = values[column] - factor * record[column];
    }
  }
}

__device__ void householder_q(float *values, const float *metadata) {
#pragma unroll 1
  for (int index = UV_RANK - 1; index >= 0; --index) {
    const float *record = metadata + index * UV_METADATA_STRIDE;
    float dot = 0.0f;
#pragma unroll 1
    for (int column = index; column < 128; ++column) {
      dot = dot + record[column] * values[column];
    }
    const float factor = record[128] * dot;
#pragma unroll 1
    for (int column = index; column < 128; ++column) {
      values[column] = values[column] - factor * record[column];
    }
  }
}

// Query projection is not part of the byte-exact cache contract, so distribute
// each reflector across a warp.  The cache writer deliberately keeps using the
// scalar routine above because changing its reduction order can change packed
// protected codes at quantization boundaries.
__device__ void householder_qt_warp(
    float *values, const float *metadata, int lane) {
  const unsigned mask = 0xffffffffu;
#pragma unroll 1
  for (int index = 0; index < UV_RANK; ++index) {
    const float *record = metadata + index * UV_METADATA_STRIDE;
    float dot = 0.0f;
#pragma unroll
    for (int item = 0; item < 4; ++item) {
      const int column = lane + item * 32;
      if (column >= index) dot += record[column] * values[column];
    }
#pragma unroll
    for (int delta = 16; delta > 0; delta >>= 1) {
      dot += __shfl_down_sync(mask, dot, delta);
    }
    const float factor = __shfl_sync(mask, record[128] * dot, 0);
#pragma unroll
    for (int item = 0; item < 4; ++item) {
      const int column = lane + item * 32;
      if (column >= index) {
        values[column] -= factor * record[column];
      }
    }
    __syncwarp(mask);
  }
}

__device__ void pack_protected_codes(
    const uint8_t *indices, uint8_t *output) {
#pragma unroll 1
  for (int byte = 0; byte < UV_HEAD_BYTES; ++byte) {
    uint8_t packed = 0;
#pragma unroll 1
    for (int bit_in_byte = 0; bit_in_byte < 8; ++bit_in_byte) {
      const int bit = byte * 8 + bit_in_byte;
      const int item = bit / UV_HEAD_BITS;
      const int shift = UV_HEAD_BITS - 1 - bit % UV_HEAD_BITS;
      packed = static_cast<uint8_t>(
          (packed << 1) | ((indices[item] >> shift) & 1u));
    }
    output[byte] = packed;
  }
}
#endif

__device__ void pack_codes(const uint8_t *indices, int bits, uint8_t *output) {
  const int output_bytes = 128 * bits / 8;
#pragma unroll 1
  for (int byte = 0; byte < output_bytes; ++byte) {
    uint8_t packed = 0;
#pragma unroll 1
    for (int lane = 0; lane < 8; ++lane) {
      const int bit = byte * 8 + lane;
      const int item = bit / bits;
      const int shift = bits - 1 - bit % bits;
      packed = static_cast<uint8_t>((packed << 1) | ((indices[item] >> shift) & 1u));
    }
    output[byte] = packed;
  }
}

__device__ void unpack_codes(const uint8_t *input, int bits, uint8_t *indices) {
#pragma unroll 1
  for (int i = 0; i < 128; ++i) {
    uint8_t value = 0;
#pragma unroll 1
    for (int lane = 0; lane < bits; ++lane) {
      const int bit = i * bits + lane;
      value = static_cast<uint8_t>((value << 1) | ((input[bit / 8] >> (7 - bit % 8)) & 1u));
    }
    indices[i] = value;
  }
}

__device__ uint8_t trellis_encode(float *values, int bits,
                                   const uint32_t *codebook_bits,
                                   const uint8_t signs[3][128], uint8_t *packed) {
  float norm;
  normalize(values, &norm);
  rotate(values, signs);
  // Keep targets live in a distinct local allocation. NVVM may otherwise
  // reuse the caller's `values` storage for `previous` after inlining.
  volatile float targets[128];
  const float scale = trellis_target_scale(values);
#pragma unroll 1
  for (int i = 0; i < 128; ++i) targets[i] = values[i] / scale;
  float previous[64];
  float current[64];
  uint8_t back[128][64];
#pragma unroll 1
  for (int state = 0; state < 64; ++state) previous[state] = 0.0f;
  const int emissions = 1 << bits;
#pragma unroll 1
  for (int position = 0; position < 128; ++position) {
#pragma unroll 1
    for (int state = 0; state < 64; ++state) current[state] = bits_float(0x7f800000u);
    const float target = targets[position];
#pragma unroll 1
    for (int state = 0; state < 64; ++state) {
#pragma unroll 1
      for (int emission = 0; emission < emissions; ++emission) {
        const int window = (state << bits) | emission;
        const int next = window & 63;
        const float error = target - bits_float(codebook_bits[window]);
        const float cost = previous[state] + error * error;
        if (cost < current[next]) {
          current[next] = cost;
          back[position][next] = static_cast<uint8_t>(state);
        }
      }
    }
#pragma unroll 1
    for (int state = 0; state < 64; ++state) previous[state] = current[state];
  }
  int state = 0;
#pragma unroll 1
  for (int candidate = 1; candidate < 64; ++candidate) {
    if (previous[candidate] < previous[state]) state = candidate;
  }
  uint8_t indices[128];
  const int emission_mask = emissions - 1;
#pragma unroll 1
  for (int position = 127; position >= 0; --position) {
    indices[position] = static_cast<uint8_t>(state & emission_mask);
    state = back[position][state];
  }
  pack_codes(indices, bits, packed);
  return static_cast<uint8_t>(state);
}

__device__ void trellis_decode_scaled(const uint8_t *packed, uint8_t start, int bits,
                                      const uint32_t *codebook_bits,
                                      const uint8_t signs[3][128], float gain,
                                      float *output) {
  uint8_t indices[128];
  unpack_codes(packed, bits, indices);
  int state = start;
#pragma unroll 1
  for (int i = 0; i < 128; ++i) {
    const int window = (state << bits) | indices[i];
    output[i] = bits_float(codebook_bits[window]);
    state = window & UV_STATE_MASK;
  }
  inverse_rotate(output, signs);
#pragma unroll 1
  for (int i = 0; i < 128; ++i) output[i] = output[i] * gain;
}

__device__ __forceinline__ int read_code(const uint8_t *packed, int item, int bits);

__device__ float trellis_code_norm(const uint8_t *packed, uint8_t start, int bits,
                                   const uint32_t *codebook_bits) {
  int state = start;
  double sum = 0.0;
#pragma unroll 1
  for (int i = 0; i < 128; ++i) {
    const int window = (state << bits) | read_code(packed, i, bits);
    const double value = static_cast<double>(bits_float(codebook_bits[window]));
    state = window & UV_STATE_MASK;
    sum = sum + value * value;
  }
  return fmaxf(static_cast<float>(sqrt(sum)), 1.1920928955078125e-7f);
}

__device__ void encode_row(const uint16_t *kv_bf16, uint8_t *slot) {
  float key[128];
  float value[128];
#pragma unroll 1
  for (int i = 0; i < 128; ++i) {
    key[i] = bf16_to_f32(kv_bf16[i]);
    value[i] = bf16_to_f32(kv_bf16[128 + i]);
  }
  float key_norm;
  normalize(key, &key_norm);
  const float residual_norm = l2_norm(key);
  if (residual_norm <= 1.1920928955078125e-7f) {
#pragma unroll 1
    for (int i = 0; i < 128; ++i) key[i] = 0.0f;
  } else {
#pragma unroll 1
    for (int i = 0; i < 128; ++i) key[i] = key[i] / residual_norm;
  }
  slot[UV_K_START] = trellis_encode(
      key, 3, UV_K_CODEBOOK, UV_K_SIGNS, slot + UV_K_PAYLOAD);
  const uint16_t key_norm_f16 = f32_to_f16(key_norm);
  const float row_gain = f16_to_f32(key_norm_f16);
  const float key_code_norm = trellis_code_norm(
      slot + UV_K_PAYLOAD, slot[UV_K_START], 3, UV_K_CODEBOOK);
  const uint16_t residual_gain_f16 =
      f32_to_f16(row_gain * residual_norm / key_code_norm);
  slot[UV_K_ROW_GAIN] = static_cast<uint8_t>(key_norm_f16);
  slot[UV_K_ROW_GAIN + 1] = static_cast<uint8_t>(key_norm_f16 >> 8);
  slot[UV_K_RESIDUAL_GAIN] = static_cast<uint8_t>(residual_gain_f16);
  slot[UV_K_RESIDUAL_GAIN + 1] = static_cast<uint8_t>(residual_gain_f16 >> 8);

  float value_norm;
  normalize(value, &value_norm);
  slot[UV_V_START] = trellis_encode(
      value, 2, UV_V_CODEBOOK, UV_V_SIGNS, slot + UV_V_PAYLOAD);
  const float value_code_norm = trellis_code_norm(
      slot + UV_V_PAYLOAD, slot[UV_V_START], 2, UV_V_CODEBOOK);
  const uint16_t value_gain_f16 = f32_to_f16(value_norm / value_code_norm);
  slot[UV_V_GAIN] = static_cast<uint8_t>(value_gain_f16);
  slot[UV_V_GAIN + 1] = static_cast<uint8_t>(value_gain_f16 >> 8);
}

__device__ void decode_row(const uint8_t *slot, float *key, float *value) {
  const float key_gain = f16_to_f32(
      static_cast<uint16_t>(slot[UV_K_RESIDUAL_GAIN]) |
      (static_cast<uint16_t>(slot[UV_K_RESIDUAL_GAIN + 1]) << 8));
  trellis_decode_scaled(slot + UV_K_PAYLOAD, slot[UV_K_START], 3,
                        UV_K_CODEBOOK, UV_K_SIGNS, key_gain, key);
  const float value_gain = f16_to_f32(
      static_cast<uint16_t>(slot[UV_V_GAIN]) |
      (static_cast<uint16_t>(slot[UV_V_GAIN + 1]) << 8));
  trellis_decode_scaled(
      slot + UV_V_PAYLOAD, slot[UV_V_START], 2, UV_V_CODEBOOK,
      UV_V_SIGNS, value_gain, value);
}

__device__ __forceinline__ int read_code(const uint8_t *packed, int item, int bits) {
  int value = 0;
#pragma unroll 1
  for (int lane = 0; lane < bits; ++lane) {
    const int bit = item * bits + lane;
    value = (value << 1) | ((packed[bit / 8] >> (7 - bit % 8)) & 1u);
  }
  return value;
}

__device__ __forceinline__ int state_at(
    const uint8_t *packed, int start_state, int item, int bits) {
  const int retained_emissions = (UV_MEMORY + bits - 1) / bits;
  const int begin = max(0, item + 1 - retained_emissions);
  int state = begin == 0 ? start_state : 0;
#pragma unroll 1
  for (int index = begin; index <= item; ++index) {
    state = ((state << bits) | read_code(packed, index, bits)) & UV_STATE_MASK;
  }
  return state;
}

__device__ __forceinline__ int state_at_window(
    const uint8_t *packed, int start_state, int item, int bits) {
  const int end_bit = (item + 1) * bits;
  if (end_bit < UV_MEMORY) {
    const int prefix = packed[0] >> (8 - end_bit);
    return ((start_state << end_bit) | prefix) & UV_STATE_MASK;
  }
  const int bit = end_bit - UV_MEMORY;
  const int byte = bit >> 3;
  const int shift = bit & 7;
  const uint16_t window = (static_cast<uint16_t>(packed[byte]) << 8) |
                          static_cast<uint16_t>(packed[byte + 1]);
  return (window >> (16 - UV_MEMORY - shift)) & UV_STATE_MASK;
}

__device__ __forceinline__ float subgroup_sum_16(float value) {
  const int warp_lane = static_cast<int>(threadIdx.x) & 31;
  const unsigned mask = warp_lane < 16 ? 0x0000ffffu : 0xffff0000u;
  value += __shfl_down_sync(mask, value, 8, 16);
  value += __shfl_down_sync(mask, value, 4, 16);
  value += __shfl_down_sync(mask, value, 2, 16);
  value += __shfl_down_sync(mask, value, 1, 16);
  return __shfl_sync(mask, value, 0, 16);
}

__device__ void rotate_parallel_64(float *values, const uint8_t signs[3][128]) {
  const int lane = static_cast<int>(threadIdx.x);
#pragma unroll 1
  for (int stage = 0; stage < 3; ++stage) {
    values[lane] = values[lane] * (signs[stage][lane] ? 1.0f : -1.0f);
    values[lane + 64] = values[lane + 64] * (signs[stage][lane + 64] ? 1.0f : -1.0f);
    __syncthreads();
#pragma unroll 1
    for (int half = 1; half < 128; half <<= 1) {
      const int group = lane / half;
      const int offset = lane - group * half;
      const int left_index = group * half * 2 + offset;
      const int right_index = left_index + half;
      const float left = values[left_index];
      const float right = values[right_index];
      values[left_index] = left + right;
      values[right_index] = left - right;
      __syncthreads();
    }
    values[lane] = values[lane] * 0x1.6a09e6p-4f;
    values[lane + 64] = values[lane + 64] * 0x1.6a09e6p-4f;
    __syncthreads();
  }
}

__device__ void trellis_encode_parallel_64(
    float *values, int bits, const uint32_t *codebook_bits,
    const uint8_t signs[3][128], float *previous, float *current,
    uint8_t *back, uint8_t *indices, uint8_t *packed,
    uint8_t *start_out, float *code_norm_out) {
  const int next = static_cast<int>(threadIdx.x);
  rotate_parallel_64(values, signs);
  previous[next] = 0.0f;
  __syncthreads();
  const float scale = trellis_target_scale(values);
  const int predecessors = 1 << bits;
  const int predecessor_shift = 6 - bits;
#pragma unroll 1
  for (int position = 0; position < 128; ++position) {
    const float *input_cost = (position & 1) == 0 ? previous : current;
    float *output_cost = (position & 1) == 0 ? current : previous;
    const float target = values[position] / scale;
    float best = bits_float(0x7f800000u);
    int best_predecessor = 0;
#pragma unroll 1
    for (int high = 0; high < 16; ++high) {
      if (high < predecessors) {
        const int predecessor = (high << predecessor_shift) | (next >> bits);
        const float error = target - bits_float(codebook_bits[(high << 6) | next]);
        const float cost = input_cost[predecessor] + error * error;
        if (cost < best) {
          best = cost;
          best_predecessor = predecessor;
        }
      }
    }
    output_cost[next] = best;
    back[position * 64 + next] = static_cast<uint8_t>(best_predecessor);
    __syncthreads();
  }
  if (next == 0) {
    int state = 0;
#pragma unroll 1
    for (int candidate = 1; candidate < 64; ++candidate) {
      if (previous[candidate] < previous[state]) state = candidate;
    }
    const int emission_mask = (1 << bits) - 1;
#pragma unroll 1
    for (int position = 127; position >= 0; --position) {
      indices[position] = static_cast<uint8_t>(state & emission_mask);
      state = back[position * 64 + state];
    }
    *start_out = static_cast<uint8_t>(state);
    pack_codes(indices, bits, packed);
    double sum = 0.0;
#pragma unroll 1
    for (int position = 0; position < 128; ++position) {
      const int window = (state << bits) | indices[position];
      const double value = static_cast<double>(bits_float(codebook_bits[window]));
      state = window & 63;
      sum = sum + value * value;
    }
    *code_norm_out = fmaxf(
        static_cast<float>(sqrt(sum)), 1.1920928955078125e-7f);
  }
  __syncthreads();
}

__device__ void encode_row_parallel_64(
    const uint16_t *kv_bf16, uint8_t *slot, float *key, float *value,
    float *previous, float *current, uint8_t *back, uint8_t *indices,
    float *scalars, uint8_t *starts) {
  const int lane = static_cast<int>(threadIdx.x);
  key[lane] = bf16_to_f32(kv_bf16[lane]);
  key[lane + 64] = bf16_to_f32(kv_bf16[lane + 64]);
  value[lane] = bf16_to_f32(kv_bf16[128 + lane]);
  value[lane + 64] = bf16_to_f32(kv_bf16[192 + lane]);
  __syncthreads();
  if (lane == 0) {
    const float row_norm = l2_norm(key);
    scalars[0] = row_norm;
    if (row_norm <= 1.1920928955078125e-7f) {
#pragma unroll 1
      for (int i = 0; i < 128; ++i) key[i] = 0.0f;
    } else {
#pragma unroll 1
      for (int i = 0; i < 128; ++i) key[i] = key[i] / row_norm;
    }
    const float residual_norm = l2_norm(key);
    scalars[1] = residual_norm;
    if (residual_norm <= 1.1920928955078125e-7f) {
#pragma unroll 1
      for (int i = 0; i < 128; ++i) key[i] = 0.0f;
    } else {
#pragma unroll 1
      for (int i = 0; i < 128; ++i) key[i] = key[i] / residual_norm;
    }
  }
  __syncthreads();
  trellis_encode_parallel_64(
      key, 3, UV_K_CODEBOOK, UV_K_SIGNS, previous, current, back,
      indices, slot, starts, scalars + 2);
  if (lane == 0) {
    slot[48] = starts[0];
    const uint16_t row_gain_f16 = f32_to_f16(scalars[0]);
    const float row_gain = f16_to_f32(row_gain_f16);
    const uint16_t residual_gain_f16 =
        f32_to_f16(row_gain * scalars[1] / scalars[2]);
    slot[49] = static_cast<uint8_t>(row_gain_f16);
    slot[50] = static_cast<uint8_t>(row_gain_f16 >> 8);
    slot[51] = static_cast<uint8_t>(residual_gain_f16);
    slot[52] = static_cast<uint8_t>(residual_gain_f16 >> 8);

    const float value_norm = l2_norm(value);
    scalars[0] = value_norm;
    if (value_norm <= 1.1920928955078125e-7f) {
#pragma unroll 1
      for (int i = 0; i < 128; ++i) value[i] = 0.0f;
    } else {
#pragma unroll 1
      for (int i = 0; i < 128; ++i) value[i] = value[i] / value_norm;
    }
  }
  __syncthreads();
  trellis_encode_parallel_64(
      value, 2, UV_V_CODEBOOK, UV_V_SIGNS, previous, current, back,
      indices, slot + 53, starts + 1, scalars + 2);
  if (lane == 0) {
    slot[85] = starts[1];
    const uint16_t value_gain_f16 = f32_to_f16(scalars[0] / scalars[2]);
    slot[86] = static_cast<uint8_t>(value_gain_f16);
    slot[87] = static_cast<uint8_t>(value_gain_f16 >> 8);
  }
  __syncthreads();
}

__device__ void rotate_warp_32(float *values, const uint8_t signs[3][128]) {
  const int lane = static_cast<int>(threadIdx.x) & 31;
#pragma unroll 1
  for (int stage = 0; stage < 3; ++stage) {
#pragma unroll
    for (int item = 0; item < 4; ++item) {
      const int dim = lane + item * 32;
      values[dim] = values[dim] * (signs[stage][dim] ? 1.0f : -1.0f);
    }
    __syncwarp();
#pragma unroll 1
    for (int half = 1; half < 128; half <<= 1) {
      float self[4];
      float peer[4];
#pragma unroll
      for (int item = 0; item < 4; ++item) {
        const int dim = lane + item * 32;
        self[item] = values[dim];
        peer[item] = values[dim ^ half];
      }
      __syncwarp();
#pragma unroll
      for (int item = 0; item < 4; ++item) {
        const int dim = lane + item * 32;
        values[dim] = (dim & half) == 0
                          ? self[item] + peer[item]
                          : peer[item] - self[item];
      }
      __syncwarp();
    }
#pragma unroll
    for (int item = 0; item < 4; ++item) {
      const int dim = lane + item * 32;
      values[dim] = values[dim] * 0x1.6a09e6p-4f;
    }
    __syncwarp();
  }
}

template <int Bits>
__device__ void trellis_encode_warp_32(
    float *values, const uint32_t *codebook_bits,
    const uint8_t signs[3][128], uint8_t *back, uint8_t *indices,
    float *final_costs, uint8_t *packed, uint8_t *start_out,
    float *code_norm_out) {
  const int lane = static_cast<int>(threadIdx.x);
  rotate_warp_32(values, signs);
  const float scale = trellis_target_scale(values);
#if UV_MEMORY == 4
  float previous = lane < UV_STATES ? 0.0f : bits_float(0x7f800000u);
  constexpr int predecessors = 1 << Bits;
  constexpr int predecessors_per_lane = predecessors / 2;
  constexpr int predecessor_shift = UV_MEMORY - Bits;
#pragma unroll 8
  for (int position = 0; position < 128; ++position) {
    const int next = lane >> 1;
    const int predecessor_half = lane & 1;
    const float target = values[position] / scale;
    float best = bits_float(0x7f800000u);
    int best_predecessor = 0;
#pragma unroll
    for (int item = 0; item < predecessors_per_lane; ++item) {
      const int high = predecessor_half * predecessors_per_lane + item;
      const int predecessor = (high << predecessor_shift) | (next >> Bits);
      const float input = __shfl_sync(0xffffffffu, previous, predecessor);
      const float error = target - bits_float(codebook_bits[UV_WINDOW(high, next)]);
      const float cost = input + error * error;
      if (cost < best) {
        best = cost;
        best_predecessor = predecessor;
      }
    }
    const float peer_best = __shfl_xor_sync(0xffffffffu, best, 1);
    const int peer_predecessor =
        __shfl_xor_sync(0xffffffffu, best_predecessor, 1);
    if ((lane & 1) == 0) {
      if (peer_best < best) {
        best = peer_best;
        best_predecessor = peer_predecessor;
      }
      back[position * UV_STATES + next] =
          static_cast<uint8_t>(best_predecessor);
    }
    previous = __shfl_sync(0xffffffffu, best, (lane & 15) * 2);
  }
  if (lane < UV_STATES) final_costs[lane] = previous;
  __syncwarp();
  if (lane == 0) {
    int state = 0;
#pragma unroll 1
    for (int candidate = 1; candidate < UV_STATES; ++candidate) {
      if (final_costs[candidate] < final_costs[state]) state = candidate;
    }
    constexpr int emission_mask = (1 << Bits) - 1;
#pragma unroll 1
    for (int position = 127; position >= 0; --position) {
      indices[position] = static_cast<uint8_t>(state & emission_mask);
      state = back[position * UV_STATES + state];
    }
    *start_out = static_cast<uint8_t>(state);
    pack_codes(indices, Bits, packed);
    double sum = 0.0;
#pragma unroll 1
    for (int position = 0; position < 128; ++position) {
      const int window = (state << Bits) | indices[position];
      const double value = static_cast<double>(bits_float(codebook_bits[window]));
      state = window & UV_STATE_MASK;
      sum = sum + value * value;
    }
    *code_norm_out = fmaxf(
        static_cast<float>(sqrt(sum)), 1.1920928955078125e-7f);
  }
  __syncwarp();
#else
  float previous_low = 0.0f;
  float previous_high = 0.0f;
  constexpr int predecessors = 1 << Bits;
  constexpr int predecessor_shift = 6 - Bits;
#pragma unroll 8
  for (int position = 0; position < 128; ++position) {
    const float target = values[position] / scale;
    const int next_low = lane;
    const int next_high = lane + 32;
    float best_low = bits_float(0x7f800000u);
    float best_high = bits_float(0x7f800000u);
    int predecessor_low = 0;
    int predecessor_high = 0;
#pragma unroll
    for (int high = 0; high < predecessors; ++high) {
        const int candidate_low =
            (high << predecessor_shift) | (next_low >> Bits);
        const int candidate_high =
            (high << predecessor_shift) | (next_high >> Bits);
        float input_low;
        float input_high;
        if (high < predecessors / 2) {
          input_low = __shfl_sync(0xffffffffu, previous_low, candidate_low);
          input_high = __shfl_sync(0xffffffffu, previous_low, candidate_high);
        } else {
          input_low = __shfl_sync(0xffffffffu, previous_high, candidate_low - 32);
          input_high = __shfl_sync(0xffffffffu, previous_high, candidate_high - 32);
        }
        const float error_low =
            target - bits_float(codebook_bits[UV_WINDOW(high, next_low)]);
        const float error_high =
            target - bits_float(codebook_bits[UV_WINDOW(high, next_high)]);
        const float cost_low = input_low + error_low * error_low;
        const float cost_high = input_high + error_high * error_high;
        if (cost_low < best_low) {
          best_low = cost_low;
          predecessor_low = candidate_low;
        }
        if (cost_high < best_high) {
          best_high = cost_high;
          predecessor_high = candidate_high;
        }
    }
    back[position * 64 + next_low] = static_cast<uint8_t>(predecessor_low);
    back[position * 64 + next_high] = static_cast<uint8_t>(predecessor_high);
    previous_low = best_low;
    previous_high = best_high;
  }
  final_costs[lane] = previous_low;
  final_costs[lane + 32] = previous_high;
  __syncwarp();
  if (lane == 0) {
    int state = 0;
#pragma unroll 1
    for (int candidate = 1; candidate < 64; ++candidate) {
      if (final_costs[candidate] < final_costs[state]) state = candidate;
    }
    constexpr int emission_mask = (1 << Bits) - 1;
#pragma unroll 1
    for (int position = 127; position >= 0; --position) {
      indices[position] = static_cast<uint8_t>(state & emission_mask);
      state = back[position * 64 + state];
    }
    *start_out = static_cast<uint8_t>(state);
    pack_codes(indices, Bits, packed);
    double sum = 0.0;
#pragma unroll 1
    for (int position = 0; position < 128; ++position) {
      const int window = (state << Bits) | indices[position];
      const double value = static_cast<double>(bits_float(codebook_bits[window]));
      state = window & 63;
      sum = sum + value * value;
    }
    *code_norm_out = fmaxf(
        static_cast<float>(sqrt(sum)), 1.1920928955078125e-7f);
  }
  __syncwarp();
#endif
}

__device__ void encode_component_warp_32(
    const uint16_t *input_bf16, uint8_t *slot, int kind, float *values,
    uint8_t *back, uint8_t *indices, float *final_costs, float *scalars,
    uint8_t *start, const float *metadata) {
  const int lane = static_cast<int>(threadIdx.x);
#pragma unroll
  for (int item = 0; item < 4; ++item) {
    const int dim = lane + item * 32;
    values[dim] = bf16_to_f32(input_bf16[dim]);
  }
  __syncwarp();
  if (lane == 0) scalars[0] = l2_norm(values);
  __syncwarp();
#pragma unroll
  for (int item = 0; item < 4; ++item) {
    const int dim = lane + item * 32;
    values[dim] = scalars[0] <= 1.1920928955078125e-7f
                      ? 0.0f
                      : values[dim] / scalars[0];
  }
  __syncwarp();
  if (kind == 0) {
#if UV_RANK > 0
    if (lane == 0) {
      householder_qt(values, metadata);
      const int levels = (1 << UV_HEAD_BITS) - 1;
#pragma unroll 1
      for (int index = 0; index < UV_RANK; ++index) {
        const float *record = metadata + index * UV_METADATA_STRIDE;
        const float coefficient = record[129] * values[index];
        int code = static_cast<int>(
            roundf((coefficient - record[130]) / record[131]));
        code = max(0, min(levels, code));
        indices[index] = static_cast<uint8_t>(code);
      }
      pack_protected_codes(indices, slot);
      const int residual_dim = 128 - UV_RANK;
      const float residual_norm = l2_norm_count(values + UV_RANK, residual_dim);
      scalars[1] = residual_norm;
#pragma unroll 1
      for (int index = 0; index < 128; ++index) {
        values[index] = index < residual_dim
                            ? (residual_norm <= 1.1920928955078125e-7f
                                   ? 0.0f
                                   : values[UV_RANK + index] / residual_norm)
                            : 0.0f;
      }
      const float trellis_norm = l2_norm(values);
      scalars[3] = trellis_norm;
      if (trellis_norm <= 1.1920928955078125e-7f) {
#pragma unroll 1
        for (int index = 0; index < 128; ++index) values[index] = 0.0f;
      } else {
#pragma unroll 1
        for (int index = 0; index < 128; ++index) {
          values[index] = values[index] / trellis_norm;
        }
      }
    }
    __syncwarp();
    trellis_encode_warp_32<3>(
        values, UV_K_CODEBOOK, UV_K_SIGNS, back, indices, final_costs,
        slot + UV_K_PAYLOAD, start, scalars + 2);
    if (lane == 0) {
      slot[UV_K_START] = start[0];
      const uint16_t row_gain_f16 = f32_to_f16(scalars[0]);
      const float row_gain = f16_to_f32(row_gain_f16);
      const uint16_t residual_gain_f16 =
          f32_to_f16(row_gain * scalars[1] / scalars[2]);
      slot[UV_K_ROW_GAIN] = static_cast<uint8_t>(row_gain_f16);
      slot[UV_K_ROW_GAIN + 1] = static_cast<uint8_t>(row_gain_f16 >> 8);
      slot[UV_K_RESIDUAL_GAIN] = static_cast<uint8_t>(residual_gain_f16);
      slot[UV_K_RESIDUAL_GAIN + 1] =
          static_cast<uint8_t>(residual_gain_f16 >> 8);
    }
#else
    if (lane == 0) scalars[1] = l2_norm(values);
    __syncwarp();
#pragma unroll
    for (int item = 0; item < 4; ++item) {
      const int dim = lane + item * 32;
      values[dim] = scalars[1] <= 1.1920928955078125e-7f
                        ? 0.0f
                        : values[dim] / scalars[1];
    }
    __syncwarp();
    trellis_encode_warp_32<3>(
        values, UV_K_CODEBOOK, UV_K_SIGNS, back, indices, final_costs,
        slot, start, scalars + 2);
    if (lane == 0) {
      slot[UV_K_START] = start[0];
      const uint16_t row_gain_f16 = f32_to_f16(scalars[0]);
      const float row_gain = f16_to_f32(row_gain_f16);
      const uint16_t residual_gain_f16 =
          f32_to_f16(row_gain * scalars[1] / scalars[2]);
      slot[UV_K_ROW_GAIN] = static_cast<uint8_t>(row_gain_f16);
      slot[UV_K_ROW_GAIN + 1] = static_cast<uint8_t>(row_gain_f16 >> 8);
      slot[UV_K_RESIDUAL_GAIN] = static_cast<uint8_t>(residual_gain_f16);
      slot[UV_K_RESIDUAL_GAIN + 1] = static_cast<uint8_t>(residual_gain_f16 >> 8);
    }
#endif
  } else {
    trellis_encode_warp_32<2>(
        values, UV_V_CODEBOOK, UV_V_SIGNS, back, indices, final_costs,
        slot + UV_V_PAYLOAD, start, scalars + 2);
    if (lane == 0) {
      slot[UV_V_START] = start[0];
      const uint16_t value_gain_f16 = f32_to_f16(scalars[0] / scalars[2]);
      slot[UV_V_GAIN] = static_cast<uint8_t>(value_gain_f16);
      slot[UV_V_GAIN + 1] = static_cast<uint8_t>(value_gain_f16 >> 8);
    }
  }
}

__device__ void decode_pair_parallel(
    const uint8_t *slot, float *key, float *value, float *scratch_key,
    float *scratch_value) {
  const int lane = static_cast<int>(threadIdx.x);
  if (lane == 0) {
    int key_state = slot[48];
    int value_state = slot[85];
#pragma unroll 1
    for (int i = 0; i < 128; ++i) {
      const int key_window = (key_state << 3) | read_code(slot, i, 3);
      const int value_window = (value_state << 2) | read_code(slot + 53, i, 2);
      key[i] = bits_float(UV_K_CODEBOOK[key_window]);
      value[i] = bits_float(UV_V_CODEBOOK[value_window]);
      key_state = key_window & UV_STATE_MASK;
      value_state = value_window & UV_STATE_MASK;
    }
  }
  __syncthreads();
#pragma unroll 1
  for (int stage = 2; stage >= 0; --stage) {
#pragma unroll 1
    for (int half = 1; half < 128; half <<= 1) {
      const float key_self = key[lane];
      const float key_peer = key[lane ^ half];
      const float value_self = value[lane];
      const float value_peer = value[lane ^ half];
      __syncthreads();
      if ((lane & half) == 0) {
        key[lane] = key_self + key_peer;
        value[lane] = value_self + value_peer;
      } else {
        key[lane] = key_peer - key_self;
        value[lane] = value_peer - value_self;
      }
      __syncthreads();
    }
    key[lane] = key[lane] * 0x1.6a09e6p-4f * (UV_K_SIGNS[stage][lane] ? 1.0f : -1.0f);
    value[lane] = value[lane] * 0x1.6a09e6p-4f * (UV_V_SIGNS[stage][lane] ? 1.0f : -1.0f);
    __syncthreads();
  }
  const float key_gain = f16_to_f32(static_cast<uint16_t>(slot[51]) |
                                    (static_cast<uint16_t>(slot[52]) << 8));
  const float value_gain = f16_to_f32(static_cast<uint16_t>(slot[86]) |
                                      (static_cast<uint16_t>(slot[87]) << 8));
  key[lane] = key[lane] * key_gain;
  value[lane] = value[lane] * value_gain;
  __syncthreads();
}

#if UV_RANK > 0
__device__ void decode_row_protected(
    const uint8_t *slot, const float *metadata, float *key, float *value) {
  float residual[128];
  const float residual_gain = f16_to_f32(
      static_cast<uint16_t>(slot[UV_K_RESIDUAL_GAIN]) |
      (static_cast<uint16_t>(slot[UV_K_RESIDUAL_GAIN + 1]) << 8));
  trellis_decode_scaled(slot + UV_K_PAYLOAD, slot[UV_K_START], 3,
                        UV_K_CODEBOOK, UV_K_SIGNS, residual_gain, residual);
  const float row_gain = f16_to_f32(
      static_cast<uint16_t>(slot[UV_K_ROW_GAIN]) |
      (static_cast<uint16_t>(slot[UV_K_ROW_GAIN + 1]) << 8));
#pragma unroll 1
  for (int index = 0; index < UV_RANK; ++index) {
    const float *record = metadata + index * UV_METADATA_STRIDE;
    const int code = read_code(slot, index, UV_HEAD_BITS);
    const float coefficient = record[130] + code * record[131];
    key[index] = record[129] * coefficient * row_gain;
  }
#pragma unroll 1
  for (int index = UV_RANK; index < 128; ++index) {
    key[index] = residual[index - UV_RANK];
  }
  householder_q(key, metadata);

  const float value_gain = f16_to_f32(
      static_cast<uint16_t>(slot[UV_V_GAIN]) |
      (static_cast<uint16_t>(slot[UV_V_GAIN + 1]) << 8));
  trellis_decode_scaled(slot + UV_V_PAYLOAD, slot[UV_V_START], 2,
                        UV_V_CODEBOOK, UV_V_SIGNS, value_gain, value);
}
#endif

}  // namespace

extern "C" __global__ void ultravec_debug_rotate_k(
    const uint16_t *__restrict__ kv_bf16, float *__restrict__ rotated, int rows) {
  const int row = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (row >= rows) return;
  float values[128];
#pragma unroll 1
  for (int i = 0; i < 128; ++i) values[i] = bf16_to_f32(kv_bf16[row * 256 + i]);
  float norm;
  normalize(values, &norm);
  const float residual_norm = l2_norm(values);
#pragma unroll 1
  for (int i = 0; i < 128; ++i) values[i] = values[i] / residual_norm;
  normalize(values, &norm);
  rotate(values, UV_K_SIGNS);
#pragma unroll 1
  for (int i = 0; i < 128; ++i) rotated[row * 128 + i] = values[i];
}

extern "C" __global__ void UV_ENCODE_NAME(
    const uint16_t *__restrict__ kv_bf16, uint8_t *__restrict__ slots,
#if UV_RANK > 0
    const float *__restrict__ runtime_metadata, int rows, int metadata_groups) {
#else
    int rows) {
#endif
  const int component = static_cast<int>(blockIdx.x);
  const int row = component >> 1;
  const int kind = component & 1;
  if (row >= rows || blockDim.x != 32) return;
  __shared__ float values[128];
  __shared__ uint8_t back[128 * UV_STATES];
  __shared__ uint8_t indices[128];
  __shared__ float final_costs[UV_STATES];
  __shared__ float scalars[4];
  __shared__ uint8_t start[1];
#if UV_RANK > 0
  const int metadata_group = row % metadata_groups;
  const float *metadata =
      runtime_metadata + metadata_group * UV_METADATA_GROUP_FLOATS;
#else
  const float *metadata = nullptr;
#endif
  encode_component_warp_32(
      kv_bf16 + row * 256 + kind * 128, slots + row * UV_SLOT_BYTES,
      kind, values, back, indices, final_costs, scalars, start, metadata);
}

extern "C" __global__ void UV_ENCODE_PAGED_NAME(
    const uint16_t *__restrict__ kv_bf16, uint8_t *__restrict__ cache,
    const int64_t *__restrict__ slot_mapping,
#if UV_RANK > 0
    const float *__restrict__ runtime_metadata,
#endif
    int tokens, int kv_heads) {
  const int component = static_cast<int>(blockIdx.x);
  const int row = component >> 1;
  const int kind = component & 1;
  const int rows = tokens * kv_heads;
  if (row >= rows || blockDim.x != 32) return;
  const int token = row / kv_heads;
  const int head = row - token * kv_heads;
  const int64_t logical_slot = slot_mapping[token];
  if (logical_slot < 0) return;
  const int64_t block = logical_slot / 16;
  const int64_t offset = logical_slot - block * 16;
  uint8_t *slot = cache + (block * kv_heads + head) * UV_PAGE_BYTES +
                  offset * UV_SLOT_BYTES;
  __shared__ float values[128];
  __shared__ uint8_t back[128 * UV_STATES];
  __shared__ uint8_t indices[128];
  __shared__ float final_costs[UV_STATES];
  __shared__ float scalars[4];
  __shared__ uint8_t start[1];
#if UV_RANK > 0
  const float *metadata = runtime_metadata + head * UV_METADATA_GROUP_FLOATS;
#else
  const float *metadata = nullptr;
#endif
  encode_component_warp_32(
      kv_bf16 + row * 256 + kind * 128, slot, kind, values, back,
      indices, final_costs, scalars, start, metadata);
}

#if UV_RANK > 0
// The serving seam keeps a short cache segment dense.  On the final row of
// that segment this kernel converts all rows concurrently; on the other decode
// steps the captured launch is an inexpensive no-op.  Batching raises writer
// occupancy without changing a byte of the canonical row encoding.
extern "C" __global__ void UV_ENCODE_TAIL_PAGE_NAME(
    const uint16_t *__restrict__ tail_kv_bf16,
    uint8_t *__restrict__ cache,
    const int64_t *__restrict__ cache_position,
    const float *__restrict__ runtime_metadata,
    int kv_heads) {
  const int64_t position = *cache_position;
  if ((position & (UV_TAIL_ROWS - 1)) != UV_TAIL_ROWS - 1) return;
  const int component = static_cast<int>(blockIdx.x);
  const int row = component >> 1;
  const int kind = component & 1;
  const int rows = UV_TAIL_ROWS * kv_heads;
  if (row >= rows || blockDim.x != 32) return;
  const int token = row / kv_heads;
  const int head = row - token * kv_heads;
  const int64_t logical_slot =
      (position & -static_cast<int64_t>(UV_TAIL_ROWS)) + token;
  const int64_t block = logical_slot / 16;
  const int64_t offset = logical_slot - block * 16;
  uint8_t *slot = cache + (block * kv_heads + head) * UV_PAGE_BYTES +
                  offset * UV_SLOT_BYTES;
  __shared__ float values[128];
  __shared__ uint8_t back[128 * UV_STATES];
  __shared__ uint8_t indices[128];
  __shared__ float final_costs[UV_STATES];
  __shared__ float scalars[4];
  __shared__ uint8_t start[1];
  const float *metadata = runtime_metadata + head * UV_METADATA_GROUP_FLOATS;
  encode_component_warp_32(
      tail_kv_bf16 + row * 256 + kind * 128, slot, kind, values, back,
      indices, final_costs, scalars, start, metadata);
}

// Full-graph seam: all layers commit their completed dense segment in one
// launch after the model forward. This removes 32 launches and cross-stream
// joins from the layer loop while retaining the exact per-row writer.
extern "C" __global__ void UV_ENCODE_TAIL_LAYERS_NAME(
    const uint16_t *__restrict__ tails_kv_bf16,
    uint8_t *__restrict__ caches,
    const int64_t *__restrict__ cache_position,
    const float *__restrict__ runtime_metadata,
    int layers,
    int blocks,
    int kv_heads) {
  const int64_t position = *cache_position;
  if ((position & (UV_TAIL_ROWS - 1)) != UV_TAIL_ROWS - 1) return;
  const int component = static_cast<int>(blockIdx.x);
  const int global_row = component >> 1;
  const int kind = component & 1;
  const int rows_per_layer = UV_TAIL_ROWS * kv_heads;
  const int layer = global_row / rows_per_layer;
  const int row = global_row - layer * rows_per_layer;
  if (layer >= layers || row >= rows_per_layer || blockDim.x != 32) return;
  const int token = row / kv_heads;
  const int head = row - token * kv_heads;
  const int64_t logical_slot =
      (position & -static_cast<int64_t>(UV_TAIL_ROWS)) + token;
  const int64_t block = logical_slot / 16;
  const int64_t offset = logical_slot - block * 16;
  uint8_t *cache = caches +
      static_cast<int64_t>(layer) * blocks * kv_heads * UV_PAGE_BYTES;
  uint8_t *slot = cache + (block * kv_heads + head) * UV_PAGE_BYTES +
                  offset * UV_SLOT_BYTES;
  const uint16_t *tail = tails_kv_bf16 +
      static_cast<int64_t>(layer) * rows_per_layer * 256;
  __shared__ float values[128];
  __shared__ uint8_t back[128 * UV_STATES];
  __shared__ uint8_t indices[128];
  __shared__ float final_costs[UV_STATES];
  __shared__ float scalars[4];
  __shared__ uint8_t start[1];
  const float *metadata = runtime_metadata +
      (static_cast<int64_t>(layer) * kv_heads + head) *
          UV_METADATA_GROUP_FLOATS;
  encode_component_warp_32(
      tail + row * 256 + kind * 128,
      slot,
      kind,
      values,
      back,
      indices,
      final_costs,
      scalars,
      start,
      metadata);
}
#endif

extern "C" __global__ void UV_DECODE_NAME(
    const uint8_t *__restrict__ slots,
#if UV_RANK > 0
    const float *__restrict__ runtime_metadata,
#endif
    float *__restrict__ kv_f32, int rows
#if UV_RANK > 0
    , int metadata_groups
#endif
    ) {
  const int row = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (row >= rows) return;
  const uint8_t *slot = slots + row * UV_SLOT_BYTES;
  float *key = kv_f32 + row * 256;
  float *value = key + 128;
#if UV_RANK > 0
  const float *metadata = runtime_metadata +
      (row % metadata_groups) * UV_METADATA_GROUP_FLOATS;
  decode_row_protected(slot, metadata, key, value);
#else
  decode_row(slot, key, value);
#endif
}

#if UV_RANK == 0
extern "C" __global__ void UV_ATTENTION_SCALAR_NAME(
    const uint16_t *__restrict__ query_bf16, const uint8_t *__restrict__ cache,
    const int32_t *__restrict__ block_table, const int32_t *__restrict__ seq_len,
    int max_blocks, int kv_heads, int q_heads, uint16_t *__restrict__ output_bf16) {
  const int q_head = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (q_head >= q_heads) return;
  const int kv_head = q_head / (q_heads / kv_heads);
  const int tokens = *seq_len;
  float query[128];
  float accumulator[128];
#pragma unroll 1
  for (int i = 0; i < 128; ++i) {
    query[i] = bf16_to_f32(query_bf16[q_head * 128 + i]);
    accumulator[i] = 0.0f;
  }
  float maximum = -bits_float(0x7f800000u);
  float denominator = 0.0f;
  float key[128];
  float value[128];
#pragma unroll 1
  for (int token = 0; token < tokens; ++token) {
    const int logical_block = token / 16;
    if (logical_block >= max_blocks) break;
    const int physical_block = block_table[logical_block];
    const int offset = token - logical_block * 16;
    const uint8_t *slot = cache +
        (static_cast<int64_t>(physical_block) * kv_heads + kv_head) * 1408 + offset * 88;
    decode_row(slot, key, value);
    float dot = 0.0f;
#pragma unroll 1
    for (int i = 0; i < 128; ++i) dot = dot + query[i] * key[i];
    const float logit = dot * 0x1.6a09e6p-4f;
    const float next_maximum = fmaxf(maximum, logit);
    const float old_scale = maximum == -bits_float(0x7f800000u) ? 0.0f : expf(maximum - next_maximum);
    const float new_scale = expf(logit - next_maximum);
    denominator = denominator * old_scale + new_scale;
#pragma unroll 1
    for (int i = 0; i < 128; ++i) {
      accumulator[i] = accumulator[i] * old_scale + value[i] * new_scale;
    }
    maximum = next_maximum;
  }
#pragma unroll 1
  for (int i = 0; i < 128; ++i) {
    output_bf16[q_head * 128 + i] = f32_to_bf16(accumulator[i] / denominator);
  }
}

extern "C" __global__ void UV_DECODE_PARALLEL_NAME(
    const uint8_t *__restrict__ slots, float *__restrict__ kv_f32, int rows) {
  const int row = static_cast<int>(blockIdx.x);
  const int lane = static_cast<int>(threadIdx.x);
  if (row >= rows || blockDim.x != 128) return;
  __shared__ float key[128];
  __shared__ float value[128];
  __shared__ float scratch_key[128];
  __shared__ float scratch_value[128];
  decode_pair_parallel(slots + row * 88, key, value, scratch_key, scratch_value);
  kv_f32[row * 256 + lane] = key[lane];
  kv_f32[row * 256 + 128 + lane] = value[lane];
}

extern "C" __global__ void UV_ATTENTION_MATERIALIZE_NAME(
    const uint16_t *__restrict__ query_bf16, const uint8_t *__restrict__ cache,
    const int32_t *__restrict__ block_table, const int32_t *__restrict__ seq_len,
    int max_blocks, int kv_heads, int q_heads, uint16_t *__restrict__ output_bf16) {
  const int q_head = static_cast<int>(blockIdx.x);
  const int lane = static_cast<int>(threadIdx.x);
  if (q_head >= q_heads || blockDim.x != 128) return;
  const int kv_head = q_head / (q_heads / kv_heads);
  const int tokens = *seq_len;
  __shared__ float key[128];
  __shared__ float value[128];
  __shared__ float scratch_key[128];
  __shared__ float scratch_value[128];
  __shared__ float softmax_state[4];
  float accumulator = 0.0f;
  const float query = bf16_to_f32(query_bf16[q_head * 128 + lane]);
  if (lane == 0) {
    softmax_state[0] = -bits_float(0x7f800000u);
    softmax_state[1] = 0.0f;
  }
  __syncthreads();
#pragma unroll 1
  for (int token = 0; token < tokens; ++token) {
    const int logical_block = token / 16;
    if (logical_block >= max_blocks) break;
    const int physical_block = block_table[logical_block];
    const int offset = token - logical_block * 16;
    const uint8_t *slot = cache +
        (static_cast<int64_t>(physical_block) * kv_heads + kv_head) * 1408 + offset * 88;
    decode_pair_parallel(slot, key, value, scratch_key, scratch_value);
    scratch_key[lane] = query * key[lane];
    __syncthreads();
#pragma unroll 1
    for (int width = 64; width >= 1; width >>= 1) {
      if (lane < width) scratch_key[lane] = scratch_key[lane] + scratch_key[lane + width];
      __syncthreads();
    }
    if (lane == 0) {
      const float logit = scratch_key[0] * 0x1.6a09e6p-4f;
      const float maximum = softmax_state[0];
      const float next_maximum = fmaxf(maximum, logit);
      const float old_scale = maximum == -bits_float(0x7f800000u)
                                  ? 0.0f
                                  : expf(maximum - next_maximum);
      const float new_scale = expf(logit - next_maximum);
      softmax_state[0] = next_maximum;
      softmax_state[1] = softmax_state[1] * old_scale + new_scale;
      softmax_state[2] = old_scale;
      softmax_state[3] = new_scale;
    }
    __syncthreads();
    accumulator = accumulator * softmax_state[2] + value[lane] * softmax_state[3];
    __syncthreads();
  }
  output_bf16[q_head * 128 + lane] = f32_to_bf16(accumulator / softmax_state[1]);
}
#endif

__device__ void transform_query_values(
    float *transformed, const float *metadata, float *query_code,
    int packed_q_head, int lane) {
#if UV_RANK > 0
  householder_qt_warp(transformed, metadata, lane);
  if (lane < UV_RANK) {
    const float *record = metadata + lane * UV_METADATA_STRIDE;
    query_code[packed_q_head * UV_QUERY_STRIDE + 128 + lane] =
        transformed[lane] * record[129] * record[131];
  }
  if (lane == 0) {
    float bias = 0.0f;
#pragma unroll 1
    for (int index = 0; index < UV_RANK; ++index) {
      const float *record = metadata + index * UV_METADATA_STRIDE;
      bias = bias + transformed[index] * record[129] * record[130];
    }
    query_code[packed_q_head * UV_QUERY_STRIDE + 128 + UV_RANK] = bias;
  }
  __syncwarp();
  const int residual_dim = 128 - UV_RANK;
  float residual_item[4];
#pragma unroll
  for (int item = 0; item < 4; ++item) {
    const int dim = lane + item * 32;
    residual_item[item] =
        dim < residual_dim ? transformed[UV_RANK + dim] : 0.0f;
  }
  // The source and destination ranges overlap. All lanes must finish their
  // reads before any lane shifts its coordinates in place.
  __syncwarp();
#pragma unroll
  for (int item = 0; item < 4; ++item) {
    const int dim = lane + item * 32;
    transformed[dim] = residual_item[item];
  }
  __syncwarp();
#endif
  rotate_warp_32(transformed, UV_K_SIGNS);
#pragma unroll
  for (int item = 0; item < 4; ++item) {
    const int dim = lane + item * 32;
    query_code[packed_q_head * UV_QUERY_STRIDE + dim] = transformed[dim];
  }
}

extern "C" __global__ void UV_TRANSFORM_QUERY_NAME(
    const uint16_t *__restrict__ query_bf16,
#if UV_RANK > 0
    const float *__restrict__ runtime_metadata,
#endif
    float *__restrict__ query_code, int q_heads
#if UV_RANK > 0
    , int kv_heads
#endif
    ) {
  const int q_head = static_cast<int>(blockIdx.x);
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int packed_q_head = q_head * 8 + warp;
  if (packed_q_head >= q_heads || blockDim.x != 256) return;
  __shared__ float transformed[8][128];
  for (int item = 0; item < 4; ++item) {
    const int dim = lane + item * 32;
    transformed[warp][dim] =
        bf16_to_f32(query_bf16[packed_q_head * 128 + dim]);
  }
  __syncwarp();
#if UV_RANK > 0
  const int query_group = q_heads / kv_heads;
  const int kv_head = packed_q_head / query_group;
  const float *metadata = runtime_metadata + kv_head * UV_METADATA_GROUP_FLOATS;
#else
  const float *metadata = nullptr;
#endif
  transform_query_values(
      transformed[warp], metadata, query_code, packed_q_head, lane);
}

extern "C" __global__ void UV_ATTENTION_PARTIAL_NAME(
    const float *__restrict__ query_code, const uint8_t *__restrict__ cache,
    const int32_t *__restrict__ block_table,
#if UV_RANK > 0
    const int64_t *__restrict__ seq_len,
#else
    const int32_t *__restrict__ seq_len,
#endif
    int max_blocks, int kv_heads, int q_heads, float *__restrict__ partials,
    int splits, uint32_t *__restrict__ counters,
    uint16_t *__restrict__ output_bf16) {
  const bool staged_reduce = splits < 0;
  splits = staged_reduce ? -splits : splits;
  const int cta = static_cast<int>(blockIdx.x);
  const int kv_head = cta / splits;
  const int split = cta - kv_head * splits;
  const int tid = static_cast<int>(threadIdx.x);
  const int group = tid >> 4;
  const int lane = tid & 15;
  const int query_group = q_heads / kv_heads;
  if (kv_head >= kv_heads || blockDim.x != 256 || query_group != 4) return;

  const int tokens = static_cast<int>(*seq_len);
  const int tokens_per_split = (tokens + splits - 1) / splits;
  const int token_begin = split * tokens_per_split;
  const int token_end = min(tokens, token_begin + tokens_per_split);
  const int iterations = token_end > token_begin
                             ? (token_end - token_begin + 15) / 16
                             : 0;

  __shared__ float merge_ml[4][8][2];
  __shared__ float merge_factor[4][32];
  __shared__ float merge_global[4][2];
  __shared__ float merge_acc[4][8][128];
  __shared__ float query_shared[4][128];
#if UV_RANK > 0
  __shared__ float protected_query_shared[4][UV_RANK + 1];
#endif
  __shared__ float key_codebook[UV_STATES << 3];
  __shared__ float value_codebook[UV_STATES << 2];
  __shared__ uint32_t arrival_ticket;

  for (int entry = tid; entry < (UV_STATES << 3); entry += 256) {
    key_codebook[entry] = bits_float(UV_K_CODEBOOK[entry]);
  }
  for (int entry = tid; entry < (UV_STATES << 2); entry += 256) {
    value_codebook[entry] = bits_float(UV_V_CODEBOOK[entry]);
  }
  for (int item = 0; item < 2; ++item) {
    const int flat = tid * 2 + item;
    const int qi = flat >> 7;
    const int dim = flat & 127;
    query_shared[qi][dim] =
        query_code[(kv_head * 4 + qi) * UV_QUERY_STRIDE + dim];
  }
#if UV_RANK > 0
  if (tid < 4 * (UV_RANK + 1)) {
    const int qi = tid / (UV_RANK + 1);
    const int item = tid - qi * (UV_RANK + 1);
    protected_query_shared[qi][item] =
        query_code[(kv_head * 4 + qi) * UV_QUERY_STRIDE + 128 + item];
  }
#endif
  __syncthreads();
  float accumulator[4][8];
  float maximum[4];
  float denominator[4];
#pragma unroll
  for (int qi = 0; qi < 4; ++qi) {
#pragma unroll
    for (int item = 0; item < 8; ++item) {
      accumulator[qi][item] = 0.0f;
    }
    maximum[qi] = -bits_float(0x7f7fffffu);
    denominator[qi] = 0.0f;
  }

#pragma unroll 1
  for (int iteration = 0; iteration < iterations; ++iteration) {
    const int token = token_begin + group + iteration * 16;
    const bool active = token < token_end;
    float key_code[8];
    float value_code[8];
    const int warp_lane = tid & 31;
    const unsigned subgroup_mask = warp_lane < 16 ? 0x0000ffffu : 0xffff0000u;
    const int safe_token = active ? token : token_end - 1;
    const int logical_block = safe_token / 16;
    const int physical_block = logical_block < max_blocks
                                   ? block_table[logical_block]
                                   : block_table[max_blocks - 1];
    const int offset = safe_token - logical_block * 16;
    const uint8_t *global_slot = cache +
        (static_cast<int64_t>(physical_block) * kv_heads + kv_head) *
            UV_PAGE_BYTES +
        offset * UV_SLOT_BYTES;
    const int key_byte = UV_K_PAYLOAD + lane * 3;
    const uint32_t key_chunk =
        (static_cast<uint32_t>(global_slot[key_byte]) << 16) |
        (static_cast<uint32_t>(global_slot[key_byte + 1]) << 8) |
        static_cast<uint32_t>(global_slot[key_byte + 2]);
    int key_state = lane == 0
                        ? static_cast<int>(global_slot[UV_K_START])
                        : static_cast<int>(global_slot[key_byte - 1] & UV_STATE_MASK);
    const int value_byte = lane * 2;
    const uint32_t value_chunk =
        (static_cast<uint32_t>(global_slot[UV_V_PAYLOAD + value_byte]) << 8) |
        static_cast<uint32_t>(global_slot[UV_V_PAYLOAD + value_byte + 1]);
    int value_state = lane == 0
                          ? static_cast<int>(global_slot[UV_V_START])
                          : static_cast<int>(global_slot[UV_V_PAYLOAD + value_byte - 1] & UV_STATE_MASK);
#pragma unroll
    for (int item = 0; item < 8; ++item) {
      const int key_emission = (key_chunk >> (21 - item * 3)) & 7;
      const int value_emission = (value_chunk >> (14 - item * 2)) & 3;
      const int key_window = (key_state << 3) | key_emission;
      const int value_window = (value_state << 2) | value_emission;
      key_code[item] = key_codebook[key_window];
      value_code[item] = value_codebook[value_window];
      key_state = key_window & UV_STATE_MASK;
      value_state = value_window & UV_STATE_MASK;
    }
    float row_key_gain = lane == 0
                             ? f16_to_f32(
                                   static_cast<uint16_t>(global_slot[UV_K_RESIDUAL_GAIN]) |
                                   (static_cast<uint16_t>(global_slot[UV_K_RESIDUAL_GAIN + 1]) << 8))
                             : 0.0f;
    float row_value_gain = lane == 0
                               ? f16_to_f32(
                                     static_cast<uint16_t>(global_slot[UV_V_GAIN]) |
                                     (static_cast<uint16_t>(global_slot[UV_V_GAIN + 1]) << 8))
                               : 0.0f;
    const float key_gain = __shfl_sync(subgroup_mask, row_key_gain, 0, 16);
    const float value_gain = __shfl_sync(subgroup_mask, row_value_gain, 0, 16);
#if UV_RANK > 0
    float row_protected_gain = lane == 0
                                   ? f16_to_f32(
                                         static_cast<uint16_t>(global_slot[UV_K_ROW_GAIN]) |
                                         (static_cast<uint16_t>(global_slot[UV_K_ROW_GAIN + 1]) << 8))
                                   : 0.0f;
    const float protected_gain =
        __shfl_sync(subgroup_mask, row_protected_gain, 0, 16);
#endif
    if (active) {
#pragma unroll
      for (int qi = 0; qi < 4; ++qi) {
        float dot = 0.0f;
#pragma unroll
        for (int item = 0; item < 8; ++item) {
          const float query_item = query_shared[qi][lane * 8 + item];
          dot = dot + query_item * key_code[item];
        }
        dot = subgroup_sum_16(dot) * key_gain;
#if UV_RANK > 0
        float protected_dot = lane == 0
                                  ? protected_query_shared[qi][UV_RANK]
                                  : 0.0f;
        if (lane < UV_RANK) {
          protected_dot += protected_query_shared[qi][lane] *
                           read_code(global_slot, lane, UV_HEAD_BITS);
        }
        if (lane + 16 < UV_RANK) {
          protected_dot += protected_query_shared[qi][lane + 16] *
                           read_code(global_slot, lane + 16, UV_HEAD_BITS);
        }
        dot += subgroup_sum_16(protected_dot) * protected_gain;
#endif
        dot = dot * 0x1.6a09e6p-4f;
        const float next_maximum = fmaxf(maximum[qi], dot);
        const float old_scale = denominator[qi] == 0.0f
                                    ? 0.0f
                                    : __expf(maximum[qi] - next_maximum);
        const float new_scale = __expf(dot - next_maximum);
        denominator[qi] = denominator[qi] * old_scale + new_scale;
#pragma unroll
        for (int item = 0; item < 8; ++item) {
          accumulator[qi][item] = accumulator[qi][item] * old_scale +
                                  value_code[item] * value_gain * new_scale;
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
                                  : expf(maximum[qi] - paired_maximum);
    const float peer_factor = peer_denominator == 0.0f
                                  ? 0.0f
                                  : expf(peer_maximum - paired_maximum);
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

  if (tid < 4 * 8) {
    const int qi = tid >> 3;
    const int source_group = tid & 7;
    const unsigned merge_mask = 0xffffffffu;
    float merged_maximum = merge_ml[qi][source_group][0];
    merged_maximum = fmaxf(
        merged_maximum,
        __shfl_xor_sync(merge_mask, merged_maximum, 4, 8));
    merged_maximum = fmaxf(
        merged_maximum,
        __shfl_xor_sync(merge_mask, merged_maximum, 2, 8));
    merged_maximum = fmaxf(
        merged_maximum,
        __shfl_xor_sync(merge_mask, merged_maximum, 1, 8));
    const float factor = merge_ml[qi][source_group][1] == 0.0f
                             ? 0.0f
                             : expf(merge_ml[qi][source_group][0] - merged_maximum);
    merge_factor[qi][source_group] = factor;
    float merged_denominator = merge_ml[qi][source_group][1] * factor;
    merged_denominator +=
        __shfl_xor_sync(merge_mask, merged_denominator, 4, 8);
    merged_denominator +=
        __shfl_xor_sync(merge_mask, merged_denominator, 2, 8);
    merged_denominator +=
        __shfl_xor_sync(merge_mask, merged_denominator, 1, 8);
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
    const int dim = flat & 127;
    float sum = 0.0f;
#pragma unroll
    for (int source_group = 0; source_group < 8; ++source_group) {
      sum = sum + merge_acc[qi][source_group][dim];
    }
    const int q_head = kv_head * 4 + qi;
    partials[(q_head * splits + split) * 130 + dim] = sum;
  }
  if (tid < 4) {
    const int q_head = kv_head * 4 + tid;
    float *partial = partials + (q_head * splits + split) * 130;
    partial[128] = merge_global[tid][0];
    partial[129] = merge_global[tid][1];
  }
  if (staged_reduce) return;
  __syncthreads();
  __threadfence();
  if (tid == 0) {
    arrival_ticket = atomicAdd(counters + kv_head, 1u);
  }
  __syncthreads();
  if (arrival_ticket + 1u != static_cast<uint32_t>(splits)) return;
  if (splits > 32) return;

  if (tid == 0) counters[kv_head] = 0u;
  if (tid < 4) {
    const int qi = tid;
    const int q_head = kv_head * 4 + qi;
    float merged_maximum = -bits_float(0x7f7fffffu);
#pragma unroll 1
    for (int source_split = 0; source_split < splits; ++source_split) {
      merged_maximum = fmaxf(
          merged_maximum,
          partials[(q_head * splits + source_split) * 130 + 128]);
    }
    float merged_denominator = 0.0f;
#pragma unroll 1
    for (int source_split = 0; source_split < splits; ++source_split) {
      const float *partial = partials + (q_head * splits + source_split) * 130;
      const float factor = partial[129] == 0.0f
                               ? 0.0f
                               : expf(partial[128] - merged_maximum);
      merge_factor[qi][source_split] = factor;
      merged_denominator = merged_denominator + partial[129] * factor;
    }
    merge_global[qi][0] = merged_maximum;
    merge_global[qi][1] = merged_denominator;
  }
  __syncthreads();

  for (int item = 0; item < 2; ++item) {
    const int flat = tid * 2 + item;
    const int qi = flat >> 7;
    const int dim = flat & 127;
    const int q_head = kv_head * 4 + qi;
    float accumulated = 0.0f;
#pragma unroll 1
    for (int source_split = 0; source_split < splits; ++source_split) {
      accumulated = accumulated +
          partials[(q_head * splits + source_split) * 130 + dim] *
          merge_factor[qi][source_split];
    }
    merge_acc[qi][0][dim] = accumulated / merge_global[qi][1];
  }
  __syncthreads();

#pragma unroll 1
  for (int stage = 2; stage >= 0; --stage) {
#pragma unroll 1
    for (int half = 1; half < 128; half <<= 1) {
      const int qi = tid >> 6;
      const int butterfly = tid & 63;
      const int pair_group = butterfly / half;
      const int pair_offset = butterfly - pair_group * half;
      const int left_index = pair_group * half * 2 + pair_offset;
      const int right_index = left_index + half;
      const float left = merge_acc[qi][0][left_index];
      const float right = merge_acc[qi][0][right_index];
      merge_acc[qi][0][left_index] = left + right;
      merge_acc[qi][0][right_index] = left - right;
      __syncthreads();
    }
    for (int item = 0; item < 2; ++item) {
      const int flat = tid * 2 + item;
      const int qi = flat >> 7;
      const int dim = flat & 127;
      merge_acc[qi][0][dim] = merge_acc[qi][0][dim] * 0x1.6a09e6p-4f *
                              (UV_V_SIGNS[stage][dim] ? 1.0f : -1.0f);
    }
    __syncthreads();
  }
  for (int item = 0; item < 2; ++item) {
    const int flat = tid * 2 + item;
    const int qi = flat >> 7;
    const int dim = flat & 127;
    const int q_head = kv_head * 4 + qi;
    output_bf16[q_head * 128 + dim] = f32_to_bf16(merge_acc[qi][0][dim]);
  }
}

#if UV_RANK == 16 && UV_HEAD_BITS == 8 && defined(UV_ENABLE_REJECTED_TENSOR)
// Page-tiled serving candidate for the primary rank-16/8 profile.  K stays in
// the orthogonal cache domain: 128 trellis coordinates, 16 affine protected
// codes, and one affine-bias coordinate.  The four GQA queries occupy the
// first rows of a padded 16x160 tensor-core tile.  V also remains in trellis
// space; the existing staged reducer performs the inverse rotation once.
extern "C" __global__ void UV_ATTENTION_TC_NAME(
    const float *__restrict__ query_code, const uint8_t *__restrict__ cache,
    const int32_t *__restrict__ block_table,
    const int64_t *__restrict__ seq_len,
    int max_blocks, int kv_heads, int q_heads, float *__restrict__ partials,
    int splits, uint32_t *__restrict__ counters,
    uint16_t *__restrict__ output_bf16) {
  (void)counters;
  (void)output_bf16;
  splits = splits < 0 ? -splits : splits;
  const int cta = static_cast<int>(blockIdx.x);
  const int kv_head = cta / splits;
  const int split = cta - kv_head * splits;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int warp_lane = tid & 31;
  const int row = tid >> 4;
  const int lane = tid & 15;
  if (kv_head >= kv_heads || q_heads != kv_heads * 4 || blockDim.x != 256) return;

  constexpr int kTile = 16;
  constexpr int kDot = 160;
  __shared__ __align__(16) __nv_bfloat16 query_tile[kTile * kDot];
  __shared__ __align__(16) __nv_bfloat16 key_tile[kTile * kDot];
  // Column-major 16x128 matrix: [output_dimension][token].
  __shared__ __align__(16) __nv_bfloat16 value_tile[128 * kTile];
  __shared__ __align__(16) float scores[kTile * kTile];
  __shared__ __align__(16) __nv_bfloat16 weights[kTile * kTile];
  __shared__ __align__(16) float page_values[kTile * 128];
  __shared__ float running_maximum[4];
  __shared__ float running_denominator[4];
  __shared__ float old_accumulator_scale[4];

  for (int flat = tid; flat < kTile * kDot; flat += 256) {
    const int query = flat / kDot;
    const int coordinate = flat - query * kDot;
    float value = 0.0f;
    if (query < 4 && coordinate < UV_QUERY_STRIDE) {
      value = query_code[(kv_head * 4 + query) * UV_QUERY_STRIDE + coordinate];
    }
    reinterpret_cast<uint16_t *>(query_tile)[flat] = f32_to_bf16(value);
  }
  if (tid < 4) {
    running_maximum[tid] = -bits_float(0x7f800000u);
    running_denominator[tid] = 0.0f;
  }
  float accumulator[2] = {0.0f, 0.0f};
  __syncthreads();

  const int tokens = static_cast<int>(*seq_len);
  const int tokens_per_split = (tokens + splits - 1) / splits;
  const int token_begin = split * tokens_per_split;
  const int token_end = min(tokens, token_begin + tokens_per_split);
  const int page_count = token_end > token_begin
                             ? (token_end - token_begin + kTile - 1) / kTile
                             : 0;

#pragma unroll 1
  for (int page = 0; page < page_count; ++page) {
    const int page_begin = token_begin + page * kTile;
    const int token = page_begin + row;
    const bool active = token < token_end;
    const int safe_token = active ? token : token_end - 1;
    const int logical_block = safe_token / 16;
    const int physical_block = logical_block < max_blocks
                                   ? block_table[logical_block]
                                   : block_table[max_blocks - 1];
    const int offset = safe_token - logical_block * 16;
    const uint8_t *slot = cache +
        (static_cast<int64_t>(physical_block) * kv_heads + kv_head) *
            UV_PAGE_BYTES +
        offset * UV_SLOT_BYTES;
    const unsigned subgroup_mask = (tid & 31) < 16 ? 0x0000ffffu : 0xffff0000u;
    const int key_byte = UV_K_PAYLOAD + lane * 3;
    const uint32_t key_chunk =
        (static_cast<uint32_t>(slot[key_byte]) << 16) |
        (static_cast<uint32_t>(slot[key_byte + 1]) << 8) |
        static_cast<uint32_t>(slot[key_byte + 2]);
    int key_state = lane == 0
                        ? static_cast<int>(slot[UV_K_START])
                        : static_cast<int>(slot[key_byte - 1] & UV_STATE_MASK);
    const int value_byte = lane * 2;
    const uint32_t value_chunk =
        (static_cast<uint32_t>(slot[UV_V_PAYLOAD + value_byte]) << 8) |
        static_cast<uint32_t>(slot[UV_V_PAYLOAD + value_byte + 1]);
    int value_state = lane == 0
                          ? static_cast<int>(slot[UV_V_START])
                          : static_cast<int>(
                                slot[UV_V_PAYLOAD + value_byte - 1] & UV_STATE_MASK);
    float row_key_gain = lane == 0
                             ? f16_to_f32(
                                   static_cast<uint16_t>(slot[UV_K_RESIDUAL_GAIN]) |
                                   (static_cast<uint16_t>(slot[UV_K_RESIDUAL_GAIN + 1]) << 8))
                             : 0.0f;
    float row_value_gain = lane == 0
                               ? f16_to_f32(
                                     static_cast<uint16_t>(slot[UV_V_GAIN]) |
                                     (static_cast<uint16_t>(slot[UV_V_GAIN + 1]) << 8))
                               : 0.0f;
    float row_protected_gain = lane == 0
                                   ? f16_to_f32(
                                         static_cast<uint16_t>(slot[UV_K_ROW_GAIN]) |
                                         (static_cast<uint16_t>(slot[UV_K_ROW_GAIN + 1]) << 8))
                                   : 0.0f;
    const float key_gain = __shfl_sync(subgroup_mask, row_key_gain, 0, 16);
    const float value_gain = __shfl_sync(subgroup_mask, row_value_gain, 0, 16);
    const float protected_gain =
        __shfl_sync(subgroup_mask, row_protected_gain, 0, 16);
#pragma unroll
    for (int item = 0; item < 8; ++item) {
      const int key_emission = (key_chunk >> (21 - item * 3)) & 7;
      const int value_emission = (value_chunk >> (14 - item * 2)) & 3;
      const int key_window = (key_state << 3) | key_emission;
      const int value_window = (value_state << 2) | value_emission;
      key_state = key_window & UV_STATE_MASK;
      value_state = value_window & UV_STATE_MASK;
      const int coordinate = lane * 8 + item;
      reinterpret_cast<uint16_t *>(key_tile)[row * kDot + coordinate] =
          f32_to_bf16(active ? bits_float(UV_K_CODEBOOK[key_window]) * key_gain : 0.0f);
      reinterpret_cast<uint16_t *>(value_tile)[coordinate * kTile + row] =
          f32_to_bf16(active ? bits_float(UV_V_CODEBOOK[value_window]) * value_gain : 0.0f);
    }
    reinterpret_cast<uint16_t *>(key_tile)[row * kDot + 128 + lane] =
        f32_to_bf16(active ? read_code(slot, lane, UV_HEAD_BITS) * protected_gain : 0.0f);
    if (lane == 0) {
      reinterpret_cast<uint16_t *>(key_tile)[row * kDot + 144] =
          f32_to_bf16(active ? protected_gain : 0.0f);
    }
    if (lane < 15) {
      reinterpret_cast<uint16_t *>(key_tile)[row * kDot + 145 + lane] =
          f32_to_bf16(0.0f);
    }
    reinterpret_cast<uint16_t *>(weights)[tid] = f32_to_bf16(0.0f);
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
      for (int coordinate = 0; coordinate < kDot; coordinate += 16) {
        wmma::load_matrix_sync(
            query_fragment, query_tile + coordinate, kDot);
        wmma::load_matrix_sync(
            key_fragment, key_tile + coordinate, kDot);
        wmma::mma_sync(
            score_fragment, query_fragment, key_fragment, score_fragment);
      }
      wmma::store_matrix_sync(scores, score_fragment, 16, wmma::mem_row_major);
    }
    __syncthreads();

    if (warp < 4 && warp_lane < 16) {
      const int query = warp;
      const int active_columns = min(16, token_end - page_begin);
      float logit = warp_lane < active_columns
                        ? scores[query * 16 + warp_lane] * 0x1.6a09e6p-4f
                        : -bits_float(0x7f800000u);
      float page_maximum = logit;
#pragma unroll
      for (int delta = 8; delta > 0; delta >>= 1) {
        page_maximum = fmaxf(
            page_maximum,
            __shfl_xor_sync(0x0000ffffu, page_maximum, delta, 16));
      }
      const float next_maximum = fmaxf(running_maximum[query], page_maximum);
      const float weight = warp_lane < active_columns
                               ? __expf(logit - next_maximum)
                               : 0.0f;
      float page_denominator = weight;
#pragma unroll
      for (int delta = 8; delta > 0; delta >>= 1) {
        page_denominator +=
            __shfl_xor_sync(0x0000ffffu, page_denominator, delta, 16);
      }
      reinterpret_cast<uint16_t *>(weights)[query * 16 + warp_lane] =
          f32_to_bf16(weight);
      if (warp_lane == 0) {
        const float old_scale = running_denominator[query] == 0.0f
                                    ? 0.0f
                                    : __expf(running_maximum[query] - next_maximum);
        old_accumulator_scale[query] = old_scale;
        running_denominator[query] =
            running_denominator[query] * old_scale + page_denominator;
        running_maximum[query] = next_maximum;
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
      wmma::load_matrix_sync(weight_fragment, weights, 16);
      wmma::load_matrix_sync(
          value_fragment, value_tile + warp * 16 * 16, 16);
      wmma::fill_fragment(value_accumulator, 0.0f);
      wmma::mma_sync(
          value_accumulator, weight_fragment, value_fragment, value_accumulator);
      wmma::store_matrix_sync(
          page_values + warp * 16,
          value_accumulator,
          128,
          wmma::mem_row_major);
    }
    __syncthreads();

#pragma unroll
    for (int item = 0; item < 2; ++item) {
      const int flat = tid + item * 256;
      const int query = flat >> 7;
      const int coordinate = flat & 127;
      accumulator[item] = accumulator[item] * old_accumulator_scale[query] +
                          page_values[query * 128 + coordinate];
    }
    __syncthreads();
  }

#pragma unroll
  for (int item = 0; item < 2; ++item) {
    const int flat = tid + item * 256;
    const int query = flat >> 7;
    const int coordinate = flat & 127;
    const int q_head = kv_head * 4 + query;
    partials[(q_head * splits + split) * 130 + coordinate] = accumulator[item];
  }
  if (tid < 4) {
    const int q_head = kv_head * 4 + tid;
    float *partial = partials + (q_head * splits + split) * 130;
    partial[128] = running_maximum[tid];
    partial[129] = running_denominator[tid];
  }
}
#endif

extern "C" __global__ void UV_ATTENTION_REDUCE_NAME(
    const float *__restrict__ partials, int q_heads, int splits,
    uint16_t *__restrict__ output_bf16) {
  const int q_head = static_cast<int>(blockIdx.x);
  const int lane = static_cast<int>(threadIdx.x);
  if (q_head >= q_heads || blockDim.x != 128 || splits > 128) return;
  __shared__ float value_code[128];
  __shared__ float weights[128];
  __shared__ float denominator;
  if (lane == 0) {
    float maximum = -bits_float(0x7f800000u);
#pragma unroll 1
    for (int split = 0; split < splits; ++split) {
      maximum = fmaxf(maximum, partials[(q_head * splits + split) * 130 + 128]);
    }
    float total = 0.0f;
#pragma unroll 1
    for (int split = 0; split < splits; ++split) {
      const float *partial = partials + (q_head * splits + split) * 130;
      const float weight = partial[129] == 0.0f ? 0.0f : expf(partial[128] - maximum);
      weights[split] = weight;
      total = total + partial[129] * weight;
    }
    denominator = total;
  }
  __syncthreads();
  float accumulated = 0.0f;
#pragma unroll 1
  for (int split = 0; split < splits; ++split) {
    accumulated = accumulated
                  + partials[(q_head * splits + split) * 130 + lane] * weights[split];
  }
  value_code[lane] = accumulated / denominator;
  __syncthreads();
  // Linearity permits one inverse V rotation after the split-softmax merge.
#pragma unroll 1
  for (int stage = 2; stage >= 0; --stage) {
#pragma unroll 1
    for (int half = 1; half < 128; half <<= 1) {
      const float self = value_code[lane];
      const float peer = value_code[lane ^ half];
      __syncthreads();
      value_code[lane] = (lane & half) == 0 ? self + peer : peer - self;
      __syncthreads();
    }
    value_code[lane] = value_code[lane] * 0x1.6a09e6p-4f
                       * (UV_V_SIGNS[stage][lane] ? 1.0f : -1.0f);
    __syncthreads();
  }
  output_bf16[q_head * 128 + lane] = f32_to_bf16(value_code[lane]);
}

extern "C" __global__ void UV_ATTENTION_REDUCE_TAIL_NAME(
    const float *__restrict__ partials,
    const uint16_t *__restrict__ query_bf16,
    const uint16_t *__restrict__ tail_kv_bf16,
    int q_heads, int kv_heads, int splits,
    uint16_t *__restrict__ output_bf16) {
  const int q_head = static_cast<int>(blockIdx.x);
  const int lane = static_cast<int>(threadIdx.x);
  if (q_head >= q_heads || blockDim.x != 128 || splits > 128 ||
      q_heads % kv_heads != 0) return;
  const int kv_head = q_head / (q_heads / kv_heads);
  __shared__ float value_code[128];
  __shared__ float weights[128];
  __shared__ float denominator;
  __shared__ float tail_weight;

  value_code[lane] =
      bf16_to_f32(query_bf16[q_head * 128 + lane]) *
      bf16_to_f32(tail_kv_bf16[kv_head * 256 + lane]);
  __syncthreads();
#pragma unroll
  for (int half = 64; half >= 1; half >>= 1) {
    if (lane < half) value_code[lane] += value_code[lane + half];
    __syncthreads();
  }
  if (lane == 0) {
    const float tail_logit = value_code[0] * 0x1.6a09e6p-4f;
    float maximum = tail_logit;
#pragma unroll 1
    for (int split = 0; split < splits; ++split) {
      maximum = fmaxf(maximum, partials[(q_head * splits + split) * 130 + 128]);
    }
    float total = 0.0f;
#pragma unroll 1
    for (int split = 0; split < splits; ++split) {
      const float *partial = partials + (q_head * splits + split) * 130;
      const float weight = partial[129] == 0.0f ? 0.0f : expf(partial[128] - maximum);
      weights[split] = weight;
      total += partial[129] * weight;
    }
    tail_weight = expf(tail_logit - maximum);
    denominator = total + tail_weight;
  }
  __syncthreads();
  float accumulated = 0.0f;
#pragma unroll 1
  for (int split = 0; split < splits; ++split) {
    accumulated += partials[(q_head * splits + split) * 130 + lane] * weights[split];
  }
  value_code[lane] = accumulated;
  __syncthreads();
  // Rotate the compressed numerator back before merging the dense-tail value.
#pragma unroll 1
  for (int stage = 2; stage >= 0; --stage) {
#pragma unroll 1
    for (int half = 1; half < 128; half <<= 1) {
      const float self = value_code[lane];
      const float peer = value_code[lane ^ half];
      __syncthreads();
      value_code[lane] = (lane & half) == 0 ? self + peer : peer - self;
      __syncthreads();
    }
    value_code[lane] = value_code[lane] * 0x1.6a09e6p-4f
                       * (UV_V_SIGNS[stage][lane] ? 1.0f : -1.0f);
    __syncthreads();
  }
  const float tail_value =
      bf16_to_f32(tail_kv_bf16[kv_head * 256 + 128 + lane]);
  output_bf16[q_head * 128 + lane] =
      f32_to_bf16((value_code[lane] + tail_value * tail_weight) / denominator);
}

#if UV_RANK > 0
extern "C" __global__ void UV_ATTENTION_REDUCE_TAIL_PAGE_NAME(
    const float *__restrict__ partials,
    const uint16_t *__restrict__ query_bf16,
    const uint16_t *__restrict__ tail_kv_bf16,
    const int64_t *__restrict__ cache_position,
    int q_heads, int kv_heads, int splits,
    uint16_t *__restrict__ output_bf16) {
  const int q_head = static_cast<int>(blockIdx.x);
  const int lane = static_cast<int>(threadIdx.x);
  if (q_head >= q_heads || blockDim.x != 128 || splits > 128 ||
      q_heads % kv_heads != 0) return;
  const int kv_head = q_head / (q_heads / kv_heads);
  const int tail_count =
      static_cast<int>((*cache_position & (UV_TAIL_ROWS - 1)) + 1);
  __shared__ float value_code[128];
  __shared__ float split_weights[128];
  __shared__ float tail_logits[UV_TAIL_ROWS];
  __shared__ float tail_weights[UV_TAIL_ROWS];
  __shared__ float warp_sums[4];
  __shared__ float denominator;

  const float query = bf16_to_f32(query_bf16[q_head * 128 + lane]);
#pragma unroll 1
  for (int token = 0; token < tail_count; ++token) {
    const int tail_offset = (token * kv_heads + kv_head) * 256;
    float dot = query * bf16_to_f32(tail_kv_bf16[tail_offset + lane]);
#pragma unroll
    for (int delta = 16; delta > 0; delta >>= 1) {
      dot += __shfl_down_sync(0xffffffffu, dot, delta);
    }
    if ((lane & 31) == 0) warp_sums[lane >> 5] = dot;
    __syncthreads();
    if (lane == 0) {
      tail_logits[token] =
          (warp_sums[0] + warp_sums[1] + warp_sums[2] + warp_sums[3]) *
          0x1.6a09e6p-4f;
    }
    __syncthreads();
  }
  if (lane == 0) {
    float maximum = tail_logits[0];
#pragma unroll 1
    for (int split = 0; split < splits; ++split) {
      maximum = fmaxf(maximum, partials[(q_head * splits + split) * 130 + 128]);
    }
#pragma unroll 1
    for (int token = 1; token < tail_count; ++token) {
      maximum = fmaxf(maximum, tail_logits[token]);
    }
    float total = 0.0f;
#pragma unroll 1
    for (int split = 0; split < splits; ++split) {
      const float *partial = partials + (q_head * splits + split) * 130;
      const float weight = partial[129] == 0.0f
                               ? 0.0f
                               : expf(partial[128] - maximum);
      split_weights[split] = weight;
      total += partial[129] * weight;
    }
#pragma unroll 1
    for (int token = 0; token < tail_count; ++token) {
      const float weight = expf(tail_logits[token] - maximum);
      tail_weights[token] = weight;
      total += weight;
    }
    denominator = total;
  }
  __syncthreads();

  float accumulated = 0.0f;
#pragma unroll 1
  for (int split = 0; split < splits; ++split) {
    accumulated += partials[(q_head * splits + split) * 130 + lane] *
                   split_weights[split];
  }
  value_code[lane] = accumulated;
  __syncthreads();
  // Rotate the compressed numerator back before merging the dense page.
#pragma unroll 1
  for (int stage = 2; stage >= 0; --stage) {
#pragma unroll 1
    for (int half = 1; half < 128; half <<= 1) {
      const float self = value_code[lane];
      const float peer = value_code[lane ^ half];
      __syncthreads();
      value_code[lane] = (lane & half) == 0 ? self + peer : peer - self;
      __syncthreads();
    }
    value_code[lane] = value_code[lane] * 0x1.6a09e6p-4f *
                       (UV_V_SIGNS[stage][lane] ? 1.0f : -1.0f);
    __syncthreads();
  }
  float dense_value = 0.0f;
#pragma unroll 1
  for (int token = 0; token < tail_count; ++token) {
    const int tail_offset = (token * kv_heads + kv_head) * 256;
    dense_value += bf16_to_f32(tail_kv_bf16[tail_offset + 128 + lane]) *
                   tail_weights[token];
  }
  output_bf16[q_head * 128 + lane] =
      f32_to_bf16((value_code[lane] + dense_value) / denominator);
}

extern "C" __global__ void UV_ROPE_TAIL_NAME(
    const uint16_t *__restrict__ query_in_bf16,
    uint16_t *__restrict__ query_out_bf16,
    const uint16_t *__restrict__ key_in_bf16,
    const uint16_t *__restrict__ value_in_bf16,
    uint16_t *__restrict__ tail_kv_bf16,
    const int64_t *__restrict__ cache_position,
    const float *__restrict__ cosine,
    const float *__restrict__ sine) {
  const int head = static_cast<int>(blockIdx.x);
  const int lane = static_cast<int>(threadIdx.x);
  if (head >= 40 || lane >= 64 || blockDim.x != 64) return;
  const int element = lane * 2;
  const int partner = element ^ 64;
  const int64_t position = *cache_position;
  const float c0 = cosine[position * 128 + element];
  const float c1 = cosine[position * 128 + element + 1];
  const float s0 = sine[position * 128 + element];
  const float s1 = sine[position * 128 + element + 1];
  const float sign = element < 64 ? -1.0f : 1.0f;
  if (head < 32) {
    const int offset = head * 128;
    const float x0 = bf16_to_f32(query_in_bf16[offset + element]);
    const float x1 = bf16_to_f32(query_in_bf16[offset + element + 1]);
    const float p0 = bf16_to_f32(query_in_bf16[offset + partner]);
    const float p1 = bf16_to_f32(query_in_bf16[offset + partner + 1]);
    query_out_bf16[offset + element] = f32_to_bf16(x0 * c0 + sign * p0 * s0);
    query_out_bf16[offset + element + 1] =
        f32_to_bf16(x1 * c1 + sign * p1 * s1);
  } else {
    const int kv_head = head - 32;
    const int input_offset = kv_head * 128;
    const int output_offset = kv_head * 256;
    const float x0 = bf16_to_f32(key_in_bf16[input_offset + element]);
    const float x1 = bf16_to_f32(key_in_bf16[input_offset + element + 1]);
    const float p0 = bf16_to_f32(key_in_bf16[input_offset + partner]);
    const float p1 = bf16_to_f32(key_in_bf16[input_offset + partner + 1]);
    tail_kv_bf16[output_offset + element] =
        f32_to_bf16(x0 * c0 + sign * p0 * s0);
    tail_kv_bf16[output_offset + element + 1] =
        f32_to_bf16(x1 * c1 + sign * p1 * s1);
    tail_kv_bf16[output_offset + 128 + element] =
        value_in_bf16[input_offset + element];
    tail_kv_bf16[output_offset + 128 + element + 1] =
        value_in_bf16[input_offset + element + 1];
  }
}

extern "C" __global__ void UV_ROPE_TAIL_PAGE_NAME(
    const uint16_t *__restrict__ query_in_bf16,
    uint16_t *__restrict__ query_out_bf16,
    const uint16_t *__restrict__ key_in_bf16,
    const uint16_t *__restrict__ value_in_bf16,
    uint16_t *__restrict__ tail_kv_bf16,
    const int64_t *__restrict__ cache_position,
    const float *__restrict__ cosine,
    const float *__restrict__ sine,
    const float *__restrict__ runtime_metadata,
    float *__restrict__ query_code) {
  const int head = static_cast<int>(blockIdx.x);
  const int lane = static_cast<int>(threadIdx.x);
  if (head >= 40 || lane >= 64 || blockDim.x != 64) return;
  __shared__ float transformed_query[128];
  const int element = lane * 2;
  const int partner = element ^ 64;
  const int64_t position = *cache_position;
  const float c0 = cosine[position * 128 + element];
  const float c1 = cosine[position * 128 + element + 1];
  const float s0 = sine[position * 128 + element];
  const float s1 = sine[position * 128 + element + 1];
  const float sign = element < 64 ? -1.0f : 1.0f;
  if (head < 32) {
    const int offset = head * 128;
    const float x0 = bf16_to_f32(query_in_bf16[offset + element]);
    const float x1 = bf16_to_f32(query_in_bf16[offset + element + 1]);
    const float p0 = bf16_to_f32(query_in_bf16[offset + partner]);
    const float p1 = bf16_to_f32(query_in_bf16[offset + partner + 1]);
    const uint16_t y0 = f32_to_bf16(x0 * c0 + sign * p0 * s0);
    const uint16_t y1 = f32_to_bf16(x1 * c1 + sign * p1 * s1);
    query_out_bf16[offset + element] = y0;
    query_out_bf16[offset + element + 1] = y1;
    transformed_query[element] = bf16_to_f32(y0);
    transformed_query[element + 1] = bf16_to_f32(y1);
  } else {
    const int kv_head = head - 32;
    const int input_offset = kv_head * 128;
    const int tail_slot = static_cast<int>(position & (UV_TAIL_ROWS - 1));
    const int output_offset = (tail_slot * 8 + kv_head) * 256;
    const float x0 = bf16_to_f32(key_in_bf16[input_offset + element]);
    const float x1 = bf16_to_f32(key_in_bf16[input_offset + element + 1]);
    const float p0 = bf16_to_f32(key_in_bf16[input_offset + partner]);
    const float p1 = bf16_to_f32(key_in_bf16[input_offset + partner + 1]);
    tail_kv_bf16[output_offset + element] =
        f32_to_bf16(x0 * c0 + sign * p0 * s0);
    tail_kv_bf16[output_offset + element + 1] =
        f32_to_bf16(x1 * c1 + sign * p1 * s1);
    tail_kv_bf16[output_offset + 128 + element] =
        value_in_bf16[input_offset + element];
    tail_kv_bf16[output_offset + 128 + element + 1] =
        value_in_bf16[input_offset + element + 1];
  }
  __syncthreads();
  if (head < 32 && lane < 32) {
    const int kv_head = head >> 2;
    transform_query_values(
        transformed_query,
        runtime_metadata + kv_head * UV_METADATA_GROUP_FLOATS,
        query_code,
        head,
        lane);
  }
}
#endif
