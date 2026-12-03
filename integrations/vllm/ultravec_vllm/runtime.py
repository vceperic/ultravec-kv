"""Allocation-free CUDA launcher for batched UltraVec-KV vLLM decode."""
from __future__ import annotations

import ctypes
from dataclasses import dataclass
import os
from pathlib import Path

import torch
from cuda.bindings import driver as cu
from vllm.v1.attention.backends.fa_utils import (
    flash_attn_varlen_func,
    get_flash_attn_version,
)

from .planner import plan_splits

DEFAULT_PREFILL_BATCH_SIZE = 8


def _check(error: object, what: str) -> None:
    if isinstance(error, tuple):
        error = error[0]
    if error != cu.CUresult.CUDA_SUCCESS:
        _, name = cu.cuGetErrorName(error)
        _, message = cu.cuGetErrorString(error)
        raise RuntimeError(f"CUDA {what}: {name.decode()}: {message.decode()}")


class _Arguments:
    def __init__(self, *values: object) -> None:
        self.holders: list[object] = []
        for value in values:
            if isinstance(value, torch.Tensor):
                self.holders.append(ctypes.c_void_p(value.data_ptr()))
            elif isinstance(value, int):
                self.holders.append(ctypes.c_int32(value))
            elif isinstance(value, float):
                self.holders.append(ctypes.c_float(value))
            else:
                raise TypeError(type(value))
        addresses = (ctypes.c_void_p * len(self.holders))(
            *[ctypes.cast(ctypes.pointer(item), ctypes.c_void_p) for item in self.holders]
        )
        self.buffer = bytes(addresses)


@dataclass(frozen=True)
class _Kernels:
    module: object
    store: object
    decode: object
    encode_query: object
    detect_shared_prefix: object | None
    attention: object
    attention_conditional: object | None
    attention_pair2: object | None
    attention_pair3: object | None
    attention_pair4: object | None
    attention_pair2_4w: object | None
    attention_pair4_4w: object | None
    attention_tile16: object | None
    attention_group2: object | None
    attention_group4: object | None
    attention_tc: object | None
    attention_tc64: object | None
    attention_tc_page16: object | None
    attention_twopass_score: object | None
    attention_twopass_value: object | None
    attention_twopass_fused: object | None
    attention_twopass_n8_value: object | None
    attention_twopass_pair2_score: object | None
    attention_twopass_pair2_value: object | None
    attention_twopass_group4_score: object | None
    attention_twopass_group4_value: object | None
    attention_twopass_prefix_score: object | None
    attention_twopass_prefix_value: object | None
    attention_twopass_prefix_group4_score: object | None
    attention_twopass_prefix_group4_value: object | None
    attention_twopass_tail_score: object | None
    attention_twopass_tail_value: object | None
    attention_tail_fused: object | None
    attention_dynamic_score: object | None
    attention_dynamic_value: object | None
    attention_dynamic_unique_score: object | None
    attention_dynamic_unique_value: object | None
    attention_dynamic_tail: object | None
    attention_dynamic_tail_score: object | None
    attention_dynamic_tail_value: object | None
    reduce: object
    reduce_two: object | None
    reduce_dynamic: object | None
    materialize_bf16: object | None
    touch_generations: object | None
    promote_prefix_bf16: object | None
    merge_dense_prefix: object | None


@dataclass
class DensePrefixCache:
    """Per-layer BF16 execution shadow for a bounded common prefix."""

    max_tokens: int
    min_tokens: int
    max_physical_blocks: int
    key: torch.Tensor
    value: torch.Tensor
    page_head_tags: torch.Tensor
    generations: torch.Tensor
    active_cu: torch.Tensor
    active_seq_lens: torch.Tensor
    block_table: torch.Tensor
    query_start_loc: torch.Tensor
    output: torch.Tensor


def _function(module: object, symbol: str) -> object:
    error, function = cu.cuModuleGetFunction(module, symbol.encode())
    _check(error, f"{symbol} lookup")
    return function


def _optional_function(module: object, symbol: str) -> object | None:
    error, function = cu.cuModuleGetFunction(module, symbol.encode())
    if error == cu.CUresult.CUDA_ERROR_NOT_FOUND:
        return None
    _check(error, f"{symbol} lookup")
    return function


class Runtime:
    supported_splits = (1, 2, 4, 8, 16, 32, 48, 56, 64, 72, 80, 96, 128)
    _shared: dict[tuple[int, int, int, int, int, float, str, str], "Runtime"] = {}

    @classmethod
    def shared(
        cls, q_heads: int, kv_heads: int, max_batch_size: int,
        max_model_len: int = 0,
        attention_scale: float | None = None,
        codec: str = "k8v4",
    ) -> "Runtime":
        device_index = torch.cuda.current_device()
        decode_kernel = os.environ.get("ULTRAVEC_KV_DECODE", "auto")
        key = (
            device_index,
            q_heads,
            kv_heads,
            max_batch_size,
            max_model_len,
            float((128.0 ** -0.5) if attention_scale is None else attention_scale),
            codec,
            decode_kernel,
        )
        runtime = cls._shared.get(key)
        if runtime is None:
            runtime = cls(
                q_heads,
                kv_heads,
                max_batch_size,
                max_model_len,
                attention_scale,
                codec,
            )
            cls._shared[key] = runtime
        return runtime

    def __init__(
        self,
        q_heads: int,
        kv_heads: int,
        max_batch_size: int,
        max_model_len: int = 0,
        attention_scale: float | None = None,
        codec: str = "k8v4",
    ) -> None:
        if q_heads % kv_heads or q_heads // kv_heads not in (4, 5, 7):
            raise ValueError("UltraVec-KV supports GQA groups 4, 5, and 7")
        if max_batch_size < 1:
            raise ValueError("max_batch_size must be positive")
        if max_model_len < 0:
            raise ValueError("max_model_len cannot be negative")
        if codec not in (
            "k8v4", "k8v4g16", "k8v4h128", "k8v4h128k",
            "k8v4sh128k", "k8v4h128s8", "k8v4h128s8i5",
        ):
            raise ValueError(
                "UltraVec-KV codec must be k8v4, k8v4g16, "
                "k8v4h128, k8v4h128k, k8v4sh128k, k8v4h128s8, "
                "or k8v4h128s8i5"
            )
        requested_codec = codec
        self.q_heads = q_heads
        self.kv_heads = kv_heads
        self.gqa_group = q_heads // kv_heads
        self.max_batch_size = max_batch_size
        self.max_model_len = max_model_len
        self.attention_scale = float(
            (128.0 ** -0.5) if attention_scale is None else attention_scale
        )
        # Every K8V4 variant (G16, H128, H128K, SH128K, S8, I5) is compiled from the
        # K8V4G128 symbol set. Dispatch is normalized while each variant keeps its own
        # page size; the per-variant PTX stem below prevents loading the wrong profile.
        self.codec = (
            "k8v4"
            if requested_codec in (
                "k8v4g16", "k8v4h128", "k8v4h128k", "k8v4sh128k",
                "k8v4h128s8", "k8v4h128s8i5",
            )
            else requested_codec
        )
        self.value_group_size = 16 if requested_codec == "k8v4g16" else 128
        self.transform = (
            "h128s8i5" if requested_codec == "k8v4h128s8i5"
            else "h128s8" if requested_codec == "k8v4h128s8"
            else "sh128k" if requested_codec == "k8v4sh128k"
            else "h128k" if requested_codec == "k8v4h128k"
            else "h128" if requested_codec == "k8v4h128"
            else "none"
        )
        self.prefill_batch_size = min(
            max_batch_size,
            int(os.environ.get(
                "ULTRAVEC_KV_PREFILL_BATCH",
                str(DEFAULT_PREFILL_BATCH_SIZE),
            )),
        )
        if self.prefill_batch_size < 1:
            raise ValueError("ULTRAVEC_KV_PREFILL_BATCH must be positive")
        self.decode_kernel = os.environ.get("ULTRAVEC_KV_DECODE", "auto")
        self.trace_selection = os.environ.get("ULTRAVEC_KV_TRACE_SELECTION") == "1"
        self._traced_selections: set[tuple[int, int, int, str, int, bool]] = set()
        if self.decode_kernel not in {
            "auto", "scalar", "conditional", "pair2", "pair3", "pair4",
            "pair2_4w", "pair4_4w",
            "scalar_staged", "tile16",
            "triton", "triton8", "triton16", "triton32",
            "group2", "group4",
            "tensor16", "tensor64", "tensor_page16", "tensor_twopass",
            "tensor_twopass_fused",
            "tensor_twopass_n8",
            "tensor_twopass_pair2",
            "tensor_twopass_group4",
            "tensor_twopass_cascade",
            "tensor_twopass_cascade_fused_tail",
            "tensor_twopass_dynamic",
            "tensor_twopass_dense_prefix",
        }:
            raise ValueError(
                f"unsupported ULTRAVEC_KV_DECODE={self.decode_kernel!r}"
            )
        if self.transform in (
            "h128", "h128k", "sh128k", "h128s8", "h128s8i5"
        ) and self.decode_kernel == "tensor16":
            raise ValueError(
                "H128 requires the fused Q8 query transform; tensor16 is unsupported"
            )
        self.page_bytes = (
            3232 if requested_codec == "k8v4h128s8i5"
            else 3392 if requested_codec in ("k8v4g16", "k8v4h128s8")
            else 3136
        )
        self.logical_slot_bytes = self.page_bytes // 16
        torch.cuda.init()
        # Materialize PyTorch's primary context before Driver API module load.
        torch.empty(1, device="cuda")
        self.sm_count = torch.cuda.get_device_properties(
            torch.cuda.current_device()
        ).multi_processor_count
        self.kernels = self._load_profiles()
        if not self.kernels:
            raise RuntimeError("no UltraVec-KV PTX profiles were found")
        device = torch.device("cuda")
        self.query_q8 = torch.empty(
            max_batch_size, q_heads, 128, device=device, dtype=torch.int8
        )
        self.query_scales = torch.empty(
            max_batch_size, q_heads, device=device, dtype=torch.float16
        )
        self.max_splits = max(self.kernels)
        # Dynamic/cascade dispatch can retain a second partial set for the
        # private tail. Its workspace requirement is not the largest loaded
        # kernel profile: an S64 prefix with an S4 private tail needs four
        # splits beyond it.
        self.partial_workspace_splits = self.max_splits + 4
        self.partials_workspace = torch.empty(
            max_batch_size * q_heads * self.partial_workspace_splits * 130,
            device=device,
            dtype=torch.float32,
        )
        self.logits_workspace = (
            torch.empty(
                max_batch_size * q_heads * max_model_len,
                device=device,
                dtype=torch.float32,
            )
            if (
                self.decode_kernel == "auto"
                or self.decode_kernel.startswith("tensor_twopass")
            ) and max_model_len
            else None
        )
        self.counters = torch.zeros(
            max_batch_size, kv_heads, device=device, dtype=torch.int32
        )
        self.detected_shared_prefix = torch.zeros(
            1, device=device, dtype=torch.int32
        )
        self.prefill_scratch = (
            torch.empty(
                2, self.prefill_batch_size * max_model_len, kv_heads, 128,
                device=device, dtype=torch.bfloat16,
            )
            if max_model_len
            else None
        )
        lengths = torch.arange(max_model_len + 1, device=device, dtype=torch.int32)
        self.cu_lengths = torch.stack((torch.zeros_like(lengths), lengths), dim=1)
        self.prefill_cu = torch.empty(
            max_batch_size + 1, device=device, dtype=torch.int32
        )
        self.prefill_k_cu = torch.empty_like(self.prefill_cu)
        self.fa_version = get_flash_attn_version(head_size=128)

    def create_dense_prefix_cache(
        self, max_tokens: int, min_tokens: int = 4096
    ) -> DensePrefixCache | None:
        """Reserve an allocator-charged per-layer common-prefix shadow."""
        if max_tokens == 0:
            return None
        if max_tokens < 0 or max_tokens % 16:
            raise ValueError(
                "ULTRAVEC_KV_DENSE_PREFIX_TOKENS must be a nonnegative "
                "multiple of 16"
            )
        if min_tokens < 16 or min_tokens % 16 or min_tokens > max_tokens:
            raise ValueError(
                "ULTRAVEC_KV_DENSE_PREFIX_MIN_TOKENS must be a multiple of "
                "16 within the dense-prefix capacity"
            )
        max_tokens = min(max_tokens, self.max_model_len)
        if min_tokens > max_tokens:
            raise ValueError(
                "dense-prefix minimum exceeds the model-bounded capacity"
            )
        # Prefix caching can retain more physical pages than the maximum
        # simultaneously active request set, especially in short-context
        # serving configurations. 65,536 pages exceeds the page pool observed on
        # the RTX 5090 while costing only 256 KiB of generation metadata per layer.
        max_physical_blocks = max(
            65_536,
            (self.max_batch_size * self.max_model_len + 15) // 16,
        )
        device = torch.device("cuda")
        blocks = max_tokens // 16
        identity_blocks = torch.arange(
            blocks, device=device, dtype=torch.int32
        )
        key = torch.empty(
            max_tokens, self.kv_heads, 128,
            device=device, dtype=torch.bfloat16,
        )
        value = torch.empty_like(key)
        return DensePrefixCache(
            max_tokens=max_tokens,
            min_tokens=min_tokens,
            max_physical_blocks=max_physical_blocks,
            key=key.view(blocks, 16, self.kv_heads, 128),
            value=value.view(blocks, 16, self.kv_heads, 128),
            page_head_tags=torch.full(
                (blocks, self.kv_heads), -1,
                device=device, dtype=torch.int64,
            ),
            generations=torch.zeros(
                max_physical_blocks, device=device, dtype=torch.int32
            ),
            active_cu=torch.zeros(2, device=device, dtype=torch.int32),
            active_seq_lens=torch.zeros(
                self.max_batch_size, device=device, dtype=torch.int32
            ),
            block_table=identity_blocks.repeat(
                self.max_batch_size, 1
            ).contiguous(),
            query_start_loc=torch.arange(
                self.max_batch_size + 1, device=device, dtype=torch.int32
            ),
            output=torch.empty(
                self.max_batch_size, self.q_heads, 128,
                device=device, dtype=torch.bfloat16,
            ),
        )

    def _load_profiles(self) -> dict[int, _Kernels]:
        configured = os.environ.get("ULTRAVEC_KV_PTX")
        candidates: dict[int, Path]
        if configured:
            configured_splits = int(os.environ.get("ULTRAVEC_KV_SPLITS", "32"))
            candidates = {configured_splits: Path(configured)}
        else:
            build = Path(__file__).resolve().parents[3] / "kernels/build"
            stem = (
                "ultravec_k8v4g16" if self.value_group_size == 16
                else "ultravec_k8v4h128s8i5" if self.transform == "h128s8i5"
                else "ultravec_k8v4h128s8" if self.transform == "h128s8"
                else "ultravec_k8v4sh128k" if self.transform == "sh128k"
                else "ultravec_k8v4h128k" if self.transform == "h128k"
                else "ultravec_k8v4h128" if self.transform == "h128"
                else "ultravec_k8v4g128"
            )
            candidates = {
                split: build / (
                    f"{stem}_d128_sm_120.ptx"
                    if split == 16
                    else f"{stem}_d128_s{split}_sm_120.ptx"
                )
                for split in self.supported_splits
            }
        selected_profiles = os.environ.get("ULTRAVEC_KV_PROFILE_SPLITS")
        if selected_profiles:
            selected = {
                int(value) for value in selected_profiles.split(",") if value
            }
            unknown = selected - set(self.supported_splits)
            if unknown:
                raise ValueError(
                    f"unsupported ULTRAVEC_KV_PROFILE_SPLITS={sorted(unknown)}"
                )
            candidates = {
                split: path for split, path in candidates.items()
                if split in selected
            }
        loaded: dict[int, _Kernels] = {}
        symbol_prefix = "ultravec_k8v4"
        for split, ptx in candidates.items():
            if split not in self.supported_splits or not ptx.is_file():
                continue
            error, module = cu.cuModuleLoadData(ptx.read_bytes())
            _check(error, f"module load ({ptx})")
            loaded[split] = _Kernels(
                module=module,
                store=_function(module, f"{symbol_prefix}_store_paged_d128"),
                decode=_function(module, f"{symbol_prefix}_decode_paged_d128"),
                encode_query=_function(module, "ultravec_q8_encode_query_d128"),
                detect_shared_prefix=(
                    _optional_function(
                        module, "ultravec_k8v4_detect_shared_prefix_d128"
                    )
                    if self.codec == "k8v4"
                    else None
                ),
                attention=_function(
                    module, f"{symbol_prefix}_attention_d128_gqa{self.gqa_group}"
                ),
                attention_conditional=(
                    _function(
                        module,
                        f"ultravec_k8v4_attention_conditional_d128_gqa{self.gqa_group}",
                    )
                    if self.codec == "k8v4"
                    else None
                ),
                attention_pair2=(
                    _function(
                        module,
                        f"ultravec_k8v4_attention_pair2_d128_gqa{self.gqa_group}",
                    )
                    if self.codec == "k8v4"
                    else None
                ),
                attention_pair3=(
                    _function(
                        module,
                        f"ultravec_k8v4_attention_pair3_d128_gqa{self.gqa_group}",
                    )
                    if self.codec == "k8v4"
                    else None
                ),
                attention_pair4=(
                    _function(
                        module,
                        f"ultravec_k8v4_attention_pair4_d128_gqa{self.gqa_group}",
                    )
                    if self.codec == "k8v4"
                    else None
                ),
                attention_pair2_4w=(
                    _optional_function(
                        module,
                        f"ultravec_k8v4_attention_pair2_4w_d128_gqa{self.gqa_group}",
                    )
                    if self.codec == "k8v4"
                    else None
                ),
                attention_pair4_4w=(
                    _optional_function(
                        module,
                        f"ultravec_k8v4_attention_pair4_4w_d128_gqa{self.gqa_group}",
                    )
                    if self.codec == "k8v4"
                    else None
                ),
                attention_tile16=(
                    _function(
                        module, "ultravec_k8v4_attention_tile16_d128_gqa7"
                    )
                    if self.codec == "k8v4" and self.gqa_group == 7
                    else None
                ),
                attention_group2=(
                    _function(
                        module,
                        f"ultravec_k8v4_attention_group2_d128_gqa{self.gqa_group}",
                    )
                    if self.codec == "k8v4"
                    else None
                ),
                attention_group4=(
                    _function(
                        module,
                        f"ultravec_k8v4_attention_group4_d128_gqa{self.gqa_group}",
                    )
                    if self.codec == "k8v4"
                    else None
                ),
                attention_tc=(
                    _function(
                        module,
                        f"ultravec_k8v4_attention_tc_d128_gqa{self.gqa_group}",
                    )
                    if self.codec == "k8v4"
                    else None
                ),
                attention_tc64=(
                    _function(
                        module,
                        f"ultravec_k8v4_attention_tc64_d128_gqa{self.gqa_group}",
                    )
                    if self.codec == "k8v4"
                    else None
                ),
                attention_tc_page16=(
                    _optional_function(
                        module,
                        f"ultravec_k8v4_attention_tc_page16_d128_gqa{self.gqa_group}",
                    )
                    if self.codec == "k8v4"
                    else None
                ),
                attention_twopass_score=(
                    _optional_function(
                        module,
                        f"ultravec_k8v4_attention_twopass_score_d128_gqa{self.gqa_group}",
                    )
                    if self.codec == "k8v4"
                    else None
                ),
                attention_twopass_value=(
                    _optional_function(
                        module,
                        f"ultravec_k8v4_attention_twopass_value_d128_gqa{self.gqa_group}",
                    )
                    if self.codec == "k8v4"
                    else None
                ),
                attention_twopass_fused=(
                    _optional_function(
                        module,
                        f"ultravec_k8v4_attention_twopass_fused_d128_gqa{self.gqa_group}",
                    )
                    if self.codec == "k8v4"
                    else None
                ),
                attention_twopass_n8_value=(
                    _optional_function(
                        module,
                        f"ultravec_k8v4_attention_twopass_n8_value_d128_gqa{self.gqa_group}",
                    )
                    if self.codec == "k8v4"
                    else None
                ),
                attention_twopass_pair2_score=(
                    _optional_function(
                        module,
                        f"ultravec_k8v4_attention_twopass_pair2_score_d128_gqa{self.gqa_group}",
                    )
                    if self.codec == "k8v4"
                    else None
                ),
                attention_twopass_pair2_value=(
                    _optional_function(
                        module,
                        f"ultravec_k8v4_attention_twopass_pair2_value_d128_gqa{self.gqa_group}",
                    )
                    if self.codec == "k8v4"
                    else None
                ),
                attention_twopass_group4_score=(
                    _optional_function(
                        module,
                        f"ultravec_k8v4_attention_twopass_group4_score_d128_gqa{self.gqa_group}",
                    )
                    if self.codec == "k8v4"
                    else None
                ),
                attention_twopass_group4_value=(
                    _optional_function(
                        module,
                        f"ultravec_k8v4_attention_twopass_group4_value_d128_gqa{self.gqa_group}",
                    )
                    if self.codec == "k8v4"
                    else None
                ),
                attention_twopass_prefix_score=(
                    _optional_function(
                        module,
                        f"ultravec_k8v4_attention_twopass_prefix_pair2_score_d128_gqa{self.gqa_group}",
                    )
                    if self.codec == "k8v4"
                    else None
                ),
                attention_twopass_prefix_value=(
                    _optional_function(
                        module,
                        f"ultravec_k8v4_attention_twopass_prefix_pair2_value_d128_gqa{self.gqa_group}",
                    )
                    if self.codec == "k8v4"
                    else None
                ),
                attention_twopass_prefix_group4_score=(
                    _optional_function(
                        module,
                        f"ultravec_k8v4_attention_twopass_prefix_group4_score_d128_gqa{self.gqa_group}",
                    )
                    if self.codec == "k8v4"
                    else None
                ),
                attention_twopass_prefix_group4_value=(
                    _optional_function(
                        module,
                        f"ultravec_k8v4_attention_twopass_prefix_group4_value_d128_gqa{self.gqa_group}",
                    )
                    if self.codec == "k8v4"
                    else None
                ),
                attention_twopass_tail_score=(
                    _optional_function(
                        module,
                        f"ultravec_k8v4_attention_twopass_tail_score_d128_gqa{self.gqa_group}",
                    )
                    if self.codec == "k8v4"
                    else None
                ),
                attention_twopass_tail_value=(
                    _optional_function(
                        module,
                        f"ultravec_k8v4_attention_twopass_tail_value_d128_gqa{self.gqa_group}",
                    )
                    if self.codec == "k8v4"
                    else None
                ),
                attention_tail_fused=(
                    _optional_function(
                        module,
                        f"ultravec_k8v4_attention_tail_fused_d128_gqa{self.gqa_group}",
                    )
                    if self.codec == "k8v4"
                    else None
                ),
                attention_dynamic_score=(
                    _optional_function(
                        module,
                        f"ultravec_k8v4_attention_twopass_dynamic_score_d128_gqa{self.gqa_group}",
                    )
                    if self.codec == "k8v4"
                    else None
                ),
                attention_dynamic_value=(
                    _optional_function(
                        module,
                        f"ultravec_k8v4_attention_twopass_dynamic_value_d128_gqa{self.gqa_group}",
                    )
                    if self.codec == "k8v4"
                    else None
                ),
                attention_dynamic_unique_score=(
                    _optional_function(
                        module,
                        f"ultravec_k8v4_attention_twopass_dynamic_unique_score_d128_gqa{self.gqa_group}",
                    )
                    if self.codec == "k8v4"
                    else None
                ),
                attention_dynamic_unique_value=(
                    _optional_function(
                        module,
                        f"ultravec_k8v4_attention_twopass_dynamic_unique_value_d128_gqa{self.gqa_group}",
                    )
                    if self.codec == "k8v4"
                    else None
                ),
                attention_dynamic_tail=(
                    _optional_function(
                        module,
                        f"ultravec_k8v4_attention_dynamic_tail_d128_gqa{self.gqa_group}",
                    )
                    if self.codec == "k8v4"
                    else None
                ),
                attention_dynamic_tail_score=(
                    _optional_function(
                        module,
                        f"ultravec_k8v4_attention_dynamic_tail_score_d128_gqa{self.gqa_group}",
                    )
                    if self.codec == "k8v4"
                    else None
                ),
                attention_dynamic_tail_value=(
                    _optional_function(
                        module,
                        f"ultravec_k8v4_attention_dynamic_tail_value_d128_gqa{self.gqa_group}",
                    )
                    if self.codec == "k8v4"
                    else None
                ),
                reduce=_function(module, "ultravec_q4_reduce_d128"),
                reduce_two=_optional_function(
                    module, "ultravec_q4_reduce_two_d128"
                ),
                reduce_dynamic=_optional_function(
                    module, "ultravec_q4_reduce_dynamic_d128"
                ),
                materialize_bf16=(
                    _function(module, "ultravec_k8v4_materialize_bf16_d128")
                    if self.codec == "k8v4"
                    else None
                ),
                touch_generations=(
                    _optional_function(
                        module, "ultravec_k8v4_touch_generations_d128"
                    )
                    if self.codec == "k8v4"
                    else None
                ),
                promote_prefix_bf16=(
                    _optional_function(
                        module, "ultravec_k8v4_promote_prefix_bf16_d128"
                    )
                    if self.codec == "k8v4"
                    else None
                ),
                merge_dense_prefix=(
                    _optional_function(
                        module, "ultravec_k8v4_merge_dense_prefix_d128"
                    )
                    if self.codec == "k8v4"
                    else None
                ),
            )
        return loaded

    @staticmethod
    def _launch(function: object, grid: int, block: int, arguments: _Arguments) -> None:
        stream = cu.CUstream(torch.cuda.current_stream().cuda_stream)
        error, = cu.cuLaunchKernel(
            function, grid, 1, 1, block, 1, 1, 0, stream, arguments.buffer, 0
        )
        _check(error, "kernel launch")

    def store(
        self,
        key: torch.Tensor,
        value: torch.Tensor,
        cache: torch.Tensor,
        slot_mapping: torch.Tensor,
        dense_prefix: DensePrefixCache | None = None,
    ) -> None:
        tokens = slot_mapping.shape[0]
        if tokens == 0:
            return
        expected = (tokens, self.kv_heads, 128)
        if key.shape != expected or value.shape != expected:
            raise ValueError(f"K/V store requires {expected}, got {key.shape}/{value.shape}")
        if key.dtype != torch.bfloat16 or value.dtype != torch.bfloat16:
            raise ValueError("K/V store requires BF16 inputs")
        if key.stride(2) != 1 or value.stride(2) != 1:
            raise ValueError("K/V store head dimensions must be contiguous")
        # Store arithmetic is identical in every split-specialized module.
        profile = (
            self._available_split_for(
                max(self.kernels), "store", "touch_generations"
            )
            if dense_prefix is not None
            else max(self.kernels)
        )
        kernels = self.kernels[profile]
        self._launch(
            kernels.store,
            tokens * self.kv_heads,
            64,
            _Arguments(
                key,
                value,
                cache,
                slot_mapping,
                key.stride(0),
                key.stride(1),
                value.stride(0),
                value.stride(1),
                tokens,
                self.kv_heads,
            ),
        )
        if dense_prefix is not None:
            if cache.shape[0] > dense_prefix.max_physical_blocks:
                raise ValueError(
                    "dense-prefix generation table is smaller than the "
                    "physical KV block pool"
                )
            if kernels.touch_generations is None:
                raise RuntimeError(
                    "dense-prefix generation tracking kernel is unavailable"
                )
            self._launch(
                kernels.touch_generations,
                (tokens + 255) // 256,
                256,
                _Arguments(
                    slot_mapping,
                    tokens,
                    dense_prefix.generations,
                    dense_prefix.max_physical_blocks,
                ),
            )

    def decode(
        self,
        cache: torch.Tensor,
        slot_mapping: torch.Tensor,
        output: torch.Tensor,
    ) -> None:
        """Materialize packed K/V for diagnostics, not serving."""
        tokens = slot_mapping.shape[0]
        if tokens == 0:
            return
        expected = (tokens, self.kv_heads, 256)
        if output.shape != expected or output.dtype != torch.float32:
            raise ValueError(f"packed decode output must be FP32 {expected}")
        if not output.is_contiguous():
            raise ValueError("packed decode output must be contiguous")
        if slot_mapping.dtype != torch.int64 or not slot_mapping.is_contiguous():
            raise ValueError("packed decode slots must be contiguous int64")
        kernels = self.kernels[max(self.kernels)]
        self._launch(
            kernels.decode,
            tokens * self.kv_heads,
            64,
            _Arguments(cache, slot_mapping, output, tokens, self.kv_heads),
        )

    def _available_split(self, requested: int) -> int:
        if requested in self.kernels:
            return requested
        lower = [split for split in self.kernels if split <= requested]
        return max(lower) if lower else min(self.kernels)

    def _available_split_for(self, requested: int, *capabilities: str) -> int:
        if not capabilities:
            raise ValueError("at least one kernel capability is required")
        eligible = [
            split for split, kernels in self.kernels.items()
            if all(
                getattr(kernels, name, None) is not None
                for name in capabilities
            )
        ]
        if not eligible:
            raise RuntimeError(
                "no loaded profile provides " + ", ".join(capabilities)
            )
        if requested in eligible:
            return requested
        lower = [split for split in eligible if split <= requested]
        return max(lower) if lower else min(eligible)

    def attention(
        self,
        query: torch.Tensor,
        cache: torch.Tensor,
        block_table: torch.Tensor,
        seq_lens: torch.Tensor,
        output: torch.Tensor,
        *,
        splits_override: int | None = None,
        max_seq_len_override: int | None = None,
        shared_prefix_len_override: int = 0,
        shared_prefix_len_tensor_override: torch.Tensor | None = None,
        dense_prefix: DensePrefixCache | None = None,
    ) -> int:
        batch_size = query.shape[0]
        if query.shape != (batch_size, self.q_heads, 128):
            raise ValueError("decode query must be [batch,q_heads,128]")
        if query.dtype != torch.bfloat16 or not query.is_contiguous():
            raise ValueError("decode query must be contiguous BF16")
        if seq_lens.shape != (batch_size,) or seq_lens.dtype != torch.int32:
            raise ValueError("sequence lengths must be int32 [batch]")
        if block_table.ndim != 2 or block_table.shape[0] != batch_size:
            raise ValueError("block table must be [batch,max_blocks]")
        if max_seq_len_override is not None and max_seq_len_override < 1:
            raise ValueError("max_seq_len_override must be positive")
        if shared_prefix_len_override < 0:
            raise ValueError("shared_prefix_len_override cannot be negative")
        if (
            shared_prefix_len_tensor_override is not None
            and (
                shared_prefix_len_tensor_override.shape != (1,)
                or shared_prefix_len_tensor_override.dtype != torch.int32
                or not shared_prefix_len_tensor_override.is_cuda
            )
        ):
            raise ValueError(
                "shared prefix device override must be CUDA int32[1]"
            )
        active_max_seq_len = (
            max_seq_len_override
            if max_seq_len_override is not None
            else max(1, block_table.shape[1] * 16)
        )
        decode_kernel = self.decode_kernel
        if decode_kernel == "auto":
            if (
                self.codec != "k8v4"
                or self.gqa_group != 7
                or active_max_seq_len < 4096
            ):
                decode_kernel = "scalar"
            elif (
                dense_prefix is not None
                and batch_size >= 8
                and active_max_seq_len >= 8192
                and active_max_seq_len <= dense_prefix.max_tokens
                and shared_prefix_len_tensor_override is not None
            ):
                decode_kernel = "tensor_twopass_dense_prefix"
            elif (
                batch_size >= 4
                and active_max_seq_len >= 8192
                and 4096 <= shared_prefix_len_override < active_max_seq_len
            ):
                decode_kernel = "tensor_twopass_cascade"
            elif (
                batch_size >= 4
                and active_max_seq_len >= 8192
                and shared_prefix_len_override >= active_max_seq_len
            ):
                decode_kernel = "tensor_twopass_group4"
            elif (
                batch_size >= 4
                and active_max_seq_len >= 8192
                and shared_prefix_len_tensor_override is not None
            ):
                decode_kernel = "tensor_twopass_dynamic"
            elif batch_size >= 4 and active_max_seq_len >= 8192:
                decode_kernel = "tensor_twopass_n8"
            elif batch_size == 1:
                decode_kernel = "pair4"
            else:
                decode_kernel = "pair2"
        if splits_override is None:
            plan = plan_splits(
                batch_size=batch_size,
                kv_heads=self.kv_heads,
                max_seq_len=active_max_seq_len,
                sm_count=self.sm_count,
            )
            splits = self._available_split(plan.splits)
            if (
                decode_kernel.startswith("tensor_twopass")
                and active_max_seq_len >= 8192
                and 64 in self.kernels
            ):
                splits = 64
            if (
                decode_kernel == "tensor_twopass_n8"
                and batch_size == 4
                and active_max_seq_len >= 16384
                and 96 in self.kernels
            ):
                splits = 96
        else:
            if splits_override not in self.kernels:
                raise ValueError(f"unavailable split profile: {splits_override}")
            splits = splits_override
        if self.trace_selection:
            capturing = torch.cuda.is_current_stream_capturing()
            selection = (
                batch_size,
                active_max_seq_len,
                shared_prefix_len_override,
                decode_kernel,
                splits,
                capturing,
            )
            if selection not in self._traced_selections:
                self._traced_selections.add(selection)
                print(
                    "ULTRAVEC_KV_SELECTION "
                    f"batch={batch_size} max_seq={active_max_seq_len} "
                    f"shared_prefix={shared_prefix_len_override} "
                    f"mode={decode_kernel} splits={splits} "
                    f"capturing={int(capturing)}",
                    flush=True,
                )
        kernels = self.kernels[splits]
        partial_items = batch_size * self.q_heads * splits * 130
        partials = self.partials_workspace[:partial_items].view(
            batch_size, self.q_heads, splits, 130
        )
        if self.codec == "k8v4" and decode_kernel not in {
            "scalar", "conditional", "pair2", "pair3", "pair4",
        }:
            query_q8 = self.query_q8[:batch_size]
            query_scales = self.query_scales[:batch_size]
            if decode_kernel != "tensor16":
                self._launch(
                    kernels.encode_query,
                    batch_size * self.q_heads,
                    64,
                    _Arguments(
                        query, query_q8, query_scales,
                        batch_size * self.q_heads,
                    ),
                )
            if decode_kernel.startswith("triton"):
                from .triton_decode import triton_k8v4_decode_stage1

                block_kv = int(decode_kernel.removeprefix("triton") or 4)
                triton_k8v4_decode_stage1(
                    query_q8,
                    query_scales,
                    cache,
                    block_table,
                    seq_lens,
                    partials,
                    splits,
                    self.attention_scale,
                    block_kv,
                )
                self._launch(
                    kernels.reduce,
                    batch_size * self.q_heads,
                    128,
                    _Arguments(
                        partials, batch_size * self.q_heads, splits, output
                    ),
                )
                return splits
            if decode_kernel == "tensor_twopass_dense_prefix":
                if dense_prefix is None:
                    raise ValueError(
                        "tensor_twopass_dense_prefix requires a BF16 shadow"
                    )
                if shared_prefix_len_tensor_override is None:
                    raise ValueError(
                        "tensor_twopass_dense_prefix requires a device prefix"
                    )
                if (
                    self.logits_workspace is None
                    or active_max_seq_len > self.max_model_len
                ):
                    raise ValueError(
                        "tensor_twopass_dense_prefix requires max_model_len "
                        "covering the active context"
                    )
                tail_splits = self._available_split_for(
                    4,
                    "attention_dynamic_tail_score",
                    "attention_dynamic_tail_value",
                )
                tail_kernels = self.kernels[tail_splits]
                assert kernels.attention_dynamic_unique_score is not None
                assert kernels.attention_dynamic_unique_value is not None
                assert tail_kernels.attention_dynamic_tail_score is not None
                assert tail_kernels.attention_dynamic_tail_value is not None
                assert kernels.promote_prefix_bf16 is not None
                assert kernels.merge_dense_prefix is not None
                logits = self.logits_workspace[
                    :batch_size * self.q_heads * self.max_model_len
                ].view(batch_size * self.q_heads, self.max_model_len)
                full_items = batch_size * self.q_heads * splits * 130
                tail_items = batch_size * self.q_heads * tail_splits * 130
                full_partials = self.partials_workspace[:full_items].view(
                    batch_size, self.q_heads, splits, 130
                )
                tail_partials = self.partials_workspace[
                    full_items:full_items + tail_items
                ].view(batch_size, self.q_heads, tail_splits, 130)
                common = (
                    cache, block_table, seq_lens, block_table.shape[1],
                    batch_size, self.kv_heads, self.q_heads,
                )
                self._launch(
                    kernels.promote_prefix_bf16,
                    min(self.sm_count, max(1, dense_prefix.max_tokens // 16)),
                    256,
                    _Arguments(
                        cache,
                        block_table,
                        dense_prefix.generations,
                        dense_prefix.page_head_tags,
                        dense_prefix.key,
                        dense_prefix.value,
                        dense_prefix.active_cu,
                        dense_prefix.active_seq_lens,
                        shared_prefix_len_tensor_override,
                        dense_prefix.max_tokens,
                        block_table.shape[1],
                        self.kv_heads,
                        dense_prefix.max_physical_blocks,
                        dense_prefix.min_tokens,
                        batch_size,
                    ),
                )
                prefix_result = flash_attn_varlen_func(
                    q=query,
                    k=dense_prefix.key,
                    v=dense_prefix.value,
                    out=dense_prefix.output[:batch_size],
                    cu_seqlens_q=dense_prefix.query_start_loc[:batch_size + 1],
                    seqused_k=dense_prefix.active_seq_lens[:batch_size],
                    max_seqlen_q=1,
                    max_seqlen_k=dense_prefix.max_tokens,
                    softmax_scale=self.attention_scale,
                    causal=True,
                    block_table=dense_prefix.block_table[:batch_size],
                    return_softmax_lse=True,
                    fa_version=self.fa_version,
                )
                prefix_output, prefix_lse = prefix_result
                unique_grid = batch_size * self.kv_heads * splits
                self._launch(
                    kernels.attention_dynamic_unique_score,
                    unique_grid,
                    128,
                    _Arguments(
                        query_q8, query_scales, *common, self.attention_scale,
                        logits, self.max_model_len, full_partials, splits,
                        dense_prefix.active_cu[1:],
                    ),
                )
                self._launch(
                    kernels.attention_dynamic_unique_value,
                    unique_grid,
                    256,
                    _Arguments(
                        *common, logits, self.max_model_len, full_partials,
                        splits, dense_prefix.active_cu[1:],
                    ),
                )
                self._launch(
                    tail_kernels.attention_dynamic_tail_score,
                    batch_size * self.kv_heads * tail_splits,
                    128,
                    _Arguments(
                        query_q8, query_scales, *common, self.attention_scale,
                        logits, self.max_model_len, tail_partials, tail_splits,
                        dense_prefix.active_cu[1:],
                    ),
                )
                self._launch(
                    tail_kernels.attention_dynamic_tail_value,
                    batch_size * self.kv_heads * tail_splits,
                    256,
                    _Arguments(
                        *common, logits, self.max_model_len, tail_partials,
                        tail_splits, dense_prefix.active_cu[1:],
                    ),
                )
                self._launch(
                    kernels.merge_dense_prefix,
                    batch_size * self.q_heads,
                    128,
                    _Arguments(
                        prefix_output,
                        prefix_lse,
                        full_partials,
                        splits,
                        tail_partials,
                        tail_splits,
                        batch_size,
                        self.q_heads,
                        dense_prefix.active_cu,
                        output,
                    ),
                )
                return splits
            if decode_kernel == "tensor_twopass_dynamic":
                if (
                    self.logits_workspace is None
                    or active_max_seq_len > self.max_model_len
                ):
                    raise ValueError(
                        "tensor_twopass_dynamic requires max_model_len covering the active context"
                    )
                if active_max_seq_len < splits * 64:
                    raise ValueError(
                        "tensor_twopass_dynamic requires at least 64 tokens per split"
                    )
                tail_splits = self._available_split_for(
                    4,
                    "attention_dynamic_tail_score",
                    "attention_dynamic_tail_value",
                )
                tail_kernels = self.kernels[tail_splits]
                if (
                    splits + tail_splits > self.partial_workspace_splits
                    or splits + tail_splits > 128
                ):
                    raise ValueError(
                        "tensor_twopass_dynamic exceeds the partial workspace"
                    )
                assert kernels.detect_shared_prefix is not None
                assert kernels.attention_dynamic_score is not None
                assert kernels.attention_dynamic_value is not None
                assert kernels.attention_dynamic_unique_score is not None
                assert kernels.attention_dynamic_unique_value is not None
                assert tail_kernels.attention_dynamic_tail_score is not None
                assert tail_kernels.attention_dynamic_tail_value is not None
                assert kernels.reduce_dynamic is not None
                logits = self.logits_workspace[
                    :batch_size * self.q_heads * self.max_model_len
                ].view(batch_size * self.q_heads, self.max_model_len)
                prefix_items = batch_size * self.q_heads * splits * 130
                tail_items = batch_size * self.q_heads * tail_splits * 130
                prefix_partials = self.partials_workspace[:prefix_items].view(
                    batch_size, self.q_heads, splits, 130
                )
                tail_partials = self.partials_workspace[
                    prefix_items:prefix_items + tail_items
                ].view(batch_size, self.q_heads, tail_splits, 130)
                common = (
                    cache, block_table, seq_lens, block_table.shape[1],
                    batch_size, self.kv_heads, self.q_heads,
                )
                device_prefix = (
                    self.detected_shared_prefix
                    if shared_prefix_len_tensor_override is None
                    else shared_prefix_len_tensor_override
                )
                if shared_prefix_len_tensor_override is None:
                    self._launch(
                        kernels.detect_shared_prefix,
                        1,
                        128,
                        _Arguments(
                            block_table, seq_lens, block_table.shape[1],
                            batch_size, 4096, 512,
                            self.detected_shared_prefix,
                        ),
                    )
                dynamic_grid = (
                    (batch_size + 3) // 4 * self.kv_heads * splits
                )
                unique_grid = batch_size * self.kv_heads * splits
                self._launch(
                    kernels.attention_dynamic_score,
                    dynamic_grid,
                    128,
                    _Arguments(
                        query_q8, query_scales, *common, self.attention_scale,
                        logits, self.max_model_len, prefix_partials, splits,
                        device_prefix,
                    ),
                )
                self._launch(
                    kernels.attention_dynamic_value,
                    dynamic_grid,
                    256,
                    _Arguments(
                        *common, logits, self.max_model_len, prefix_partials,
                        splits, device_prefix,
                    ),
                )
                self._launch(
                    kernels.attention_dynamic_unique_score,
                    unique_grid,
                    128,
                    _Arguments(
                        query_q8, query_scales, *common, self.attention_scale,
                        logits, self.max_model_len, prefix_partials, splits,
                        device_prefix,
                    ),
                )
                self._launch(
                    kernels.attention_dynamic_unique_value,
                    unique_grid,
                    256,
                    _Arguments(
                        *common, logits, self.max_model_len, prefix_partials,
                        splits, device_prefix,
                    ),
                )
                self._launch(
                    tail_kernels.attention_dynamic_tail_score,
                    batch_size * self.kv_heads * tail_splits,
                    128,
                    _Arguments(
                        query_q8, query_scales, *common, self.attention_scale,
                        logits, self.max_model_len, tail_partials, tail_splits,
                        device_prefix,
                    ),
                )
                self._launch(
                    tail_kernels.attention_dynamic_tail_value,
                    batch_size * self.kv_heads * tail_splits,
                    256,
                    _Arguments(
                        *common, logits, self.max_model_len, tail_partials,
                        tail_splits, device_prefix,
                    ),
                )
                self._launch(
                    kernels.reduce_dynamic,
                    batch_size * self.q_heads,
                    128,
                    _Arguments(
                        prefix_partials, splits, tail_partials, tail_splits,
                        batch_size * self.q_heads,
                        device_prefix, output,
                    ),
                )
                return splits
            if decode_kernel in {
                "tensor_twopass_cascade",
                "tensor_twopass_cascade_fused_tail",
            }:
                if (
                    self.logits_workspace is None
                    or active_max_seq_len > self.max_model_len
                ):
                    raise ValueError(
                        "tensor_twopass_cascade requires max_model_len covering the active context"
                    )
                if not 0 < shared_prefix_len_override < active_max_seq_len:
                    raise ValueError(
                        "tensor_twopass_cascade requires a nonempty shared prefix and tail"
                    )
                if shared_prefix_len_override < splits * 64:
                    raise ValueError(
                        "tensor_twopass_cascade requires at least 64 prefix tokens per split"
                    )
                tail_tokens = active_max_seq_len - shared_prefix_len_override
                tail_plan = plan_splits(
                    batch_size=batch_size,
                    kv_heads=self.kv_heads,
                    max_seq_len=tail_tokens,
                    sm_count=self.sm_count,
                )
                tail_capabilities = (
                    ("attention_tail_fused",)
                    if decode_kernel == "tensor_twopass_cascade_fused_tail"
                    else (
                        "attention_twopass_tail_score",
                        "attention_twopass_tail_value",
                    )
                )
                tail_splits = self._available_split_for(
                    tail_plan.splits, *tail_capabilities
                )
                tail_kernels = self.kernels[tail_splits]
                if (
                    splits + tail_splits > self.partial_workspace_splits
                    or splits + tail_splits > 128
                ):
                    raise ValueError(
                        "tensor_twopass_cascade requires room for prefix and tail splits"
                )
                prefix_score = (
                    kernels.attention_twopass_prefix_group4_score
                    if batch_size >= 4
                    else kernels.attention_twopass_prefix_score
                )
                prefix_value = (
                    kernels.attention_twopass_prefix_group4_value
                    if batch_size >= 4
                    else kernels.attention_twopass_prefix_value
                )
                assert prefix_score is not None
                assert prefix_value is not None
                if decode_kernel == "tensor_twopass_cascade_fused_tail":
                    assert tail_kernels.attention_tail_fused is not None
                else:
                    assert tail_kernels.attention_twopass_tail_score is not None
                    assert tail_kernels.attention_twopass_tail_value is not None
                assert kernels.reduce_two is not None
                logits = self.logits_workspace[
                    :batch_size * self.q_heads * self.max_model_len
                ].view(batch_size * self.q_heads, self.max_model_len)
                prefix_items = batch_size * self.q_heads * splits * 130
                tail_items = batch_size * self.q_heads * tail_splits * 130
                prefix_partials = self.partials_workspace[:prefix_items].view(
                    batch_size, self.q_heads, splits, 130
                )
                tail_partials = self.partials_workspace[
                    prefix_items:prefix_items + tail_items
                ].view(batch_size, self.q_heads, tail_splits, 130)
                prefix_group_size = 4 if batch_size >= 4 else 2
                prefix_grid = (
                    (batch_size + prefix_group_size - 1) // prefix_group_size
                    * self.kv_heads * splits
                )
                tail_grid = batch_size * self.kv_heads * tail_splits
                common = (
                    cache, block_table, seq_lens, block_table.shape[1],
                    batch_size, self.kv_heads, self.q_heads,
                )
                self._launch(
                    prefix_score,
                    prefix_grid,
                    128,
                    _Arguments(
                        query_q8, query_scales, *common, self.attention_scale,
                        logits, self.max_model_len, prefix_partials, splits,
                        shared_prefix_len_override,
                    ),
                )
                self._launch(
                    prefix_value,
                    prefix_grid,
                    256,
                    _Arguments(
                        *common, logits, self.max_model_len, prefix_partials,
                        splits, shared_prefix_len_override,
                    ),
                )
                if decode_kernel == "tensor_twopass_cascade_fused_tail":
                    self._launch(
                        tail_kernels.attention_tail_fused,
                        tail_grid,
                        128,
                        _Arguments(
                            query_q8, query_scales, *common, tail_partials,
                            tail_splits, shared_prefix_len_override,
                        ),
                    )
                else:
                    self._launch(
                        tail_kernels.attention_twopass_tail_score,
                        tail_grid,
                        128,
                        _Arguments(
                            query_q8, query_scales, *common,
                            self.attention_scale, logits, self.max_model_len,
                            tail_partials, tail_splits,
                            shared_prefix_len_override,
                        ),
                    )
                    self._launch(
                        tail_kernels.attention_twopass_tail_value,
                        tail_grid,
                        256,
                        _Arguments(
                            *common, logits, self.max_model_len, tail_partials,
                            tail_splits, shared_prefix_len_override,
                        ),
                    )
                self._launch(
                    kernels.reduce_two,
                    batch_size * self.q_heads,
                    128,
                    _Arguments(
                        prefix_partials, splits, tail_partials, tail_splits,
                        batch_size * self.q_heads, output,
                    ),
                )
                return splits
            if decode_kernel == "tensor_twopass_fused":
                fused_tokens_limit = 256 if splits >= 128 else 512
                if ((active_max_seq_len + splits - 1) // splits
                        > fused_tokens_limit):
                    raise ValueError(
                        "tensor_twopass_fused exceeds the compiled shared-logit window"
                    )
                assert kernels.attention_twopass_fused is not None
                grid = batch_size * self.kv_heads * splits
                self._launch(
                    kernels.attention_twopass_fused,
                    grid,
                    128,
                    _Arguments(
                        query_q8, query_scales, cache, block_table, seq_lens,
                        block_table.shape[1], batch_size, self.kv_heads,
                        self.q_heads, self.attention_scale, partials, splits,
                    ),
                )
                self._launch(
                    kernels.reduce,
                    batch_size * self.q_heads,
                    128,
                    _Arguments(
                        partials, batch_size * self.q_heads, splits, output
                    ),
                )
                return splits
            if decode_kernel in {
                "tensor_twopass", "tensor_twopass_n8",
                "tensor_twopass_pair2", "tensor_twopass_group4",
            }:
                if (
                    self.logits_workspace is None
                    or active_max_seq_len > self.max_model_len
                ):
                    raise ValueError(
                        "tensor_twopass requires max_model_len covering the active context"
                    )
                if active_max_seq_len < splits * 64:
                    raise ValueError(
                        "tensor_twopass requires at least 64 tokens per split"
                    )
                grouped_requests = (
                    4 if decode_kernel == "tensor_twopass_group4"
                    else 2 if decode_kernel == "tensor_twopass_pair2"
                    else 1
                )
                if grouped_requests > 1 and shared_prefix_len_override < active_max_seq_len:
                    raise ValueError(
                        f"{decode_kernel} requires a fully shared active context"
                    )
                score_kernel = (
                    kernels.attention_twopass_group4_score
                    if grouped_requests == 4
                    else kernels.attention_twopass_pair2_score
                    if grouped_requests == 2
                    else kernels.attention_twopass_score
                )
                value_kernel = (
                    kernels.attention_twopass_group4_value
                    if grouped_requests == 4
                    else kernels.attention_twopass_pair2_value
                    if grouped_requests == 2
                    else kernels.attention_twopass_n8_value
                    if decode_kernel == "tensor_twopass_n8"
                    else kernels.attention_twopass_value
                )
                assert score_kernel is not None
                assert value_kernel is not None
                logits = self.logits_workspace[
                    :batch_size * self.q_heads * self.max_model_len
                ].view(batch_size * self.q_heads, self.max_model_len)
                request_groups = (
                    batch_size + grouped_requests - 1
                ) // grouped_requests
                grid = request_groups * self.kv_heads * splits
                self._launch(
                    score_kernel,
                    grid,
                    128,
                    _Arguments(
                        query_q8, query_scales, cache, block_table, seq_lens,
                        block_table.shape[1], batch_size, self.kv_heads,
                        self.q_heads, self.attention_scale, logits,
                        self.max_model_len, partials, splits,
                    ),
                )
                self._launch(
                    value_kernel,
                    grid,
                    256
                    if grouped_requests > 1 or decode_kernel == "tensor_twopass_n8"
                    else 128,
                    _Arguments(
                        cache, block_table, seq_lens, block_table.shape[1],
                        batch_size, self.kv_heads, self.q_heads, logits,
                        self.max_model_len, partials, splits,
                    ),
                )
                self._launch(
                    kernels.reduce,
                    batch_size * self.q_heads,
                    128,
                    _Arguments(
                        partials, batch_size * self.q_heads, splits, output
                    ),
                )
                return splits
            if decode_kernel == "tensor16":
                assert kernels.attention_tc is not None
                kernel = kernels.attention_tc
                grid = batch_size * self.kv_heads * splits
                arguments = _Arguments(
                    query, cache, block_table, seq_lens,
                    block_table.shape[1], batch_size, self.kv_heads,
                    self.q_heads, self.attention_scale, partials, splits,
                )
            elif decode_kernel == "tensor64":
                assert kernels.attention_tc64 is not None
                kernel = kernels.attention_tc64
                grid = batch_size * self.kv_heads * splits
                arguments = _Arguments(
                    query_q8, query_scales, cache, block_table, seq_lens,
                    block_table.shape[1], batch_size, self.kv_heads,
                    self.q_heads, self.attention_scale, partials, splits,
                )
            elif decode_kernel == "tensor_page16":
                assert kernels.attention_tc_page16 is not None
                kernel = kernels.attention_tc_page16
                grid = batch_size * self.kv_heads * splits
                arguments = _Arguments(
                    query_q8, query_scales, cache, block_table, seq_lens,
                    block_table.shape[1], batch_size, self.kv_heads,
                    self.q_heads, self.attention_scale, partials, splits,
                )
            elif decode_kernel in {"pair2_4w", "pair4_4w"}:
                kernel = (
                    kernels.attention_pair2_4w
                    if decode_kernel == "pair2_4w"
                    else kernels.attention_pair4_4w
                )
                assert kernel is not None
                grid = batch_size * self.kv_heads * splits
                arguments = _Arguments(
                    query_q8, query_scales, cache, block_table, seq_lens,
                    block_table.shape[1], batch_size, self.kv_heads,
                    self.q_heads, partials, splits,
                )
            elif decode_kernel in {"group2", "group4"}:
                chunk = int(decode_kernel.removeprefix("group"))
                query_groups = (self.gqa_group + chunk - 1) // chunk
                kernel = (
                    kernels.attention_group2
                    if chunk == 2
                    else kernels.attention_group4
                )
                assert kernel is not None
                grid = batch_size * self.kv_heads * query_groups * splits
                arguments = _Arguments(
                    query_q8, query_scales, cache, block_table, seq_lens,
                    block_table.shape[1], batch_size, self.kv_heads,
                    self.q_heads, partials, splits,
                )
            elif decode_kernel == "tile16":
                if kernels.attention_tile16 is None:
                    raise ValueError("tile16 decode requires GQA7")
                kernel = kernels.attention_tile16
                grid = batch_size * self.kv_heads * splits
                arguments = _Arguments(
                    query_q8, query_scales, cache, block_table, seq_lens,
                    block_table.shape[1], batch_size, self.kv_heads,
                    self.q_heads, partials, splits,
                )
            else:
                kernel = kernels.attention
                grid = batch_size * self.kv_heads * splits
                arguments = _Arguments(
                    query_q8, query_scales, cache, block_table, seq_lens,
                    block_table.shape[1], batch_size, self.kv_heads,
                    self.q_heads, partials, -splits,
                    self.counters[:batch_size], output,
                )
            self._launch(
                kernel,
                grid,
                128 if decode_kernel in {
                    "tile16", "pair2_4w", "pair4_4w", "tensor_page16",
                }
                else 256,
                arguments,
            )
            self._launch(
                kernels.reduce,
                batch_size * self.q_heads,
                128,
                _Arguments(partials, batch_size * self.q_heads, splits, output),
            )
            return splits
        query_q8 = self.query_q8[:batch_size]
        query_scales = self.query_scales[:batch_size]
        counters = self.counters[:batch_size]
        self._launch(
            kernels.encode_query,
            batch_size * self.q_heads,
            64,
            _Arguments(
                query, query_q8, query_scales, batch_size * self.q_heads
            ),
        )
        arguments = _Arguments(
            query_q8, query_scales, cache, block_table, seq_lens,
            block_table.shape[1], batch_size, self.kv_heads, self.q_heads,
            partials, splits, counters, output,
        )
        kernel = (
            kernels.attention_pair4
            if decode_kernel == "pair4"
            else (
                kernels.attention_pair3
                if decode_kernel == "pair3"
                else (
                    kernels.attention_pair2
                    if decode_kernel == "pair2"
                    else (
                        kernels.attention_conditional
                        if decode_kernel == "conditional"
                        else kernels.attention
                    )
                )
            )
        )
        assert kernel is not None
        self._launch(
            kernel,
            batch_size * self.kv_heads * splits,
            256,
            arguments,
        )
        if splits > 32:
            self._launch(
                kernels.reduce,
                batch_size * self.q_heads,
                128,
                _Arguments(partials, batch_size * self.q_heads, splits, output),
            )
        return splits

    def _flash_attention(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        cu_seqlens_q: torch.Tensor,
        cu_seqlens_k: torch.Tensor,
        max_seqlen_q: int,
        max_seqlen_k: int,
        output: torch.Tensor,
    ) -> torch.Tensor:
        kwargs = dict(
            q=query,
            k=key,
            v=value,
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_k=cu_seqlens_k,
            max_seqlen_q=max_seqlen_q,
            max_seqlen_k=max_seqlen_k,
            softmax_scale=self.attention_scale,
            causal=True,
            out=output,
        )
        if self.fa_version is not None:
            kwargs["fa_version"] = self.fa_version
        return flash_attn_varlen_func(**kwargs)

    def _materialize_request(
        self,
        cache: torch.Tensor,
        block_table: torch.Tensor,
        seq_len: int,
        scratch_offset: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.codec != "k8v4" or self.prefill_scratch is None:
            raise RuntimeError("bounded continuation prefill requires K8V4 scratch")
        if seq_len > self.max_model_len:
            raise ValueError(
                f"sequence length {seq_len} exceeds scratch {self.max_model_len}"
            )
        kernels = self.kernels[max(self.kernels)]
        if kernels.materialize_bf16 is None:
            raise RuntimeError("K8V4 BF16 materialization kernel is unavailable")
        if scratch_offset < 0 or (
            scratch_offset + seq_len > self.prefill_scratch.shape[1]
        ):
            raise ValueError("materialization exceeds bounded prefill scratch")
        key = self.prefill_scratch[0, scratch_offset : scratch_offset + seq_len]
        value = self.prefill_scratch[1, scratch_offset : scratch_offset + seq_len]
        self._launch(
            kernels.materialize_bf16,
            ((seq_len + 15) // 16) * self.kv_heads,
            256,
            _Arguments(
                cache, block_table, key, value,
                seq_len, block_table.numel(), self.kv_heads,
            ),
        )
        return key, value

    def prefill(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        cache: torch.Tensor,
        block_table: torch.Tensor,
        query_start_loc: torch.Tensor,
        query_start_loc_cpu: torch.Tensor,
        seq_lens: torch.Tensor,
        seq_lens_cpu: torch.Tensor,
        output: torch.Tensor,
    ) -> None:
        """Run bounded FA2 prefill from raw or materialized K8V4 K/V."""
        tokens = query.shape[0]
        if tokens == 0:
            return
        if query.shape != (tokens, self.q_heads, 128):
            raise ValueError("prefill query must be [tokens,q_heads,128]")
        expected_kv = (tokens, self.kv_heads, 128)
        if key.shape != expected_kv or value.shape != expected_kv:
            raise ValueError(f"prefill K/V must be {expected_kv}")
        if any(tensor.dtype != torch.bfloat16 for tensor in (query, key, value)):
            raise ValueError("prefill Q/K/V must be BF16")
        if output.shape != query.shape or not output.is_contiguous():
            raise ValueError("prefill output must be contiguous and match query")
        if query_start_loc_cpu.device.type != "cpu" or seq_lens_cpu.device.type != "cpu":
            raise ValueError("prefill offsets and lengths must be CPU tensors")
        requests = query_start_loc_cpu.numel() - 1
        if requests != block_table.shape[0] or seq_lens_cpu.numel() != requests:
            raise ValueError("prefill metadata request dimensions disagree")
        if seq_lens.shape != (requests,) or seq_lens.dtype != torch.int32:
            raise ValueError("prefill sequence lengths must be CUDA int32")
        if query_start_loc.dtype != torch.int32 or query_start_loc.device.type != "cuda":
            raise ValueError("prefill query offsets must be CUDA int32")
        starts = query_start_loc_cpu.tolist()
        lengths = seq_lens_cpu.tolist()
        request = 0
        while request < requests:
            begin = starts[request]
            end = starts[request + 1]
            if end <= begin:
                request += 1
                continue
            query_len = end - begin
            seq_len = lengths[request]
            cached_len = seq_len - query_len
            if cached_len < 0:
                raise ValueError("prefill sequence length cannot trail its query chunk")
            if cached_len == 0:
                run_end = request + 1
                max_query_len = query_len
                while run_end < requests:
                    next_begin = starts[run_end]
                    next_end = starts[run_end + 1]
                    next_query_len = next_end - next_begin
                    if next_query_len <= 0 or lengths[run_end] != next_query_len:
                        break
                    max_query_len = max(max_query_len, next_query_len)
                    run_end += 1
                run_tokens_end = starts[run_end]
                run_requests = run_end - request
                if begin == 0 and run_end == requests:
                    cu = query_start_loc
                else:
                    cu = self.prefill_cu[:run_requests + 1]
                    torch.sub(
                        query_start_loc[request : run_end + 1], begin, out=cu
                    )
                result = self._flash_attention(
                    query[begin:run_tokens_end],
                    key[begin:run_tokens_end],
                    value[begin:run_tokens_end],
                    cu,
                    cu,
                    max_query_len,
                    max_query_len,
                    output[begin:run_tokens_end],
                )
                if result.data_ptr() != output[begin:run_tokens_end].data_ptr():
                    output[begin:run_tokens_end].copy_(result)
                request = run_end
            else:
                run_end = request
                scratch_tokens = 0
                max_query_len = 0
                max_seq_len = 0
                while (
                    run_end < requests
                    and run_end - request < self.prefill_batch_size
                ):
                    next_begin = starts[run_end]
                    next_end = starts[run_end + 1]
                    next_query_len = next_end - next_begin
                    next_seq_len = lengths[run_end]
                    next_cached_len = next_seq_len - next_query_len
                    if next_query_len <= 0 or next_cached_len <= 0:
                        break
                    self._materialize_request(
                        cache,
                        block_table[run_end],
                        next_seq_len,
                        scratch_offset=scratch_tokens,
                    )
                    scratch_tokens += next_seq_len
                    max_query_len = max(max_query_len, next_query_len)
                    max_seq_len = max(max_seq_len, next_seq_len)
                    run_end += 1
                run_requests = run_end - request
                run_tokens_end = starts[run_end]
                q_cu = self.prefill_cu[: run_requests + 1]
                k_cu = self.prefill_k_cu[: run_requests + 1]
                torch.sub(query_start_loc[request : run_end + 1], begin, out=q_cu)
                k_cu[0].zero_()
                torch.cumsum(
                    seq_lens[request:run_end], dim=0, out=k_cu[1:]
                )
                k = self.prefill_scratch[0, :scratch_tokens]
                v = self.prefill_scratch[1, :scratch_tokens]
                result = self._flash_attention(
                    query[begin:run_tokens_end],
                    k,
                    v,
                    q_cu,
                    k_cu,
                    max_query_len,
                    max_seq_len,
                    output[begin:run_tokens_end],
                )
                if result.data_ptr() != output[begin:run_tokens_end].data_ptr():
                    output[begin:run_tokens_end].copy_(result)
                request = run_end
