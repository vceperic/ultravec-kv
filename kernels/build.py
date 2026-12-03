#!/usr/bin/env python3
"""Generate LLVM IR, PTX, and a validation cubin with the pinned 5090 tools."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tomllib

ROOT = Path(__file__).resolve().parents[1]
KERNELS = ROOT / "kernels"
BUILD = KERNELS / "build"
CONFIG = ROOT / "configs/layout-r0-d128.json"
M4_CONFIG = ROOT / "configs/layout-serving-r0-d128-k3-v2-m4.json"
ENVIRONMENT = ROOT / "configs/environment-5090.toml"
# The CUDA toolkit whose headers clang compiles against; the frozen environment is 12.8.
CUDA_PATH = os.environ.get("ULTRAVEC_CUDA_PATH", "/usr/local/cuda-12.8")

PROFILES = {
    "m6": {
        "config": CONFIG,
        "memory": 6,
        "rank": 0,
        "head_bits": 4,
        "stem": "ultravec_r0_d128_sm_120",
        "manifest": "manifest.json",
    },
    "m6-state-table": {
        "config": CONFIG,
        "memory": 6,
        "rank": 0,
        "head_bits": 4,
        "stem": "ultravec_r0_d128_state_table_sm_120",
        "manifest": "manifest-m6-state-table.json",
        "source": "kernels/ablation/state_table/ultravec_r0_d128.cu",
    },
    "m4": {
        "config": M4_CONFIG,
        "memory": 4,
        "rank": 0,
        "head_bits": 4,
        "stem": "ultravec_r0_d128_k3_v2_m4_sm_120",
        "manifest": "manifest-m4.json",
    },
}

for suffix, splits in (
    ("-s1", 1),
    ("-s2", 2),
    ("-s4", 4),
    ("-s8", 8),
    ("", 16),
    ("-s32", 32),
    ("-s48", 48),
    ("-s56", 56),
    ("-s64", 64),
    ("-s72", 72),
    ("-s80", 80),
    ("-s96", 96),
    ("-s128", 128),
):
    stem_suffix = "" if splits == 16 else f"_s{splits}"
    PROFILES[f"k8v4g128{suffix}"] = {
        "config": ROOT / "configs/layout-k8v4g128-d128.json",
        "stem": f"ultravec_k8v4g128_d128{stem_suffix}_sm_120",
        "manifest": f"manifest-k8v4g128{suffix}.json",
        "source": "kernels/src/ultravec_q4_d128.cu",
        "splits": splits,
    }

for suffix, splits in (
    ("-s1", 1),
    ("-s2", 2),
    ("-s4", 4),
    ("-s8", 8),
    ("", 16),
    ("-s32", 32),
    ("-s48", 48),
    ("-s56", 56),
    ("-s64", 64),
    ("-s72", 72),
    ("-s80", 80),
    ("-s96", 96),
    ("-s128", 128),
):
    stem_suffix = "" if splits == 16 else f"_s{splits}"
    PROFILES[f"k8v4g16{suffix}"] = {
        "config": ROOT / "configs/layout-k8v4g16-d128.json",
        "stem": f"ultravec_k8v4g16_d128{stem_suffix}_sm_120",
        "manifest": f"manifest-k8v4g16{suffix}.json",
        "source": "kernels/src/ultravec_q4_d128.cu",
        "splits": splits,
        "value_group_size": 16,
    }

for suffix, splits in (
    ("-s1", 1),
    ("-s2", 2),
    ("-s4", 4),
    ("-s8", 8),
    ("", 16),
    ("-s32", 32),
    ("-s48", 48),
    ("-s56", 56),
    ("-s64", 64),
    ("-s72", 72),
    ("-s80", 80),
    ("-s96", 96),
    ("-s128", 128),
):
    stem_suffix = "" if splits == 16 else f"_s{splits}"
    PROFILES[f"k8v4h128{suffix}"] = {
        "config": ROOT / "configs/layout-k8v4h128-d128.json",
        "stem": f"ultravec_k8v4h128_d128{stem_suffix}_sm_120",
        "manifest": f"manifest-k8v4h128{suffix}.json",
        "source": "kernels/src/ultravec_q4_d128.cu",
        "splits": splits,
        "h128": True,
        "transform_name": "normalized_sylvester_h128_v1",
    }

for suffix, splits in (
    ("-s1", 1),
    ("-s2", 2),
    ("-s4", 4),
    ("-s8", 8),
    ("", 16),
    ("-s32", 32),
    ("-s48", 48),
    ("-s56", 56),
    ("-s64", 64),
    ("-s72", 72),
    ("-s80", 80),
    ("-s96", 96),
    ("-s128", 128),
):
    stem_suffix = "" if splits == 16 else f"_s{splits}"
    PROFILES[f"k8v4h128k{suffix}"] = {
        "config": ROOT / "configs/layout-k8v4h128k-d128.json",
        "stem": f"ultravec_k8v4h128k_d128{stem_suffix}_sm_120",
        "manifest": f"manifest-k8v4h128k{suffix}.json",
        "source": "kernels/src/ultravec_q4_d128.cu",
        "splits": splits,
        "h128": True,
        "transform_name": "normalized_sylvester_h128_qk_only_v1",
        "format_version": 6,
    }

for suffix, splits in (
    ("-s1", 1),
    ("-s2", 2),
    ("-s4", 4),
    ("-s8", 8),
    ("", 16),
    ("-s32", 32),
    ("-s48", 48),
    ("-s56", 56),
    ("-s64", 64),
    ("-s72", 72),
    ("-s80", 80),
    ("-s96", 96),
    ("-s128", 128),
):
    stem_suffix = "" if splits == 16 else f"_s{splits}"
    PROFILES[f"k8v4sh128k{suffix}"] = {
        "config": ROOT / "configs/layout-k8v4sh128k-d128.json",
        "stem": f"ultravec_k8v4sh128k_d128{stem_suffix}_sm_120",
        "manifest": f"manifest-k8v4sh128k{suffix}.json",
        "source": "kernels/src/ultravec_q4_d128.cu",
        "splits": splits,
        "h128": True,
        "h128_signed": True,
        "transform_name": "signed_sylvester_h128_qk_seed65537_v1",
        "format_version": 7,
    }

for suffix, splits in (
    ("-s1", 1),
    ("-s2", 2),
    ("-s4", 4),
    ("-s8", 8),
    ("", 16),
    ("-s32", 32),
    ("-s48", 48),
    ("-s56", 56),
    ("-s64", 64),
    ("-s72", 72),
    ("-s80", 80),
    ("-s96", 96),
    ("-s128", 128),
):
    stem_suffix = "" if splits == 16 else f"_s{splits}"
    PROFILES[f"k8v4h128s8{suffix}"] = {
        "config": ROOT / "configs/layout-k8v4h128s8-d128.json",
        "stem": f"ultravec_k8v4h128s8_d128{stem_suffix}_sm_120",
        "manifest": f"manifest-k8v4h128s8{suffix}.json",
        "source": "kernels/src/ultravec_q4_d128.cu",
        "splits": splits,
        "h128": True,
        "sparse8_fp8": True,
        "transform_name": "normalized_sylvester_h128_sparse8_pair_fp8_v1",
        "format_version": 8,
    }

for suffix, splits in (
    ("-s1", 1),
    ("-s2", 2),
    ("-s4", 4),
    ("-s8", 8),
    ("", 16),
    ("-s32", 32),
    ("-s48", 48),
    ("-s56", 56),
    ("-s64", 64),
    ("-s72", 72),
    ("-s80", 80),
    ("-s96", 96),
    ("-s128", 128),
):
    stem_suffix = "" if splits == 16 else f"_s{splits}"
    PROFILES[f"k8v4h128s8i5{suffix}"] = {
        "config": ROOT / "configs/layout-k8v4h128s8i5-d128.json",
        "stem": f"ultravec_k8v4h128s8i5_d128{stem_suffix}_sm_120",
        "manifest": f"manifest-k8v4h128s8i5{suffix}.json",
        "source": "kernels/src/ultravec_q4_d128.cu",
        "splits": splits,
        "h128": True,
        "sparse8_i5f8": True,
        "transform_name": "normalized_sylvester_h128_sparse8_pair_i5f8_nearest_v3",
        "format_version": 10,
    }


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def tools(*, allow_tool_drift: bool = False) -> dict[str, Path]:
    with ENVIRONMENT.open("rb") as handle:
        config = tomllib.load(handle)
    found: dict[str, Path] = {}
    for name in ("clang", "llc", "ptxas"):
        record = config["tool"][name]
        override = os.environ.get(record["override_env"])
        resolved = Path(override) if override else Path(shutil.which(record["executable"]) or "")
        if not resolved.is_file():
            raise SystemExit(
                f"missing {name}: set {record['override_env']} or install {record['executable']}"
            )
        actual = sha256(resolved)
        if actual != record["sha256"] and not allow_tool_drift:
            raise SystemExit(
                f"{name} hash mismatch for {resolved}: expected {record['sha256']}, got {actual}; "
                f"set {record['override_env']} to the frozen executable"
            )
        found[name] = resolved
    return found


def tables(config: Path, kind: str, seed: int) -> dict:
    completed = subprocess.run(
        ["cargo", "run", "--quiet", "--locked", "--offline", "--",
         "trellis-tables", str(config), kind, str(seed)],
        cwd=ROOT, text=True, capture_output=True, check=True,
    )
    return json.loads(completed.stdout)


def render_tables(key: dict, value: dict) -> str:
    def array(name: str, values: list[int], ctype: str) -> str:
        rows = [values[index:index + 8] for index in range(0, len(values), 8)]
        body = ",\n".join("  " + ", ".join(str(item) for item in row) for row in rows)
        return f"__device__ __constant__ {ctype} {name}[{len(values)}] = {{\n{body}\n}};\n"

    def signs(name: str, stages: list[list[int]]) -> str:
        rendered = []
        for stage in stages:
            rows = [stage[index:index + 16] for index in range(0, len(stage), 16)]
            rendered.append("  {\n" + ",\n".join(
                "    " + ", ".join(str(item) for item in row) for row in rows
            ) + "\n  }")
        return f"__device__ __constant__ uint8_t {name}[3][128] = {{\n" + ",\n".join(rendered) + "\n};\n"

    return (
        "#pragma once\n#include <stdint.h>\n\n"
        + array("UV_K_CODEBOOK", key["codebook_f32_bits"], "uint32_t")
        + array("UV_V_CODEBOOK", value["codebook_f32_bits"], "uint32_t")
        + signs("UV_K_SIGNS", key["sign_bits"])
        + signs("UV_V_SIGNS", value["sign_bits"])
    )


def build_profile(name: str, k_seed: int, v_seed: int, tool: dict[str, Path]) -> dict:
    profile = PROFILES[name]
    config = profile["config"]
    if name.startswith((
        "k8v4g128", "k8v4g16", "k8v4h128", "k8v4h128k", "k8v4sh128k",
    )):
        return build_q4_profile(profile, tool)
    memory = profile["memory"]
    rank = profile["rank"]
    head_bits = profile["head_bits"]
    stem = profile["stem"]
    source = profile.get("source", "kernels/src/ultravec_r0_d128.cu")
    header = BUILD / "generated_tables.cuh"
    header.write_text(
        render_tables(tables(config, "k", k_seed), tables(config, "v", v_seed)),
        encoding="utf-8",
    )
    llvm_ir = BUILD / f"{stem}.ll"
    output = BUILD / f"{stem}.ptx"
    cubin = BUILD / f"{stem}.cubin"
    clang_command = [
        str(tool["clang"]), "-x", "cuda", "--cuda-device-only",
        f"--cuda-path={CUDA_PATH}", "--cuda-gpu-arch=sm_120",
        "-std=c++17", "-O3", "-ffp-contract=off", f"-DUV_MEMORY={memory}",
        f"-DUV_RANK={rank}", f"-DUV_HEAD_BITS={head_bits}",
        "-I", "kernels/build", "-S", "-emit-llvm",
        source, "-o", str(llvm_ir.relative_to(ROOT)),
    ]
    llc_command = [
        str(tool["llc"]), "-march=nvptx64", "-mcpu=sm_120", "-O3",
        "-o", str(output.relative_to(ROOT)), str(llvm_ir.relative_to(ROOT)),
    ]
    ptxas_command = [
        str(tool["ptxas"]), "-arch=sm_120", str(output.relative_to(ROOT)),
        "-o", str(cubin.relative_to(ROOT)),
    ]
    subprocess.run(clang_command, cwd=ROOT, check=True)
    subprocess.run(llc_command, cwd=ROOT, check=True)
    subprocess.run(ptxas_command, cwd=ROOT, check=True)
    manifest = {
        "schema_version": 1,
        "profile": name,
        "target": "sm_120",
        "arithmetic_order": "deterministic_v1",
        "trellis_memory": memory,
        "protected_rank": rank,
        "protected_bits": head_bits,
        "config": str(config.relative_to(ROOT)),
        "config_sha256": sha256(config),
        "k_seed": k_seed,
        "v_seed": v_seed,
        "source": source,
        "source_sha256": sha256(ROOT / source),
        "tables_sha256": sha256(header),
        "llvm_ir_sha256": sha256(llvm_ir),
        "ptx_sha256": sha256(output),
        "cubin_sha256": sha256(cubin),
        "tool_sha256": {tool_name: sha256(path) for tool_name, path in sorted(tool.items())},
    }
    (BUILD / profile["manifest"]).write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return manifest


def build_q4_profile(profile: dict, tool: dict[str, Path]) -> dict:
    config = profile["config"]
    stem = profile["stem"]
    source = ROOT / profile["source"]
    llvm_ir = BUILD / f"{stem}.ll"
    output = BUILD / f"{stem}.ptx"
    cubin = BUILD / f"{stem}.cubin"
    clang_command = [
        str(tool["clang"]), "-x", "cuda", "--cuda-device-only",
        f"--cuda-path={CUDA_PATH}", "--cuda-gpu-arch=sm_120",
        "-std=c++17", "-O3", "-ffp-contract=off", "-S", "-emit-llvm",
        f"-DUV_Q4_SPLITS={profile['splits']}",
        f"-DUV_K8V4_VALUE_GROUP_SIZE={profile.get('value_group_size', 128)}",
        f"-DUV_K8V4_H128={int(profile.get('h128', False))}",
        f"-DUV_K8V4_H128_SIGNED={int(profile.get('h128_signed', False))}",
        f"-DUV_K8V4_SPARSE8_FP8={int(profile.get('sparse8_fp8', False))}",
        f"-DUV_K8V4_SPARSE8_I5F8={int(profile.get('sparse8_i5f8', False))}",
        str(source.relative_to(ROOT)), "-o", str(llvm_ir.relative_to(ROOT)),
    ]
    llc_command = [
        str(tool["llc"]), "-march=nvptx64", "-mcpu=sm_120", "-O3",
        "-o", str(output.relative_to(ROOT)), str(llvm_ir.relative_to(ROOT)),
    ]
    ptxas_command = [
        str(tool["ptxas"]), "-arch=sm_120", str(output.relative_to(ROOT)),
        "-o", str(cubin.relative_to(ROOT)),
    ]
    subprocess.run(clang_command, cwd=ROOT, check=True)
    subprocess.run(llc_command, cwd=ROOT, check=True)
    subprocess.run(ptxas_command, cwd=ROOT, check=True)
    manifest = {
        "schema_version": 2,
        "profile": profile["stem"].removeprefix("ultravec_").removesuffix("_sm_120"),
        "target": "sm_120",
        "arithmetic_order": (
            "deterministic_h128_sparse8_pair_i5f8_nearest_v3"
            if profile.get("sparse8_i5f8", False)
            else
            "deterministic_h128_sparse8_pair_fp8_v1"
            if profile.get("sparse8_fp8", False)
            else "deterministic_signed_h128_v1"
            if profile.get("h128_signed", False)
            else "deterministic_h128_v1"
            if profile.get("h128", False)
            else "deterministic_v2"
        ),
        "format_version": profile.get("format_version", (
            6 if "k8v4h128k" in profile["stem"]
            else 5 if "k8v4h128" in profile["stem"]
            else 4 if "k8v4g16" in profile["stem"]
            else 3 if "k8v4" in profile["stem"]
            else 2
        )),
        "page_layout": (
            "scale_headers_then_k_rows_then_v_rows_then_sparse8_i5f8"
            if profile.get("sparse8_i5f8", False)
            else
            "scale_headers_then_k_rows_then_v_rows_then_sparse8_fp8"
            if profile.get("sparse8_fp8", False)
            else "scale_headers_then_k_rows_then_v_rows"
            if "k8v4" in profile["stem"]
            else "scale_headers_then_interleaved_kv_rows"
        ),
        "attention_splits": profile["splits"],
        "transform": profile.get("transform_name", "none"),
        "config": str(config.relative_to(ROOT)),
        "config_sha256": sha256(config),
        "source_sha256": sha256(source),
        "llvm_ir_sha256": sha256(llvm_ir),
        "ptx_sha256": sha256(output),
        "cubin_sha256": sha256(cubin),
        "tool_sha256": {tool_name: sha256(path) for tool_name, path in sorted(tool.items())},
    }
    (BUILD / profile["manifest"]).write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--k-seed", type=int, default=17)
    parser.add_argument("--v-seed", type=int, default=29)
    parser.add_argument("--profile", choices=(*PROFILES, "all"), default="m6")
    parser.add_argument(
        "--allow-tool-drift", action="store_true",
        help="build with current tools while still recording their hashes",
    )
    args = parser.parse_args()
    tool = tools(allow_tool_drift=args.allow_tool_drift)
    BUILD.mkdir(parents=True, exist_ok=True)
    names = tuple(PROFILES) if args.profile == "all" else (args.profile,)
    manifests = [build_profile(name, args.k_seed, args.v_seed, tool) for name in names]
    rendered: object = manifests[0] if len(manifests) == 1 else {"profiles": manifests}
    print(json.dumps(rendered, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
